import asyncio

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from fastapi import HTTPException

from nanoserve.gateway import (
    CLOSED,
    HALF_OPEN,
    OPEN,
    Backend,
    CircuitBreaker,
    Gateway,
    UpstreamError,
)

USAGE = {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}


class FakeUpstream:
    """Backends as a function (method, host, body) -> (status, json); may raise UpstreamError."""

    def __init__(self, handler):
        self.handler = handler
        self.calls: list[str] = []

    async def request(self, method, url, body, timeout_s):
        host = url.split("//", 1)[1].split("/", 1)[0]
        self.calls.append(host)
        return self.handler(method, host, body)

    async def close(self):
        pass


def _ok(method, host, body):
    return 200, {"choices": [{"text": "x"}], "usage": USAGE}


def _gateway(handler, threshold=2):
    backends = [
        Backend("cheap", "http://cheap", 0.1, CircuitBreaker(threshold, 60)),
        Backend("pricey", "http://pricey", 1.0, CircuitBreaker(threshold, 60)),
    ]
    up = FakeUpstream(handler)
    return Gateway(backends, {"k1": "alpha"}, upstream=up), up


def test_breaker_state_machine():
    b = CircuitBreaker(failure_threshold=2, cooldown_s=10)
    assert b.allow(0)
    b.record_failure(0)
    assert b.state == CLOSED
    b.record_failure(1)
    assert b.state == OPEN and not b.allow(5)
    assert b.allow(11)
    b.on_attempt(11)
    assert b.state == HALF_OPEN and not b.allow(11)  # only one probe
    b.record_failure(12)
    assert b.state == OPEN
    b.on_attempt(23)
    b.record_success(23)
    assert b.state == CLOSED
    assert [e["to"] for e in b.events] == [OPEN, HALF_OPEN, OPEN, HALF_OPEN, CLOSED]


def test_routes_to_cheapest_idle_backend_and_accounts_cost():
    gw, _ = _gateway(_ok)
    out = asyncio.run(gw.complete({"prompt": "1"}, "alpha"))
    assert out["gateway"] == {"backend": "cheap", "attempts": 1}
    usage = gw.usage["alpha"]
    assert usage["requests"] == 1 and usage["prompt_tokens"] == 8
    assert usage["cost_usd"] == pytest.approx(12 / 1000 * 0.1)
    assert usage["by_backend"]["cheap"]["requests"] == 1


def test_failover_and_breaker_opens():
    def handler(method, host, body):
        if host == "cheap":
            raise UpstreamError("ClientConnectorError")
        return _ok(method, host, body)

    gw, _ = _gateway(handler)
    for _ in range(3):
        out = asyncio.run(gw.complete({"prompt": "1"}, "alpha"))
        assert out["gateway"]["backend"] == "pricey"
    assert gw.backends[0].breaker.state == OPEN
    assert gw.failovers == 2  # the third request skipped the open backend entirely


def test_all_backends_down_is_503():
    gw, _ = _gateway(lambda m, h, b: (500, {"detail": "boom"}))
    with pytest.raises(HTTPException) as e:
        asyncio.run(gw.complete({"prompt": "1"}, "alpha"))
    assert e.value.status_code == 503


def test_client_errors_are_not_retried():
    gw, up = _gateway(lambda m, h, b: (400, {"detail": "bad prompt"}))
    with pytest.raises(HTTPException) as e:
        asyncio.run(gw.complete({"prompt": "?"}, "alpha"))
    assert e.value.status_code == 400 and e.value.detail == "bad prompt"
    assert up.calls == ["cheap"]


def test_health_probe_closes_breaker():
    healthy = {"cheap": False}

    def handler(method, host, body):
        if method == "GET":
            return (200, {}) if healthy[host] else (503, {})
        raise UpstreamError("down")

    gw, _ = _gateway(handler, threshold=1)
    gw.backends = gw.backends[:1]
    with pytest.raises(HTTPException):
        asyncio.run(gw.complete({"prompt": "1"}, "alpha"))
    cheap = gw.backends[0]
    assert cheap.breaker.state == OPEN
    cheap.breaker.opened_at -= 120  # cooldown elapsed
    healthy["cheap"] = True

    async def one_probe():
        task = asyncio.create_task(gw.health_loop(0.01))
        await asyncio.sleep(0.05)
        task.cancel()

    asyncio.run(one_probe())
    assert cheap.breaker.state == CLOSED


def test_auth_and_rate_limit():
    gw, _ = _gateway(_ok)
    assert gw.tenant_for("Bearer k1") == "alpha"
    with pytest.raises(HTTPException):
        gw.tenant_for("Bearer nope")
    gw.rate_limit_rps = 1.0
    gw.check_rate("alpha")
    gw.check_rate("alpha")
    with pytest.raises(HTTPException) as e:
        gw.check_rate("alpha")
    assert e.value.status_code == 429


@pytest.mark.parametrize("invalid_payload", [None, {"usage": {}}, {"usage": {"total_tokens": 1}}])
def test_invalid_usage_fails_over_without_partial_accounting(invalid_payload):
    def handler(method, host, body):
        return (200, invalid_payload) if host == "cheap" else _ok(method, host, body)

    gw, _ = _gateway(handler, threshold=1)
    result = asyncio.run(gw.complete({"prompt": "1"}, "alpha"))
    assert result["gateway"] == {"backend": "pricey", "attempts": 2}
    assert gw.backends[0].breaker.state == OPEN
    assert list(gw.usage["alpha"]["by_backend"]) == ["pricey"]


def test_cancelled_half_open_request_releases_probe(monkeypatch):
    async def scenario():
        gw, upstream = _gateway(_ok, threshold=1)
        cheap = gw.backends[0]
        cheap.breaker.record_failure(0)
        cheap.breaker.opened_at -= 120
        entered = asyncio.Event()
        request = upstream.request

        async def block(*args):
            entered.set()
            await asyncio.Future()

        monkeypatch.setattr(upstream, "request", block)
        task = asyncio.create_task(gw.complete({"prompt": "1"}, "alpha"))
        await asyncio.wait_for(entered.wait(), timeout=1)
        assert cheap.breaker.state == HALF_OPEN and cheap.breaker.probing
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cheap.inflight == 0
        monkeypatch.setattr(upstream, "request", request)
        result = await gw.complete({"prompt": "1"}, "alpha")
        assert result["gateway"]["backend"] == "cheap"
        assert cheap.breaker.state == CLOSED

    asyncio.run(scenario())


def test_stale_attempt_does_not_release_half_open_probe():
    b = CircuitBreaker(failure_threshold=1, cooldown_s=10)
    stale = b.on_attempt(0)
    b.record_failure(1, b.on_attempt(0))
    probe = b.on_attempt(11)
    b.record_success(12, stale)
    assert b.state == HALF_OPEN and not b.allow(12)
    b.record_success(13, probe)
    assert b.state == CLOSED


@pytest.mark.parametrize("status, expected", [(200, "pricey"), (502, "pricey"), (400, None)])
def test_gateway_handles_non_json_upstream_http_responses(status, expected):
    async def scenario():
        async def plain_text(_):
            return web.Response(status=status, text="proxy page")

        async def valid(_):
            return web.json_response(_ok(None, None, None)[1])

        good_app, bad_app = web.Application(), web.Application()
        good_app.router.add_post("/v1/completions", valid)
        bad_app.router.add_post("/v1/completions", plain_text)
        async with TestServer(good_app) as good, TestServer(bad_app) as bad:
            gw = Gateway(
                [
                    Backend("cheap", str(bad.make_url("/")).rstrip("/"), 0.1, CircuitBreaker()),
                    Backend("pricey", str(good.make_url("/")).rstrip("/"), 1.0, CircuitBreaker()),
                ],
                {},
            )
            try:
                if expected is None:
                    with pytest.raises(HTTPException) as e:
                        await gw.complete({"prompt": "1"}, "alpha")
                    assert e.value.status_code == 400
                    assert gw.failovers == 0
                else:
                    result = await gw.complete({"prompt": "1"}, "alpha")
                    assert result["gateway"] == {"backend": expected, "attempts": 2}
            finally:
                await gw.upstream.close()

    asyncio.run(scenario())
