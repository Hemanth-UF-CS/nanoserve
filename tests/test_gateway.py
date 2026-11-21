import asyncio

import httpx
import pytest
from fastapi import HTTPException

from nanoserve.gateway import CLOSED, HALF_OPEN, OPEN, Backend, CircuitBreaker, Gateway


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
    assert b.state == CLOSED and [e["to"] for e in b.events] == [
        OPEN,
        HALF_OPEN,
        OPEN,
        HALF_OPEN,
        CLOSED,
    ]


def _gateway(handler, tenants=None, threshold=2):
    backends = [
        Backend("cheap", "http://cheap", 0.1, CircuitBreaker(threshold, 60)),
        Backend("pricey", "http://pricey", 1.0, CircuitBreaker(threshold, 60)),
    ]
    return Gateway(backends, tenants or {"k1": "alpha"}, transport=httpx.MockTransport(handler))


def _ok(request: httpx.Request) -> httpx.Response:
    usage = {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}
    return httpx.Response(200, json={"choices": [{"text": "x"}], "usage": usage})


def test_routes_to_cheapest_idle_backend_and_accounts_cost():
    gw = _gateway(_ok)
    out = asyncio.run(gw.complete({"prompt": "1"}, "alpha"))
    assert out["gateway"] == {"backend": "cheap", "attempts": 1}
    usage = gw.usage["alpha"]
    assert usage["requests"] == 1 and usage["prompt_tokens"] == 8
    assert usage["cost_usd"] == pytest.approx(12 / 1000 * 0.1)
    assert usage["by_backend"]["cheap"]["requests"] == 1


def test_failover_and_breaker_opens():
    def handler(request):
        if request.url.host == "cheap":
            raise httpx.ConnectError("refused", request=request)
        return _ok(request)

    gw = _gateway(handler)
    for _ in range(3):
        out = asyncio.run(gw.complete({"prompt": "1"}, "alpha"))
        assert out["gateway"]["backend"] == "pricey"
    cheap = gw.backends[0]
    assert cheap.breaker.state == OPEN
    assert gw.failovers == 2  # third request skipped the open backend entirely


def test_all_backends_down_is_503():
    def handler(request):
        return httpx.Response(500, json={"detail": "boom"})

    gw = _gateway(handler)
    with pytest.raises(HTTPException) as e:
        asyncio.run(gw.complete({"prompt": "1"}, "alpha"))
    assert getattr(e.value, "status_code", None) == 503


def test_client_errors_are_not_retried():
    calls = []

    def handler(request):
        calls.append(request.url.host)
        return httpx.Response(400, json={"detail": "bad prompt"})

    gw = _gateway(handler)
    with pytest.raises(HTTPException) as e:
        asyncio.run(gw.complete({"prompt": "?"}, "alpha"))
    assert getattr(e.value, "status_code", None) == 400 and calls == ["cheap"]


def test_auth_and_rate_limit():
    gw = _gateway(_ok)
    assert gw.tenant_for("Bearer k1") == "alpha"
    with pytest.raises(HTTPException):
        gw.tenant_for("Bearer nope")
    gw.rate_limit_rps = 1.0
    gw.check_rate("alpha")
    gw.check_rate("alpha")
    with pytest.raises(HTTPException) as e:
        gw.check_rate("alpha")
    assert getattr(e.value, "status_code", None) == 429
