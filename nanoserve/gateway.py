"""LLM gateway: tenant auth, rate limits, routing, circuit breaking, failover, cost attribution.

    python -m nanoserve.gateway --port 8000 \
        --backend gpu3090=http://127.0.0.1:8001,0.20 \
        --backend gpu4090=http://127.0.0.1:8002,0.35 \
        --tenant key-alpha=alpha --tenant key-beta=beta

Routing picks the backend with the fewest in-flight requests among those whose breaker
admits traffic (ties go to the cheaper one). A connection error, timeout, 5xx or invalid
success response counts as a failure: the request is retried on the next backend, and after
``failure_threshold`` consecutive failures the backend's breaker opens for ``cooldown_s``.
After the cooldown one probe is let through (half-open); success closes the breaker.

Streaming is not proxied: ``stream=true`` is rejected with 400.
"""

from __future__ import annotations

import argparse
import asyncio
import time
from collections import defaultdict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from typing import Any, Protocol

import aiohttp
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

CLOSED, OPEN, HALF_OPEN = "closed", "open", "half_open"
USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")


@dataclass
class CircuitBreaker:
    failure_threshold: int = 3
    cooldown_s: float = 5.0
    state: str = CLOSED
    failures: int = 0
    opened_at: float = 0.0
    probing: bool = False
    events: list[dict[str, Any]] = field(default_factory=list)
    _generation: int = field(default=0, init=False)

    def _transition(self, new: str, now: float) -> None:
        if new != self.state:
            self.events.append({"t": now, "from": self.state, "to": new})
            self.state = new
            self._generation += 1

    def allow(self, now: float) -> bool:
        """Would this breaker admit a request now? (No side effects.)"""
        if self.state == CLOSED:
            return True
        if self.state == OPEN:
            return now - self.opened_at >= self.cooldown_s
        return not self.probing

    def on_attempt(self, now: float) -> int:
        """Called for the backend actually chosen; claims the single half-open probe."""
        if self.state == OPEN and now - self.opened_at >= self.cooldown_s:
            self._transition(HALF_OPEN, now)
        if self.state == HALF_OPEN:
            self.probing = True
        return self._generation

    def abandon_attempt(self, generation: int) -> None:
        if generation == self._generation and self.state == HALF_OPEN:
            self.probing = False

    def record_success(self, now: float, generation: int | None = None) -> None:
        if generation is not None and generation != self._generation:
            return
        self.failures = 0
        self.probing = False
        self._transition(CLOSED, now)

    def record_failure(self, now: float, generation: int | None = None) -> None:
        if generation is not None and generation != self._generation:
            return
        self.failures += 1
        self.probing = False
        if self.state == HALF_OPEN or self.failures >= self.failure_threshold:
            self.opened_at = now
            self._transition(OPEN, now)


@dataclass
class Backend:
    name: str
    url: str
    price_per_1k_tokens: float
    breaker: CircuitBreaker
    inflight: int = 0


@dataclass
class TokenBucket:
    rate: float
    burst: float
    tokens: float = 0.0
    last: float = 0.0

    def take(self, now: float) -> bool:
        if self.last == 0.0:
            self.tokens, self.last = self.burst, now
        self.tokens = min(self.burst, self.tokens + (now - self.last) * self.rate)
        self.last = now
        if self.tokens >= 1:
            self.tokens -= 1
            return True
        return False


class UpstreamError(Exception):
    """Connection failure or timeout talking to a backend."""


class Upstream(Protocol):
    async def request(
        self, method: str, url: str, body: dict[str, Any] | None, timeout_s: float
    ) -> tuple[int, Any]: ...

    async def close(self) -> None: ...


class AiohttpUpstream:
    """HTTP client for backends.

    aiohttp rather than httpx: under 64 concurrent requests, httpx's pool collapsed to
    ~160 req/s even on a trivial endpoint, while aiohttp sustained ~6,000 req/s
    (measured against the same server; see the README).
    """

    def __init__(self, max_connections: int = 512) -> None:
        self.max_connections = max_connections
        self.session: aiohttp.ClientSession | None = None

    async def request(
        self, method: str, url: str, body: dict[str, Any] | None, timeout_s: float
    ) -> tuple[int, Any]:
        if self.session is None:
            connector = aiohttp.TCPConnector(limit=self.max_connections)
            self.session = aiohttp.ClientSession(connector=connector)
        timeout = aiohttp.ClientTimeout(total=timeout_s, sock_connect=1.0)
        try:
            async with self.session.request(method, url, json=body, timeout=timeout) as r:
                if method == "GET" or r.status >= 500:
                    return r.status, None
                try:
                    data = await r.json(content_type=None)
                except ValueError as e:
                    if 400 <= r.status < 500:
                        return r.status, {"detail": f"upstream returned HTTP {r.status}"}
                    raise UpstreamError("invalid response JSON") from e
                return r.status, data
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            raise UpstreamError(type(e).__name__) from e

    async def close(self) -> None:
        if self.session is not None:
            await self.session.close()


def _usage_row() -> dict[str, Any]:
    return {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}


def _valid_usage(data: Any) -> bool:
    usage = data.get("usage") if isinstance(data, dict) else None
    return isinstance(usage, dict) and all(
        type(usage.get(field)) is int and usage[field] >= 0 for field in USAGE_FIELDS
    )


class Gateway:
    def __init__(
        self,
        backends: list[Backend],
        tenants: dict[str, str],
        rate_limit_rps: float = 0.0,
        timeout_s: float = 30.0,
        upstream: Upstream | None = None,
    ) -> None:
        if not backends:
            raise ValueError("need at least one backend")
        self.backends = backends
        self.tenants = tenants
        self.rate_limit_rps = rate_limit_rps
        self.buckets: dict[str, TokenBucket] = {}
        self.usage: dict[str, dict[str, Any]] = defaultdict(
            lambda: {**_usage_row(), "by_backend": defaultdict(_usage_row)}
        )
        self.failovers = 0
        self.timeout_s = timeout_s
        self.upstream: Upstream = upstream or AiohttpUpstream()
        self.reg = CollectorRegistry()
        self.m_req = Counter(
            "gateway_requests", "Requests by outcome", ["tenant", "status"], registry=self.reg
        )
        self.m_upstream = Counter(
            "gateway_upstream_attempts", "Upstream attempts", ["backend", "ok"], registry=self.reg
        )
        self.m_failover = Counter("gateway_failovers", "Retries elsewhere", registry=self.reg)
        self.m_lat = Histogram("gateway_latency_seconds", "End-to-end latency", registry=self.reg)
        g_open = Gauge("gateway_breaker_open", "1 if open", ["backend"], registry=self.reg)
        for b in backends:
            g_open.labels(b.name).set_function(lambda b=b: float(b.breaker.state == OPEN))

    def tenant_for(self, authorization: str | None) -> str:
        if not self.tenants:
            return "anonymous"
        key = (authorization or "").removeprefix("Bearer ").strip()
        if key not in self.tenants:
            raise HTTPException(401, "invalid API key")
        return self.tenants[key]

    def check_rate(self, tenant: str) -> None:
        if self.rate_limit_rps <= 0:
            return
        bucket = self.buckets.setdefault(
            tenant, TokenBucket(self.rate_limit_rps, 2 * self.rate_limit_rps)
        )
        if not bucket.take(time.monotonic()):
            raise HTTPException(429, "rate limit exceeded")

    def candidates(self) -> list[Backend]:
        now = time.monotonic()
        order = sorted(self.backends, key=lambda b: (b.inflight, b.price_per_1k_tokens))
        return [b for b in order if b.breaker.allow(now)]

    async def complete(self, body: dict[str, Any], tenant: str) -> dict[str, Any]:
        tried: set[str] = set()
        last_error = "no healthy backend"
        while True:
            pool = [b for b in self.candidates() if b.name not in tried]
            if not pool:
                raise HTTPException(503, f"all backends failed: {last_error}")
            backend = pool[0]
            if tried:
                self.failovers += 1
                self.m_failover.inc()
            tried.add(backend.name)
            generation = backend.breaker.on_attempt(time.monotonic())
            backend.inflight += 1
            status, data = 0, None
            try:
                status, data = await self.upstream.request(
                    "POST", f"{backend.url}/v1/completions", body, self.timeout_s
                )
            except UpstreamError as e:
                ok, last_error = False, f"{backend.name}: {e}"
            except asyncio.CancelledError:
                backend.breaker.abandon_attempt(generation)
                raise
            else:
                ok = 400 <= status < 500 or (200 <= status < 300 and _valid_usage(data))
                reason = "invalid completion usage" if 200 <= status < 300 else f"HTTP {status}"
                last_error = f"{backend.name}: {reason}"
            finally:
                backend.inflight -= 1
            now = time.monotonic()
            self.m_upstream.labels(backend.name, str(ok)).inc()
            if not ok:
                backend.breaker.record_failure(now, generation)
                continue
            backend.breaker.record_success(now, generation)
            if status >= 400:
                detail = data.get("detail", data) if isinstance(data, dict) else data
                raise HTTPException(status, detail)
            out = data
            self.account(tenant, backend, out["usage"])
            out["gateway"] = {"backend": backend.name, "attempts": len(tried)}
            return out

    def account(self, tenant: str, backend: Backend, usage: dict[str, int]) -> None:
        cost = usage["total_tokens"] / 1000 * backend.price_per_1k_tokens
        t = self.usage[tenant]
        for row in (t, t["by_backend"][backend.name]):
            row["requests"] += 1
            row["prompt_tokens"] += usage["prompt_tokens"]
            row["completion_tokens"] += usage["completion_tokens"]
            row["cost_usd"] += cost

    async def health_loop(self, interval_s: float) -> None:
        """Probe backends whose breaker is open/half-open so they recover without traffic."""
        while True:
            await asyncio.sleep(interval_s)
            for b in self.backends:
                if b.breaker.state == CLOSED or not b.breaker.allow(time.monotonic()):
                    continue
                generation = b.breaker.on_attempt(time.monotonic())
                try:
                    status, _ = await self.upstream.request("GET", f"{b.url}/health", None, 1.0)
                    healthy = status == 200
                except UpstreamError:
                    healthy = False
                except asyncio.CancelledError:
                    b.breaker.abandon_attempt(generation)
                    raise
                now = time.monotonic()
                (b.breaker.record_success if healthy else b.breaker.record_failure)(now, generation)


def build_app(gw: Gateway, health_interval_s: float = 1.0) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        task = asyncio.create_task(gw.health_loop(health_interval_s))
        yield
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        await gw.upstream.close()

    app = FastAPI(title="nanoserve gateway", lifespan=lifespan)
    app.state.gateway = gw

    @app.post("/v1/completions")
    async def completions(
        request: Request, authorization: str | None = Header(default=None)
    ) -> dict[str, Any]:
        tenant = gw.tenant_for(authorization)
        body = await request.json()
        if body.get("stream"):
            gw.m_req.labels(tenant, "400").inc()
            raise HTTPException(400, "the gateway does not proxy streaming; call a server")
        gw.check_rate(tenant)
        t0 = time.perf_counter()
        try:
            out = await gw.complete(body, tenant)
        except HTTPException as e:
            gw.m_req.labels(tenant, str(e.status_code)).inc()
            raise
        gw.m_req.labels(tenant, "200").inc()
        gw.m_lat.observe(time.perf_counter() - t0)
        return out

    @app.get("/v1/usage")
    async def usage() -> dict[str, Any]:
        return {"tenants": gw.usage, "failovers": gw.failovers}

    @app.get("/v1/backends")
    async def backends() -> list[dict[str, Any]]:
        return [
            {
                "name": b.name,
                "url": b.url,
                "price_per_1k_tokens": b.price_per_1k_tokens,
                "inflight": b.inflight,
                "breaker": b.breaker.state,
                "breaker_events": b.breaker.events,
            }
            for b in gw.backends
        ]

    @app.get("/health")
    async def health() -> dict[str, Any]:
        up = [b.name for b in gw.backends if b.breaker.state != OPEN]
        return {"status": "ok" if up else "degraded", "backends_up": up}

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(generate_latest(gw.reg), media_type=CONTENT_TYPE_LATEST)

    return app


def parse_backend(spec: str, threshold: int, cooldown: float) -> Backend:
    name, rest = spec.split("=", 1)
    url, price = rest.rsplit(",", 1)
    return Backend(name, url.rstrip("/"), float(price), CircuitBreaker(threshold, cooldown))


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--backend", action="append", required=True, help="name=url,price_per_1k")
    p.add_argument("--tenant", action="append", default=[], help="api_key=tenant (repeatable)")
    p.add_argument("--rate-limit-rps", type=float, default=0.0, help="per tenant; 0 = off")
    p.add_argument("--failure-threshold", type=int, default=3)
    p.add_argument("--cooldown-s", type=float, default=5.0)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args(argv)
    backends = [parse_backend(s, args.failure_threshold, args.cooldown_s) for s in args.backend]
    tenants = dict(s.split("=", 1) for s in args.tenant)
    gw = Gateway(backends, tenants, args.rate_limit_rps)
    uvicorn.run(build_app(gw), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
