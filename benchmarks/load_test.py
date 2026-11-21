"""Closed-loop load test against the gateway (or a single server) with answer checking.

Each worker keeps one request in flight. The client is aiohttp: an httpx client collapsed
to ~160 req/s at 64 connections even against a trivial endpoint, which would have measured
the load generator instead of the system. Requests alternate between the base model on
addition (``model=arith``) and the SFT+DPO adapter on subtraction (``model=sub``) using
held-out test problems, so the run also verifies that multi-LoRA routing returns correct answers
under load. Tenants rotate across the supplied API keys.

    python benchmarks/load_test.py --url http://127.0.0.1:8000 --concurrency 1 8 32 64 \
        --key key-alpha --key key-beta --out results/load_test.json
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import time
from collections import Counter
from typing import Any

import aiohttp

from nanoserve import arith


def problems(n: int, seed: int = 0) -> list[dict[str, Any]]:
    _, test_pairs = arith.dev_test_split()
    out = []
    for i, op in zip(range(n), itertools.cycle("+-"), strict=False):
        pair = test_pairs[(seed + i * 7919) % len(test_pairs)][None]
        prompt, answer = arith.encode_problems(op, pair)
        out.append(
            {
                "prompt": arith.TOK.decode(prompt[0].tolist()),
                "expected": arith.TOK.decode(answer[0].tolist()),
                "model": "arith" if op == "+" else "sub",
            }
        )
    return out


def pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, round(q / 100 * (len(xs) - 1)))]


async def run_level(
    url: str,
    concurrency: int,
    duration_s: float,
    keys: list[str],
    on_tick: Any = None,
) -> dict[str, Any]:
    """Run ``concurrency`` closed-loop workers for ``duration_s``; return summary + timeline."""
    probs = problems(4096)
    counter = itertools.count()
    records: list[dict[str, Any]] = []
    connector = aiohttp.TCPConnector(limit=concurrency + 8)
    timeout = aiohttp.ClientTimeout(total=60.0)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as client:
        t0 = time.perf_counter()
        deadline = t0 + duration_s

        async def worker(wid: int) -> None:
            while time.perf_counter() < deadline:
                i = next(counter)
                pr = probs[i % len(probs)]
                key = keys[i % len(keys)] if keys else None
                headers = {"Authorization": f"Bearer {key}"} if key else {}
                body = {"prompt": pr["prompt"], "max_tokens": arith.ANSWER_LEN,
                        "model": pr["model"]}  # fmt: skip
                start = time.perf_counter()
                rec: dict[str, Any] = {"t": start - t0, "model": pr["model"]}
                try:
                    async with client.post(
                        f"{url}/v1/completions", json=body, headers=headers
                    ) as r:
                        rec["status"] = r.status
                        out = await r.json(content_type=None)
                    if rec["status"] == 200:
                        rec["correct"] = out["choices"][0]["text"] == pr["expected"]
                        rec["tokens"] = out["usage"]["completion_tokens"]
                        gw = out.get("gateway", {})
                        rec["backend"] = gw.get("backend", out.get("backend"))
                        rec["attempts"] = gw.get("attempts", 1)
                except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                    rec["status"] = type(e).__name__
                rec["latency_s"] = time.perf_counter() - start
                records.append(rec)

        tasks = [asyncio.create_task(worker(w)) for w in range(concurrency)]
        if on_tick is not None:
            tasks.append(asyncio.create_task(on_tick(t0)))
        await asyncio.gather(*tasks)
        wall = time.perf_counter() - t0

    ok = [r for r in records if r["status"] == 200]
    lat = [r["latency_s"] for r in ok]
    return {
        "concurrency": concurrency,
        "duration_s": wall,
        "requests": len(records),
        "ok": len(ok),
        "failed": len(records) - len(ok),
        "failure_kinds": dict(Counter(str(r["status"]) for r in records if r["status"] != 200)),
        "requests_per_s": len(ok) / wall,
        "completion_tokens_per_s": sum(r["tokens"] for r in ok) / wall,
        "latency_p50_s": pct(lat, 50),
        "latency_p95_s": pct(lat, 95),
        "latency_p99_s": pct(lat, 99),
        "answer_accuracy": sum(r["correct"] for r in ok) / len(ok) if ok else None,
        "answer_accuracy_by_model": {
            m: sum(r["correct"] for r in ok if r["model"] == m)
            / max(1, sum(r["model"] == m for r in ok))
            for m in ("arith", "sub")
        },
        "by_backend": dict(Counter(r.get("backend") for r in ok)),
        "retried_requests": sum(r.get("attempts", 1) > 1 for r in ok),
        "timeline": records,
    }


def main() -> None:
    from nanoserve.env import write_result

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32, 64])
    p.add_argument("--duration-s", type=float, default=15.0)
    p.add_argument("--key", action="append", default=[])
    p.add_argument("--out", default=None)
    args = p.parse_args()
    levels = []
    for c in args.concurrency:
        res = asyncio.run(run_level(args.url, c, args.duration_s, args.key))
        res.pop("timeline")
        print(json.dumps(res))
        levels.append(res)
    if args.out:
        write_result(args.out, {"url": args.url, "levels": levels})


if __name__ == "__main__":
    main()
