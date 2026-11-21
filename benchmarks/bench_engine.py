"""Serving benchmarks for one GPU: generation modes, slot sweep, precision, CUDA graphs.

Workload: ragged prompts cut from the Shakespeare validation split (16-128 chars) with ragged
generation lengths (32-128 tokens), all submitted at t=0 (offline batch inference). Greedy
decoding, so every mode produces identical text and only the schedule differs. Throughput
counts generated tokens only; latency and TTFT include queueing time.

    CUDA_VISIBLE_DEVICES=0 python benchmarks/bench_engine.py --ckpt checkpoints/shakespeare.pt \
        --arith-ckpt checkpoints/arith.pt --out results/engine_rtx3090.json
"""

from __future__ import annotations

import argparse
import copy
import statistics
from collections.abc import Callable
from typing import Any

import torch

from nanoserve import arith
from nanoserve.data import CharTokenizer, encode_corpus, get_batch, shakespeare_text
from nanoserve.engine import Engine, Request, now, run_naive
from nanoserve.env import write_result
from nanoserve.model import GPT, load_checkpoint
from nanoserve.quant import quantize_int8, weight_bytes

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def workload(n: int, tok: CharTokenizer, seed: int = 0) -> list[tuple[list[int], int]]:
    text = shakespeare_text()
    val = text[int(0.9 * len(text)) :]
    g = torch.Generator().manual_seed(seed)
    specs = []
    for _ in range(n):
        plen = int(torch.randint(16, 129, (1,), generator=g))
        start = int(torch.randint(0, len(val) - plen, (1,), generator=g))
        gen_len = int(torch.randint(32, 129, (1,), generator=g))
        specs.append((tok.encode(val[start : start + plen]), gen_len))
    return specs


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, round(q / 100 * (len(xs) - 1)))]


def measure(
    run: Callable[[list[Request]], list[Request]],
    specs: list[tuple[list[int], int]],
    device: torch.device,
) -> dict[str, Any]:
    reqs = [Request(list(p), n) for p, n in specs]
    torch.cuda.reset_peak_memory_stats(device)
    t0 = now(device)
    done = run(reqs)
    wall = now(device) - t0
    gen = sum(len(r.output) for r in done)
    lat = [r.latency for r in done]
    ttft = [r.ttft for r in done]
    return {
        "requests": len(done),
        "generated_tokens": gen,
        "wall_s": wall,
        "tokens_per_s": gen / wall,
        "latency_p50_s": pct(lat, 50),
        "latency_p95_s": pct(lat, 95),
        "ttft_p50_s": pct(ttft, 50),
        "ttft_p95_s": pct(ttft, 95),
        "peak_mem_bytes": torch.cuda.max_memory_allocated(device),
    }


def engine_runner(model: GPT, slots: int, policy: str, graph: bool = False) -> tuple[Any, int]:
    eng = Engine(model, max_slots=slots, policy=policy, cuda_graph=graph)
    return eng.run, eng.cache.nbytes


def warm(model: GPT, specs: list[tuple[list[int], int]], slots: int, graph: bool = False) -> None:
    run, _ = engine_runner(model, slots, "continuous", graph)
    run([Request(list(p), min(n, 8)) for p, n in specs[: 2 * slots]])


@torch.no_grad()
def val_loss(model: GPT, tok: CharTokenizer, device: torch.device, iters: int = 50) -> float:
    text = shakespeare_text()
    data = encode_corpus(text, tok)[int(0.9 * len(text)) :]
    g = torch.Generator().manual_seed(0)
    losses = []
    for _ in range(iters):
        x, y = get_batch(data, model.cfg.block_size, 64, device, g)
        losses.append(model(x, y)[1].item())
    return statistics.fmean(losses)


def precision_variants(base: GPT) -> dict[str, GPT]:
    out = {}
    for name in ("fp32", "bf16"):
        out[name] = copy.deepcopy(base).to(DTYPES[name]).eval()
    out["int8 (bf16 act)"] = quantize_int8(copy.deepcopy(base).to(torch.bfloat16)).eval()
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ckpt", default="checkpoints/shakespeare.pt")
    p.add_argument("--arith-ckpt", default="checkpoints/arith.pt")
    p.add_argument("--requests", type=int, default=256)
    p.add_argument("--mode-requests", type=int, default=64)
    p.add_argument("--slots", type=int, nargs="+", default=[1, 4, 16, 64, 128])
    p.add_argument("--out", required=True)
    args = p.parse_args()
    device = torch.device("cuda")
    gpu = torch.cuda.get_device_name(device)
    base, vocab = load_checkpoint(args.ckpt, device)
    tok = CharTokenizer(vocab)
    base.set_sdpa(True)
    model = copy.deepcopy(base).to(torch.bfloat16).eval()
    specs = workload(args.requests, tok)
    mode_specs = specs[: args.mode_requests]
    result: dict[str, Any] = {"gpu": gpu, "model_params": base.num_params()}
    print(gpu)

    # A. generation modes, bf16, 16 slots for the batched modes
    warm(model, specs, 16)
    modes = {
        "naive (no cache)": lambda r: run_naive(model, r),
        "kv cache (1 slot)": engine_runner(model, 1, "static")[0],
        "static batching (16)": engine_runner(model, 16, "static")[0],
        "continuous batching (16)": engine_runner(model, 16, "continuous")[0],
    }
    result["modes"] = []
    for name, run in modes.items():
        row = {"mode": name, **measure(run, mode_specs, device)}
        print(row)
        result["modes"].append(row)

    # B. slot sweep, static vs continuous, bf16
    result["slot_sweep"] = []
    for slots in args.slots:
        warm(model, specs, slots)
        for policy in ("static", "continuous"):
            run, kv = engine_runner(model, slots, policy)
            row = {"slots": slots, "policy": policy, "kv_cache_bytes": kv}
            row.update(measure(run, specs, device))
            print(row)
            result["slot_sweep"].append(row)

    # C. CUDA graph decode vs eager (continuous)
    result["cuda_graph"] = []
    for slots in args.slots:
        for graph in (False, True):
            warm(model, specs, slots, graph)
            run, _ = engine_runner(model, slots, "continuous", graph)
            row = {"slots": slots, "cuda_graph": graph, **measure(run, specs, device)}
            print(row)
            result["cuda_graph"].append(row)

    # D. precision: memory, quality, speed (continuous, 64 slots)
    result["precision"] = []
    variants = precision_variants(base)
    arith_variants = {}
    if args.arith_ckpt:
        arith_base, _ = load_checkpoint(args.arith_ckpt, device)
        arith_base.set_sdpa(True)
        arith_variants = precision_variants(arith_base)
        _, test_pairs = arith.dev_test_split()
    for name, m in variants.items():
        warm(m, specs, 64)
        run, kv = engine_runner(m, 64, "continuous")
        row = {
            "precision": name,
            "weight_bytes": weight_bytes(m),
            "kv_cache_bytes": kv,
            "shakespeare_val_loss": val_loss(m, tok, device),
            **measure(run, specs, device),
        }
        if arith_variants:
            row["arith_plus_test_acc"] = arith.accuracy(arith_variants[name], "+", test_pairs)
        print(row)
        result["precision"].append(row)

    result["workload"] = {
        "requests": args.requests,
        "mode_requests": args.mode_requests,
        "prompt_chars": "16-128",
        "generated_tokens_per_request": "32-128",
        "decoding": "greedy",
        "arrival": "all at t=0",
    }
    write_result(args.out, result)


if __name__ == "__main__":
    main()
