"""Training throughput (tokens/s) for fp32 / tf32 / bf16 / bf16+SDPA / bf16+SDPA+compile.

Runs the lecture config for ``--steps`` steps per variant on every visible GPU and writes
``results/train_throughput.json``. Throughput excludes the first warmup steps (where
``torch.compile`` compiles) and evaluation time.

    CUDA_DEVICE_ORDER=PCI_BUS_ID python benchmarks/bench_train.py
"""

from __future__ import annotations

import argparse

import torch

from nanoserve.env import write_result
from nanoserve.train import parse_args, train

VARIANTS = {
    "fp32": [],
    "tf32": ["--dtype", "tf32"],
    "bf16": ["--dtype", "bf16"],
    "bf16+sdpa": ["--dtype", "bf16", "--sdpa"],
    "bf16+sdpa+compile": ["--dtype", "bf16", "--sdpa", "--compile"],
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--out", default="results/train_throughput.json")
    args = p.parse_args()
    results = []
    for dev in range(torch.cuda.device_count()):
        for name, flags in VARIANTS.items():
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch._dynamo.reset()
            targs = parse_args(
                [
                    "--max-iters", str(args.steps), "--eval-interval", str(args.steps),
                    "--eval-iters", "1", "--device", f"cuda:{dev}", *flags,
                ]
            )  # fmt: skip
            torch.cuda.set_device(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            s = train(targs)
            row = {
                "gpu": torch.cuda.get_device_name(dev),
                "variant": name,
                "tokens_per_s": s["tokens_per_s"],
                "peak_mem_bytes": torch.cuda.max_memory_allocated(dev),
                "steps": args.steps,
                "tokens_per_step": s["tokens_per_step"],
            }
            print(row)
            results.append(row)
    for gpu in {r["gpu"] for r in results}:
        base = next(r for r in results if r["gpu"] == gpu and r["variant"] == "fp32")
        for r in results:
            if r["gpu"] == gpu:
                r["speedup_vs_fp32"] = r["tokens_per_s"] / base["tokens_per_s"]
    write_result(args.out, {"config": "lecture (6L/6H/384d, block 256, batch 64)", "runs": results})


if __name__ == "__main__":
    main()
