"""Two-GPU DDP scaling for the lecture config (bf16 + SDPA, fixed per-GPU batch of 64).

Runs each GPU alone, then both with torchrun, and writes ``results/ddp_scaling.json``.
The GPUs are heterogeneous (RTX 3090 + RTX 4090) and synchronous data parallelism steps at
the pace of the slower one, so efficiency is reported against two baselines:

* ``vs_sum``: DDP tokens/s over (3090 alone + 4090 alone), the ideal for unequal GPUs with
  perfect load balancing (which plain DDP does not do);
* ``vs_2x_slowest``: DDP tokens/s over 2 x the slower GPU alone, the ideal for plain DDP.

    python benchmarks/bench_ddp.py
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from nanoserve.env import write_result

PY = sys.executable


def run(cmd: list[str], gpus: str, out: Path) -> dict:
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpus}
    subprocess.run([*cmd, "--results", str(out)], env=env, check=True)
    return json.loads(out.read_text())["summary"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--work-dir", default="runs/ddp")
    args = p.parse_args()
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    flags = ["--dtype", "bf16", "--sdpa", "--max-iters", str(args.steps),
             "--eval-interval", str(args.steps), "--eval-iters", "1"]  # fmt: skip
    single = {}
    for name, gpu in (("rtx3090", "0"), ("rtx4090", "1")):
        single[name] = run([PY, "-m", "nanoserve.train", *flags], gpu, work / f"{name}.json")
    torchrun = [PY, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2"]
    ddp = run([*torchrun, "-m", "nanoserve.train", *flags], "0,1", work / "ddp.json")
    tps = {k: v["tokens_per_s"] for k, v in single.items()}
    payload = {
        "config": "lecture 6L/6H/384d, block 256, batch 64 per GPU, bf16 + SDPA, no compile",
        "steps": args.steps,
        "single_gpu_tokens_per_s": tps,
        "ddp_tokens_per_s": ddp["tokens_per_s"],
        "efficiency_vs_sum": ddp["tokens_per_s"] / sum(tps.values()),
        "efficiency_vs_2x_slowest": ddp["tokens_per_s"] / (2 * min(tps.values())),
        "speedup_vs_fastest_single": ddp["tokens_per_s"] / max(tps.values()),
    }
    print(json.dumps(payload, indent=2))
    write_result("results/ddp_scaling.json", payload)


if __name__ == "__main__":
    main()
