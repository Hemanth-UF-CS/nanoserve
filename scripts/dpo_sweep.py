"""Small DPO hyper-parameter sweep on top of a strong and a weak SFT adapter.

Selection uses the *dev* split only; the chosen configuration is re-reported on test.

    python scripts/dpo_sweep.py --strong adapters/sub_sft.pt --weak adapters/sub_sft_weak.pt
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

from nanoserve import dpo
from nanoserve.env import write_result

GRID = {"beta": [0.1, 0.5], "lr": [1e-4, 1e-5], "nll_weight": [0.0, 1.0], "pairs": [5000, 20000]}
# NLL-only controls (dpo_weight 0): how much of a DPO+NLL gain is just more supervised training?
CONTROLS = [{"beta": 0.1, "lr": lr, "nll_weight": 1.0, "pairs": 20000} for lr in (1e-4, 1e-5)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="checkpoints/arith.pt")
    p.add_argument("--strong", default="adapters/sub_sft.pt")
    p.add_argument("--weak", default="adapters/sub_sft_weak.pt")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--work-dir", default="runs/dpo_sweep")
    p.add_argument("--out", default="results/arith_dpo_sweep.json")
    args = p.parse_args()
    runs = []
    grid = [dict(zip(GRID, v, strict=True)) for v in itertools.product(*GRID.values())]
    jobs = [(cfg, 1.0) for cfg in grid] + [(cfg, 0.0) for cfg in CONTROLS]
    for sft_name, sft_path in (("strong", args.strong), ("weak", args.weak)):
        for cfg, dpo_weight in jobs:
            kind = "dpo" if dpo_weight else "nll_only_control"
            tag = kind + "_" + "_".join(f"{k}{v}" for k, v in cfg.items())
            out = Path(args.work_dir) / f"{sft_name}_{tag}.pt"
            dargs = dpo.build_parser().parse_args(
                [
                    "--base", args.base, "--sft", sft_path, "--out", str(out),
                    "--steps", str(args.steps), "--eval-interval", str(args.steps),
                    "--beta", str(cfg["beta"]), "--lr", str(cfg["lr"]),
                    "--nll-weight", str(cfg["nll_weight"]), "--pairs", str(cfg["pairs"]),
                    "--dpo-weight", str(dpo_weight),
                ]
            )  # fmt: skip
            res = dpo.run(dargs)
            row = {
                "sft": sft_name,
                "kind": kind,
                **cfg,
                "adapter": str(out),
                "frac_on_policy_negatives": res["frac_on_policy_negatives"],
                "dev_sft": res["acc_sft"]["dev"],
                "dev_after": res["acc_dpo"]["dev"],
                "test_sft": res["acc_sft"]["test"],
                "test_after": res["acc_dpo"]["test"],
            }
            print(row)
            runs.append(row)
    best = {
        name: max(
            (r for r in runs if r["sft"] == name and r["kind"] == "dpo"),
            key=lambda r: r["dev_after"],
        )
        for name in ("strong", "weak")
    }
    payload = {"grid": GRID, "controls": CONTROLS, "steps": args.steps, "runs": runs}
    write_result(args.out, {**payload, "best_dpo_by_dev": best})


if __name__ == "__main__":
    main()
