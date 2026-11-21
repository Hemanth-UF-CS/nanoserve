"""Retrain the dev-selected DPO config into adapters/sub_dpo.pt and build the results table.

python scripts/finalize_arith.py
"""

from __future__ import annotations

from nanoserve import arith, dpo
from nanoserve.env import read_result


def main() -> None:
    best = read_result("results/arith_dpo_sweep.json")["best_dpo_by_dev"]["strong"]
    dpo.main(
        [
            "--base", "checkpoints/arith.pt", "--sft", "adapters/sub_sft.pt",
            "--out", "adapters/sub_dpo.pt", "--beta", str(best["beta"]), "--lr", str(best["lr"]),
            "--nll-weight", str(best["nll_weight"]), "--pairs", str(best["pairs"]),
        ]
    )  # fmt: skip
    weak = read_result("results/arith_dpo_sweep.json")["best_dpo_by_dev"]["weak"]
    arith.main(
        [
            "table", "--base", "checkpoints/arith.pt",
            "--adapters", "sft=adapters/sub_sft.pt", "sft+dpo=adapters/sub_dpo.pt",
            "sft_weak=adapters/sub_sft_weak.pt", f"sft_weak+dpo={weak['adapter']}",
        ]
    )  # fmt: skip


if __name__ == "__main__":
    main()
