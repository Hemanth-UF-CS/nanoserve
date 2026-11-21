"""Loss-curve PNGs from the JSONL training logs in results/.

python scripts/plot_curves.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # categorical slots 1-3, fixed order
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a64", "#e6e5e0", "#fcfcfb"
RESULTS = Path("results")


def load(name: str) -> list[dict]:
    return [json.loads(line) for line in (RESULTS / f"{name}.jsonl").read_text().splitlines()]


def style(ax: plt.Axes, title: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel("step", color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def plot_runs(ax: plt.Axes, runs: dict[str, str], train_too: bool, ymax: float) -> None:
    for i, (color, (label, name)) in enumerate(zip(SERIES, runs.items(), strict=False)):
        rows = load(name)
        steps = [r["step"] for r in rows]
        val = [r["val_loss"] for r in rows]
        ax.plot(steps, val, color=color, linewidth=2, label=f"{label} (val)")
        if train_too:
            ax.plot(steps, [r["train_loss"] for r in rows], color=color, linewidth=1.2,
                    linestyle="--", alpha=0.8, label=f"{label} (train)")  # fmt: skip
        best = min(rows, key=lambda r: r["val_loss"])
        ax.plot(best["step"], best["val_loss"], "o", color=color, markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=2)  # fmt: skip
        ax.annotate(f"{best['val_loss']:.3f}", (best["step"], best["val_loss"]),
                    textcoords="offset points", xytext=(0, -16 - 12 * i), ha="center",
                    color=INK, fontsize=8)  # fmt: skip
    ax.set_ylim(top=ymax)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)


def main() -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=SURFACE)
    runs = {"learned pos": "shakespeare_learned", "RoPE": "shakespeare_rope"}
    if (RESULTS / "shakespeare_fp32_control.jsonl").exists():
        runs["learned pos, fp32 control"] = "shakespeare_fp32_control"
    plot_runs(ax, runs, train_too=True, ymax=2.2)
    style(
        ax,
        "Tiny Shakespeare, lecture config (dot = best val; fp32 control overlaps learned pos)",
        "loss",
    )
    fig.tight_layout()
    fig.savefig(RESULTS / "shakespeare_loss.png", dpi=150)

    if (RESULTS / "ex3_pretrain.jsonl").exists():
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE)
        plot_runs(a1, {"TinyStories pretrain": "ex3_pretrain"}, train_too=True, ymax=2.0)
        style(a1, "EX3 pretraining on TinyStories", "loss")
        plot_runs(
            a2,
            {
                "from scratch, lr 3e-4": "shakespeare_learned",
                "fine-tuned, lr 1e-4": "ex3_finetune_lr1e-4",
                "fine-tuned, lr 3e-4": "ex3_finetune_lr3e-4",
            },
            train_too=False,
            ymax=2.2,
        )
        style(a2, "Shakespeare val loss: scratch vs fine-tuned", "val loss")
        fig.tight_layout()
        fig.savefig(RESULTS / "ex3_loss.png", dpi=150)


if __name__ == "__main__":
    main()
