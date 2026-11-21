"""Render every reported number from results/*.json into results/summary.md.

The README's tables are copied from this file, so each number traces to a JSON written by a
committed script (each JSON records GPU, driver, CUDA, torch and git SHA).

    python scripts/summarize_results.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from nanoserve.env import read_result

R = Path("results")


def table(headers: list[str], rows: list[list[Any]], align: str = "") -> str:
    align = align or "l" + "r" * (len(headers) - 1)
    sep = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def short_gpu(name: str) -> str:
    return name.replace("NVIDIA GeForce ", "")


def provenance(d: dict[str, Any]) -> str:
    m = d["meta"]
    gpus = ", ".join(short_gpu(g) for g in m.get("gpus", [])) or "cpu"
    return (
        f"<sub>{gpus} · driver {m.get('driver')} · CUDA {m['cuda_runtime']} · "
        f"torch {m['torch']} · git {m['git_sha'][:7]}</sub>"
    )


def section_train_throughput() -> str:
    d = read_result(R / "train_throughput.json")
    variants = list(dict.fromkeys(r["variant"] for r in d["runs"]))
    gpus = list(dict.fromkeys(r["gpu"] for r in d["runs"]))
    rows = []
    for v in variants:
        row = [v]
        for g in gpus:
            r = next(x for x in d["runs"] if x["gpu"] == g and x["variant"] == v)
            row.append(f"{r['tokens_per_s'] / 1e3:,.0f}k ({r['speedup_vs_fp32']:.2f}x)")
        rows.append(row)
    return (
        "### Training throughput (tokens/s, lecture config)\n\n"
        + table(["variant", *[short_gpu(g) for g in gpus]], rows)
        + "\n\n"
        + provenance(d)
    )


def section_shakespeare() -> str:
    runs = {
        "learned positions (bf16+SDPA+compile)": "shakespeare_learned",
        "RoPE, EX4 (bf16+SDPA+compile)": "shakespeare_rope",
        "learned positions, fp32 explicit-math control": "shakespeare_fp32_control",
        "EX3: TinyStories pretrain -> fine-tune, lr 1e-4": "ex3_finetune_lr1e-4",
        "EX3: TinyStories pretrain -> fine-tune, lr 3e-4": "ex3_finetune_lr3e-4",
    }
    rows, prov = [], ""
    for label, name in runs.items():
        path = R / f"{name}.json"
        if not path.exists():
            continue
        d = read_result(path)
        s = d["summary"]
        rows.append(
            [
                label,
                f"{s['params'] / 1e6:.2f}M",
                f"{s['best_val']['val_loss']:.4f} @ {s['best_val']['step']}",
                f"{s['final']['val_loss']:.4f}",
                f"{s['final']['train_loss']:.4f}",
            ]
        )
        prov = provenance(d)
    out = "### Tiny Shakespeare (6L/6H/384d, block 256, dropout 0.2, 5000 steps)\n\n"
    out += table(["run", "params", "best val @ step", "val @ 5000", "train @ 5000"], rows)
    pre = R / "ex3_pretrain.json"
    if pre.exists():
        d = read_result(pre)
        f = d["summary"]["final"]
        corpus = read_result(R / "ex3_corpus.json")
        out += (
            f"\n\nEX3 pretraining: {corpus['chars_kept'] / 1e6:.0f}M chars of TinyStories "
            f"mapped to the Shakespeare vocab ({100 * corpus['frac_dropped']:.2f}% of chars "
            f"dropped), {d['summary']['steps']} steps, dropout 0: final train "
            f"{f['train_loss']:.4f} / val {f['val_loss']:.4f}."
        )
    return out + "\n\n" + prov


def section_arith() -> str:
    pre = read_result(R / "arith_pretrain.json")
    sft = read_result(R / "arith_sft.json")
    tab = read_result(R / "arith_table.json")
    acc = {(r["model"], r["op"]): r["accuracy"] for r in tab["rows"]}
    labels = {
        ("base", "+"): "base, `+`",
        ("base", "-"): "base, `-` (never trained on it)",
        ("sft", "-"): "LoRA SFT, `-`",
        ("sft+dpo", "-"): "LoRA SFT + DPO (dev-selected config), `-`",
        ("sft (adapter off)", "+"): "`+` with the adapter switched off",
        ("sft_weak", "-"): "weak LoRA SFT (100 steps), `-`",
        ("sft_weak+dpo", "-"): "weak SFT + DPO (dev-selected config), `-`",
    }
    rows = [[lbl, f"{100 * acc[k]:.2f}%"] for k, lbl in labels.items() if k in acc]
    on = tab["plus_with_adapter_on"]
    rows.append(["`+` with the SFT+DPO adapter *on*", f"{100 * on['sft+dpo']:.2f}%"])
    out = (
        f"### Arithmetic: pretrain -> LoRA SFT -> DPO (exact match, {tab['test_problems']:,} "
        "held-out test problems)\n\n" + table(["model / task", "accuracy"], rows)
    )
    out += (
        f"\n\nBase: {pre['params'] / 1e6:.2f}M params, {pre['steps']} steps. "
        f"LoRA r={sft['rank']} on {', '.join(sft['targets'])}: "
        f"{sft['trainable_params']:,} trainable params "
        f"({sft['trainable_pct_of_base']:.2f}% of the base), "
        f"adapter file {sft['adapter_file_bytes'] / 1024:.0f} KiB."
    )
    sweep = read_result(R / "arith_dpo_sweep.json")
    srows = []
    for r in sweep["runs"]:
        srows.append(
            [
                r["sft"],
                "NLL-only control" if r["kind"] != "dpo" else "DPO",
                r["beta"] if r["kind"] == "dpo" else "-",
                f"{r['lr']:g}",
                r["nll_weight"],
                r["pairs"],
                f"{100 * r['dev_sft']:.2f}%",
                f"{100 * r['dev_after']:.2f}%",
            ]
        )
    out += "\n\n#### DPO sweep (selection on dev only)\n\n" + table(
        ["SFT", "objective", "beta", "lr", "NLL w", "pairs", "dev before", "dev after"], srows
    )
    return out + "\n\n" + provenance(tab)


def section_engine(gpu_file: str) -> str:
    d = read_result(R / gpu_file)
    name = short_gpu(d["gpu"])

    def ms(x: float) -> str:
        return f"{1e3 * x:,.0f}"

    out = f"### Serving engine on {name}\n\n"
    out += "Generation modes (64 ragged requests, bf16, all submitted at t=0):\n\n"
    out += table(
        ["mode", "tok/s", "latency p50 ms", "p95 ms", "TTFT p50 ms", "p95 ms"],
        [
            [
                r["mode"],
                f"{r['tokens_per_s']:,.0f}",
                ms(r["latency_p50_s"]),
                ms(r["latency_p95_s"]),
                ms(r["ttft_p50_s"]),
                ms(r["ttft_p95_s"]),
            ]
            for r in d["modes"]
        ],
    )
    out += "\n\nSlot sweep (256 requests):\n\n"
    rows = []
    for r in d["slot_sweep"]:
        g = next(x for x in d["cuda_graph"] if x["slots"] == r["slots"] and x["cuda_graph"])
        rows.append(
            [
                r["slots"],
                r["policy"],
                f"{r['tokens_per_s']:,.0f}",
                f"{g['tokens_per_s']:,.0f}" if r["policy"] == "continuous" else "",
                ms(r["latency_p50_s"]),
                ms(r["latency_p95_s"]),
                ms(r["ttft_p50_s"]),
                ms(r["ttft_p95_s"]),
                f"{r['kv_cache_bytes'] / 2**20:.1f}",
            ]
        )
    out += table(
        [
            "slots",
            "policy",
            "tok/s",
            "tok/s + CUDA graph",
            "lat p50 ms",
            "p95 ms",
            "TTFT p50 ms",
            "p95 ms",
            "KV cache MiB",
        ],
        rows,
    )
    out += "\n\nPrecision (continuous batching, 64 slots):\n\n"
    out += table(
        ["precision", "weights MiB", "KV MiB", "Shakespeare val loss", "arith `+` acc", "tok/s"],
        [
            [
                r["precision"],
                f"{r['weight_bytes'] / 2**20:.1f}",
                f"{r['kv_cache_bytes'] / 2**20:.0f}",
                f"{r['shakespeare_val_loss']:.4f}",
                f"{100 * r['arith_plus_test_acc']:.2f}%",
                f"{r['tokens_per_s']:,.0f}",
            ]
            for r in d["precision"]
        ],
    )
    return out + "\n\n" + provenance(d)


def section_ddp() -> str:
    path = R / "ddp_scaling.json"
    if not path.exists():
        return ""
    d = read_result(path)
    rows = [
        [f"{k.upper().replace('RTX', 'RTX ')} alone", f"{v:,.0f}"]
        for k, v in d["single_gpu_tokens_per_s"].items()
    ]
    rows.append(["DDP, both GPUs", f"{d['ddp_tokens_per_s']:,.0f}"])
    return (
        "### Two-GPU DDP (bf16 + SDPA, batch 64 per GPU)\n\n"
        + table(["setup", "tokens/s"], rows)
        + f"\n\nEfficiency vs sum of singles: {100 * d['efficiency_vs_sum']:.1f}%; "
        f"vs 2x the slower GPU: {100 * d['efficiency_vs_2x_slowest']:.1f}%; "
        f"speedup over the faster GPU alone: {d['speedup_vs_fastest_single']:.2f}x.\n\n"
        + provenance(d)
    )


def main() -> None:
    parts = [
        "# Results summary\n\nGenerated by `scripts/summarize_results.py` from `results/*.json`.",
        section_train_throughput(),
        section_shakespeare(),
        section_arith(),
    ]
    for f in ("engine_rtx3090.json", "engine_rtx4090.json"):
        if (R / f).exists():
            parts.append(section_engine(f))
    parts.append(section_ddp())
    if (R / "platform_demo.md").exists():
        parts.append("### Platform demo\n\nSee [platform_demo.md](platform_demo.md).")
    (R / "summary.md").write_text("\n\n".join(p for p in parts if p) + "\n")


if __name__ == "__main__":
    main()
