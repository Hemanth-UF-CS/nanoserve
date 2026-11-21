"""LoRA supervised fine-tuning of the arithmetic base model on a new operation.

python -m nanoserve.sft --base checkpoints/arith.pt --op - --out adapters/sub_sft.pt
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import torch

from nanoserve import arith, lora
from nanoserve.env import write_result
from nanoserve.model import load_checkpoint

SFT_TARGETS = ("attn.qkv", "attn.proj", "ffwd.fc1", "ffwd.fc2")


def run(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    model, _ = load_checkpoint(args.base, device)
    model.set_sdpa(True)
    total_base = model.num_params()
    lora.add_adapter(model, args.name, r=args.rank, alpha=args.alpha, targets=SFT_TARGETS)
    trainable = lora.mark_only_adapter_trainable(model, args.name)
    lora.set_adapter(model, args.name)
    train_pairs, _ = arith.split_pairs()
    dev_pairs, _ = arith.dev_test_split()
    opt = torch.optim.AdamW(lora.lora_parameters(model, args.name), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05
    )
    gen = torch.Generator().manual_seed(args.seed)
    log = []
    t0 = time.perf_counter()
    model.train()
    for step in range(1, args.steps + 1):
        x, y = arith.sample_batch(args.op, train_pairs, args.batch_size, gen, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % args.eval_interval == 0 or step == args.steps:
            acc = arith.accuracy(model, args.op, dev_pairs[: args.eval_n], args.name)
            lora.set_adapter(model, args.name)
            model.train()
            row = {"step": step, "loss": loss.item(), f"dev_acc_{args.op}": acc}
            log.append(row)
            print(json.dumps(row))
    size = lora.save_adapter(model, args.name, args.out, op=args.op, base=args.base)
    return {
        "op": args.op,
        "rank": args.rank,
        "alpha": args.alpha,
        "targets": list(SFT_TARGETS),
        "trainable_params": trainable,
        "base_params": total_base,
        "trainable_pct_of_base": 100.0 * trainable / total_base,
        "adapter_file_bytes": size,
        "steps": args.steps,
        "train_s": time.perf_counter() - t0,
        "log": log,
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--base", required=True)
    p.add_argument("--op", default="-")
    p.add_argument("--name", default="sub")
    p.add_argument("--out", default="adapters/sub_sft.pt")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--eval-n", type=int, default=5000)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--results", default="results/arith_sft.json")
    args = p.parse_args(argv)
    payload = run(args)
    write_result(args.results, payload)
    print(json.dumps({k: v for k, v in payload.items() if k != "log"}, indent=2))


if __name__ == "__main__":
    main()
