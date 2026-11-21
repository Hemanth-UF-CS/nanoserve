"""Train the character-level GPT (lecture defaults), optionally with bf16, SDPA, compile, DDP.

Single GPU:   python -m nanoserve.train --out checkpoints/shakespeare.pt
Two GPUs:     torchrun --nproc_per_node 2 -m nanoserve.train ...
Fine-tune:    python -m nanoserve.train --init-from checkpoints/pretrain.pt --lr 1e-4 ...
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from nanoserve.data import (
    CharTokenizer,
    encode_corpus,
    get_batch,
    shakespeare_text,
    train_val_split,
)
from nanoserve.env import write_result
from nanoserve.model import GPT, GPTConfig, load_checkpoint, save_checkpoint


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data", default="shakespeare", help="'shakespeare' or a path to a .txt file")
    p.add_argument("--init-from", default=None, help="checkpoint to fine-tune from")
    p.add_argument("--out", default=None, help="checkpoint path to write at the end")
    p.add_argument("--log", default=None, help="JSONL file for eval-interval metrics")
    p.add_argument("--results", default=None, help="summary JSON (with run metadata)")
    p.add_argument("--sample-out", default=None, help="write a generated sample here")
    p.add_argument("--sample-chars", type=int, default=2000)
    p.add_argument("--n-layer", type=int, default=6)
    p.add_argument("--n-head", type=int, default=6)
    p.add_argument("--n-embd", type=int, default=384)
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--rope", action="store_true", help="rotary embeddings instead of learned")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-iters", type=int, default=5000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--eval-iters", type=int, default=200)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--dtype", choices=["fp32", "tf32", "bf16"], default="fp32")
    p.add_argument("--sdpa", action="store_true", help="use F.scaled_dot_product_attention")
    p.add_argument("--compile", action="store_true", help="torch.compile the model")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def _load_data(spec: str, tok: CharTokenizer | None) -> tuple[torch.Tensor, CharTokenizer]:
    shakespeare = shakespeare_text()
    tok = tok or CharTokenizer.from_text(shakespeare)
    if spec == "shakespeare":
        return encode_corpus(shakespeare, tok), tok
    path = Path(spec)
    cache = path.with_suffix(".u8.pt")
    if cache.exists():
        return torch.load(cache, weights_only=True), tok
    data = encode_corpus(tok.filter(path.read_text(encoding="utf-8", errors="ignore")), tok)
    torch.save(data, cache)
    return data, tok


@torch.no_grad()
def estimate_loss(
    model: torch.nn.Module,
    splits: dict[str, torch.Tensor],
    args: argparse.Namespace,
    autocast: contextlib.AbstractContextManager,
    device: torch.device,
) -> dict[str, float]:
    """Mean loss over ``eval_iters`` random batches per split (fixed seed, so comparable)."""
    out = {}
    model.eval()
    for name, data in splits.items():
        gen = torch.Generator().manual_seed(0)
        losses = torch.zeros(args.eval_iters)
        for k in range(args.eval_iters):
            x, y = get_batch(data, args.block_size, args.batch_size, device, gen)
            with autocast:
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def train(args: argparse.Namespace) -> dict[str, Any]:
    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank, world = 0, 1
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    else:
        device = torch.device(args.device)
    master = rank == 0
    torch.manual_seed(args.seed)
    if args.dtype == "tf32":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    tok = None
    if args.init_from:
        base, vocab = load_checkpoint(args.init_from, "cpu")
        tok = CharTokenizer(vocab)
    data, tok = _load_data(args.data, tok)
    train_data, val_data = train_val_split(data)

    if args.init_from:
        model = base
        model.cfg.dropout = args.dropout
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = args.dropout
    else:
        cfg = GPTConfig(
            vocab_size=tok.vocab_size,
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            dropout=args.dropout,
            rope=args.rope,
        )
        model = GPT(cfg)
    args.block_size = model.cfg.block_size
    model.set_sdpa(args.sdpa)
    model.to(device)
    n_params = model.num_params()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    fwd_model: torch.nn.Module = model
    if args.compile:
        fwd_model = torch.compile(fwd_model)
    if ddp:
        fwd_model = DistributedDataParallel(fwd_model, device_ids=[device.index])

    use_bf16 = args.dtype == "bf16"
    autocast = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if use_bf16
        else contextlib.nullcontext()
    )
    gen = torch.Generator().manual_seed(args.seed + rank)
    log_f = open(args.log, "w") if (args.log and master) else None  # noqa: SIM115
    if master:
        print(f"params={n_params / 1e6:.2f}M device={device} world={world} dtype={args.dtype}")

    def sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    tokens_per_step = args.batch_size * args.block_size * world
    warmup = min(20, max(args.max_iters // 10, 1))
    timed_steps, timed_s = 0, 0.0
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    for step in range(args.max_iters + 1):
        if step % args.eval_interval == 0 or step == args.max_iters:
            if master:
                losses = estimate_loss(
                    model, {"train": train_data, "val": val_data}, args, autocast, device
                )
                tps = tokens_per_step * timed_steps / timed_s if timed_s else None
                row = {
                    "step": step,
                    "train_loss": losses["train"],
                    "val_loss": losses["val"],
                    "elapsed_s": time.perf_counter() - t_start,
                    "tokens_per_s": tps,
                }
                history.append(row)
                print(json.dumps(row))
                if log_f:
                    log_f.write(json.dumps(row) + "\n")
                    log_f.flush()
            if ddp:
                dist.barrier()
        if step == args.max_iters:
            break
        sync()
        t0 = time.perf_counter()
        x, y = get_batch(train_data, args.block_size, args.batch_size, device, gen)
        with autocast:
            _, loss = fwd_model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sync()
        if step >= warmup:
            timed_steps += 1
            timed_s += time.perf_counter() - t0

    summary: dict[str, Any] = {
        "params": n_params,
        "world_size": world,
        "steps": args.max_iters,
        "tokens_per_step": tokens_per_step,
        "tokens_per_s": tokens_per_step * timed_steps / timed_s if timed_s else math.nan,
        "final": history[-1] if history else None,
        "best_val": min(history, key=lambda r: r["val_loss"]) if history else None,
        "wall_s": time.perf_counter() - t_start,
    }
    if master and args.results:
        write_result(args.results, {"args": vars(args), "summary": summary, "history": history})
    if master and args.out:
        save_checkpoint(args.out, model, tok.vocab, train_args=vars(args), summary=summary)
    if master and args.sample_out:
        model.eval()
        g = torch.Generator(device=device).manual_seed(args.seed)
        ctx = torch.zeros((1, 1), dtype=torch.long, device=device)
        out = model.generate(ctx, args.sample_chars, temperature=1.0, generator=g)
        Path(args.sample_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.sample_out).write_text(tok.decode(out[0].tolist()))
    if log_f:
        log_f.close()
    if ddp:
        dist.destroy_process_group()
    return summary


def main(argv: list[str] | None = None) -> None:
    summary = train(parse_args(argv))
    if summary["final"] is not None:
        print(json.dumps({"summary": summary}))


if __name__ == "__main__":
    main()
