"""3-digit arithmetic as a GPT task (lecture EX2), plus the evaluation shared by SFT and DPO.

Format: ``"123+045=" -> "8610"``. Operands are zero-padded to 3 digits and the 4-digit result
is written *reversed* (least-significant digit first), so the model can emit carries in the
order it computes them. Loss is applied to the answer tokens only.

Held-out split: problems are split on the unordered operand pair, so ``a+b`` and ``b+a`` (and
the single subtraction ``max-min``) always land on the same side of the split. The held-out
problems are further split into dev (monitoring, hyper-parameter selection) and test (the
only numbers reported in the results table).

    python -m nanoserve.arith pretrain --out checkpoints/arith.pt
    python -m nanoserve.arith table --base checkpoints/arith.pt --adapters sft=a.pt dpo=b.pt
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import torch

from nanoserve import lora
from nanoserve.data import CharTokenizer
from nanoserve.env import write_result
from nanoserve.model import GPT, GPTConfig, load_checkpoint, save_checkpoint

VOCAB = "+-0123456789="
TOK = CharTokenizer(VOCAB)
PROMPT_LEN = 8  # "123+045="
ANSWER_LEN = 4
SEQ_LEN = PROMPT_LEN + ANSWER_LEN
DEV_SIZE = 10_000  # first DEV_SIZE held-out problems: monitoring and hyper-parameter selection


def operands(op: str, pair: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Map canonical pair ids (lo * 1000 + hi, lo <= hi) to operands for ``op``."""
    lo, hi = pair // 1000, pair % 1000
    if op == "-":
        return hi, lo  # non-negative result
    swap = (pair * 2654435761 % 2**32) % 2 == 1  # deterministic order for '+'
    return torch.where(swap, hi, lo), torch.where(swap, lo, hi)


def split_pairs(test_frac: float = 0.1, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    lo, hi = torch.meshgrid(torch.arange(1000), torch.arange(1000), indexing="ij")
    canon = (lo * 1000 + hi)[lo <= hi]
    perm = canon[torch.randperm(len(canon), generator=torch.Generator().manual_seed(seed))]
    n_test = int(test_frac * len(perm))
    return perm[n_test:], perm[:n_test]


def dev_test_split() -> tuple[torch.Tensor, torch.Tensor]:
    """Held-out problems split into dev (selection) and test (reported numbers only)."""
    _, heldout = split_pairs()
    return heldout[:DEV_SIZE], heldout[DEV_SIZE:]


def _digits(x: torch.Tensor, n: int) -> torch.Tensor:
    pows = 10 ** torch.arange(n - 1, -1, -1)
    return (x[:, None] // pows) % 10


def encode_problems(op: str, pairs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Token tensors ``(N, PROMPT_LEN)`` prompts and ``(N, ANSWER_LEN)`` reversed answers."""
    a, b = operands(op, pairs)
    result = a + b if op == "+" else a - b
    digit0 = TOK.stoi["0"]
    prompt = torch.cat(
        [
            _digits(a, 3) + digit0,
            torch.full((len(a), 1), TOK.stoi[op]),
            _digits(b, 3) + digit0,
            torch.full((len(a), 1), TOK.stoi["="]),
        ],
        dim=1,
    )
    answer = _digits(result, ANSWER_LEN).flip(1) + digit0
    return prompt, answer


def lm_batch(prompt: torch.Tensor, answer: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Next-token inputs/targets with the loss masked (-1) everywhere except the answer."""
    seq = torch.cat([prompt, answer], dim=1)
    x, y = seq[:, :-1], seq[:, 1:].clone()
    y[:, : PROMPT_LEN - 1] = -1
    return x, y


def sample_batch(
    op: str, pairs: torch.Tensor, n: int, gen: torch.Generator, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    idx = torch.randint(len(pairs), (n,), generator=gen)
    x, y = lm_batch(*encode_problems(op, pairs[idx]))
    return x.to(device), y.to(device)


@torch.no_grad()
def greedy_answers(model: GPT, prompt: torch.Tensor, batch: int = 4096) -> torch.Tensor:
    """Greedy-decode ANSWER_LEN tokens for each prompt (fixed length, so a plain forward)."""
    model.eval()
    device = model.tok_emb.weight.device
    outs = []
    for chunk in prompt.split(batch):
        idx = chunk.to(device)
        for _ in range(ANSWER_LEN):
            logits, _ = model(idx)
            idx = torch.cat([idx, logits[:, -1].argmax(-1, keepdim=True)], dim=1)
        outs.append(idx[:, PROMPT_LEN:].cpu())
    return torch.cat(outs)


def accuracy(model: GPT, op: str, pairs: torch.Tensor, adapter: str | None = None) -> float:
    """Exact-match accuracy on every problem in ``pairs``."""
    if lora.adapter_names(model):
        lora.set_adapter(model, adapter)
    prompt, answer = encode_problems(op, pairs)
    pred = greedy_answers(model, prompt)
    if lora.adapter_names(model):
        lora.set_adapter(model, None)
    return (pred == answer).all(dim=1).float().mean().item()


def pretrain(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    train_pairs, _ = split_pairs()
    dev_pairs, _ = dev_test_split()
    cfg = GPTConfig(
        vocab_size=len(VOCAB),
        block_size=16,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=0.0,
    )
    model = GPT(cfg).to(device)
    model.set_sdpa(True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05
    )
    gen = torch.Generator().manual_seed(args.seed)
    log = []
    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        x, y = sample_batch("+", train_pairs, args.batch_size, gen, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % args.eval_interval == 0 or step == args.steps:
            acc = accuracy(model, "+", dev_pairs[: args.eval_n])
            model.train()
            row = {"step": step, "loss": loss.item(), "dev_acc_plus": acc}
            log.append(row)
            print(json.dumps(row))
    save_checkpoint(args.out, model, VOCAB, train_args=vars(args))
    return {
        "params": model.num_params(),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "train_s": time.perf_counter() - t0,
        "log": log,
    }


def table(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate base and adapters on the held-out *test* problems for '+' and '-'."""
    model, _ = load_checkpoint(args.base, args.device)
    _, test_pairs = dev_test_split()
    names = []
    for spec in args.adapters:
        name, path = spec.split("=", 1)
        lora.load_adapter(model, name, path)
        names.append(name)
    model.set_sdpa(True)
    rows = [
        {"model": "base", "op": "+", "accuracy": accuracy(model, "+", test_pairs)},
        {"model": "base", "op": "-", "accuracy": accuracy(model, "-", test_pairs)},
    ]
    for name in names:
        rows.append({"model": name, "op": "-", "accuracy": accuracy(model, "-", test_pairs, name)})
    for name in names:
        lora.set_adapter(model, None)
        rows.append(
            {
                "model": f"{name} (adapter off)",
                "op": "+",
                "accuracy": accuracy(model, "+", test_pairs),
            }
        )
    plus_with = {n: accuracy(model, "+", test_pairs, n) for n in names}
    return {"test_problems": len(test_pairs), "rows": rows, "plus_with_adapter_on": plus_with}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pre = sub.add_parser("pretrain")
    pre.add_argument("--out", default="checkpoints/arith.pt")
    pre.add_argument("--n-layer", type=int, default=4)
    pre.add_argument("--n-head", type=int, default=4)
    pre.add_argument("--n-embd", type=int, default=256)
    pre.add_argument("--steps", type=int, default=6000)
    pre.add_argument("--batch-size", type=int, default=512)
    pre.add_argument("--lr", type=float, default=1e-3)
    pre.add_argument("--eval-interval", type=int, default=500)
    pre.add_argument("--eval-n", type=int, default=5000)
    pre.add_argument("--seed", type=int, default=1337)
    pre.add_argument("--results", default="results/arith_pretrain.json")
    tab = sub.add_parser("table")
    tab.add_argument("--base", required=True)
    tab.add_argument("--adapters", nargs="*", default=[], help="name=path.pt")
    tab.add_argument("--results", default="results/arith_table.json")
    for sp in (pre, tab):
        sp.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    payload = pretrain(args) if args.cmd == "pretrain" else table(args)
    write_result(args.results, payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
