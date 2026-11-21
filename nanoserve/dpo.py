"""Direct Preference Optimization on top of a LoRA SFT adapter.

Policy and reference live in the same model: the reference is the frozen SFT adapter and the
policy is a trainable copy of it, so only one base model is resident (multi-LoRA routing).

Preference pairs: chosen = the correct answer; rejected = an answer *sampled from the SFT
policy* when that sample is wrong (on-policy negatives), otherwise a one-digit corruption of
the correct answer.

    loss = -dpo_weight * log sigmoid(beta * [(log pi(c) - log ref(c)) - (log pi(r) - log ref(r))])
           - nll_weight * mean log pi(c) / answer_len          (optional, RPO-style)

    python -m nanoserve.dpo --base checkpoints/arith.pt --sft adapters/sub_sft.pt \
        --out adapters/sub_dpo.pt
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import torch
import torch.nn.functional as F

from nanoserve import arith, lora
from nanoserve.env import write_result
from nanoserve.model import GPT, load_checkpoint


def answer_logp(model: GPT, prompt: torch.Tensor, answer: torch.Tensor) -> torch.Tensor:
    """Sum of log-probabilities of the answer tokens, one value per row."""
    x, y = arith.lm_batch(prompt, answer)
    logits, _ = model(x)
    logp = F.log_softmax(logits.float(), dim=-1)
    mask = y != -1
    tok_logp = logp.gather(-1, y.clamp(min=0)[..., None]).squeeze(-1)
    return (tok_logp * mask).sum(dim=1)


def _batched_logp(
    model: GPT, prompt: torch.Tensor, answer: torch.Tensor, chunk: int = 4096
) -> torch.Tensor:
    parts = zip(prompt.split(chunk), answer.split(chunk), strict=True)
    return torch.cat([answer_logp(model, p, a) for p, a in parts])


@torch.no_grad()
def sample_answers(
    model: GPT, prompt: torch.Tensor, temperature: float, gen: torch.Generator
) -> torch.Tensor:
    idx = prompt
    for _ in range(arith.ANSWER_LEN):
        logits, _ = model(idx)
        probs = F.softmax(logits[:, -1].float() / temperature, dim=-1)
        nxt = torch.multinomial(probs, 1, generator=gen)
        idx = torch.cat([idx, nxt], dim=1)
    return idx[:, arith.PROMPT_LEN :]


def build_pairs(
    model: GPT,
    ref_name: str,
    op: str,
    pairs: torch.Tensor,
    n: int,
    temperature: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    device = model.tok_emb.weight.device
    cpu_gen = torch.Generator().manual_seed(seed)
    dev_gen = torch.Generator(device=device).manual_seed(seed)
    chosen_pairs = pairs[torch.randint(len(pairs), (n,), generator=cpu_gen)]
    prompt, chosen = arith.encode_problems(op, chosen_pairs)
    prompt, chosen = prompt.to(device), chosen.to(device)
    lora.set_adapter(model, ref_name)
    model.eval()
    sampled = torch.cat(
        [sample_answers(model, p, temperature, dev_gen) for p in prompt.split(4096)]
    )
    on_policy = (sampled != chosen).any(dim=1)
    corrupt = chosen.clone()
    pos = torch.randint(arith.ANSWER_LEN, (n,), generator=cpu_gen).to(device)
    shift = torch.randint(1, 10, (n,), generator=cpu_gen).to(device)
    digit0 = arith.TOK.stoi["0"]
    rows = torch.arange(n, device=device)
    corrupt[rows, pos] = (corrupt[rows, pos] - digit0 + shift) % 10 + digit0
    rejected = torch.where(on_policy[:, None], sampled, corrupt)
    return prompt, chosen, rejected, on_policy.float().mean().item()


def run(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    model, _ = load_checkpoint(args.base, device)
    model.set_sdpa(True)
    lora.load_adapter(model, "ref", args.sft)
    lora.copy_adapter(model, "ref", "policy")
    train_pairs, _ = arith.split_pairs()
    dev_pairs, test_pairs = arith.dev_test_split()
    before = {
        "dev": arith.accuracy(model, args.op, dev_pairs, "ref"),
        "test": arith.accuracy(model, args.op, test_pairs, "ref"),
    }

    prompt, chosen, rejected, frac_on_policy = build_pairs(
        model, "ref", args.op, train_pairs, args.pairs, args.sample_temperature, args.seed
    )
    with torch.no_grad():
        lora.set_adapter(model, "ref")
        ref_c = _batched_logp(model, prompt, chosen)
        ref_r = _batched_logp(model, prompt, rejected)

    lora.mark_only_adapter_trainable(model, "policy")
    opt = torch.optim.AdamW(lora.lora_parameters(model, "policy"), lr=args.lr, weight_decay=0.0)
    gen = torch.Generator().manual_seed(args.seed + 1)
    log = []
    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        model.train()
        lora.set_adapter(model, "policy")
        b = torch.randint(args.pairs, (args.batch_size,), generator=gen).to(device)
        both = answer_logp(
            model, torch.cat([prompt[b], prompt[b]]), torch.cat([chosen[b], rejected[b]])
        )
        pi_c, pi_r = both.chunk(2)
        margin = (pi_c - ref_c[b]) - (pi_r - ref_r[b])
        loss = -args.dpo_weight * F.logsigmoid(args.beta * margin).mean()
        if args.nll_weight:  # RPO-style anchor: keep the chosen answer likely, not just ranked
            loss = loss - args.nll_weight * pi_c.mean() / arith.ANSWER_LEN
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % args.eval_interval == 0 or step == args.steps:
            acc = arith.accuracy(model, args.op, dev_pairs[: args.eval_n], "policy")
            row = {
                "step": step,
                "loss": loss.item(),
                "reward_accuracy": (margin > 0).float().mean().item(),
                "mean_margin": (args.beta * margin).mean().item(),
                "chosen_logp_delta": (pi_c - ref_c[b]).mean().item(),
                f"dev_acc_{args.op}": acc,
            }
            log.append(row)
            print(json.dumps(row))
    after = {
        "dev": arith.accuracy(model, args.op, dev_pairs, "policy"),
        "test": arith.accuracy(model, args.op, test_pairs, "policy"),
    }
    size = lora.save_adapter(model, "policy", args.out, op=args.op, base=args.base, sft=args.sft)
    return {
        "op": args.op,
        "beta": args.beta,
        "lr": args.lr,
        "nll_weight": args.nll_weight,
        "dpo_weight": args.dpo_weight,
        "pairs": args.pairs,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "sample_temperature": args.sample_temperature,
        "frac_on_policy_negatives": frac_on_policy,
        "acc_sft": before,
        "acc_dpo": after,
        "dev_problems": len(dev_pairs),
        "test_problems": len(test_pairs),
        "adapter_file_bytes": size,
        "train_s": time.perf_counter() - t0,
        "log": log,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--base", required=True)
    p.add_argument("--sft", required=True, help="SFT adapter used as init and reference")
    p.add_argument("--op", default="-")
    p.add_argument("--out", default="adapters/sub_dpo.pt")
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--nll-weight", type=float, default=0.0, help="NLL on chosen (RPO)")
    p.add_argument("--dpo-weight", type=float, default=1.0, help="0 = NLL-only control")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--pairs", type=int, default=20000)
    p.add_argument("--sample-temperature", type=float, default=1.0)
    p.add_argument("--eval-interval", type=int, default=100)
    p.add_argument("--eval-n", type=int, default=5000)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--results", default="results/arith_dpo.json")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    payload = run(args)
    write_result(args.results, payload)
    print(json.dumps({k: v for k, v in payload.items() if k != "log"}, indent=2))


if __name__ == "__main__":
    main()
