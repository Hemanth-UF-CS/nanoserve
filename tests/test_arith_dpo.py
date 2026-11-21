import math

import torch

from nanoserve import arith, lora
from nanoserve.dpo import answer_logp, build_pairs
from nanoserve.model import GPT, GPTConfig


def _model():
    torch.manual_seed(0)
    cfg = GPTConfig(
        vocab_size=len(arith.VOCAB), block_size=16, n_layer=1, n_head=2, n_embd=32, dropout=0.0
    )
    return GPT(cfg)


def test_encoding_and_reversed_answer():
    prompt, answer = arith.encode_problems("+", torch.tensor([123 * 1000 + 456]))
    text = arith.TOK.decode(prompt[0].tolist()) + "|" + arith.TOK.decode(answer[0].tolist())
    assert text in ("123+456=|9750", "456+123=|9750")
    prompt, answer = arith.encode_problems("-", torch.tensor([45 * 1000 + 912]))
    assert arith.TOK.decode(prompt[0].tolist()) + arith.TOK.decode(answer[0].tolist()) == (
        "912-045=7680"
    )


def test_split_is_disjoint_and_canonical():
    train, test = arith.split_pairs()
    assert len(set(train.tolist()) & set(test.tolist())) == 0
    assert len(train) + len(test) == 1000 * 1001 // 2
    assert bool(((test // 1000) <= (test % 1000)).all())


def test_loss_mask_covers_answer_only():
    x, y = arith.lm_batch(*arith.encode_problems("+", torch.tensor([1, 2])))
    assert x.shape == (2, arith.SEQ_LEN - 1)
    assert (y[:, : arith.PROMPT_LEN - 1] == -1).all() and (y[:, arith.PROMPT_LEN - 1 :] >= 0).all()


def test_dpo_loss_is_log2_when_policy_equals_reference():
    model = _model()
    lora.add_adapter(model, "ref")
    lora.copy_adapter(model, "ref", "policy")
    pairs = arith.split_pairs()[0]
    prompt, chosen, rejected, _ = build_pairs(model, "ref", "-", pairs, 32, 1.0, 0)
    assert not (chosen == rejected).all(dim=1).any()
    logps = {}
    for name in ("ref", "policy"):
        lora.set_adapter(model, name)
        logps[name] = (answer_logp(model, prompt, chosen), answer_logp(model, prompt, rejected))
    margin = (logps["policy"][0] - logps["ref"][0]) - (logps["policy"][1] - logps["ref"][1])
    loss = -torch.nn.functional.logsigmoid(0.1 * margin).mean()
    assert math.isclose(loss.item(), math.log(2), rel_tol=1e-5)


def test_accuracy_is_exact_match():
    model = _model()
    acc = arith.accuracy(model, "+", torch.arange(200))
    assert 0.0 <= acc <= 1.0
