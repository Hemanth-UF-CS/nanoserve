import math

import pytest
import torch
from conftest import DEVICES, tiny_config

from nanoserve.model import GPT


def test_initial_loss_is_near_uniform(tiny_model):
    idx = torch.randint(0, 17, (4, 16))
    _, loss = tiny_model(idx, idx)
    assert abs(loss.item() - math.log(17)) < 0.3


def test_future_tokens_do_not_affect_past(tiny_model):
    """Lecture correction: tokens from the future cannot communicate with the past."""
    idx = torch.randint(0, 17, (1, 16))
    changed = idx.clone()
    changed[0, 10:] = (changed[0, 10:] + 1) % 17
    a, _ = tiny_model(idx)
    b, _ = tiny_model(changed)
    torch.testing.assert_close(a[:, :10], b[:, :10])
    assert not torch.allclose(a[:, 10:], b[:, 10:])


def test_attention_scaled_by_head_size():
    """Lecture correction: scores are scaled by head_size**-0.5, not n_embd**-0.5."""
    torch.manual_seed(0)
    attn = GPT(tiny_config(n_head=4)).eval().blocks[0].attn
    x = torch.randn(2, 8, 32)
    q, k, v = attn.qkv(x).split(32, dim=2)
    q, k, v = (t.view(2, 8, 4, 8).transpose(1, 2) for t in (q, k, v))
    mask = torch.tril(torch.ones(8, 8, dtype=torch.bool))

    def manual(scale: float) -> torch.Tensor:
        att = (q @ k.transpose(-2, -1) * scale).masked_fill(~mask, float("-inf"))
        y = (att.softmax(-1) @ v).transpose(1, 2).reshape(2, 8, 32)
        return attn.proj(y)

    out = attn(x)
    torch.testing.assert_close(out, manual(8**-0.5))
    assert not torch.allclose(out, manual(32**-0.5), atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rope", [False, True])
def test_sdpa_matches_explicit_math(device, rope):
    torch.manual_seed(0)
    model = GPT(tiny_config(rope=rope)).to(device).eval()
    idx = torch.randint(0, 17, (3, 32), device=device)
    ref, _ = model(idx)
    model.set_sdpa(True)
    fast, _ = model(idx)
    torch.testing.assert_close(fast, ref, atol=1e-5, rtol=1e-4)


def test_rope_has_no_position_table():
    model = GPT(tiny_config(rope=True))
    assert model.pos_emb is None
    assert model.num_params() < GPT(tiny_config()).num_params()


def test_too_long_sequence_raises(tiny_model):
    with pytest.raises(ValueError):
        tiny_model(torch.zeros(1, 33, dtype=torch.long))


def test_overfits_single_batch():
    torch.manual_seed(0)
    model = GPT(tiny_config())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    idx = torch.randint(0, 17, (2, 16))
    for _ in range(150):
        _, loss = model(idx[:, :-1], idx[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1
