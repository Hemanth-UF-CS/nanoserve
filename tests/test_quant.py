import torch
import torch.nn as nn

from nanoserve.quant import Int8Linear, quantize_int8, weight_bytes


def test_int8_linear_close_to_fp32():
    torch.manual_seed(0)
    lin = nn.Linear(64, 32)
    q = Int8Linear(lin)
    x = torch.randn(8, 64)
    err = (q(x) - lin(x)).abs().max().item()
    assert err < 0.02
    assert q.weight.dtype == torch.int8


def test_quantize_model_shrinks_weights(tiny_model):
    idx = torch.randint(0, 17, (2, 16))
    ref, _ = tiny_model(idx)
    before = weight_bytes(tiny_model)
    quantize_int8(tiny_model)
    after = weight_bytes(tiny_model)
    out, _ = tiny_model(idx)
    assert after < before
    assert isinstance(tiny_model.blocks[0].attn.qkv, Int8Linear)
    assert isinstance(tiny_model.lm_head, nn.Linear)
    assert (out.softmax(-1) - ref.softmax(-1)).abs().max().item() < 0.01
