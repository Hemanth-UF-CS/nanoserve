import pytest
import torch
from conftest import DEVICES, tiny_config

from nanoserve import lora
from nanoserve.engine import Engine, Request, run_naive
from nanoserve.model import GPT, save_checkpoint
from nanoserve.quant import quantize_int8


def _perturb(model, name, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.lora_bank[name].B.values():
            p.copy_(torch.randn(p.shape, generator=g) * 0.5)


def test_zero_init_adapter_is_identity(tiny_model):
    idx = torch.randint(0, 17, (2, 10))
    ref, _ = tiny_model(idx)
    lora.add_adapter(tiny_model, "a")
    lora.set_adapter(tiny_model, "a")
    out, _ = tiny_model(idx)
    torch.testing.assert_close(out, ref)


def test_only_adapter_params_train(tiny_model):
    lora.add_adapter(tiny_model, "a", r=4)
    n = lora.mark_only_adapter_trainable(tiny_model, "a")
    trainable = [p for p in tiny_model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in trainable) == n
    # 2 layers x (qkv: 4*32 + 96*4, proj: 4*32 + 32*4)
    assert n == 2 * ((4 * 32 + 96 * 4) + (4 * 32 + 32 * 4))
    lora.set_adapter(tiny_model, "a")
    idx = torch.randint(0, 17, (2, 10))
    _, loss = tiny_model(idx, idx)
    loss.backward()
    assert all(p.grad is None for p in tiny_model.parameters() if not p.requires_grad)


def test_save_load_roundtrip(tiny_model, tmp_path):
    lora.add_adapter(tiny_model, "a")
    _perturb(tiny_model, "a", 0)
    lora.set_adapter(tiny_model, "a")
    idx = torch.randint(0, 17, (2, 10))
    ref, _ = tiny_model(idx)
    size = lora.save_adapter(tiny_model, "a", tmp_path / "a.pt")
    assert size > 0
    save_checkpoint(tmp_path / "base.pt", tiny_model, "x" * 17)
    base_keys = torch.load(tmp_path / "base.pt", weights_only=True)["model"].keys()
    assert not any("lora" in k for k in base_keys)
    torch.manual_seed(0)
    fresh = GPT(tiny_config()).eval()
    lora.load_adapter(fresh, "a", tmp_path / "a.pt")
    lora.set_adapter(fresh, "a")
    out, _ = fresh(idx)
    torch.testing.assert_close(out, ref)


@pytest.mark.parametrize("device", DEVICES)
def test_per_row_routing_matches_single_adapter(device):
    torch.manual_seed(0)
    model = GPT(tiny_config()).to(device).eval()
    for i, name in enumerate(["a", "b"]):
        lora.add_adapter(model, name, r=4 + 4 * i)
        _perturb(model, name, i)
    idx = torch.randint(0, 17, (3, 10), device=device)
    expected = []
    for row, name in enumerate([None, "a", "b"]):
        lora.set_adapter(model, name)
        expected.append(model(idx[row : row + 1])[0])
    lora.refresh_stacks(model)
    lora.set_route(model, torch.tensor([0, 1, 2], device=device))
    out, _ = model(idx)
    torch.testing.assert_close(out, torch.cat(expected), atol=1e-5, rtol=1e-4)


def test_engine_mixes_adapters_in_one_batch(tiny_model):
    for i, name in enumerate(["a", "b"]):
        lora.add_adapter(tiny_model, name)
        _perturb(tiny_model, name, i)
    reqs = [([1, 2, 3], 6, a) for a in (None, "a", "b", "a")]
    ref = [run_naive(tiny_model, [Request(p, n, adapter=a)])[0].output for p, n, a in reqs]
    out = Engine(tiny_model, max_slots=4).run([Request(p, n, adapter=a) for p, n, a in reqs])
    assert [r.output for r in out] == ref
    assert ref[0] != ref[1] or ref[1] != ref[2]


def test_adapter_on_int8_base(tiny_model):
    quantize_int8(tiny_model)
    lora.add_adapter(tiny_model, "a")
    _perturb(tiny_model, "a", 0)
    idx = torch.randint(0, 17, (2, 10))
    base, _ = tiny_model(idx)
    lora.set_adapter(tiny_model, "a")
    adapted, _ = tiny_model(idx)
    assert not torch.allclose(base, adapted)


def test_targets_must_match(tiny_model):
    lora.add_adapter(tiny_model, "a")
    with pytest.raises(ValueError):
        lora.add_adapter(tiny_model, "b", targets=("ffwd.fc1",))
