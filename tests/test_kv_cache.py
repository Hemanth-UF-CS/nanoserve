import pytest
import torch
from conftest import DEVICES, tiny_config

from nanoserve.engine import Engine, Request, run_naive
from nanoserve.model import GPT


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rope", [False, True])
def test_cached_logits_match_full_forward(device, rope):
    torch.manual_seed(0)
    model = GPT(tiny_config(rope=rope)).to(device).eval()
    idx = torch.randint(0, 17, (1, 20), device=device)
    full, _ = model(idx)
    eng = Engine(model, max_slots=2)
    slot = torch.tensor([1], device=device)
    first = model.forward_cached(idx[:, :12], eng.cache, slot, torch.tensor([0], device=device), 12)
    steps = [first]
    for t in range(12, 20):
        steps.append(
            model.forward_cached(
                idx[:, t : t + 1], eng.cache, slot, torch.tensor([t], device=device), t + 1
            )
        )
    torch.testing.assert_close(torch.cat(steps, dim=1), full, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_engine_greedy_matches_naive(device):
    torch.manual_seed(0)
    model = GPT(tiny_config()).to(device).eval()
    prompt = [1, 2, 3, 4, 5]
    naive = run_naive(model, [Request(prompt, 20)])[0].output
    cached = Engine(model, max_slots=1).run([Request(prompt, 20)])[0].output
    assert cached == naive
