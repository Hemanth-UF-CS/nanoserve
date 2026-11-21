import pytest
import torch
from conftest import DEVICES, requires_cuda, tiny_config

from nanoserve.engine import Engine, Request, run_naive, sample
from nanoserve.model import GPT


def _ragged(n=7):
    g = torch.Generator().manual_seed(1)
    return [
        (
            torch.randint(
                0, 17, (int(torch.randint(1, 12, (1,), generator=g)),), generator=g
            ).tolist(),
            int(torch.randint(1, 15, (1,), generator=g)),
        )
        for _ in range(n)
    ]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("policy", ["static", "continuous"])
@pytest.mark.parametrize("rope", [False, True])
def test_ragged_batch_matches_one_at_a_time(device, policy, rope):
    """Batched, right-padded prefill of ragged prompts gives the same tokens as one-by-one."""
    torch.manual_seed(0)
    model = GPT(tiny_config(rope=rope)).to(device).eval()
    specs = _ragged()
    ref = [run_naive(model, [Request(p, n)])[0].output for p, n in specs]
    out = Engine(model, max_slots=3, policy=policy).run([Request(p, n) for p, n in specs])
    assert [r.output for r in out] == ref
    assert all(len(r.output) == n for r, (_, n) in zip(out, specs, strict=False))


def test_continuous_takes_fewer_steps_than_static(tiny_model):
    specs = [([1, 2], 2), ([3], 20), ([4, 5], 2), ([6], 2)]
    static = Engine(tiny_model, max_slots=2, policy="static")
    static.run([Request(p, n) for p, n in specs])
    cont = Engine(tiny_model, max_slots=2, policy="continuous")
    cont.run([Request(p, n) for p, n in specs])
    assert cont.steps < static.steps


def test_slots_are_reused(tiny_model):
    eng = Engine(tiny_model, max_slots=2)
    eng.run([Request([1], 3) for _ in range(5)])
    assert sorted(eng.free) == [0, 1]
    assert not eng.active


def test_timing_fields(tiny_model):
    r = Engine(tiny_model, max_slots=2).run([Request([1, 2], 4)])[0]
    assert 0 <= r.ttft <= r.latency


def test_prompt_left_truncated_to_fit(tiny_model):
    r = Engine(tiny_model, max_slots=1).run([Request(list(range(17)) * 3, 8)])[0]
    assert len(r.prompt) == 32 - 8 and len(r.output) == 8


def test_rejects_bad_requests(tiny_model):
    eng = Engine(tiny_model, max_slots=1)
    with pytest.raises(ValueError):
        eng.submit(Request([], 4))
    with pytest.raises(ValueError):
        eng.submit(Request([1], 32))


def test_sampling_respects_top_k_and_greedy_rows():
    logits = torch.tensor([[0.0, 5.0, 4.0, -1.0], [3.0, 0.0, 0.0, 0.0]])
    g = torch.Generator().manual_seed(0)
    for _ in range(50):
        out = sample(logits, [1.0, 0.0], [2, None], g)
        assert out[0].item() in (1, 2) and out[1].item() == 0


def test_seeded_sampling_is_reproducible(tiny_model):
    a = Engine(tiny_model, max_slots=2, seed=3).run([Request([1], 10, temperature=1.0)])
    b = Engine(tiny_model, max_slots=2, seed=3).run([Request([1], 10, temperature=1.0)])
    assert a[0].output == b[0].output


@requires_cuda
def test_cuda_graph_decode_matches_eager():
    torch.manual_seed(0)
    model = GPT(tiny_config()).cuda().eval()
    specs = _ragged()
    eager = Engine(model, max_slots=4).run([Request(p, n) for p, n in specs])
    graph = Engine(model, max_slots=4, cuda_graph=True).run([Request(p, n) for p, n in specs])
    assert [r.output for r in graph] == [r.output for r in eager]


@requires_cuda
def test_bf16_engine_runs_on_cuda():
    torch.manual_seed(0)
    model = GPT(tiny_config()).cuda().to(torch.bfloat16).eval()
    out = Engine(model, max_slots=4).run([Request(p, n) for p, n in _ragged()])
    assert all(r.done for r in out)
