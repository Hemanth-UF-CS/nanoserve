import sys
from pathlib import Path

import pytest
import torch

from nanoserve.model import GPT, GPTConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lectures"))

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")


def tiny_config(**kw) -> GPTConfig:
    base = dict(vocab_size=17, block_size=32, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    base.update(kw)
    return GPTConfig(**base)


@pytest.fixture
def tiny_model() -> GPT:
    torch.manual_seed(0)
    return GPT(tiny_config()).eval()
