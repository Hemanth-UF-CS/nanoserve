"""Character-level data: tokenizer, Tiny Shakespeare, and corpora mapped onto its vocabulary."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import torch

SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)
DATA_DIR = Path("data")


class CharTokenizer:
    def __init__(self, vocab: str) -> None:
        self.vocab = vocab
        self.stoi = {c: i for i, c in enumerate(vocab)}

    @classmethod
    def from_text(cls, text: str) -> CharTokenizer:
        return cls("".join(sorted(set(text))))

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.vocab[i] for i in ids)

    def filter(self, s: str) -> str:
        """Drop characters outside the vocabulary (used to map other corpora onto it)."""
        return "".join(c for c in s if c in self.stoi)


def download(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
    return dest


def shakespeare_text(data_dir: Path = DATA_DIR) -> str:
    return download(SHAKESPEARE_URL, data_dir / "shakespeare.txt").read_text(encoding="utf-8")


def encode_corpus(text: str, tok: CharTokenizer) -> torch.Tensor:
    """Encode to a compact uint8 tensor (character vocabularies are < 256 symbols)."""
    if tok.vocab_size > 256:
        raise ValueError("vocabulary too large for uint8 storage")
    lut = np.full(0x110000, 255, dtype=np.uint8)
    for c, i in tok.stoi.items():
        lut[ord(c)] = i
    out = torch.from_numpy(lut[np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)])
    if tok.vocab_size < 256 and bool((out == 255).any()):
        raise ValueError("text contains characters outside the vocabulary; call tok.filter")
    return out


def train_val_split(data: torch.Tensor, frac: float = 0.9) -> tuple[torch.Tensor, torch.Tensor]:
    n = int(frac * len(data))
    return data[:n], data[n:]


def get_batch(
    data: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: torch.device | str,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    offs = torch.arange(block_size + 1)
    chunk = data[ix[:, None] + offs].long()
    x, y = chunk[:, :-1], chunk[:, 1:]
    if torch.device(device).type == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(
            device, non_blocking=True
        )
    return x.to(device), y.to(device)
