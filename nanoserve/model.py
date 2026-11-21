"""The GPT from Karpathy's "Let's build GPT", extended with hooks for serving.

Differences from the lecture code, all switchable so the lecture behaviour can be reproduced:

* EX1: the per-head ``Head`` modules are fused into one ``qkv`` projection that computes all
  heads in a single matmul (``CausalSelfAttention``). ``GPT.from_lecture_state_dict`` maps a
  lecture checkpoint onto it exactly.
* EX4: optional rotary position embeddings (``GPTConfig.rope``) replace the learned absolute
  position table.
* An optional ``F.scaled_dot_product_attention`` fast path (``GPT.set_sdpa``); the explicit
  softmax(QK^T / sqrt(d_head)) path stays the default so it can be checked against the lecture.
* ``forward_cached``: incremental decoding against a slot KV cache, used by ``nanoserve.engine``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 65
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.2
    rope: bool = False
    rope_base: float = 10000.0

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head


class KVCache:
    """Slot KV cache: one fixed ``max_len`` region per concurrent sequence.

    Layout is ``(n_layer, n_slots, n_head, max_len, head_dim)``. A sequence owns a slot for its
    whole lifetime, so memory is reserved for the worst case (``max_len``) up front. That is the
    trade-off paged attention removes; see the README.
    """

    def __init__(
        self,
        cfg: GPTConfig,
        n_slots: int,
        max_len: int,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        shape = (cfg.n_layer, n_slots, cfg.n_head, max_len, cfg.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.n_slots = n_slots
        self.max_len = max_len

    @property
    def nbytes(self) -> int:
        return 2 * self.k.numel() * self.k.element_size()


def _rope_tables(head_dim: int, max_len: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(max_len, dtype=torch.float32), inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate pairs (x[..., i], x[..., i + d/2]) by position-dependent angles."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class CausalSelfAttention(nn.Module):
    """All heads in one module (lecture EX1)."""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.head_dim
        self.dropout = cfg.dropout
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
        self.register_buffer("tril", mask, persistent=False)
        self.use_sdpa = False

    def _heads(
        self, x: torch.Tensor, cos: torch.Tensor | None, sin: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        if cos is not None and sin is not None:
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        return q, k, v

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor | None = None, sin: torch.Tensor | None = None
    ) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self._heads(x, cos, sin)
        if self.use_sdpa:
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
            )
        else:
            # Lecture correction: scale by sqrt(head_size), not sqrt(n_embd).
            att = (q @ k.transpose(-2, -1)) * self.head_dim**-0.5
            # Lecture correction: tokens from the *future* cannot communicate with the past.
            att = att.masked_fill(~self.tril[:T, :T], float("-inf"))
            att = self.attn_dropout(F.softmax(att, dim=-1))
            y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(y))

    def forward_cached(
        self,
        x: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        slots: torch.Tensor,
        pidx: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        attn_bias: torch.Tensor,
        kv_len: int,
        full_slots: bool,
    ) -> torch.Tensor:
        """Attend ``x`` (B, T) at absolute positions ``pidx`` (B, T) using the slot cache.

        New keys/values are written into ``cache_k[slots, :, pidx]`` before attending, so a
        token sees itself and every earlier token of its own sequence, nothing else.
        """
        B, T, C = x.shape
        q, k, v = self._heads(x, cos, sin)
        rows = slots[:, None]
        cache_k[rows, :, pidx] = k.transpose(1, 2).to(cache_k.dtype)
        cache_v[rows, :, pidx] = v.transpose(1, 2).to(cache_v.dtype)
        if full_slots:  # batch row i is slot i: attend over a view, no gather copy.
            keys, values = cache_k[:, :, :kv_len], cache_v[:, :, :kv_len]
        else:
            keys, values = cache_k[slots, :, :kv_len], cache_v[slots, :, :kv_len]
        y = F.scaled_dot_product_attention(
            q, keys.to(q.dtype), values.to(q.dtype), attn_mask=attn_bias
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class FeedForward(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.fc2 = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(F.relu(self.fc1(x))))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.ffwd = FeedForward(cfg)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor | None = None, sin: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), cos, sin)
        return x + self.ffwd(self.ln2(x))

    def forward_cached(self, x: torch.Tensor, *args: Any) -> torch.Tensor:
        x = x + self.attn.forward_cached(self.ln1(x), *args)
        return x + self.ffwd(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = None if cfg.rope else nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size)
        if cfg.rope:
            cos, sin = _rope_tables(cfg.head_dim, cfg.block_size, cfg.rope_base)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def set_sdpa(self, enabled: bool) -> None:
        for block in self.blocks:
            block.attn.use_sdpa = enabled

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, T = idx.shape
        if self.cfg.block_size < T:
            raise ValueError(f"sequence length {T} > block_size {self.cfg.block_size}")
        x = self.tok_emb(idx)
        cos = sin = None
        if self.pos_emb is not None:
            x = x + self.pos_emb(torch.arange(T, device=idx.device))
        else:
            cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        for block in self.blocks:
            x = block(x, cos, sin)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1), ignore_index=-1
            )
        return logits, loss

    def forward_cached(
        self,
        idx: torch.Tensor,
        cache: KVCache,
        slots: torch.Tensor,
        positions: torch.Tensor,
        kv_len: int,
        full_slots: bool = False,
    ) -> torch.Tensor:
        """Logits for ``idx`` (B, T) whose first token sits at ``positions`` (B,) in ``slots``.

        ``kv_len`` bounds how much of each slot is read; it must exceed every position written.
        ``full_slots`` asserts that batch row i is slot i, which lets attention read the cache
        through a view instead of a gather (used by the CUDA-graph decode step).
        """
        T = idx.shape[1]
        pidx = positions[:, None] + torch.arange(T, device=idx.device)[None, :]
        x = self.tok_emb(idx)
        cos = sin = None
        if self.pos_emb is not None:
            x = x + self.pos_emb(pidx)
        else:
            cos, sin = self.rope_cos[pidx][:, None], self.rope_sin[pidx][:, None]
        # One additive mask for all layers: key j is visible to the token at position p iff j <= p.
        allowed = torch.arange(kv_len, device=idx.device)[None, None, :] <= pidx[:, :, None]
        attn_bias = torch.zeros(allowed.shape, dtype=x.dtype, device=idx.device)
        attn_bias = attn_bias.masked_fill(~allowed, float("-inf"))[:, None]
        for i, block in enumerate(self.blocks):
            x = block.forward_cached(
                x, cache.k[i], cache.v[i], slots, pidx, cos, sin, attn_bias, kv_len, full_slots
            )
        return self.lm_head(self.ln_f(x))

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Lecture-style generation: re-run the whole (cropped) context for every token."""
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.block_size :])
            logits = logits[:, -1, :].float()
            if temperature == 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")
                probs = F.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, 1, generator=generator)
            idx = torch.cat((idx, nxt), dim=1)
        return idx

    @classmethod
    def from_lecture_state_dict(cls, sd: dict[str, torch.Tensor], cfg: GPTConfig) -> GPT:
        """Build a GPT from a state dict of the lecture's ``GPTLanguageModel``."""
        model = cls(cfg)
        new: dict[str, torch.Tensor] = {
            "tok_emb.weight": sd["token_embedding_table.weight"],
            "pos_emb.weight": sd["position_embedding_table.weight"],
            "ln_f.weight": sd["ln_f.weight"],
            "ln_f.bias": sd["ln_f.bias"],
            "lm_head.weight": sd["lm_head.weight"],
            "lm_head.bias": sd["lm_head.bias"],
        }
        for i in range(cfg.n_layer):
            p = f"blocks.{i}."
            per_head = {
                name: torch.cat(
                    [sd[f"{p}sa.heads.{h}.{name}.weight"] for h in range(cfg.n_head)], dim=0
                )
                for name in ("query", "key", "value")
            }
            new[f"{p}attn.qkv.weight"] = torch.cat(
                [per_head["query"], per_head["key"], per_head["value"]], dim=0
            )
            new[f"{p}attn.proj.weight"] = sd[f"{p}sa.proj.weight"]
            new[f"{p}attn.proj.bias"] = sd[f"{p}sa.proj.bias"]
            for ours, theirs in (("fc1", "0"), ("fc2", "2")):
                new[f"{p}ffwd.{ours}.weight"] = sd[f"{p}ffwd.net.{theirs}.weight"]
                new[f"{p}ffwd.{ours}.bias"] = sd[f"{p}ffwd.net.{theirs}.bias"]
            for ln in ("ln1", "ln2"):
                new[f"{p}{ln}.weight"] = sd[f"{p}{ln}.weight"]
                new[f"{p}{ln}.bias"] = sd[f"{p}{ln}.bias"]
        model.load_state_dict(new)
        return model


def save_checkpoint(path: str | Path, model: GPT, vocab: str, **extra: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = getattr(model, "_orig_mod", model)
    state = {k: v for k, v in raw.state_dict().items() if "lora_" not in k}
    torch.save({"config": asdict(raw.cfg), "model": state, "vocab": vocab, **extra}, path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[GPT, str]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device), ckpt["vocab"]
