"""Inference engine: naive generation, KV cache, static batching and continuous batching.

The engine owns a slot KV cache (``model.KVCache``). Each request is prefilled into a free
slot, then decoded one token per ``step()`` together with every other active request.

* ``policy="static"``: a new batch is admitted only when the previous one has fully finished
  (requests that finish early leave their slot idle until the slowest one is done).
* ``policy="continuous"``: finished requests free their slot immediately and waiting
  requests are admitted at the next step (iteration-level scheduling, as in Orca/vLLM).
* ``cuda_graph=True``: the decode step always runs over all slots with fixed shapes and is
  replayed from a captured CUDA graph, removing per-kernel launch overhead.

All timestamps call ``torch.cuda.synchronize()`` first when running on CUDA, so latencies
measure finished GPU work rather than kernel enqueue time.
"""

from __future__ import annotations

import itertools
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from nanoserve import lora
from nanoserve.model import GPT, KVCache

_ids = itertools.count()


@dataclass
class Request:
    prompt: list[int]
    max_new_tokens: int
    temperature: float = 0.0
    top_k: int | None = None
    adapter: str | None = None
    on_token: Callable[[Request, int], None] | None = None
    rid: int = field(default_factory=lambda: next(_ids))
    output: list[int] = field(default_factory=list)
    t_submit: float = 0.0
    t_first: float = 0.0
    t_done: float = 0.0
    done: bool = False
    error: str | None = None

    @property
    def ttft(self) -> float:
        return self.t_first - self.t_submit

    @property
    def latency(self) -> float:
        return self.t_done - self.t_submit


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def now(device: torch.device) -> float:
    _sync(device)
    return time.perf_counter()


def sample(
    logits: torch.Tensor,
    temperatures: list[float],
    top_ks: list[int | None],
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample one token per row. Temperature 0 means greedy for that row."""
    logits = logits.float()
    greedy = logits.argmax(dim=-1)
    if all(t == 0 for t in temperatures):
        return greedy
    vocab = logits.size(-1)
    temp = torch.tensor(temperatures, device=logits.device).clamp(min=1e-5)
    scaled = logits / temp[:, None]
    ks = [min(k, vocab) if k else vocab for k in top_ks]
    if min(ks) < vocab:
        top, _ = torch.topk(scaled, max(ks), dim=-1)
        kth = top.gather(1, torch.tensor(ks, device=logits.device)[:, None] - 1)
        scaled = scaled.masked_fill(scaled < kth, float("-inf"))
    sampled = torch.multinomial(F.softmax(scaled, dim=-1), 1, generator=generator).squeeze(1)
    is_greedy = torch.tensor([t == 0 for t in temperatures], device=logits.device)
    return torch.where(is_greedy, greedy, sampled)


class Engine:
    def __init__(
        self,
        model: GPT,
        max_slots: int = 16,
        max_len: int | None = None,
        policy: str = "continuous",
        cuda_graph: bool = False,
        seed: int = 0,
    ) -> None:
        if policy not in ("static", "continuous"):
            raise ValueError(f"unknown policy {policy!r}")
        self.model = model.eval()
        self.cfg = model.cfg
        ref = model.tok_emb.weight
        self.device, self.dtype = ref.device, ref.dtype
        self.max_len = min(max_len or self.cfg.block_size, self.cfg.block_size)
        self.max_slots = max_slots
        self.policy = policy
        self.cache = KVCache(self.cfg, max_slots, self.max_len, self.device, self.dtype)
        self.free = list(range(max_slots - 1, -1, -1))
        self.active: dict[int, Request] = {}
        self.waiting: deque[Request] = deque()
        self.pos = [0] * max_slots
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.steps = 0
        self.has_adapters = bool(lora.adapter_names(model))
        if self.has_adapters:
            lora.refresh_stacks(model, self.dtype)
        self.graph: torch.cuda.CUDAGraph | None = None
        if cuda_graph:
            if self.device.type != "cuda":
                raise ValueError("cuda_graph requires a CUDA model")
            self._capture()

    # ---------------------------------------------------------------- public API
    def submit(self, req: Request) -> Request:
        if req.max_new_tokens < 1 or req.max_new_tokens >= self.max_len:
            raise ValueError(f"max_new_tokens must be in [1, {self.max_len - 1}]")
        if not req.prompt:
            raise ValueError("empty prompt")
        if req.adapter is not None and req.adapter not in lora.adapter_names(self.model):
            raise ValueError(f"unknown adapter {req.adapter!r}")
        keep = self.max_len - req.max_new_tokens
        req.prompt = req.prompt[-keep:]
        req.t_submit = time.perf_counter()
        self.waiting.append(req)
        return req

    def has_work(self) -> bool:
        return bool(self.waiting or self.active)

    @torch.no_grad()
    def step(self) -> list[Request]:
        """Admit, prefill and decode once. Returns the requests that finished."""
        admitted: list[tuple[Request, int]] = []
        if self.policy == "continuous" or not self.active:
            while self.waiting and self.free:
                req, slot = self.waiting.popleft(), self.free.pop()
                self.active[slot] = req
                admitted.append((req, slot))
        if admitted:
            self._prefill(admitted)
        new = {r.rid for r, _ in admitted}
        decode = [r for r in self.active.values() if r.rid not in new and not r.done]
        if decode:
            self._decode(decode)
        self.steps += 1
        finished = [r for r in self.active.values() if r.done]
        for r in finished:
            slot = next(s for s, q in self.active.items() if q is r)
            del self.active[slot]
            self.free.append(slot)
        return finished

    def run(self, requests: Iterable[Request]) -> list[Request]:
        """Submit everything at t=0 and run to completion (offline/batch inference)."""
        reqs = [self.submit(r) for r in requests]
        while self.has_work():
            self.step()
        _sync(self.device)
        return reqs

    # ---------------------------------------------------------------- internals
    def _route(self, reqs: list[Request]) -> None:
        if self.has_adapters:
            ids = [lora.adapter_id(self.model, r.adapter) for r in reqs]
            lora.set_route(self.model, torch.tensor(ids, device=self.device))

    def _emit(self, reqs: list[Request], tokens: list[int]) -> None:
        t = None
        for req, tok in zip(reqs, tokens, strict=True):
            req.output.append(tok)
            if len(req.output) == 1:
                t = t or now(self.device)
                req.t_first = t
            if len(req.output) >= req.max_new_tokens:
                req.done = True
                t = t or now(self.device)
                req.t_done = t
            if req.on_token is not None:  # after bookkeeping, so callbacks see final state
                req.on_token(req, tok)

    def _prefill(self, batch: list[tuple[Request, int]]) -> None:
        """Prefill every newly admitted request in one forward pass.

        Prompts are right-padded to the longest one. Padding writes throwaway K/V at
        positions past each prompt; the causal mask hides them and decoding overwrites
        position p before any token can attend to it.
        """
        reqs = [r for r, _ in batch]
        lens = [len(r.prompt) for r in reqs]
        width = max(lens)
        idx = torch.tensor([r.prompt + [0] * (width - n) for r, n in zip(reqs, lens, strict=True)],
                           device=self.device)  # fmt: skip
        self._route(reqs)
        logits = self.model.forward_cached(
            idx,
            self.cache,
            torch.tensor([s for _, s in batch], device=self.device),
            torch.zeros(len(batch), dtype=torch.long, device=self.device),
            kv_len=width,
        )
        last = logits[torch.arange(len(batch), device=self.device),
                      torch.tensor(lens, device=self.device) - 1]  # fmt: skip
        for (_, slot), n in zip(batch, lens, strict=True):
            self.pos[slot] = n
        toks = sample(last, [r.temperature for r in reqs], [r.top_k for r in reqs], self.generator)
        self._emit(reqs, toks.tolist())

    def _decode(self, reqs: list[Request]) -> None:
        slot_of = {r.rid: s for s, r in self.active.items()}
        slots = [slot_of[r.rid] for r in reqs]
        if self.graph is not None:
            logits = self._decode_graph(reqs, slots)
        else:
            self._route(reqs)
            logits = self.model.forward_cached(
                torch.tensor([[r.output[-1]] for r in reqs], device=self.device),
                self.cache,
                torch.tensor(slots, device=self.device),
                torch.tensor([self.pos[s] for s in slots], device=self.device),
                kv_len=max(self.pos[s] for s in slots) + 1,
            )[:, -1]
        for s in slots:
            self.pos[s] += 1
        toks = sample(
            logits, [r.temperature for r in reqs], [r.top_k for r in reqs], self.generator
        )
        self._emit(reqs, toks.tolist())

    # ---------------------------------------------------------------- CUDA graph
    def _capture(self) -> None:
        S, dev = self.max_slots, self.device
        self._g_tok = torch.zeros(S, 1, dtype=torch.long, device=dev)
        self._g_pos = torch.zeros(S, dtype=torch.long, device=dev)
        self._g_slots = torch.arange(S, device=dev)
        self._g_route = torch.zeros(S, dtype=torch.long, device=dev)
        if self.has_adapters:
            lora.set_route(self.model, self._g_route)

        def fwd() -> torch.Tensor:
            return self.model.forward_cached(
                self._g_tok, self.cache, self._g_slots, self._g_pos, self.max_len, full_slots=True
            )[:, -1]

        side = torch.cuda.Stream(dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.no_grad(), torch.cuda.stream(side):
            for _ in range(3):
                fwd()
        torch.cuda.current_stream(dev).wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(self.graph):
            self._g_logits = fwd()
        self.cache.k.zero_()
        self.cache.v.zero_()

    def _decode_graph(self, reqs: list[Request], slots: list[int]) -> torch.Tensor:
        # Rows that are not decoding this step write a throwaway K/V at their slot's *next*
        # position (overwritten by the real token later) or at 0 for free slots.
        tok = [0] * self.max_slots
        pos = [self.pos[s] if s in self.active else 0 for s in range(self.max_slots)]
        route = [0] * self.max_slots
        for r, s in zip(reqs, slots, strict=True):
            tok[s] = r.output[-1]
            if self.has_adapters:
                route[s] = lora.adapter_id(self.model, r.adapter)
        self._g_tok.copy_(torch.tensor(tok, device=self.device)[:, None])
        self._g_pos.copy_(torch.tensor(pos, device=self.device))
        if self.has_adapters:
            self._g_route.copy_(torch.tensor(route, device=self.device))
        self.graph.replay()
        return self._g_logits[torch.tensor(slots, device=self.device)]


@torch.no_grad()
def run_naive(model: GPT, requests: Iterable[Request], seed: int = 0) -> list[Request]:
    """Baseline: one request at a time, full forward over the whole context per token."""
    model.eval()
    device = model.tok_emb.weight.device
    gen = torch.Generator(device=device).manual_seed(seed)
    reqs = list(requests)
    routed = bool(lora.adapter_names(model))
    t0 = now(device)
    for req in reqs:
        req.t_submit = t0
        if routed:
            lora.set_adapter(model, req.adapter)
        idx = torch.tensor([req.prompt], device=device)
        for _ in range(req.max_new_tokens):
            logits, _ = model(idx[:, -model.cfg.block_size :])
            tok = sample(logits[:, -1], [req.temperature], [req.top_k], gen)
            idx = torch.cat((idx, tok[:, None]), dim=1)
            req.output.append(int(tok.item()))
            if len(req.output) == 1:
                req.t_first = now(device)
        req.t_done = now(device)
        req.done = True
    if routed:
        lora.set_adapter(model, None)
    return reqs
