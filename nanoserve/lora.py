"""LoRA adapters with per-request routing (multi-LoRA).

Adapters attach to the base model through forward hooks on the target linear layers, so the
base weights and their state-dict keys are never touched: one frozen base can carry many
adapters, and the base can be quantized (``nanoserve.quant``) before adapters are attached.

Routing has two modes:

* ``set_adapter(model, name)``: every row in the batch uses one adapter (or none). This is
  the training path; it uses the live parameters so gradients flow.
* ``set_route(model, ids)``: ``ids[b]`` picks the adapter for batch row ``b`` (0 = base model).
  The hook gathers each row's A/B from stacked tensors and applies them with two batched
  matmuls, so a batch mixing adapters runs in one forward pass (the gather-based "BGMV"
  idea from Punica/S-LoRA, without the custom kernel).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

DEFAULT_TARGETS = ("attn.qkv", "attn.proj")


class LoRAAdapter(nn.Module):
    def __init__(self, shapes: dict[str, tuple[int, int]], r: int, alpha: float) -> None:
        super().__init__()
        self.r = r
        self.alpha = alpha
        self.A = nn.ParameterDict()
        self.B = nn.ParameterDict()
        for key, (fan_in, fan_out) in shapes.items():
            a = torch.empty(r, fan_in)
            nn.init.kaiming_uniform_(a, a=5**0.5)
            self.A[key] = nn.Parameter(a)
            self.B[key] = nn.Parameter(torch.zeros(fan_out, r))

    @property
    def scaling(self) -> float:
        return self.alpha / self.r


@dataclass
class _LoRAState:
    names: list[str] = field(default_factory=list)
    route: int | torch.Tensor | None = None
    stacks: dict[str, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    targets: dict[str, nn.Module] = field(default_factory=dict)
    target_spec: tuple[str, ...] = ()


def _key(module_name: str) -> str:
    return module_name.replace(".", "__")


def _state(model: nn.Module) -> _LoRAState:
    st = getattr(model, "_lora_state", None)
    if st is None:
        st = _LoRAState()
        object.__setattr__(model, "_lora_state", st)
        model.lora_bank = nn.ModuleDict()
    return st


def _make_hook(model: nn.Module, key: str):
    def hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
        st: _LoRAState = model._lora_state
        route = st.route
        if route is None:
            return out
        x = inputs[0]
        if isinstance(route, int):
            adapter = model.lora_bank[st.names[route - 1]]
            a, b = adapter.A[key], adapter.B[key]
            return out + (x.to(a.dtype) @ a.t() @ b.t()).to(out.dtype) * adapter.scaling
        a_stack, b_stack = st.stacks[key]
        a_rows, b_rows = a_stack[route], b_stack[route]  # (B, r, in), (B, out, r)
        x3 = x.reshape(x.shape[0], -1, x.shape[-1]).to(a_rows.dtype)
        delta = torch.bmm(torch.bmm(x3, a_rows.transpose(1, 2)), b_rows.transpose(1, 2))
        return out + delta.reshape(out.shape).to(out.dtype)

    return hook


def add_adapter(
    model: nn.Module,
    name: str,
    r: int = 8,
    alpha: float = 16.0,
    targets: tuple[str, ...] = DEFAULT_TARGETS,
) -> LoRAAdapter:
    """Create a zero-initialised adapter (B = 0, so the model output is unchanged)."""
    st = _state(model)
    if name in st.names:
        raise ValueError(f"adapter {name!r} already exists")
    if st.targets and tuple(targets) != st.target_spec:
        raise ValueError(f"all adapters must share targets {st.target_spec}, got {targets}")
    if not st.targets:
        st.target_spec = tuple(targets)
        for mod_name, mod in model.named_modules():
            if any(mod_name.endswith(t) for t in targets) and hasattr(mod, "in_features"):
                st.targets[_key(mod_name)] = mod
                mod.register_forward_hook(_make_hook(model, _key(mod_name)))
        if not st.targets:
            raise ValueError(f"no modules match targets {targets}")
    shapes = {k: (m.in_features, m.out_features) for k, m in st.targets.items()}
    ref = next(model.parameters())
    adapter = LoRAAdapter(shapes, r, alpha).to(device=ref.device)
    model.lora_bank[name] = adapter
    st.names.append(name)
    return adapter


def adapter_names(model: nn.Module) -> list[str]:
    st = getattr(model, "_lora_state", None)
    return list(st.names) if st else []


def adapter_id(model: nn.Module, name: str | None) -> int:
    """Routing id for ``name``: 0 is the base model, adapters are numbered from 1."""
    if name is None:
        return 0
    return _state(model).names.index(name) + 1


def set_adapter(model: nn.Module, name: str | None) -> None:
    """Route every batch row through ``name`` (``None`` disables adapters)."""
    st = _state(model)
    st.route = None if name is None else adapter_id(model, name)


def set_route(model: nn.Module, ids: torch.Tensor | None) -> None:
    """Per-row routing; call ``refresh_stacks`` after adding or loading adapters."""
    _state(model).route = ids


def refresh_stacks(model: nn.Module, dtype: torch.dtype | None = None) -> None:
    """Stack all adapters (rank-padded, scaling folded into B) for per-row routing."""
    st = _state(model)
    if not st.names:
        st.stacks = {}
        return
    rmax = max(model.lora_bank[n].r for n in st.names)
    st.stacks = {}
    for key, mod in st.targets.items():
        ref = model.lora_bank[st.names[0]].A[key]
        dt = dtype or ref.dtype
        a_stack = torch.zeros(len(st.names) + 1, rmax, mod.in_features, device=ref.device, dtype=dt)
        b_stack = torch.zeros(
            len(st.names) + 1, mod.out_features, rmax, device=ref.device, dtype=dt
        )
        for i, n in enumerate(st.names, start=1):
            ad = model.lora_bank[n]
            a_stack[i, : ad.r] = ad.A[key].detach().to(dt)
            b_stack[i, :, : ad.r] = (ad.B[key].detach() * ad.scaling).to(dt)
        st.stacks[key] = (a_stack, b_stack)


def lora_parameters(model: nn.Module, name: str) -> list[nn.Parameter]:
    return list(model.lora_bank[name].parameters())


def mark_only_adapter_trainable(model: nn.Module, name: str) -> int:
    """Freeze everything except adapter ``name``; returns the trainable parameter count."""
    for p in model.parameters():
        p.requires_grad_(False)
    params = lora_parameters(model, name)
    for p in params:
        p.requires_grad_(True)
    return sum(p.numel() for p in params)


def save_adapter(model: nn.Module, name: str, path: str | Path, **meta: Any) -> int:
    """Save one adapter; returns the file size in bytes."""
    ad = model.lora_bank[name]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "r": ad.r,
        "alpha": ad.alpha,
        "targets": list(model._lora_state.target_spec),
        "state": {k: v.detach().cpu() for k, v in ad.state_dict().items()},
        "meta": meta,
    }
    torch.save(payload, path)
    return path.stat().st_size


def load_adapter(model: nn.Module, name: str, path: str | Path) -> LoRAAdapter:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    targets = tuple(payload["targets"])
    ad = add_adapter(model, name, r=payload["r"], alpha=payload["alpha"], targets=targets)
    ad.load_state_dict(payload["state"])
    return ad


def copy_adapter(model: nn.Module, src: str, dst: str) -> LoRAAdapter:
    s = model.lora_bank[src]
    ad = add_adapter(model, dst, r=s.r, alpha=s.alpha, targets=model._lora_state.target_spec)
    ad.load_state_dict(s.state_dict())
    return ad
