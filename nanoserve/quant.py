"""Int8 weight-only quantization (per-output-channel absmax).

Weights are stored as int8 with one fp scale per output row. The forward dequantizes on the
fly (``x @ W_int8^T`` in the activation dtype, then scale per output channel). This halves or
quarters weight memory but is not a fused int8 kernel: on GPUs the extra cast is pure
overhead, so expect it to be *slower* than bf16 at this model size. The README discusses the
fused alternatives (bitsandbytes, Marlin, FP8 on Ada/Hopper).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Int8Linear(nn.Module):
    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        w = linear.weight.detach().float()
        scale = w.abs().amax(dim=1).clamp(min=1e-8) / 127.0
        q = torch.round(w / scale[:, None]).clamp(-127, 127).to(torch.int8)
        self.register_buffer("weight", q)
        self.register_buffer("scale", scale.to(linear.weight.dtype))
        bias = linear.bias.detach().clone() if linear.bias is not None else None
        self.register_buffer("bias", bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight.to(x.dtype)) * self.scale.to(x.dtype)
        if self.bias is not None:
            y = y + self.bias.to(x.dtype)
        return y


def quantize_int8(model: nn.Module, skip: tuple[str, ...] = ("lm_head",)) -> nn.Module:
    """Replace every ``nn.Linear`` (except ``skip``) with ``Int8Linear``, in place.

    Call before attaching LoRA adapters: adapters hook the modules present at attach time.
    """
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and not any(full.endswith(s) for s in skip):
                setattr(module, child_name, Int8Linear(child))
    return model


def weight_bytes(model: nn.Module) -> int:
    """Bytes of the base weights (state dict minus adapters; masks and KV cache excluded)."""
    return sum(
        t.numel() * t.element_size() for k, t in model.state_dict().items() if "lora_" not in k
    )
