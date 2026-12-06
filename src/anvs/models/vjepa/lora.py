"""Minimal LoRA for the V-JEPA 2.1 encoder (no ``peft``).

:func:`apply_lora` replaces every ``nn.Linear`` whose module path (relative to the encoder) matches
``blocks.<i>.attn.<target>`` for ``target`` in ``targets`` (default ``qkv`` and ``proj``) by a :class:`LoRALinear`:

    y = W x + b + (alpha / rank) * B(A(dropout(x)))      A: [rank, in] kaiming-uniform(a=sqrt(5)), B: [out, rank] = 0

The base ``weight``/``bias`` are the *same* ``Parameter`` objects as in the original linear (frozen, dtype unchanged),
registered under the same names, so the wrapped encoder's state dict is the original one plus
``<path>.lora_A.weight`` / ``<path>.lora_B.weight`` (the fingerprint over the base keys is unchanged, and a persisted
pre-LoRA encoder state dict loads into the wrapped one with only the LoRA keys missing). LoRA weights are float32
(trainable; autocast casts them for the matmul); without autocast the LoRA branch runs in the LoRA dtype and is cast
back to the base output dtype. At init B = 0, so the wrapped encoder computes exactly the base function.

:func:`merge_lora_` folds ``W + s * B @ A`` into plain ``nn.Linear`` modules (optional fast inference path; the default
evaluation keeps the unmerged, exact form).
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

LORA_KEYS = ("rank", "alpha", "targets", "dropout")
LORA_PARAM_RE = re.compile(r"(^|\.)lora_[AB]\.")  # state-dict / parameter names of LoRA weights


def is_lora_key(name: str) -> bool:
    return LORA_PARAM_RE.search(name) is not None


class LoRALinear(nn.Module):
    """``F.linear(x, weight, bias) + scale * lora_B(lora_A(dropout(x)))`` with the base weight/bias frozen."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError(f"LoRA rank must be >= 1, got {rank}")
        self.in_features, self.out_features = base.in_features, base.out_features
        self.weight = base.weight
        self.bias = base.bias
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)
        self.rank, self.alpha = int(rank), float(alpha)
        self.scale = self.alpha / self.rank
        dev = base.weight.device
        self.lora_A = nn.Linear(self.in_features, self.rank, bias=False, device=dev, dtype=torch.float32)
        self.lora_B = nn.Linear(self.rank, self.out_features, bias=False, device=dev, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.lora_dropout = nn.Dropout(float(dropout)) if dropout and dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        y = F.linear(x, self.weight, self.bias)
        if torch.is_autocast_enabled(x.device.type):
            d = self.lora_B(self.lora_A(self.lora_dropout(x)))
        else:
            d = self.lora_B(self.lora_A(self.lora_dropout(x.to(self.lora_A.weight.dtype))))
        return y + (self.scale * d).to(y.dtype)

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        lin = nn.Linear(self.in_features, self.out_features, bias=self.bias is not None, device=self.weight.device,
                        dtype=self.weight.dtype)
        delta = self.scale * (self.lora_B.weight.float() @ self.lora_A.weight.float())
        lin.weight.copy_((self.weight.float() + delta).to(self.weight.dtype))
        if self.bias is not None:
            lin.bias.copy_(self.bias)
        lin.requires_grad_(False)
        return lin

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, rank={self.rank}, alpha={self.alpha:g}"


def lora_config(cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate / complete a ``model.params.lora`` dict (defaults rank 16, alpha 32, targets [qkv, proj], dropout 0)."""
    cfg = dict(cfg or {})
    bad = sorted(set(cfg) - set(LORA_KEYS))
    if bad:
        raise ValueError(f"vjepa_seg: unknown lora keys {bad}; allowed {list(LORA_KEYS)}")
    targets = cfg.get("targets", ["qkv", "proj"])
    if isinstance(targets, str):
        targets = [targets]
    targets = [str(t) for t in targets]
    if not targets or any(t not in ("qkv", "proj") for t in targets):
        raise ValueError(f"vjepa_seg: lora.targets must be a non-empty subset of [qkv, proj], got {targets}")
    out = dict(rank=int(cfg.get("rank", 16)), alpha=float(cfg.get("alpha", 32)), targets=targets,
               dropout=float(cfg.get("dropout", 0.0)))
    if out["rank"] < 1 or out["alpha"] <= 0 or not 0.0 <= out["dropout"] < 1.0:
        raise ValueError(f"vjepa_seg: invalid lora config {out}")
    return out


def target_regex(targets: Sequence[str]) -> re.Pattern:
    return re.compile(r"^blocks\.\d+\.attn\.(" + "|".join(re.escape(t) for t in targets) + r")$")


def apply_lora(encoder: nn.Module, rank: int = 16, alpha: float = 32.0, targets: Sequence[str] = ("qkv", "proj"),
               dropout: float = 0.0) -> List[str]:
    """Wrap the targeted ``nn.Linear`` modules of ``encoder`` in place; returns the wrapped module paths (sorted)."""
    pat = target_regex(targets)
    hits = [(n, m) for n, m in encoder.named_modules() if pat.match(n)]
    if not hits:
        raise ValueError(f"apply_lora: no module matches {pat.pattern}")
    wrapped = []
    for name, mod in hits:
        if isinstance(mod, LoRALinear):
            raise ValueError(f"apply_lora: {name} is already wrapped")
        if type(mod) is not nn.Linear:
            raise TypeError(f"apply_lora: {name} is {type(mod).__name__}, expected nn.Linear")
        parent_name, _, child = name.rpartition(".")
        parent = encoder.get_submodule(parent_name) if parent_name else encoder
        setattr(parent, child, LoRALinear(mod, rank, alpha, dropout))
        wrapped.append(name)
    return sorted(wrapped)


def lora_modules(module: nn.Module) -> List[LoRALinear]:
    return [m for m in module.modules() if isinstance(m, LoRALinear)]


@torch.no_grad()
def merge_lora_(encoder: nn.Module) -> int:
    """Replace every :class:`LoRALinear` in ``encoder`` by a plain merged ``nn.Linear``; returns the count."""
    names = [n for n, m in encoder.named_modules() if isinstance(m, LoRALinear)]
    for name in names:
        parent_name, _, child = name.rpartition(".")
        parent = encoder.get_submodule(parent_name) if parent_name else encoder
        setattr(parent, child, getattr(parent, child).merged_linear())
    return len(names)
