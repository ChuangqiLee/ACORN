"""Shared helpers for the baseline zoo.

Every baseline is a :class:`TensorSegWrapper` around a network ``net`` that maps ``[B,C,Z,H,W] -> [B,1,Z,H,W]``.
The wrapper

* sets ``expects_tensor = True`` (the training loop passes a stacked tensor, channel order ``[ref, aux_resampled]``),
* pads the input symmetrically to the spatial multiple the network needs (``input_multiple``, per axis Z,H,W) and to an
  optional minimum size, runs the network, takes the full-resolution head if the network returns several outputs
  (deep supervision), crops the logits back to the input grid and returns the contract output dict
  (``anvs.contracts``), with ``ref_logits`` in float32,
* exposes ``spec`` (a small dict documenting the configuration/compromises) for logging.

Axis convention: tensors are ``[B,C,Z,H,W]``; every kernel/stride tuple in this package is ordered (Z, H, W), so the
anisotropic "3x3x1" (x,y,z) kernel of the literature is written ``(1,3,3)`` here.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

Triple = Tuple[int, int, int]


def as_triple(v: Any) -> Triple:
    """Return ``v`` as a 3-tuple of ints (scalars are broadcast)."""
    if isinstance(v, (int, float)):
        return (int(v),) * 3  # type: ignore[return-value]
    t = tuple(int(x) for x in v)
    if len(t) != 3:
        raise ValueError(f"expected 3 values (Z,H,W), got {v!r}")
    return t  # type: ignore[return-value]


def stride_product(strides: Sequence[Any]) -> Triple:
    """Cumulative downsampling factor (Z,H,W) of a list of per-stage strides."""
    acc = [1, 1, 1]
    for s in strides:
        s3 = as_triple(s)
        acc = [a * b for a, b in zip(acc, s3)]
    return tuple(acc)  # type: ignore[return-value]


def lcm_triple(a: Sequence[int], b: Sequence[int]) -> Triple:
    return tuple(math.lcm(int(x), int(y)) for x, y in zip(a, b))  # type: ignore[return-value]


def symmetric_pad_amounts(shape: Sequence[int], multiple: Sequence[int], min_size: Sequence[int] = (1, 1, 1)
                          ) -> List[Tuple[int, int]]:
    """Per-axis (before, after) padding that makes each axis >= min_size and a multiple of ``multiple``."""
    pads: List[Tuple[int, int]] = []
    for n, m, lo in zip(shape, multiple, min_size):
        target = max(int(n), int(lo))
        target = int(math.ceil(target / m) * m)
        tot = target - int(n)
        pads.append((tot // 2, tot - tot // 2))
    return pads


def pad_volume(x: torch.Tensor, pads: Sequence[Tuple[int, int]], mode: str = "replicate") -> torch.Tensor:
    """Pad a ``[B,C,Z,H,W]`` tensor by ``pads`` = [(z0,z1),(h0,h1),(w0,w1)].

    ``replicate`` padding can only add < size voxels in one call; larger pads fall back to constant padding with the
    per-sample minimum (background of a z-scored MR volume), which never fabricates structure.
    """
    if all(a == 0 and b == 0 for a, b in pads):
        return x
    flat = [pads[2][0], pads[2][1], pads[1][0], pads[1][1], pads[0][0], pads[0][1]]
    if mode == "replicate" and all(max(p) < n for p, n in zip(pads, x.shape[2:])):
        return F.pad(x, flat, mode="replicate")
    if mode in ("replicate", "min"):
        out = F.pad(x, flat, mode="constant", value=0.0)
        mn = x.amin(dim=(2, 3, 4), keepdim=True)
        z, h, w = x.shape[2:]
        valid = torch.zeros((1, 1) + tuple(out.shape[2:]), dtype=torch.bool, device=x.device)
        valid[..., pads[0][0]:pads[0][0] + z, pads[1][0]:pads[1][0] + h, pads[2][0]:pads[2][0] + w] = True
        return torch.where(valid, out, mn.to(out.dtype).expand_as(out))
    return F.pad(x, flat, mode="constant", value=0.0)


def crop_volume(y: torch.Tensor, pads: Sequence[Tuple[int, int]], shape: Sequence[int]) -> torch.Tensor:
    """Undo :func:`pad_volume` on a network output."""
    z, h, w = (int(s) for s in shape)
    return y[..., pads[0][0]:pads[0][0] + z, pads[1][0]:pads[1][0] + h, pads[2][0]:pads[2][0] + w]


def check_params(params: Mapping[str, Any], allowed: Iterable[str], model: str) -> None:
    """Fail loudly on unknown config keys (typos in YAML otherwise silently fall back to defaults)."""
    extra = sorted(set(params) - set(allowed))
    if extra:
        raise ValueError(f"model '{model}': unknown params {extra}; allowed: {sorted(allowed)}")


def empty_output(ref_logits: torch.Tensor) -> Dict[str, Any]:
    return {"ref_logits": ref_logits, "aux_logits": None, "latent_logits": None, "occ": None, "ssn": None}


class TensorSegWrapper(nn.Module):
    """Pad -> net -> select full-res head -> crop -> contract dict.

    Args:
        net: network ``[B,C,Z',H',W'] -> Tensor | list/tuple of Tensors`` (first element = full-resolution logits) or a
            dict with key ``'logits'`` (other keys are forwarded into the output dict after cropping when they are
            full-resolution tensors, or verbatim otherwise).
        in_channels: expected C.
        input_multiple: (Z,H,W) divisibility the network needs.
        min_size: (Z,H,W) minimum padded size.
        name: registry name (for messages).
        spec: free-form documentation dict.
        pad_mode: 'replicate' (default; falls back to per-sample min for large pads) | 'min' | 'zeros'.
    """

    expects_tensor = True

    def __init__(self, net: nn.Module, in_channels: int, input_multiple: Sequence[int], name: str,
                 spec: Optional[Dict[str, Any]] = None, min_size: Sequence[int] = (1, 1, 1),
                 pad_mode: str = "replicate") -> None:
        super().__init__()
        if pad_mode not in ("replicate", "min", "zeros"):
            raise ValueError(f"pad_mode must be replicate|min|zeros, got {pad_mode}")
        self.net = net
        self.in_channels = int(in_channels)
        self.input_multiple = as_triple(input_multiple)
        # the engine pads batches at the high end to `size_divisor` (anvs.train); internal padding is then a no-op
        self.size_divisor = self.input_multiple
        self.min_size = as_triple(min_size)
        self.model_name = name
        self.pad_mode = pad_mode
        self.spec: Dict[str, Any] = dict(spec or {})
        self.spec.update({"name": name, "in_channels": self.in_channels, "input_multiple": list(self.input_multiple),
                          "min_size": list(self.min_size), "pad_mode": pad_mode})

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:  # type: ignore[override]
        if not torch.is_tensor(x) or x.ndim != 5:
            raise ValueError(f"{self.model_name}: expects a tensor [B,C,Z,H,W], got "
                             f"{type(x).__name__} {getattr(x, 'shape', None)}")
        if x.shape[1] != self.in_channels:
            raise ValueError(f"{self.model_name}: expected C={self.in_channels} (order [ref, aux_resampled]), "
                             f"got {x.shape[1]}")
        shape = tuple(x.shape[2:])
        pads = symmetric_pad_amounts(shape, self.input_multiple, self.min_size)
        xp = pad_volume(x, pads, self.pad_mode)
        y = self.net(xp)
        extras: Dict[str, Any] = {}
        if isinstance(y, dict):
            extras = {k: v for k, v in y.items() if k != "logits"}
            y = y["logits"]
        elif isinstance(y, (list, tuple)):
            y = y[0]
        elif torch.is_tensor(y) and y.ndim == 6:  # MONAI DynUNet deep-supervision stack [B,heads,C,...]
            y = y[:, 0]
        logits = crop_volume(y, pads, shape).float()
        out = empty_output(logits)
        for k, v in extras.items():
            out[k] = _crop_extra(v, pads, shape, tuple(xp.shape[2:]))
        return out


def _crop_extra(v: Any, pads: Sequence[Tuple[int, int]], shape: Sequence[int], padded: Sequence[int]) -> Any:
    """Crop auxiliary outputs: full-res tensors exactly, lower-res tensors proportionally (padding is divisible)."""
    if isinstance(v, (list, tuple)):
        return type(v)(_crop_extra(t, pads, shape, padded) for t in v)
    if not torch.is_tensor(v) or v.ndim != 5:
        return v
    fac = [p // s for p, s in zip(padded, v.shape[2:])]
    if any(f < 1 or p % s for f, p, s in zip(fac, padded, v.shape[2:])):
        return v
    sp = [(a // f, b // f) for (a, b), f in zip(pads, fac)]
    sh = [int(math.ceil(n / f)) for n, f in zip(shape, fac)]
    return crop_volume(v, sp, sh)


class GradCheckpoint(nn.Module):
    """Activation checkpointing around a sub-module (training with grad only). Adds a ``m.`` prefix to state-dict keys,
    so checkpoints are only interchangeable between runs with the same ``grad_checkpoint`` setting."""

    def __init__(self, m: nn.Module) -> None:
        super().__init__()
        self.m = m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint

            return checkpoint(self.m, x, use_reentrant=False)
        return self.m(x)


def wrap_checkpoint(container: nn.ModuleList) -> None:
    """Wrap every element of a ModuleList in :class:`GradCheckpoint` (in place)."""
    for i in range(len(container)):
        container[i] = GradCheckpoint(container[i])


@torch.no_grad()
def sliding_window_logits(model: nn.Module, x: torch.Tensor, roi_size: Sequence[int], overlap: float = 0.25,
                          sw_batch_size: int = 1, mode: str = "gaussian") -> torch.Tensor:
    """Inference helper for volumes too large for one pass (e.g. thin-slice 160x256x256 for transformer baselines).

    Wraps MONAI ``sliding_window_inference`` around a wrapped baseline (which handles padding inside each window).
    Returns full-volume float32 logits ``[B,1,Z,H,W]``.
    """
    from monai.inferers import sliding_window_inference

    def _f(t: torch.Tensor) -> torch.Tensor:
        return model(t)["ref_logits"]

    roi = tuple(min(int(r), int(n)) for r, n in zip(roi_size, x.shape[2:]))
    return sliding_window_inference(x, roi, sw_batch_size, _f, overlap=overlap, mode=mode).float()


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


BuildFn = Callable[[Dict[str, Any]], nn.Module]
