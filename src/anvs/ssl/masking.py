"""Masks and masked losses of the self-supervised pretraining objective.

* :func:`tube_mask` -- in-plane blocks of ``block`` x ``block`` voxels at ``ratio`` of the (ceil) block grid, the SAME
  pattern on every slice of the slab (tube masking).
* :func:`slice_mask` -- ``round(slice_ratio * Z)`` whole slices (capped at ``Z - 1`` so one slice stays visible).
* :func:`make_mask` -- their union ``[Z, H, W]`` (bool). Task (a): ratio 0.6, task (b): 0.75; both + 20 % slices.
* :func:`apply_mask` -- ``x * (1 - m) + token * m`` (``token`` = the learned per-family scalar).
* :func:`masked_l1` -- L1 on the voxels with ``weight`` > 0 only (``mask & valid``), float32.
All draws come from a caller-owned ``numpy.random.Generator`` (its state is part of the pretraining checkpoint).
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch


def tube_mask(H: int, W: int, block: int = 32, ratio: float = 0.6, rng: Optional[np.random.Generator] = None
              ) -> np.ndarray:
    """``[H, W]`` bool: ``round(ratio * nb)`` of the ``nb = ceil(H/block) * ceil(W/block)`` blocks, chosen without
    replacement (border blocks are cropped to the image)."""
    rng = rng if rng is not None else np.random.default_rng()
    nby, nbx = math.ceil(H / block), math.ceil(W / block)
    n = nby * nbx
    k = int(round(float(ratio) * n))
    k = min(max(k, 0), n)
    g = np.zeros(n, dtype=bool)
    if k:
        g[rng.choice(n, size=k, replace=False)] = True
    g = g.reshape(nby, nbx)
    m = np.repeat(np.repeat(g, block, axis=0), block, axis=1)
    return m[:H, :W]


def n_whole_slices(Z: int, slice_ratio: float = 0.2) -> int:
    return int(min(max(int(round(float(slice_ratio) * Z)), 0), max(Z - 1, 0)))


def slice_mask(Z: int, slice_ratio: float = 0.2, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """``[Z]`` bool with :func:`n_whole_slices` slices set."""
    rng = rng if rng is not None else np.random.default_rng()
    k = n_whole_slices(Z, slice_ratio)
    s = np.zeros(Z, dtype=bool)
    if k:
        s[rng.choice(Z, size=k, replace=False)] = True
    return s


def make_mask(shape: Tuple[int, int, int], ratio: float = 0.6, slice_ratio: float = 0.2, block: int = 32,
              rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """``[Z, H, W]`` bool = tube mask (same on every slice) OR whole masked slices."""
    Z, H, W = (int(v) for v in shape)
    rng = rng if rng is not None else np.random.default_rng()
    t = tube_mask(H, W, block, ratio, rng)
    s = slice_mask(Z, slice_ratio, rng)
    return t[None, :, :] | s[:, None, None]


def apply_mask(x: torch.Tensor, m: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
    """Replace the masked voxels of ``x`` by ``token`` (differentiable in ``token``)."""
    return torch.where(m.bool(), token.to(x.dtype).expand_as(x), x)


def masked_l1(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mean |pred - target| over the voxels with ``weight`` > 0 (float32); returns (loss, n_voxels). A sample without
    any weighted voxel gives loss 0 (no gradient)."""
    w = weight.float()
    n = w.sum()
    d = (pred.float() - target.float()).abs() * w
    return d.sum() / n.clamp_min(1.0), n


def masked_psnr(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor,
                data_range: Optional[float] = None) -> float:
    """PSNR (dB) on the weighted voxels; ``data_range`` defaults to the target's range inside ``weight``."""
    w = weight.bool()
    if not bool(w.any()):
        return float("nan")
    t = target.float()[w]
    p = pred.float()[w]
    mse = float(((p - t) ** 2).mean())
    rng = float(data_range) if data_range is not None else float(t.max() - t.min())
    if mse <= 0 or rng <= 0:
        return float("nan")
    return 10.0 * math.log10(rng * rng / mse)
