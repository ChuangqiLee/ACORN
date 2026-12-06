"""R-region observation heads of TandemKNet (ACORN-K).

* ``OccupancyHeadK``: ``OccupancyHead`` with R output channels (same init; R = 1 is ``OccupancyHead`` exactly).
* ``SSNHeadK``: low-rank + diagonal Gaussian over the R-channel logits; the factor conv has rank x R outputs
  (region-major: channel ``r * rank + j``), the diagonal conv R outputs (same init as ``SSNHead``; R = 1 has the
  ``SSNHead`` shapes and initialisation draws).
* ``ssn_sample_k``: K samples ``[K,B,R,Z,H,W]``. The low-rank code ``eps_r [K,B,rank]`` is shared by the regions
  (cross-region correlation kept) and every region adds its own diagonal noise; with R = 1 it IS
  ``heads.ssn_sample`` (same tensors, same RNG calls).
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import ConvNormAct
from .heads import ssn_sample

__all__ = ["OccupancyHeadK", "SSNHeadK", "ssn_sample_k"]


class OccupancyHeadK(nn.Module):
    """Per-voxel, per-region slab occupancy logits from the full-resolution decoder features."""

    def __init__(self, ch: int, n_regions: int = 1, hidden: int = 16, bias_init: float = -4.0) -> None:
        super().__init__()
        self.body = ConvNormAct(ch, hidden)
        self.out = nn.Conv3d(hidden, int(n_regions), 1)
        nn.init.normal_(self.out.weight, std=0.01)
        nn.init.constant_(self.out.bias, bias_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.body(x)).float()


class SSNHeadK(nn.Module):
    """Low-rank + diagonal covariance of the R-channel logits on the stride-``scale`` decoder level."""

    def __init__(self, ch: int, rank: int = 10, scale: int = 4, n_regions: int = 1, diag_init: float = 0.01) -> None:
        super().__init__()
        self.rank, self.scale, self.n_regions = int(rank), int(scale), int(n_regions)
        self.factor = nn.Conv3d(ch, self.rank * self.n_regions, 1)
        self.diag = nn.Conv3d(ch, self.n_regions, 1)
        nn.init.normal_(self.factor.weight, std=1e-3)
        nn.init.zeros_(self.factor.bias)
        nn.init.normal_(self.diag.weight, std=1e-3)
        nn.init.constant_(self.diag.bias, float(torch.log(torch.expm1(torch.tensor(diag_init)))))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {"cov_factor": self.factor(x).float(), "cov_diag": F.softplus(self.diag(x).float()) + 1e-5}


def ssn_sample_k(ssn: Dict[str, object], K: int, index: Optional[int] = None, antithetic: bool = True,
                 out_shape: Optional[Sequence[int]] = None, generator: Optional[torch.Generator] = None
                 ) -> torch.Tensor:
    """``K`` logit samples ``[K, B, R, Z, H, W]`` from ``{'mean' [B,R,...], 'cov_factor' [B,rank*R,Z,h,w],
    'cov_diag' [B,R,Z,h,w], 'scale', 'n_regions'}`` (factors on the padded stride-``scale`` grid; noise drawn there and
    up-sampled in-plane; ``antithetic`` pairs +noise / -noise). R = 1 delegates to :func:`heads.ssn_sample`."""
    mean = ssn["mean"]
    fac = ssn["cov_factor"]
    diag = ssn["cov_diag"]
    assert isinstance(mean, torch.Tensor) and isinstance(fac, torch.Tensor) and isinstance(diag, torch.Tensor)
    R = int(ssn.get("n_regions", mean.shape[1]))  # type: ignore[union-attr]
    if R == 1:
        return ssn_sample(ssn, K, index=index, antithetic=antithetic, out_shape=out_shape, generator=generator)
    scale = int(ssn.get("scale", 4))  # type: ignore[union-attr]
    if index is not None:
        mean, fac, diag = mean[index:index + 1], fac[index:index + 1], diag[index:index + 1]
    B = fac.shape[0]
    rank = fac.shape[1] // R
    zl, hl, wl = fac.shape[2:]
    shape = tuple(int(s) for s in (out_shape if out_shape is not None else mean.shape[-3:]))
    n = (K + 1) // 2 if antithetic else K
    dev = fac.device
    with torch.autocast(device_type=dev.type, enabled=False):
        eps_r = torch.randn(n, B, rank, device=dev, generator=generator, dtype=torch.float32)
        eps_v = torch.randn(n, B, R, zl, hl, wl, device=dev, generator=generator, dtype=torch.float32)
        f = fac.float().reshape(B, R, rank, zl, hl, wl)
        noise = torch.einsum("kbj,bcjzhw->kbczhw", eps_r, f) + diag.float().sqrt().unsqueeze(0) * eps_v
        noise = F.interpolate(noise.reshape(n * B * R * zl, 1, hl, wl), scale_factor=(scale, scale), mode="bilinear",
                              align_corners=False)
    noise = noise.reshape(n, B, R, zl, hl * scale, wl * scale)[..., :shape[0], :shape[1], :shape[2]]
    if antithetic:
        noise = torch.cat([noise, -noise], dim=0)[:K]
    return mean[..., :shape[0], :shape[1], :shape[2]].float().unsqueeze(0) + noise
