"""Decoder and observation heads of TANDEM.

* ``Decoder2D``: in-plane U-Net decoder with skips (z untouched); transposed ``(1,2,2)`` convs invert the encoder's
  patchify down-sampling exactly (same voxel-centre convention).  Produces the latent logits ``L`` on the reference grid.
  Option ``conv3d_from_level=L0`` (pseudo-3-D decoder; default ``None`` = off): at decoder levels
  ``>= L0`` the convs after the first ``ConvNormAct(2c->c)`` are ``P3DConvNormAct`` (``(1,3,3)`` conv + gated zero-init
  ``(3,1,1)`` conv residual + norm + act); ``forward(feats, spacing)`` passes the ref-grid spacing to their gates.
* ``RaterHead`` (RATER): ``D_s = max_offset * tanh(conv2([F_s, logits]))``, a small 2-layer conv head; the last layer is
  zero-initialised so every rater starts at the consensus (``D = 0``).  Optional band limiting
  ``D <- D * 4 sigma(L)(1 - sigma(L))``.
* ``OccupancyHead`` (SOV): sigmoid head on the full-resolution decoder features (returns logits; the model applies the
  sigmoid).
* ``SSNHead`` (CAL): low-rank (rank 10) + diagonal Gaussian over the latent logits with mean ``L``; covariance factors are
  predicted on the 4x down-sampled decoder level and the *noise* is up-sampled to full resolution, so sampling ``K``
  maps never materialises a ``[V, rank]`` full-resolution factor (``ssn_sample``).
* ``SideFiLM`` (SIDE): FiLM of the bottleneck from an embedding of the laterality token (zero-initialised = identity).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import TP_GATES, ConvNormAct, SpacingGate, make_act, make_norm

__all__ = ["Decoder2D", "P3DConvNormAct", "RaterHead", "OccupancyHead", "SSNHead", "SideFiLM", "ssn_sample"]


class P3DConvNormAct(nn.Module):
    """Pseudo-3-D decoder conv: ``y = conv(x)`` (``(1,3,3)``), ``y = y + g(s) * tp(y)`` (``tp``: zero-init ``(3,1,1)``, symmetric z
    zero padding), then InstanceNorm3d and LeakyReLU. Equals ``ConvNormAct(c, c)`` at init."""

    def __init__(self, ch: int, tp_gate: str = "none", s_ref: float = 6.5) -> None:
        super().__init__()
        self.conv = nn.Conv3d(ch, ch, (1, 3, 3), padding=(0, 1, 1), bias=False)
        self.tp = nn.Conv3d(ch, ch, (3, 1, 1), padding=(1, 0, 0), bias=False)
        nn.init.zeros_(self.tp.weight)
        self.gate = SpacingGate(tp_gate, s_ref)
        self.norm = make_norm(ch)
        self.act = make_act()

    @property
    def needs_spacing(self) -> bool:
        return self.gate.needs_spacing

    def forward(self, x: torch.Tensor, spacing: Optional[torch.Tensor] = None) -> torch.Tensor:
        y = self.conv(x)
        t = self.tp(y)
        g = self.gate(spacing, t)
        y = y + (t if g is None else g * t)
        return self.act(self.norm(y))


class Decoder2D(nn.Module):
    """U-Net decoder: for l = L-2 .. 0: up(1,2,2) -> cat skip_l -> 2 x ConvNormAct.  Returns ``[d_{L-2}, ..., d_0]``.

    ``conv3d_from_level`` (pseudo-3-D option): levels ``l >= L0`` use ``[ConvNormAct(2c->c), P3DConvNormAct(c) x (convs_per_level-1)]``
    (needs ``convs_per_level >= 2``); block ``i`` is level ``L-2-i``. ``tp_gate`` / ``s_ref`` as in the encoder.
    """

    def __init__(self, channels: Sequence[int] = (32, 64, 128, 256, 320), convs_per_level: int = 2, *,
                 conv3d_from_level: Optional[int] = None, tp_gate: str = "none", s_ref: float = 6.5) -> None:
        super().__init__()
        ch = tuple(int(c) for c in channels)
        if conv3d_from_level is not None:
            if not 0 <= int(conv3d_from_level) < len(ch):
                raise ValueError(f"conv3d_from_level must be in 0..{len(ch) - 1}, got {conv3d_from_level!r}")
            if int(convs_per_level) < 2:
                raise ValueError("conv3d_from_level needs decoder convs_per_level >= 2")
        if tp_gate not in TP_GATES:
            raise ValueError(f"tp_gate must be one of {TP_GATES}, got {tp_gate!r}")
        self.ups = nn.ModuleList()
        self.blocks = nn.ModuleList()
        self._p3d: List[bool] = []
        for lvl in range(len(ch) - 2, -1, -1):
            self.ups.append(nn.ConvTranspose3d(ch[lvl + 1], ch[lvl], (1, 2, 2), stride=(1, 2, 2), bias=False))
            p3d = conv3d_from_level is not None and lvl >= int(conv3d_from_level)
            layers: List[nn.Module] = [ConvNormAct(2 * ch[lvl], ch[lvl])]
            if p3d:
                layers += [P3DConvNormAct(ch[lvl], tp_gate, s_ref) for _ in range(int(convs_per_level) - 1)]
            else:
                layers += [ConvNormAct(ch[lvl], ch[lvl]) for _ in range(int(convs_per_level) - 1)]
            self.blocks.append(nn.Sequential(*layers))
            self._p3d.append(p3d)
        self.needs_spacing = any(self._p3d) and tp_gate == "spacing"

    def forward(self, feats: Sequence[torch.Tensor], spacing: Optional[torch.Tensor] = None) -> List[torch.Tensor]:
        if self.needs_spacing and spacing is None:
            raise ValueError("this decoder has spacing-gated P3D convs: forward(feats, spacing) needs spacing")
        h = feats[-1]
        outs: List[torch.Tensor] = []
        for i, (up, blk) in enumerate(zip(self.ups, self.blocks)):
            skip = feats[len(feats) - 2 - i]
            if self._p3d[i]:
                h = torch.cat([up(h), skip], dim=1)
                for layer in blk:
                    h = layer(h, spacing) if isinstance(layer, P3DConvNormAct) else layer(h)
            else:
                h = blk(torch.cat([up(h), skip], dim=1))
            outs.append(h)
        return outs


class RaterHead(nn.Module):
    """Sequence-specific bounded logit offset ``D = max_offset * tanh(f([F_s, logits]))``."""

    def __init__(self, feat_ch: int, hidden: int = 16, max_offset: float = 3.0, band: bool = False) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(feat_ch + 1, hidden, (1, 3, 3), padding=(0, 1, 1), bias=False)
        self.norm = make_norm(hidden)
        self.act = make_act()
        self.conv2 = nn.Conv3d(hidden, 1, 1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        self.max_offset = float(max_offset)
        self.band = bool(band)

    def forward(self, feat: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm(self.conv1(torch.cat([feat, logits.to(feat.dtype)], dim=1))))
        d = self.max_offset * torch.tanh(self.conv2(h).float())
        if self.band:
            p = torch.sigmoid(logits.float())
            d = d * (4.0 * p * (1.0 - p))
        return d


class OccupancyHead(nn.Module):
    """Per-voxel slab occupancy logits from the full-resolution decoder features."""

    def __init__(self, ch: int, hidden: int = 16, bias_init: float = -4.0) -> None:
        super().__init__()
        self.body = ConvNormAct(ch, hidden)
        self.out = nn.Conv3d(hidden, 1, 1)
        nn.init.normal_(self.out.weight, std=0.01)
        nn.init.constant_(self.out.bias, bias_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.body(x)).float()


class SSNHead(nn.Module):
    """Low-rank + diagonal covariance of the latent logits, predicted on the stride-``scale`` decoder level."""

    def __init__(self, ch: int, rank: int = 10, scale: int = 4, diag_init: float = 0.01) -> None:
        super().__init__()
        self.rank, self.scale = int(rank), int(scale)
        self.factor = nn.Conv3d(ch, self.rank, 1)
        self.diag = nn.Conv3d(ch, 1, 1)
        nn.init.normal_(self.factor.weight, std=1e-3)
        nn.init.zeros_(self.factor.bias)
        nn.init.normal_(self.diag.weight, std=1e-3)
        nn.init.constant_(self.diag.bias, float(torch.log(torch.expm1(torch.tensor(diag_init)))))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {"cov_factor": self.factor(x).float(), "cov_diag": F.softplus(self.diag(x).float()) + 1e-5}


def ssn_sample(ssn: Dict[str, object], K: int, index: Optional[int] = None, antithetic: bool = True,
               out_shape: Optional[Sequence[int]] = None, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Draw ``K`` latent-logit samples ``[K, B, 1, Z, H, W]`` from an SSN output dict.

    ``ssn`` = ``{'mean': [B,1,Z,H,W], 'cov_factor': [B,R,Z,h,w], 'cov_diag': [B,1,Z,h,w], 'scale': int}`` (the factors live
    on the padded stride-``scale`` grid). ``index`` selects one sample of the batch (B=1 result); ``out_shape`` (Z,H,W)
    crops mean and noise (defaults to the mean's shape). Noise ``P eps_r + sqrt(diag) eps_v`` is drawn on the low-res grid
    and up-sampled (trilinear, in-plane only) to full resolution; ``antithetic`` pairs ``+noise / -noise``.
    """
    mean = ssn["mean"]
    fac = ssn["cov_factor"]
    diag = ssn["cov_diag"]
    scale = int(ssn.get("scale", 4))  # type: ignore[union-attr]
    assert isinstance(mean, torch.Tensor) and isinstance(fac, torch.Tensor) and isinstance(diag, torch.Tensor)
    if index is not None:
        mean, fac, diag = mean[index:index + 1], fac[index:index + 1], diag[index:index + 1]
    B, R = fac.shape[:2]
    zl, hl, wl = fac.shape[2:]
    shape = tuple(int(s) for s in (out_shape if out_shape is not None else mean.shape[-3:]))
    n = (K + 1) // 2 if antithetic else K
    dev = fac.device
    with torch.autocast(device_type=dev.type, enabled=False):  # sampling always in float32
        eps_r = torch.randn(n, B, R, device=dev, generator=generator, dtype=torch.float32)
        eps_v = torch.randn(n, B, 1, zl, hl, wl, device=dev, generator=generator, dtype=torch.float32)
        noise = torch.einsum("kbr,brzhw->kbzhw", eps_r, fac.float()).unsqueeze(2) \
            + diag.float().sqrt().unsqueeze(0) * eps_v
        # z is not resampled: bilinear in-plane up-sampling == trilinear with scale (1, s, s), but cheaper
        noise = F.interpolate(noise.reshape(n * B * zl, 1, hl, wl), scale_factor=(scale, scale), mode="bilinear",
                              align_corners=False)
    noise = noise.reshape(n, B, 1, zl, hl * scale, wl * scale)[..., :shape[0], :shape[1], :shape[2]]
    if antithetic:
        noise = torch.cat([noise, -noise], dim=0)[:K]
    return mean[..., :shape[0], :shape[1], :shape[2]].float().unsqueeze(0) + noise


class SideFiLM(nn.Module):
    """FiLM ``x * (1 + gamma) + beta`` from a laterality token embedding (identity at initialisation)."""

    def __init__(self, ch: int, n_tokens: int = 7, emb: int = 16, hidden: int = 64) -> None:
        super().__init__()
        self.emb = nn.Embedding(n_tokens, emb)
        self.mlp = nn.Sequential(nn.Linear(emb, hidden), nn.SiLU(), nn.Linear(hidden, 2 * ch))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
        gb = self.mlp(self.emb(token.to(x.device)))
        gamma, beta = gb.to(x.dtype).view(x.shape[0], -1, 1, 1, 1).chunk(2, dim=1)
        return x * (1.0 + gamma) + beta
