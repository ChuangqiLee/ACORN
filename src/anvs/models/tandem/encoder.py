"""2.5D native-grid encoder (NGE) for TANDEM.

Each sequence is encoded on its own cached grid by per-slice 2D ResNet-style stages:

* level 0: stride 1, level l >= 1: in-plane stride 2**l (default channels 32, 64, 128, 256, 320; strides 1, 2, 4, 8, 16),
  **no pooling along z** (thick slices stay thick);
* every spatial convolution has kernel ``(1, k, k)`` (Z, H, W).  A Conv3d with a depth-1 kernel is mathematically identical
  to a 2D convolution applied to every slice with the slices folded into the batch dimension, but keeps the
  ``[B, C, Z, H, W]`` layout the alignment (grid_sample) and slice-SSM stages need, so no permute/copy is required between
  stages (measured on A100/bf16: same speed as the folded Conv2d within 10 %);
* normalisation is a per-volume InstanceNorm3d (statistics over Z, H, W of one volume), so all slices of a volume share one
  normalisation (a per-slice norm would amplify noise in near-empty top/bottom slices);
* down-sampling is a 2x2 stride-2 "patchify" convolution (kernel = stride, no padding).  With this choice the centre of
  feature voxel ``u`` at level ``l`` is exactly the input voxel ``s*u + (s-1)/2`` (``s = 2**l``), which is the convention the
  world-space alignment (``wsa.py``) relies on (no half-voxel drift between pyramid levels);
* optional light through-plane mixing: a residual depthwise ``3x1x1`` convolution after each stage (zero-initialised, so the
  encoder starts as a pure 2D network).

Inputs must have H and W divisible by ``2**(n_levels-1)`` (the model pads at the high end before calling the encoder).

Optional feature injection (used by the optional V-JEPA prior, ``vjepa_prior.py``): ``forward(x, inject={level: t})`` adds ``t`` (same shape as that
level's features, cast to their dtype) to the features right after the stage of that level, so the injected level's
output contains it and every deeper level is computed from it. ``inject=None`` (or an empty dict) is plain TANDEM.
Any level can be injected: the prior uses levels 3/4 (in-plane strides 8/16), its ``multires`` option adds levels 2/3 (strides 4/8);
level ``l`` has channels ``channels[l]`` (default 128 at level 2, 256 at level 3, 320 at level 4).

Pseudo-3-D option (default off = the network above, state_dict unchanged):
``conv3d_from_level=L0`` replaces the residual blocks of every level ``>= L0`` by :class:`ResBlockP3D` -- a pseudo-3D
block ``y = act(norm1(conv_in1(x))); y = y + g(s) * tp(y); out = act(norm2(conv_in2(y)) + x)`` with in-plane ``(1,3,3)``
convs and a full ``C->C`` through-plane ``(3,1,1)`` conv ``tp`` (zero-initialised, symmetric z zero padding, so the block
starts exactly as a :class:`ResBlock2D`). ``g(s)`` is the per-block slice-spacing gate :class:`SpacingGate`
(``tp_gate='spacing'``: ``g = exp(a log(s / s_ref) + b)``, scalars ``a = b = 0`` at init so ``g = 1``; ``'none'``: ``g = 1``,
no parameters). ``s`` is the through-plane spacing (mm) of the volume being encoded, a ``[B]`` tensor passed as
``forward(x, inject, spacing)`` (required when a spacing gate exists). Down-sampling stays the (1,2,2) patchify conv: no z
stride anywhere (the WSA voxel-centre convention and the SAS slice spacing are untouched); the ``ThroughPlaneDW`` after
each stage stays.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn

__all__ = ["ConvNormAct", "ResBlock2D", "ResBlockP3D", "SpacingGate", "ThroughPlaneDW", "Encoder2p5D", "make_norm",
           "make_act", "TP_GATES", "GATE_LOG_CLAMP"]

TP_GATES = ("none", "spacing")
#: bound of the gate exponent ``a log(s/s_ref) + b`` (g in [e^-4, e^4] ~ [0.018, 54.6]); inactive at init (exponent 0)
GATE_LOG_CLAMP = 4.0


def make_norm(ch: int) -> nn.Module:
    """Per-volume instance norm (affine)."""
    return nn.InstanceNorm3d(ch, affine=True, eps=1e-5)


def make_act() -> nn.Module:
    return nn.LeakyReLU(0.01, inplace=True)


class ConvNormAct(nn.Sequential):
    """In-plane conv ``(1,k,k)`` -> InstanceNorm3d -> LeakyReLU."""

    def __init__(self, cin: int, cout: int, k: int = 3) -> None:
        super().__init__(
            nn.Conv3d(cin, cout, (1, k, k), padding=(0, k // 2, k // 2), bias=False),
            make_norm(cout),
            make_act(),
        )


class ResBlock2D(nn.Module):
    """Per-slice basic residual block: conv-norm-act-conv-norm (+identity) -> act; kernels ``(1,3,3)``."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(ch, ch, (1, 3, 3), padding=(0, 1, 1), bias=False)
        self.norm1 = make_norm(ch)
        self.conv2 = nn.Conv3d(ch, ch, (1, 3, 3), padding=(0, 1, 1), bias=False)
        self.norm2 = make_norm(ch)
        self.act = make_act()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.norm1(self.conv1(x)))
        y = self.norm2(self.conv2(y))
        return self.act(y + x)


class SpacingGate(nn.Module):
    """Per-block slice-thickness gate ``g(s) = exp(clamp(a * log(s / s_ref) + b))``.

    ``mode='spacing'``: learnable scalars ``a``, ``b`` (zero-initialised, so ``g = 1`` for every spacing at init).
    ``mode='none'``: constant ``g = 1`` without parameters (``forward`` returns ``None`` = "no scaling").
    ``forward(spacing, like)`` takes the through-plane spacing in mm as a ``[B]`` (or scalar) tensor and returns ``g``
    as ``[B,1,1,1,1]`` in ``like``'s dtype/device. The exponent is computed in float32 (outside autocast effects: the
    inputs are cast explicitly) and clamped to ``+-GATE_LOG_CLAMP``; the gate consumes no RNG (deterministic recompute
    under activation checkpointing).
    """

    def __init__(self, mode: str = "none", s_ref: float = 6.5) -> None:
        super().__init__()
        if mode not in TP_GATES:
            raise ValueError(f"tp_gate must be one of {TP_GATES}, got {mode!r}")
        if not float(s_ref) > 0:
            raise ValueError("s_ref must be > 0")
        self.mode = mode
        self.s_ref = float(s_ref)
        if mode == "spacing":
            self.a = nn.Parameter(torch.zeros(()))
            self.b = nn.Parameter(torch.zeros(()))

    @property
    def needs_spacing(self) -> bool:
        return self.mode == "spacing"

    def forward(self, spacing: Optional[torch.Tensor], like: torch.Tensor) -> Optional[torch.Tensor]:
        if self.mode == "none":
            return None
        if spacing is None:
            raise ValueError("tp_gate='spacing' needs the through-plane spacing (mm) of every sample")
        B = like.shape[0]
        s = torch.as_tensor(spacing).to(device=like.device, dtype=torch.float32).reshape(-1)
        if s.numel() == 1 and B != 1:
            s = s.expand(B)
        if s.numel() != B:
            raise ValueError(f"spacing has {s.numel()} entries for a batch of {B}")
        e = self.a.float() * torch.log(s.clamp_min(1e-3) / self.s_ref) + self.b.float()
        g = torch.exp(e.clamp(-GATE_LOG_CLAMP, GATE_LOG_CLAMP))
        return g.to(like.dtype).view(B, 1, 1, 1, 1)


class ResBlockP3D(nn.Module):
    """Pseudo-3D residual block; kernels ``(1,3,3)`` in-plane + gated zero-init ``(3,1,1)`` through-plane.

    ``y = act(norm1(conv_in1(x))); y = y + g(s) * tp(y); y = norm2(conv_in2(y)); out = act(y + x)``. With ``tp`` zero-
    initialised (and ``g = 1``) the block computes exactly a :class:`ResBlock2D` at init. No in-place op touches a tensor
    that ``tp`` (or its gate) needs for backward: the residual is out-of-place.
    """

    def __init__(self, ch: int, tp_gate: str = "none", s_ref: float = 6.5) -> None:
        super().__init__()
        self.conv_in1 = nn.Conv3d(ch, ch, (1, 3, 3), padding=(0, 1, 1), bias=False)
        self.norm1 = make_norm(ch)
        self.tp = nn.Conv3d(ch, ch, (3, 1, 1), padding=(1, 0, 0), bias=False)
        nn.init.zeros_(self.tp.weight)
        self.gate = SpacingGate(tp_gate, s_ref)
        self.conv_in2 = nn.Conv3d(ch, ch, (1, 3, 3), padding=(0, 1, 1), bias=False)
        self.norm2 = make_norm(ch)
        self.act = make_act()

    @property
    def needs_spacing(self) -> bool:
        return self.gate.needs_spacing

    def forward(self, x: torch.Tensor, spacing: Optional[torch.Tensor] = None) -> torch.Tensor:
        y = self.act(self.norm1(self.conv_in1(x)))
        t = self.tp(y)
        g = self.gate(spacing, t)
        y = y + (t if g is None else g * t)
        y = self.norm2(self.conv_in2(y))
        return self.act(y + x)


class ThroughPlaneDW(nn.Module):
    """Residual depthwise ``3x1x1`` conv along z (zero-initialised: identity at start)."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.dw = nn.Conv3d(ch, ch, (3, 1, 1), padding=(1, 0, 0), groups=ch, bias=False)
        nn.init.zeros_(self.dw.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.dw(x)


class Encoder2p5D(nn.Module):
    """Multi-scale 2.5D encoder returning one feature map per level ``[B, C_l, Z, H/2**l, W/2**l]``.

    Args:
        in_ch: input channels (1 for a native-grid sequence; 2 for an input-concatenation ablation).
        channels: channels per level (default 32, 64, 128, 256, 320).
        blocks: residual blocks per level.
        tp_conv: add the residual depthwise through-plane conv after every stage.
        conv3d_from_level: levels ``>= conv3d_from_level`` use :class:`ResBlockP3D` (``None`` = plain 2.5D encoder).
        tp_gate: gate of the P3D through-plane conv (``'none'`` | ``'spacing'``).
        s_ref: reference slice spacing (mm) of the spacing gate.
    """

    def __init__(self, in_ch: int = 1, channels: Sequence[int] = (32, 64, 128, 256, 320),
                 blocks: Sequence[int] = (1, 2, 2, 3, 4), tp_conv: bool = True, *,
                 conv3d_from_level: Optional[int] = None, tp_gate: str = "none", s_ref: float = 6.5) -> None:
        super().__init__()
        if len(channels) != len(blocks):
            raise ValueError("channels and blocks must have the same length")
        self.channels = tuple(int(c) for c in channels)
        self.n_levels = len(self.channels)
        if conv3d_from_level is not None and not 0 <= int(conv3d_from_level) < self.n_levels:
            raise ValueError(f"conv3d_from_level must be in 0..{self.n_levels - 1}, got {conv3d_from_level!r}")
        if tp_gate not in TP_GATES:
            raise ValueError(f"tp_gate must be one of {TP_GATES}, got {tp_gate!r}")
        self.conv3d_from_level = None if conv3d_from_level is None else int(conv3d_from_level)
        self._p3d = [self.conv3d_from_level is not None and lvl >= self.conv3d_from_level
                     for lvl in range(self.n_levels)]
        self.needs_spacing = any(self._p3d) and tp_gate == "spacing"
        self.stem = ConvNormAct(in_ch, self.channels[0])
        self.downs = nn.ModuleList()
        self.stages = nn.ModuleList()
        self.tps = nn.ModuleList()
        for lvl, (c, nb) in enumerate(zip(self.channels, blocks)):
            if lvl == 0:
                self.downs.append(nn.Identity())
            else:
                cp = self.channels[lvl - 1]
                self.downs.append(nn.Sequential(
                    nn.Conv3d(cp, c, (1, 2, 2), stride=(1, 2, 2), bias=False), make_norm(c), make_act()))
            if self._p3d[lvl]:
                self.stages.append(nn.Sequential(*[ResBlockP3D(c, tp_gate, s_ref) for _ in range(int(nb))]))
            else:
                self.stages.append(nn.Sequential(*[ResBlock2D(c) for _ in range(int(nb))]))
            self.tps.append(ThroughPlaneDW(c) if tp_conv else nn.Identity())

    @property
    def multiple(self) -> int:
        """Required divisor of H and W."""
        return 2 ** (self.n_levels - 1)

    def forward(self, x: torch.Tensor, inject: Optional[Dict[int, torch.Tensor]] = None,
                spacing: Optional[torch.Tensor] = None) -> List[torch.Tensor]:
        """``spacing``: per-sample through-plane spacing (mm) ``[B]``, used only by spacing-gated P3D blocks."""
        if self.needs_spacing and spacing is None:
            raise ValueError("this encoder has spacing-gated P3D blocks: forward(x, inject, spacing) needs spacing")
        if x.ndim != 5:
            raise ValueError(f"encoder expects [B,C,Z,H,W], got {tuple(x.shape)}")
        m = self.multiple
        if x.shape[-1] % m or x.shape[-2] % m:
            raise ValueError(f"H and W must be divisible by {m}, got {tuple(x.shape[-2:])}")
        feats: List[torch.Tensor] = []
        h = self.stem(x)
        for lvl, (down, stage, tp) in enumerate(zip(self.downs, self.stages, self.tps)):
            if self._p3d[lvl]:
                h = down(h)
                for blk in stage:
                    h = blk(h, spacing)
                h = tp(h)
            else:
                h = tp(stage(down(h)))
            if inject is not None and lvl in inject:
                t = inject[lvl]
                if tuple(t.shape) != tuple(h.shape):
                    raise ValueError(f"inject[{lvl}] has shape {tuple(t.shape)}, level features {tuple(h.shape)}")
                h = h + t.to(h.dtype)
            feats.append(h)
        return feats
