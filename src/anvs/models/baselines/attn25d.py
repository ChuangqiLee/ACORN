"""``attn25d``: 2.5D attention U-Net for thick-slice MRI.

Our implementation of the design of Wang et al. (MICCAI 2019, spatial attention with hardness-weighted loss) and Shapey
et al. (Sci Data 2021 / Med Image Anal 2021): mostly in-plane (2D) processing of thick-slice data, a few through-plane
convolutions, and spatial attention maps at every decoder level that receive explicit supervision from the
(down-sampled) tumour mask.

Architecture (tensors [B,C,Z,H,W]; no pooling along Z, so any Z works):

1. **5-slice stacks.** For every slice z the network input is the stack of slices z-2..z+2 of all C channels
   (edge slices replicated), i.e. C*5 input channels; the in-plane encoder below is a 2D network applied to every
   stack with shared weights (implemented as Conv3d with kernel (1,k,k), which is exactly a per-slice 2D conv).
2. **In-plane encoder.** ``len(features)`` stages of [conv(1,3,3)-IN-LReLU] x2; stages > 0 start with a (1,2,2)
   stride-2 in-plane convolution (``features`` = 32,64,128,256,320 -> H/W % 16).
3. **Through-plane blocks.** After every encoder stage >= ``z_from`` and in the bottleneck a residual block of two
   (3,1,1) convolutions mixes neighbouring slices (the "3x1x1" through-plane convolutions).
4. **Decoder with spatial attention.** Each decoder stage upsamples in-plane (transposed conv (1,2,2)), concatenates the
   skip, applies [conv(1,3,3)] x2 and a spatial attention module: a = sigmoid(conv1x1(LReLU(conv(1,3,3)(f)))),
   f <- f * (1 + a) (residual attention as in Wang et al.). The attention *logits* of every decoder stage are returned
   as ``out['attn_logits']`` (list, coarsest first, each [B,1,Z,h,w]) — the auxiliary attention-supervision hook.

Attention supervision: :func:`attention_supervision_loss` (soft Dice + BCE between each attention map and the mask
max-pooled in-plane to the map's size). The registered loss ``dice_ce_attn25d`` = the engine's ``dice_ce`` +
``attn_weight`` x that term; it registers when this module is imported (i.e. whenever any baseline is built).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..registry import register_model
from ._common import TensorSegWrapper, check_params


def _cbr(cin: int, cout: int, k: Tuple[int, int, int] = (1, 3, 3), stride: Tuple[int, int, int] = (1, 1, 1)
         ) -> nn.Sequential:
    pad = tuple(v // 2 for v in k)
    return nn.Sequential(nn.Conv3d(cin, cout, k, stride=stride, padding=pad, bias=False),
                         nn.InstanceNorm3d(cout, affine=True), nn.LeakyReLU(0.01, inplace=True))


class ThroughPlaneBlock(nn.Module):
    """Residual pair of (3,1,1) convolutions (slice mixing)."""

    def __init__(self, c: int) -> None:
        super().__init__()
        self.c1 = _cbr(c, c, (3, 1, 1))
        self.c2 = nn.Sequential(nn.Conv3d(c, c, (3, 1, 1), padding=(1, 0, 0), bias=False),
                                nn.InstanceNorm3d(c, affine=True))
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.c2(self.c1(x)))


class SpatialAttention(nn.Module):
    """a = sigmoid(conv1x1(LReLU(conv(1,3,3)(f)))); returns (f * (1 + a), attention logits)."""

    def __init__(self, c: int, hidden: int = 16) -> None:
        super().__init__()
        self.c1 = nn.Conv3d(c, hidden, (1, 3, 3), padding=(0, 1, 1))
        self.act = nn.LeakyReLU(0.01, inplace=True)
        self.c2 = nn.Conv3d(hidden, 1, 1)

    def forward(self, f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logit = self.c2(self.act(self.c1(f)))
        return f * (1.0 + torch.sigmoid(logit)), logit


class Attn25DUNet(nn.Module):
    def __init__(self, in_channels: int, features: Sequence[int] = (32, 64, 128, 256, 320), stack: int = 5,
                 z_from: int = 1, attention: bool = True, dropout: float = 0.0) -> None:
        super().__init__()
        if stack % 2 != 1 or stack < 1:
            raise ValueError("stack must be an odd positive integer")
        self.stack = stack
        self.attention = attention
        n = len(features)
        self.enc = nn.ModuleList()
        self.zblk = nn.ModuleDict()
        cin = in_channels * stack
        for i, f in enumerate(features):
            first = _cbr(cin, f, (1, 3, 3), (1, 2, 2) if i > 0 else (1, 1, 1))
            self.enc.append(nn.Sequential(first, _cbr(f, f)))
            if i >= z_from:
                self.zblk[str(i)] = ThroughPlaneBlock(f)
            cin = f
        self.drop = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        self.att = nn.ModuleList()
        for i in range(n - 1, 0, -1):
            self.up.append(nn.ConvTranspose3d(features[i], features[i - 1], (1, 2, 2), stride=(1, 2, 2)))
            self.dec.append(nn.Sequential(_cbr(2 * features[i - 1], features[i - 1]), _cbr(features[i - 1],
                                                                                            features[i - 1])))
            self.att.append(SpatialAttention(features[i - 1]) if attention else nn.Identity())
        self.head = nn.Conv3d(features[0], 1, 1)

    def make_stacks(self, x: torch.Tensor) -> torch.Tensor:
        """[B,C,Z,H,W] -> [B,C*stack,Z,H,W]: channel block j holds slice z+j-r (edge slices replicated)."""
        r = self.stack // 2
        if r == 0:
            return x
        z = x.shape[2]
        idx = torch.arange(z, device=x.device)
        parts = [x.index_select(2, (idx + o).clamp(0, z - 1)) for o in range(-r, r + 1)]
        return torch.cat(parts, dim=1)

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        x = self.make_stacks(x)
        skips = []
        for i, blk in enumerate(self.enc):
            x = blk(x)
            if str(i) in self.zblk:
                x = self.zblk[str(i)](x)
            skips.append(x)
        x = self.drop(skips.pop())
        attn: List[torch.Tensor] = []
        for up, dec, att in zip(self.up, self.dec, self.att):
            x = dec(torch.cat([up(x), skips.pop()], dim=1))
            if self.attention:
                x, a = att(x)
                attn.append(a)
        return {"logits": self.head(x), "attn_logits": attn if self.attention else None}


@register_model("attn25d")
def build_attn25d(params: Dict[str, Any]) -> nn.Module:
    """params: in_channels=2, features=[32,64,128,256,320], stack=5, z_from=1, attention=True, dropout=0.0,
    pad_mode."""
    check_params(params, ("in_channels", "pad_mode", "features", "stack", "z_from", "attention", "dropout"),
                 "attn25d")
    cin = int(params.get("in_channels", 2))
    feats = list(params.get("features", [32, 64, 128, 256, 320]))
    net = Attn25DUNet(cin, feats, int(params.get("stack", 5)), int(params.get("z_from", 1)),
                      bool(params.get("attention", True)), float(params.get("dropout", 0.0)))
    m = 2 ** (len(feats) - 1)
    return TensorSegWrapper(net, cin, (1, m, m), "attn25d",
                            spec={"features": feats, "stack": net.stack, "z_pooling": "none",
                                  "attention_hook": "out['attn_logits'] (coarsest first)"},
                            pad_mode=params.get("pad_mode", "replicate"))


def attention_supervision_loss(attn_logits: Optional[Sequence[torch.Tensor]],
                               masks: Sequence[Optional[torch.Tensor]], smooth: float = 1e-5
                               ) -> Optional[torch.Tensor]:
    """Mean over decoder levels of (soft Dice + BCE) between attention maps and in-plane max-pooled masks.

    ``attn_logits``: list of [B,1,Z,h,w] (Z = full Z, h/w = H/W divided by 2^k, possibly larger than the mask grid when
    the batch was padded at the high end); ``masks``: per-sample [1,Z,H,W] tensors (or None). Returns None if there is
    nothing to supervise. Computed in float32 (AMP-safe).
    """
    if not attn_logits:
        return None
    terms = []
    n = len(attn_logits)
    for j, lg in enumerate(attn_logits):
        fac = 2 ** (n - 1 - j)  # in-plane down-sampling factor of decoder level j (last level = full resolution)
        inter = lg.new_zeros((), dtype=torch.float32)
        denom = lg.new_zeros((), dtype=torch.float32)
        bce = lg.new_zeros((), dtype=torch.float32)
        nvox = 0
        for b, m in enumerate(masks):
            if m is None:
                continue
            tg = m.to(device=lg.device, dtype=torch.float32)[None]  # [1,1,Z,H,W]
            if fac > 1:
                tg = F.max_pool3d(tg, (1, fac, fac), (1, fac, fac), ceil_mode=True)
            tg = tg[0]
            zz = min(tg.shape[-3], lg.shape[-3])
            hh = min(tg.shape[-2], lg.shape[-2])
            ww = min(tg.shape[-1], lg.shape[-1])
            pl = lg[b, :, :zz, :hh, :ww].float()
            tg = tg[:, :zz, :hh, :ww]
            pr = torch.sigmoid(pl)
            inter = inter + (pr * tg).sum()
            denom = denom + pr.sum() + tg.sum()
            bce = bce + F.binary_cross_entropy_with_logits(pl, tg, reduction="sum")
            nvox += tg.numel()
        if nvox == 0:
            continue
        terms.append(1.0 - (2 * inter + smooth) / (denom + smooth) + bce / nvox)
    if not terms:
        return None
    return torch.stack(terms).mean()


def _register_attn_loss() -> None:
    from ...losses import register_loss

    @register_loss("dice_ce_attn25d")
    def dice_ce_attn25d(out: Dict[str, Any], batch: List[Dict[str, Any]], cfg: Dict[str, Any]
                        ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Engine ``dice_ce`` (anvs.losses_generic) + attn_weight x attention supervision.

        cfg.loss.params: everything ``dice_ce`` accepts, plus ``attn_weight`` (default 0.5).
        """
        from ...losses_generic import dice_ce_loss  # imported lazily

        loss, parts = dice_ce_loss(out, batch, cfg)
        w = float((((cfg.get("loss") or {}).get("params")) or {}).get("attn_weight", 0.5))
        masks = [(s.get("ref") or {}).get("mask") if isinstance(s, dict) else None for s in batch]
        a = attention_supervision_loss(out.get("attn_logits"), masks) if w > 0 else None
        if a is not None:
            loss = loss + w * a
            parts = dict(parts)
            parts["attn"] = float(a.detach())
        return loss, parts


_register_attn_loss()

__all__ = ["Attn25DUNet", "attention_supervision_loss", "ThroughPlaneBlock", "SpatialAttention"]
