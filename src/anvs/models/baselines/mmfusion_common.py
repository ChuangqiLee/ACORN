"""Shared pieces of the missing-modality fusion baselines HeMIS, RFNet and mmFormer.

The building blocks below (``general_conv3d``, the modality-specific encoder and ``Decoder_sep``) follow the
published RFNet / mmFormer code (Ding et al., ICCV 2021; Zhang et al., MICCAI 2022), re-implemented here.

Input contract (unchanged engine, ``expects_tensor = True``): ``x[B, 2, Z, H, W]`` in the family-slot layout of the
other dual baselines, channel 0 = T1 family, channel 1 = T2 family resampled onto the T1 grid (``dual_resampled``).
A family that is absent arrives as an all-zero channel (the dataset's / evaluator's missing-series convention; a
present cached series is z-scored and never identically zero, outside-FOV voxels carry the series minimum). The
fusion models only READ that convention to obtain the availability code ``avail[B, K]`` (K = 2 modalities); the
missing modality is then handled by each method's own mechanism (HeMIS: moments over the available embeddings only;
RFNet / mmFormer: the modality mask of the fusion modules), never by feeding a zero image through a shared path.

Native missing-modality training (all three papers): in ``model.train()`` every sample draws a modality subset
uniformly from the non-empty subsets of its AVAILABLE modalities (two available -> {T1}, {T2}, {T1, T2} with 1/3 each,
the K = 2 case of the papers' uniform draw over the 15 subsets of 4 modalities); a sample with one series keeps it.
The engine's own ``data.seq_dropout_p`` is therefore 0 for these three baselines (the subset draw replaces sequence
dropout).

Auxiliary training outputs (RFNet / mmFormer regularisers, only in training mode):
  ``mm_sep_logits``   list of K full-resolution logits ``[B,1,Z,H,W]`` of the shared modality-specific decoder,
  ``mm_sep_valid``    bool ``[B, K]``: modality really present in the sample (the separate decoder is supervised for
                      every present modality, whatever the drawn subset, as in the papers' code where the complete
                      training data feed the separate decoder),
  ``mm_ds_logits``    list of full-resolution logits of the lower-level heads (RFNet: probabilistic region maps of
                      the PRM generators; mmFormer: deep-supervision heads of the fusion decoder).
The loss ``dice_ce_mmfusion`` = the engine's ``dice_ce`` on ``ref_logits`` + ``sep_weight`` x sum_k dice_ce(sep_k)
+ ``ds_weight`` x sum_l dice_ce(ds_l) (both weights 1.0 as in the papers' ``fuse + sep + prm`` losses).

K-family: the three ports take ``k_mod`` (number of modality
channels, default ``K_MOD`` = 2) and ``out_channels`` (region sigmoids, default 1); RFNet also ``prm_target``
('binary' = the two-region (background, foreground) adaptation, default; 'class_map' = PRM over the dataset's classes, returned raw as
``mm_prm_logits``). The defaults rebuild the two-family modules in the same order (seeded initialisation unchanged).
``fusion_mask`` / ``draw_training_subset`` are K-general already. The K loss is ``dice_ce_mmfusion_k``
(:mod:`anvs.losses_regions`).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._common import as_triple

K_MOD = 2  # T1 family, T2 family


def modality_availability(x: torch.Tensor) -> torch.Tensor:
    """bool ``[B, C]``: channel c of sample b is not identically zero."""
    return x.detach().flatten(2).ne(0).any(dim=2)


def draw_training_subset(avail: torch.Tensor) -> torch.Tensor:
    """Uniform draw over the non-empty subsets of the available modalities (per sample; torch global RNG)."""
    B, K = avail.shape
    out = avail.clone()
    for b in range(B):
        idx = torch.nonzero(avail[b], as_tuple=False).flatten().tolist()
        if len(idx) <= 1:
            continue
        n_sub = (1 << len(idx)) - 1
        code = int(torch.randint(1, n_sub + 1, (1,)).item())  # 1 .. 2^n - 1, uniform
        row = torch.zeros(K, dtype=torch.bool, device=avail.device)
        for j, k in enumerate(idx):
            if code & (1 << j):
                row[k] = True
        out[b] = row
    return out


def fusion_mask(x: torch.Tensor, training: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(avail, mask)``: real availability and the modality mask used by the fusion (random subset in training)."""
    avail = modality_availability(x)
    if not bool(avail.any(dim=1).all()):
        # a sample without any input (cannot occur through the engine / evaluator); fuse nothing -> treat both as present
        avail = avail | (~avail.any(dim=1, keepdim=True))
    mask = draw_training_subset(avail) if training else avail
    return avail, mask


def pad3(k: Sequence[int]) -> Tuple[int, int, int]:
    return tuple(int(v) // 2 for v in as_triple(k))  # type: ignore[return-value]


class ConvINAct(nn.Sequential):
    """``general_conv3d`` of the RFNet / mmFormer code: Conv3d -> InstanceNorm3d -> LeakyReLU(0.2)."""

    def __init__(self, cin: int, cout: int, k: Sequence[int] = (3, 3, 3), stride: Sequence[int] = (1, 1, 1),
                 slope: float = 0.2) -> None:
        k3 = as_triple(k)
        super().__init__(nn.Conv3d(cin, cout, k3, stride=as_triple(stride), padding=pad3(k3), bias=True),
                         nn.InstanceNorm3d(cout, affine=True), nn.LeakyReLU(slope, inplace=True))


class ResEncoder(nn.Module):
    """Modality-specific encoder of RFNet / mmFormer (one input channel): per level ``c1`` (strided conv below level 0)
    then ``x = c1 + c3(c2(c1))``. Returns the list of level features x1..xL (full resolution first)."""

    def __init__(self, feats: Sequence[int], kernels: Sequence[Sequence[int]], strides: Sequence[Sequence[int]]) -> None:
        super().__init__()
        assert len(kernels) == len(feats) and len(strides) == len(feats) - 1
        self.c1, self.c2, self.c3 = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        cin = 1
        for i, (f, k) in enumerate(zip(feats, kernels)):
            s = (1, 1, 1) if i == 0 else as_triple(strides[i - 1])
            ks = k if i == 0 else tuple(max(a, b) for a, b in zip(as_triple(k), s))
            self.c1.append(ConvINAct(cin, f, ks, s))
            self.c2.append(ConvINAct(f, f, k))
            self.c3.append(ConvINAct(f, f, k))
            cin = f

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        outs = []
        for c1, c2, c3 in zip(self.c1, self.c2, self.c3):
            x = c1(x)
            x = x + c3(c2(x))
            outs.append(x)
        return outs


class SepDecoder(nn.Module):
    """Shared modality-specific decoder (``Decoder_sep`` of RFNet / mmFormer): trilinear up-sampling, conv, skip concat,
    conv, 1x1 conv, per level; 1x1 head to one logit. Weights are shared across modalities."""

    def __init__(self, feats: Sequence[int], kernels: Sequence[Sequence[int]], strides: Sequence[Sequence[int]],
                 out_channels: int = 1) -> None:
        super().__init__()
        L = len(feats)
        self.strides = [as_triple(s) for s in strides]
        self.up_c, self.cat_c, self.out_c = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for i in range(L - 2, -1, -1):  # decoder level i receives level i+1
            self.up_c.append(ConvINAct(feats[i + 1], feats[i], kernels[i]))
            self.cat_c.append(ConvINAct(2 * feats[i], feats[i], kernels[i]))
            self.out_c.append(ConvINAct(feats[i], feats[i], (1, 1, 1)))
        self.head = nn.Conv3d(feats[0], int(out_channels), 1)

    def forward(self, xs: Sequence[torch.Tensor]) -> torch.Tensor:
        L = len(xs)
        d = xs[-1]
        for j, i in enumerate(range(L - 2, -1, -1)):
            d = F.interpolate(d, size=xs[i].shape[2:], mode="trilinear", align_corners=False)
            d = self.up_c[j](d)
            d = self.out_c[j](self.cat_c[j](torch.cat([xs[i], d], 1)))
        return self.head(d)


def up_to(t: torch.Tensor, size: Sequence[int]) -> torch.Tensor:
    if tuple(t.shape[2:]) == tuple(size):
        return t
    return F.interpolate(t, size=tuple(int(s) for s in size), mode="trilinear", align_corners=False)


# ------------------------------------------------------------------------------------------------------------- loss
def _register_loss() -> None:
    from ...losses import register_loss
    from ...losses_generic import _masks, dice_ce_loss, dice_ce_term

    @register_loss("dice_ce_mmfusion")
    def dice_ce_mmfusion(out: Dict[str, Any], batch: List[Dict[str, Any]], cfg: Dict[str, Any]
                         ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """``dice_ce`` on ``ref_logits`` (+ the papers' regularisers when the model returns them, training only)."""
        p = ((cfg.get("loss") or {}).get("params") or {})
        wd, wc, smooth = float(p.get("dice_weight", 1.0)), float(p.get("ce_weight", 1.0)), float(p.get("smooth", 1e-5))
        ws, wds = float(p.get("sep_weight", 1.0)), float(p.get("ds_weight", 1.0))
        total, parts = dice_ce_loss(out, batch, cfg)
        masks = _masks(batch, "ref")
        sep, valid = out.get("mm_sep_logits"), out.get("mm_sep_valid")
        if sep is not None and ws > 0:
            acc = total.new_zeros(())
            for k, lg in enumerate(sep):
                mk = [m if (m is not None and bool(valid[b, k])) else None for b, m in enumerate(masks)]
                d, c = dice_ce_term(lg, mk, smooth)
                if d is not None:
                    acc = acc + wd * d + wc * c
                    parts[f"sep{k}_dice"] = float(d.detach())
            total = total + ws * acc
            parts["sep_loss"] = float(acc.detach())
        ds = out.get("mm_ds_logits")
        if ds is not None and wds > 0:
            acc = total.new_zeros(())
            for lg in ds:
                d, c = dice_ce_term(lg, masks, smooth)
                if d is not None:
                    acc = acc + wd * d + wc * c
            total = total + wds * acc
            parts["ds_loss"] = float(acc.detach())
        parts["loss"] = float(total.detach())
        return total, parts


_register_loss()
