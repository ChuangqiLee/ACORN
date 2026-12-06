"""``rfnet``: RFNet, Region-aware Fusion Network (Ding, Yu & Yang, ICCV 2021), adapted to anisotropic multi-family
input.

Credit: structure and fusion follow the authors' published code (``models.py`` of the RFNet repository); this file is a
re-implementation in this package's building blocks.


* Modality-specific encoders (one per family, not shared): per level ``c1`` (stride-2 conv below level 0), then
  ``x = c1 + c3(c2(c1))``, conv-IN-LeakyReLU(0.2).
* Fusion decoder with a Region-aware Fusion Module (RFM) at every level:
  - Probabilistic Region Map generator (PRM): from the masked modality stack (missing modalities' features set to zero,
    ``y[mask] = x[mask]``), an embedding (1x1 -> k -> 1x1 conv) and a 1x1 head with a softmax over the regions; below
    the bottleneck the PRM also takes the up-sampled decoder feature (``prm_generator`` vs ``prm_generator_laststage``).
  - Region-aware modality fusion: every modality feature is split into regions by the (detached) region map; per region
    a modality-attention weight is computed from the region-averaged features and the region size (two 1x1 convs,
    sigmoid), and the weighted sum over modalities gives the region feature; the region features are fused
    (1x1 -> k -> 1x1 conv) and concatenated with a short-cut branch on the masked stack.
  - Decoder: trilinear up-sampling, conv, concat with the RFM output, conv, 1x1 conv; 1x1 head.
* Shared separate decoder (``Decoder_sep``) on each modality's own encoder features: the segmentation-based
  regulariser of the paper (training only).
* Regions: the binary task has two regions (background, tumour) in place of BraTS' four (BG, NCR/NET, ED, ET).
* Training: uniform random subsets of the available modalities; loss = fuse + sum_k sep_k + sum_l PRM_l (each the
  engine's soft Dice + BCE; the PRM maps are supervised through their tumour-region logit, the 2-class softmax
  equivalent), registered as ``dice_ce_mmfusion``.

Adaptations: 5 levels with anisotropic kernels/strides ((1,3,3) kernels and (1,2,2) strides in the first two levels, as
in ``unet3d_aniso``) in place of 4 isotropic levels; widths 16-256; zero conv padding; binary output (one sigmoid
logit).

K-family: ``in_channels`` = K modality encoders, ``out_channels`` = R region
sigmoids of the fused head and the separate decoder, ``prm_target: class_map`` = PRM over the dataset's classes
(``num_regions`` = class count incl. background), returned as raw logits ``mm_prm_logits`` for the class-map loss of
``dice_ce_mmfusion_k``. Defaults (2, 1, 'binary') build the two-family binary modules exactly.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..registry import register_model
from ._common import TensorSegWrapper, as_triple, check_params, stride_product
from .mmfusion_common import K_MOD, ConvINAct, ResEncoder, SepDecoder, fusion_mask, up_to

_KEYS = ("in_channels", "features", "kernels", "strides", "num_regions", "attn_hidden", "pad_mode", "out_channels",
         "prm_target")
PRM_TARGETS = ("binary", "class_map")


def _masked(xs: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """``y[mask] = x[mask]`` (others zero) on a stack ``[B,K,C,...]``."""
    return xs * m.to(xs.dtype).view(m.shape[0], m.shape[1], *([1] * (xs.ndim - 2)))


class PRMGenerator(nn.Module):
    def __init__(self, c: int, k: Sequence[int], n_reg: int, last: bool, k_mod: int = K_MOD) -> None:
        super().__init__()
        self.last = last
        q = max(c // 4, 1)
        self.embedding = nn.Sequential(ConvINAct(int(k_mod) * c, q, (1, 1, 1)), ConvINAct(q, q, k),
                                       ConvINAct(q, c, (1, 1, 1)))
        self.prm = nn.Sequential(ConvINAct(c if last else 2 * c, 16, (1, 1, 1)), nn.Conv3d(16, n_reg, 1))

    def forward(self, xs: torch.Tensor, m: torch.Tensor, dec: torch.Tensor = None) -> torch.Tensor:
        B, K, C = xs.shape[:3]
        y = _masked(xs, m).reshape(B, K * C, *xs.shape[3:])
        e = self.embedding(y)
        return self.prm(e if self.last else torch.cat([dec, e], 1))  # region logits (softmax over dim 1)


class ModalFusion(nn.Module):
    """Region-specific modality attention (``modal_fusion``)."""

    def __init__(self, c: int, hidden: int, k_mod: int = K_MOD) -> None:
        super().__init__()
        self.weight = nn.Sequential(nn.Conv3d(int(k_mod) * c + 1, hidden, 1), nn.LeakyReLU(0.2, inplace=True),
                                    nn.Conv3d(hidden, int(k_mod), 1))

    def forward(self, x: torch.Tensor, prm: torch.Tensor) -> torch.Tensor:
        # x: [B,K,C,...] region features (already multiplied by the region map); prm: [B,1,...] region probability
        B, K, C = x.shape[:3]
        dims = tuple(range(3, x.ndim))
        prm_avg = prm.float().mean(dim=tuple(range(2, prm.ndim))) + 1e-7  # [B,1]
        feat_avg = x.float().mean(dim=dims) / prm_avg.view(B, 1, 1)  # [B,K,C]
        z = torch.cat([feat_avg.reshape(B, K * C), prm_avg.view(B, 1)], 1).view(B, K * C + 1, 1, 1, 1)
        w = torch.sigmoid(self.weight(z.to(x.dtype)).view(B, K)).view(B, K, 1, *([1] * (x.ndim - 3)))
        return (x * w.to(x.dtype)).sum(1)


class RFM(nn.Module):
    """Region-aware modal fusion module (``region_aware_modal_fusion``); output channels = c."""

    def __init__(self, c: int, k: Sequence[int], n_reg: int, hidden: int, k_mod: int = K_MOD) -> None:
        super().__init__()
        self.n_reg = n_reg
        self.modal_fusion = nn.ModuleList([ModalFusion(c, hidden, k_mod) for _ in range(n_reg)])
        h = max(c // 2, 1)
        self.region_fusion = nn.Sequential(ConvINAct(n_reg * c, c, (1, 1, 1)), ConvINAct(c, c, k), ConvINAct(c, h, (1, 1, 1)))
        self.short_cut = nn.Sequential(ConvINAct(int(k_mod) * c, c, (1, 1, 1)), ConvINAct(c, c, k),
                                       ConvINAct(c, c - h, (1, 1, 1)))

    def forward(self, xs: torch.Tensor, prm: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        B, K, C = xs.shape[:3]
        y = _masked(xs, m)
        prm = prm.to(y.dtype)
        regions = []
        for i in range(self.n_reg):
            p_i = prm[:, i:i + 1]  # [B,1,...]
            regions.append(self.modal_fusion[i](y * p_i.unsqueeze(1), p_i))  # [B,C,...]
        rf = torch.cat(regions, 1)
        return torch.cat([self.region_fusion(rf), self.short_cut(y.reshape(B, K * C, *xs.shape[3:]))], 1)


class RFNet(nn.Module):
    def __init__(self, feats: Sequence[int], kernels: Sequence[Sequence[int]], strides: Sequence[Sequence[int]],
                 n_reg: int = 2, hidden: int = 128, k_mod: int = K_MOD, out_channels: int = 1,
                 prm_target: str = "binary") -> None:
        super().__init__()
        if prm_target not in PRM_TARGETS:
            raise ValueError(f"rfnet prm_target must be one of {PRM_TARGETS}, got {prm_target!r}")
        L = len(feats)
        self.L, self.n_reg = L, n_reg
        self.k, self.prm_target = int(k_mod), prm_target
        self.enc = nn.ModuleList([ResEncoder(feats, kernels, strides) for _ in range(self.k)])
        self.dec_sep = SepDecoder(feats, kernels, strides, out_channels)
        self.rfm = nn.ModuleList([RFM(feats[i], kernels[i], n_reg, hidden, self.k) for i in range(L)])
        self.prm = nn.ModuleList([PRMGenerator(feats[i], kernels[i], n_reg, last=(i == L - 1), k_mod=self.k)
                                  for i in range(L)])
        self.up_c, self.cat_c, self.out_c = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for i in range(L - 2, -1, -1):
            self.up_c.append(ConvINAct(feats[i + 1], feats[i], kernels[i]))
            self.cat_c.append(ConvINAct(2 * feats[i], feats[i], kernels[i]))
            self.out_c.append(ConvINAct(feats[i], feats[i], (1, 1, 1)))
        self.head = nn.Conv3d(feats[0], int(out_channels), 1)

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        avail, m = fusion_mask(x, self.training)
        fk = [self.enc[k](x[:, k:k + 1]) for k in range(self.k)]  # every encoder runs; the mask acts in the fusion
        stacks = [torch.stack([fk[k][l] for k in range(self.k)], 1) for l in range(self.L)]
        prm_logits: List[torch.Tensor] = []
        lg = self.prm[-1](stacks[-1], m)
        prm_logits.append(lg)
        d = self.rfm[-1](stacks[-1], torch.softmax(lg.float(), 1).detach(), m)
        for j, i in enumerate(range(self.L - 2, -1, -1)):
            d = self.up_c[j](F.interpolate(d, size=stacks[i].shape[3:], mode="trilinear", align_corners=False))
            lg = self.prm[i](stacks[i], m, d)
            prm_logits.append(lg)
            r = self.rfm[i](stacks[i], torch.softmax(lg.float(), 1).detach(), m)
            d = self.out_c[j](self.cat_c[j](torch.cat([r, d], 1)))
        out: Dict[str, Any] = {"logits": self.head(d)}
        if self.training:
            full = x.shape[2:]
            out["mm_sep_logits"] = [self.dec_sep(fk[k]) for k in range(self.k)]
            out["mm_sep_valid"] = avail
            if self.prm_target == "class_map":  # K-family: raw class logits for the class-map PRM loss
                out["mm_prm_logits"] = [up_to(p.float(), full) for p in prm_logits]
                return out
            # PRM supervision: tumour-region logit (2-class softmax == sigmoid of the logit difference), all levels
            out["mm_ds_logits"] = [up_to((p[:, -1:] - p[:, :1]).float() if self.n_reg == 2 else p[:, 1:].float(), full)
                                   for p in prm_logits]
        return out


@register_model("rfnet")
def build_rfnet(params: Dict[str, Any]) -> nn.Module:
    """params: in_channels=2, features=[16,32,64,128,256], kernels, strides, num_regions=2, attn_hidden=128;
    K-family: in_channels = K (>= 2), out_channels = R, prm_target 'class_map' with num_regions = class count."""
    check_params(params, _KEYS, "rfnet")
    k = int(params.get("in_channels", 2))
    if k < 2:
        raise ValueError("rfnet needs in_channels >= 2 modality channels (e.g. [T1 family, T2 family])")
    prm_target = str(params.get("prm_target", "binary"))
    n_reg = int(params.get("num_regions", 2))
    if prm_target == "binary" and n_reg != 2:
        raise ValueError("rfnet: the binary task has 2 regions (background, tumour)")
    if prm_target == "class_map" and n_reg < 2:
        raise ValueError("rfnet prm_target class_map needs num_regions = the class count incl. background (>= 2)")
    feats = list(params.get("features", [16, 32, 64, 128, 256]))
    kernels = params.get("kernels", [[1, 3, 3], [1, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3]])
    strides = params.get("strides", [[1, 2, 2], [1, 2, 2], [2, 2, 2], [2, 2, 2]])
    net = RFNet(feats, kernels, strides, n_reg, int(params.get("attn_hidden", 128)), k_mod=k,
                out_channels=int(params.get("out_channels", 1)), prm_target=prm_target)
    return TensorSegWrapper(net, k, stride_product(strides), "rfnet",
                            spec={"paper": "Ding et al. ICCV 2021", "features": feats, "kernels": kernels,
                                  "strides": strides, "regions": ["background", "tumour"]},
                            pad_mode=params.get("pad_mode", "replicate"))
