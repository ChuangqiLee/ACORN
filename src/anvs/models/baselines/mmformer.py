"""``mmformer``: mmFormer (Zhang et al., MICCAI 2022, "mmFormer: Multimodal Medical Transformer for Incomplete
Multimodal Learning of Brain Tumor Segmentation"), adapted to anisotropic multi-family input.

Credit: the structure follows the authors' published code (``mmformer.py`` of the mmFormer repository, itself built on
the RFNet code base); this file is a re-implementation in this package's building blocks.


* Hybrid modality-specific encoders: per modality a convolutional encoder (5 levels, ``c1 + c3(c2(c1))`` blocks), then
  an intra-modal transformer on the bottleneck: 1x1 conv to the token width D, learned positional embedding, a
  pre-norm transformer (multi-head self-attention + MLP) of depth ``depth``.
* Modality masking (``MaskModal``): the features of the modalities outside the mask (missing at inference, randomly
  dropped in training) are set to zero in every skip stack and in the bottleneck token maps.
* Inter-modal transformer: the tokens of all modalities (each with its own positional embedding) are concatenated and
  processed jointly (self-attention across modalities), reshaped back to K token maps and projected by a 1x1 conv to
  K x C_L channels.
* Convolutional fusion decoder: at each level a fusion block (1x1 -> k -> 1x1 conv) on the masked modality stack,
  U-Net decoding with trilinear up-sampling, deep-supervision heads at the four lower levels.
* Auxiliary regulariser: a shared convolutional decoder on each modality's own encoder features (training only).
* Training: uniform random subsets of the available modalities; loss = fuse + sum_k sep_k + sum_l deep-supervision_l
  (each the engine's soft Dice + BCE), registered as ``dice_ce_mmfusion``.

Adaptations: anisotropic kernels/strides ((1,3,3) and (1,2,2) in the first two levels; bottleneck stride (4,16,16)
instead of 16^3), widths 16-32-64-128-128 (paper 8-16-32-64-128: base width as in the RFNet port, bottleneck width 128
as in the paper), D = 512, MLP 4096, 8 heads, depth 1 (paper values); positional embeddings defined on the token grid of
the training patch (24x224x224 -> 6x14x14) and resampled trilinearly for other input sizes (as for the anisotropic UNETR
of :mod:`.monai_nets`); the inter-modal output is reshaped per modality (the authors' ``view`` interleaves tokens of
different positions); flash attention (``scaled_dot_product_attention``); binary output (one sigmoid logit).

K-family: ``in_channels`` = K modality encoders / intra transformers / positional
embeddings (K x N tokens in the inter-modal transformer), ``out_channels`` = R region sigmoids of the fused head, the
deep-supervision heads and the separate decoder; ``pos_grid`` = patch / stride product (7 x 7 x 7 for 112^3). The
defaults (2, 1) build the two-family modules in the same order.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..registry import register_model
from ._common import TensorSegWrapper, as_triple, check_params, stride_product
from .mmfusion_common import K_MOD, ConvINAct, ResEncoder, SepDecoder, fusion_mask, up_to

_KEYS = ("in_channels", "features", "kernels", "strides", "token_dim", "mlp_dim", "heads", "depth", "dropout",
         "pos_grid", "pad_mode", "out_channels")


class MSA(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        return self.drop(self.proj(o.transpose(1, 2).reshape(B, N, D)))


class Transformer(nn.Module):
    """mmFormer ``Transformer``: per layer x = x + pos; x = x + MSA(LN(x)); x = x + FFN(LN(x))."""

    def __init__(self, dim: int, depth: int, heads: int, mlp: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                nn.LayerNorm(dim), MSA(dim, heads, dropout), nn.LayerNorm(dim),
                nn.Sequential(nn.Linear(dim, mlp), nn.GELU(), nn.Dropout(dropout), nn.Linear(mlp, dim), nn.Dropout(dropout))]))

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        for n1, att, n2, ffn in self.layers:
            x = x + pos
            x = x + att(n1(x))
            x = x + ffn(n2(x))
        return x


class MMFormer(nn.Module):
    def __init__(self, feats: Sequence[int], kernels: Sequence[Sequence[int]], strides: Sequence[Sequence[int]],
                 dim: int = 512, mlp: int = 4096, heads: int = 8, depth: int = 1, dropout: float = 0.1,
                 pos_grid: Sequence[int] = (6, 14, 14), k_mod: int = K_MOD, out_channels: int = 1) -> None:
        super().__init__()
        L = len(feats)
        self.L, self.dim, self.pos_grid = L, dim, tuple(int(v) for v in pos_grid)
        self.k = int(k_mod)
        R = int(out_channels)
        cL = feats[-1]
        self.enc = nn.ModuleList([ResEncoder(feats, kernels, strides) for _ in range(self.k)])
        self.encode_conv = nn.ModuleList([nn.Conv3d(cL, dim, 1) for _ in range(self.k)])
        n_tok = self.pos_grid[0] * self.pos_grid[1] * self.pos_grid[2]
        self.pos = nn.ParameterList([nn.Parameter(torch.zeros(1, n_tok, dim)) for _ in range(self.k)])
        for p in self.pos:
            nn.init.trunc_normal_(p, std=0.02)
        self.intra = nn.ModuleList([Transformer(dim, depth, heads, mlp, dropout) for _ in range(self.k)])
        self.inter = Transformer(dim, depth, heads, mlp, dropout)
        self.inter_decode = nn.Conv3d(self.k * dim, self.k * cL, 1)
        self.dec_sep = SepDecoder(feats, kernels, strides, R)
        # fusion decoder (Decoder_fuse): fusion_postnorm blocks + U-Net decoding + deep-supervision heads
        self.fuse = nn.ModuleList([nn.Sequential(ConvINAct(self.k * feats[i], feats[i], (1, 1, 1)),
                                                 ConvINAct(feats[i], feats[i], kernels[i]),
                                                 ConvINAct(feats[i], feats[i], (1, 1, 1))) for i in range(L)])
        self.up_c, self.cat_c, self.out_c, self.ds = nn.ModuleList(), nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for i in range(L - 2, -1, -1):
            self.ds.append(nn.Conv3d(feats[i + 1], R, 1))  # seg_d{l}: head on the level above before up-sampling
            self.up_c.append(ConvINAct(feats[i + 1], feats[i], kernels[i]))
            self.cat_c.append(ConvINAct(2 * feats[i], feats[i], kernels[i]))
            self.out_c.append(ConvINAct(feats[i], feats[i], (1, 1, 1)))
        self.head = nn.Conv3d(feats[0], R, 1)

    def _pos(self, k: int, grid: Sequence[int]) -> torch.Tensor:
        p = self.pos[k]
        if tuple(grid) == self.pos_grid:
            return p
        g = p.transpose(1, 2).reshape(1, self.dim, *self.pos_grid)
        g = F.interpolate(g.float(), size=tuple(int(v) for v in grid), mode="trilinear", align_corners=False)
        return g.flatten(2).transpose(1, 2).to(p.dtype)

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        avail, m = fusion_mask(x, self.training)
        B = x.shape[0]
        fk = [self.enc[k](x[:, k:k + 1]) for k in range(self.k)]
        grid = tuple(fk[0][-1].shape[2:])
        N = grid[0] * grid[1] * grid[2]
        mw = m.to(fk[0][0].dtype)
        # intra-modal transformers on each modality's bottleneck
        intra = []
        for k in range(self.k):
            t = self.encode_conv[k](fk[k][-1]).flatten(2).transpose(1, 2)  # [B,N,D]
            intra.append(self.intra[k](t, self._pos(k, grid)))
        # MaskModal: zero the features of masked modalities (skip stacks and bottleneck tokens)
        stacks = [torch.cat([fk[k][l] * mw[:, k].view(B, 1, 1, 1, 1) for k in range(self.k)], 1) for l in range(self.L - 1)]
        tok = torch.cat([intra[k] * mw[:, k].view(B, 1, 1).to(intra[k].dtype) for k in range(self.k)], 1)  # [B,K*N,D]
        pos = torch.cat([self._pos(k, grid) for k in range(self.k)], 1)
        inter = self.inter(tok, pos)  # self-attention across the tokens of all modalities
        inter = inter.view(B, self.k, N, self.dim).permute(0, 1, 3, 2).reshape(B, self.k * self.dim, *grid)
        x5 = self.inter_decode(inter)
        d = self.fuse[-1](x5)
        ds_logits: List[torch.Tensor] = []
        for j, i in enumerate(range(self.L - 2, -1, -1)):
            ds_logits.append(self.ds[j](d))
            d = self.up_c[j](F.interpolate(d, size=stacks[i].shape[2:], mode="trilinear", align_corners=False))
            r = self.fuse[i](stacks[i])
            d = self.out_c[j](self.cat_c[j](torch.cat([r, d], 1)))
        out: Dict[str, Any] = {"logits": self.head(d)}
        if self.training:
            full = x.shape[2:]
            out["mm_sep_logits"] = [self.dec_sep(fk[k]) for k in range(self.k)]
            out["mm_sep_valid"] = avail
            out["mm_ds_logits"] = [up_to(t.float(), full) for t in ds_logits]
        return out


@register_model("mmformer")
def build_mmformer(params: Dict[str, Any]) -> nn.Module:
    """params: in_channels=2, features=[16,32,64,128,128], kernels, strides, token_dim=512, mlp_dim=4096,
    heads=8, depth=1, dropout=0.1, pos_grid=[6,14,14] (token grid of the 24x224x224 training patch)."""
    check_params(params, _KEYS, "mmformer")
    k = int(params.get("in_channels", 2))
    if k < 2:
        raise ValueError("mmformer needs in_channels >= 2 modality channels (e.g. [T1 family, T2 family])")
    feats = list(params.get("features", [16, 32, 64, 128, 128]))
    kernels = params.get("kernels", [[1, 3, 3], [1, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3]])
    strides = params.get("strides", [[1, 2, 2], [1, 2, 2], [2, 2, 2], [2, 2, 2]])
    net = MMFormer(feats, kernels, strides, int(params.get("token_dim", 512)), int(params.get("mlp_dim", 4096)),
                   int(params.get("heads", 8)), int(params.get("depth", 1)), float(params.get("dropout", 0.1)),
                   params.get("pos_grid", [6, 14, 14]), k_mod=k, out_channels=int(params.get("out_channels", 1)))
    return TensorSegWrapper(net, k, stride_product(strides), "mmformer",
                            spec={"paper": "Zhang et al. MICCAI 2022", "features": feats, "kernels": kernels,
                                  "strides": strides, "token_dim": int(params.get("token_dim", 512)),
                                  "mlp_dim": int(params.get("mlp_dim", 4096)), "heads": int(params.get("heads", 8)),
                                  "depth": int(params.get("depth", 1))},
                            pad_mode=params.get("pad_mode", "replicate"))
