"""InternVideo-Next ViT (plain-torch port) for ``ivnext_seg``.

Licence / provenance
--------------------
Ported from ``modeling_internvideo_next.py`` of the Hugging Face repository
``revliter/internvideo_next_large_p14_res224_f16`` (revision b14495944fe821fbc2fbdd7f01404508ba0d5a6f, licence: MIT, as
declared in the model card) which is itself the ``InternVideo2``-style backbone of the official repository
``OpenGVLab/InternVideo`` (folder ``InternVideo-Next/models/InternVideo_next.py``, Apache-2.0, Copyright (c) OpenGVLab).
InternVideo-Next: Wang et al., "InternVideo-Next: Towards General Video Foundation Models without Video-Text
Supervision", arXiv:2512.01342.

    MIT License -- Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
    associated documentation files (the "Software"), to deal in the Software without restriction, including without
    limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the
    Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
    The above copyright notice and this permission notice shall be included in all copies or substantial portions of
    the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
    LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
    SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
    CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
    THE SOFTWARE.

What changed versus the reference (numerically equivalent apart from kernel rounding; verified against the reference):
- no ``transformers`` (``PreTrainedModel``/config are replaced by :func:`build_internvideo_next`, which reads the
  ``model_config`` block of ``config.json``), no ``flash_attn``, no ``timm``/``einops``;
- ``flash_attn``'s fused ``DropoutAddRMSNorm(prenorm=True)`` residual stream ``(x, residual)`` is written as the
  equivalent standard pre-norm residual ``h = h + ls(f(norm(h)))`` (the reference's hidden state after a block is
  ``x + residual``, which is exactly ``h``); ``FlashAttention`` -> ``F.scaled_dot_product_attention``; ``FusedMLP`` ->
  ``fc1 -> GELU(tanh approximation, flash_attn's default 'gelu_approx') -> fc2`` (``mlp_act='gelu'`` gives the
  reference's unfused ``nn.GELU`` path);
- the position-embedding interpolation (other T or token grid than 16 x 16 x 16) is device-agnostic and supports a
  non-square grid (the reference moves tensors through ``.cpu()``/``.cuda()`` and assumes a square grid);
- weights are loaded with ``strict=True`` from ``model.safetensors`` (prefix ``model.`` stripped), including the unused
  attention-pooling ``clip_projector`` so that the load is exact.
Parameter / state-dict names are identical to the reference (``model.`` prefix removed).
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.environ.get("ACORN_REPO", os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir] * 4)))
PRETRAINED_DIR = os.path.join(_REPO_ROOT, "pretrained", "internvideo_next")
DEFAULT_CKPT = os.path.join(PRETRAINED_DIR, "model.safetensors")
DEFAULT_CONFIG = os.path.join(PRETRAINED_DIR, "config.json")
CHECKPOINT_SHA256 = "538d64384706e96b7b01844bd9debc8fe8f9e3c86ee0162d8d0cb51c28fea51d"
PATCH_SIZE = 14
CLS_TOKENS = 4


# ------------------------------------------------------------------------------------------------ sin-cos init (tiny)
def _1d_sincos(embed_dim: int, pos: torch.Tensor) -> torch.Tensor:
    omega = torch.arange(embed_dim // 2, dtype=torch.float64) / (embed_dim / 2.0)
    omega = 1.0 / 10000 ** omega
    out = pos.reshape(-1).double()[:, None] * omega[None]
    return torch.cat([torch.sin(out), torch.cos(out)], 1)


def sincos_3d(embed_dim: int, grid: int, t: int, cls_tokens: int) -> torch.Tensor:
    """3-D sin-cos table [cls_tokens + t*grid*grid, D] in the reference layout (spatial 3/4 of D, temporal 1/4)."""
    ds, dt = embed_dim // 4 * 3, embed_dim // 4
    gh, gw = torch.meshgrid(torch.arange(grid, dtype=torch.float64), torch.arange(grid, dtype=torch.float64),
                            indexing="xy")
    sp = torch.cat([_1d_sincos(ds // 2, gh), _1d_sincos(ds // 2, gw)], 1)  # [grid*grid, ds]
    tp = _1d_sincos(dt, torch.arange(t, dtype=torch.float64))  # [t, dt]
    pe = torch.cat([tp[:, None, :].expand(t, grid * grid, dt), sp[None].expand(t, grid * grid, ds)], -1)
    pe = pe.reshape(-1, embed_dim)
    return torch.cat([torch.zeros(cls_tokens, embed_dim, dtype=torch.float64), pe], 0).float()


# ------------------------------------------------------------------------------------------------ layers
class RMSNorm(nn.Module):
    """RMSNorm (statistics and scaling in fp32, result in the input dtype -- as flash_attn's fused kernel)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return (h * self.weight.float()).to(dt)


class LayerScale(nn.Module):
    """``x * lr_scale`` in fp32 (reference ``force_fp32=True``, autocast disabled), result in the input dtype."""

    def __init__(self, dim: int, init_values: float = 1e-5) -> None:
        super().__init__()
        self.lr_scale = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() * self.lr_scale.float()).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int, qkv_bias: bool = False, qk_normalization: bool = True) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.qk_normalization = qk_normalization
        self.q_norm = RMSNorm(dim) if qk_normalization else nn.Identity()
        self.k_norm = RMSNorm(dim) if qk_normalization else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        H = self.num_heads
        qkv = self.qkv(x).reshape(B, N, 3, C)
        q, k, v = qkv.unbind(2)  # [B, N, C] each (heads flattened: q/k norm over the full dim, as the reference)
        q, k = self.q_norm(q), self.k_norm(k)
        dt = v.dtype
        q, k = q.to(dt), k.to(dt)
        q, k, v = (t.reshape(B, N, H, C // H).transpose(1, 2) for t in (q, k, v))
        o = F.scaled_dot_product_attention(q, k, v)  # scale head_dim ** -0.5 (reference)
        return self.proj(o.transpose(1, 2).reshape(B, N, C))


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int, act: str = "gelu_tanh") -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        if act not in ("gelu_tanh", "gelu"):
            raise ValueError(f"mlp act must be gelu_tanh|gelu, got {act}")
        self.approx = "tanh" if act == "gelu_tanh" else "none"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate=self.approx))


class Block(nn.Module):
    """Pre-norm block ``h = h + ls1(attn(norm1(h))); h = h + ls2(mlp(norm2(h)))`` (== the reference's fused
    prenorm residual stream ``x + residual``)."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float, init_values: float, qk_normalization: bool,
                 mlp_act: str) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = Attention(dim, num_heads, qkv_bias=False, qk_normalization=qk_normalization)
        self.ls1 = LayerScale(dim, init_values)
        self.norm2 = RMSNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), mlp_act)
        self.ls2 = LayerScale(dim, init_values)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):
    """Per-patch pixel RMSNorm (``norm_before``, feature order (t2, hp, wp, c)) -> Conv3d -> RMSNorm; [B, T', L, D]."""

    def __init__(self, patch_size: int, in_chans: int, embed_dim: int, tubelet_size: int = 1) -> None:
        super().__init__()
        self.patch_size = (patch_size, patch_size)
        self.tubelet_size = tubelet_size
        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=(tubelet_size, patch_size, patch_size),
                              stride=(tubelet_size, patch_size, patch_size))
        self.norm = RMSNorm(embed_dim)
        self.norm_before = RMSNorm(tubelet_size * patch_size * patch_size * in_chans)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T, H, W = x.shape
        t2, hp, wp = self.tubelet_size, self.patch_size[0], self.patch_size[1]
        t1, ht, wt = T // t2, H // hp, W // wp
        y = x.permute(0, 2, 3, 4, 1)  # b t h w c
        # "b (t1 t2) (ht hp) (wt wp) c -> b (t1 ht wt) (t2 hp wp c)"
        y = y.reshape(B, t1, t2, ht, hp, wt, wp, C).permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(B, t1 * ht * wt, -1)
        y = self.norm_before(y)
        y = y.reshape(B, t1, ht, wt, t2, hp, wp, C).permute(0, 1, 4, 2, 5, 3, 6, 7).reshape(B, T, H, W, C)
        y = self.proj(y.permute(0, 4, 1, 2, 3))  # [B, D, T', ht, wt]
        y = y.flatten(3).permute(0, 2, 3, 1)  # [B, T', L, D]
        return self.norm(y)


class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, out_dim: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.q_bias = nn.Parameter(torch.zeros(dim))
        self.k_bias = nn.Parameter(torch.zeros(dim))
        self.v_bias = nn.Parameter(torch.zeros(dim))
        self.proj = nn.Linear(dim, out_dim)

    def forward(self, x: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        H = self.num_heads
        q = F.linear(x, self.q.weight, self.q_bias).reshape(B, N, H, -1).transpose(1, 2)
        kk = F.linear(k, self.k.weight, self.k_bias).reshape(B, k.shape[1], H, -1).transpose(1, 2)
        vv = F.linear(v, self.v.weight, self.v_bias).reshape(B, v.shape[1], H, -1).transpose(1, 2)
        attn = ((q * self.scale) @ kk.transpose(-2, -1)).softmax(-1)
        return self.proj((attn @ vv).transpose(1, 2).reshape(B, N, -1))


class AttentionPoolingBlock(nn.Module):
    """``clip_projector`` (attention pooling to the 768-d CLIP space); unused here, kept for an exact strict load."""

    def __init__(self, dim: int, num_heads: int, out_dim: int) -> None:
        super().__init__()
        self.norm1_q = nn.LayerNorm(dim, eps=1e-5)
        self.norm1_k = nn.LayerNorm(dim, eps=1e-5)
        self.norm1_v = nn.LayerNorm(dim, eps=1e-5)
        self.cross_attn = CrossAttention(dim, num_heads, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xq = self.norm1_q(x.mean(1, keepdim=True))
        return self.cross_attn(xq, k=self.norm1_k(x), v=self.norm1_v(x)).squeeze(1)


# ------------------------------------------------------------------------------------------------ backbone
class InternVideoNextBackbone(nn.Module):
    """The ViT of InternVideo-Next (tubelet 1: one temporal token per frame; ``cls_token_num`` = 4 extra tokens).

    ``forward(x [B,3,T,H,W])`` -> ``[B, T*(H/14)*(W/14), D]`` (cls tokens removed; = the reference ``extract_features``;
    tokens are (T, H', W') row-major) or, with ``projected=True``, the pooled ``[B, clip_embed_dim]``.
    """

    def __init__(self, in_chans: int = 3, patch_size: int = 14, img_size: int = 224, embed_dim: int = 1024,
                 depth: int = 24, num_heads: int = 16, mlp_ratio: float = 4.0, init_values: float = 1e-5,
                 qk_normalization: bool = True, attn_pool_num_heads: int = 16, clip_embed_dim: int = 768,
                 num_frames: int = 16, tubelet_size: int = 1, cls_token_num: int = CLS_TOKENS,
                 mlp_act: str = "gelu_tanh", sincos_init: bool = True) -> None:
        super().__init__()
        self.num_frames, self.tubelet_size = int(num_frames), int(tubelet_size)
        self.patch = int(patch_size)
        self.grid = int(img_size) // int(patch_size)
        self.embed_dim, self.cls_token_num = int(embed_dim), int(cls_token_num)
        self.patch_embed = PatchEmbed(patch_size, in_chans, embed_dim, tubelet_size)
        self.cls_token = nn.Parameter(torch.zeros(1, cls_token_num, embed_dim))
        t_tok = self.num_frames // self.tubelet_size
        self.pos_embed = nn.Parameter(torch.zeros(1, t_tok * self.grid * self.grid + cls_token_num, embed_dim))
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads, mlp_ratio, init_values, qk_normalization, mlp_act)
                                     for _ in range(depth)])
        self.clip_projector = AttentionPoolingBlock(embed_dim, attn_pool_num_heads, clip_embed_dim)
        if sincos_init and self.pos_embed.device.type != "meta":
            with torch.no_grad():
                self.pos_embed.copy_(sincos_3d(embed_dim, self.grid, t_tok, cls_token_num)[None])

    @property
    def dtype(self) -> torch.dtype:
        return self.patch_embed.proj.weight.dtype

    def pos_embed_for(self, t: int, h: int, w: int) -> torch.Tensor:
        """Position embedding for a (t, h, w) token grid: the stored one, else interpolated like the reference
        ``expand_pos_embed`` (temporal: linear; spatial: bicubic; align_corners False) -- generalised to h != w."""
        pe = self.pos_embed
        t0, g = self.num_frames // self.tubelet_size, self.grid
        if (t, h, w) == (t0, g, g):
            return pe
        D, nc = pe.shape[-1], self.cls_token_num
        extra, tok = pe[:, :nc], pe[:, nc:].float()
        tok = tok.reshape(t0, g, g, D)
        if t != t0:
            y = tok.permute(1, 2, 3, 0).reshape(g * g, D, t0)
            y = F.interpolate(y, size=t, mode="linear", align_corners=False)
            tok = y.reshape(g, g, D, t).permute(3, 0, 1, 2)
        if (h, w) != (g, g):
            y = tok.permute(0, 3, 1, 2)  # [t, D, g, g]
            y = F.interpolate(y, size=(h, w), mode="bicubic", align_corners=False)
            tok = y.permute(0, 2, 3, 1)
        return torch.cat([extra, tok.reshape(1, -1, D).to(pe.dtype)], 1)

    def forward(self, x: torch.Tensor, projected: bool = False) -> torch.Tensor:
        B, C, T, H, W = x.shape
        if T % self.tubelet_size or H % self.patch or W % self.patch:
            raise ValueError(f"clip {tuple(x.shape)}: need T % {self.tubelet_size} == 0 and H, W % {self.patch} == 0")
        x = self.patch_embed(x.to(self.dtype))
        B, Tt, L, D = x.shape
        x = x.reshape(B, Tt * L, D)
        x = torch.cat([self.cls_token.expand(B, -1, -1).to(x.dtype), x], 1)
        x = x + self.pos_embed_for(Tt, H // self.patch, W // self.patch).to(x.dtype)
        for blk in self.blocks:
            x = blk(x)
        if projected:
            return self.clip_projector(x)
        return x[:, self.cls_token_num:, :]


# ------------------------------------------------------------------------------------------------ construction
def _dtype(d: Any) -> torch.dtype:
    if isinstance(d, torch.dtype):
        return d
    return {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16, "fp16": torch.float16, "float16": torch.float16,
            "fp32": torch.float32, "float32": torch.float32}[str(d)]


def read_model_config(config: str = DEFAULT_CONFIG) -> Dict[str, Any]:
    with open(config) as f:
        cfg = json.load(f)
    mc = dict(cfg.get("model_config", cfg))
    allowed = {"in_chans", "patch_size", "img_size", "embed_dim", "depth", "num_heads", "mlp_ratio", "init_values",
               "qk_normalization", "attn_pool_num_heads", "clip_embed_dim", "num_frames", "tubelet_size",
               "cls_token_num"}
    bad = sorted(set(mc) - allowed)
    if bad:
        raise ValueError(f"{config}: unsupported model_config keys {bad}")
    return mc


def build_internvideo_next(checkpoint: Optional[str] = DEFAULT_CKPT, config: str = DEFAULT_CONFIG,
                           dtype: Any = torch.bfloat16, freeze: bool = True, mlp_act: str = "gelu_tanh",
                           tiny: Optional[Dict[str, Any]] = None) -> Tuple[InternVideoNextBackbone, Dict[str, Any]]:
    """Build the backbone and load ``checkpoint`` (safetensors) with ``strict=True``.

    ``tiny`` ({embed_dim, depth, num_heads, num_frames, img_size}) builds a small randomly initialised backbone of the
    same class for CPU tests (no checkpoint). Frozen: ``requires_grad_(False)``, eval mode, cast to ``dtype``.
    """
    report: Dict[str, Any] = {}
    if tiny is not None:
        kw = dict(embed_dim=32, depth=4, num_heads=2, num_frames=16, img_size=224, attn_pool_num_heads=2,
                  clip_embed_dim=16)
        kw.update({k: v for k, v in tiny.items()})
        enc = InternVideoNextBackbone(mlp_act=mlp_act, **kw)
        with torch.no_grad():  # LayerScale 1e-5 would make the tiny random blocks a near-identity
            for n, p in enc.named_parameters():
                if n.endswith("lr_scale"):
                    p.fill_(0.5)
        ckpt = None
        mc = kw
    else:
        mc = read_model_config(config)
        from safetensors.torch import load_file
        sd = load_file(checkpoint)
        sd = {(k[len("model."):] if k.startswith("model.") else k): v for k, v in sd.items()}
        with torch.device("meta"):
            enc = InternVideoNextBackbone(mlp_act=mlp_act, sincos_init=False, **mc)
        res = enc.load_state_dict(sd, strict=True, assign=True)  # raises on any missing/unexpected key
        report = dict(missing_keys=list(res.missing_keys), unexpected_keys=list(res.unexpected_keys),
                      n_tensors=len(sd), stored_dtype=str(next(iter(sd.values())).dtype))
        del sd
        ckpt = checkpoint
    dt = _dtype(dtype)
    enc.to(dt)
    if freeze:
        enc.requires_grad_(False)
        enc.eval()
    meta = dict(backbone=("tiny" if tiny is not None else "internvideo_next_large_p14_res224_f16"),
                embed_dim=int(enc.embed_dim), depth=len(enc.blocks), num_frames=int(enc.num_frames),
                img_size=int(enc.grid * enc.patch), patch_size=int(enc.patch), tubelet_size=int(enc.tubelet_size),
                n_params=int(sum(p.numel() for p in enc.parameters())), checkpoint=ckpt, dtype=str(dt),
                mlp_act=mlp_act, **report)
    return enc, meta


def tokens_to_map(tokens: torch.Tensor, t: int, h: int, w: int) -> torch.Tensor:
    """``[B, t*h*w, D]`` (row-major (T, H', W')) -> ``[B, D, t, h, w]``."""
    B, N, D = tokens.shape
    if N != t * h * w:
        raise ValueError(f"token count {N} != t*h*w = {t}*{h}*{w}")
    return tokens.transpose(1, 2).reshape(B, D, t, h, w)


def intermediate_tokens(encoder: InternVideoNextBackbone, clip: torch.Tensor, layers: Sequence[int]
                        ) -> List[torch.Tensor]:
    """Outputs of ``encoder.blocks[i]`` for ``i in layers`` (forward hooks), cls tokens removed: ``[B, N, D]`` each.
    The forward stops after the deepest requested block."""
    layers = [int(i) for i in layers]
    depth = len(encoder.blocks)
    if not layers or min(layers) < 0 or max(layers) >= depth:
        raise ValueError(f"layers {layers} out of range for depth {depth}")
    got: Dict[int, torch.Tensor] = {}
    nc = encoder.cls_token_num

    class _Stop(Exception):
        pass

    last = max(layers)
    handles = []
    for i in sorted(set(layers)):
        def _hook(mod: nn.Module, inp: Any, out: torch.Tensor, i: int = i) -> None:
            got[i] = out[:, nc:, :]
            if i == last and last < depth - 1:
                raise _Stop()
        handles.append(encoder.blocks[i].register_forward_hook(_hook))
    try:
        encoder(clip)
    except _Stop:
        pass
    finally:
        for h in handles:
            h.remove()
    return [got[i] for i in layers]
