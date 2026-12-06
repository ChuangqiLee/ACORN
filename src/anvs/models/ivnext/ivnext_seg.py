"""``ivnext_seg``: frozen InternVideo-Next ViT-L/14 dense video features + the ``vjepa_seg`` decoder.

The MRI slice stack is read as a 16-frame video (frame = slice; InternVideo-Next has tubelet 1, so one temporal token
per frame and no frame duplication). Forward of the inner network on ``x [B, C_in, Z, H, W]`` (``dual_resampled``:
[ref, aux on the ref grid], robust z-scored; padded by the wrapper to H, W % 16 == 0):

1. **Adapter** ``Conv3d(C_in -> 3, k=1)`` with the identity-like init (ref, ref, aux) of
   :mod:`anvs.models.vjepa.vjepa_seg` -- the same class.
2. **Clips**: Z is padded symmetrically (replicate) to at least ``clip_len`` (16) and cut into sliding windows of
   ``clip_len`` slices with stride ``clip_stride`` (8; the last window is aligned to the end so every slice is covered);
   in-plane the raw grid is fed **1:1** (no lift; a 224 crop is the native 224 input, 16 x 16 patches of 14 raw px),
   padded (replicate, high end) to a multiple of 14 when needed.
3. **Frozen encoder** (``backbone.build_internvideo_next``; no grad, eval mode, weights in ``encoder_dtype``, autocast in
   the same dtype on CUDA): the outputs of ``blocks[out_layers]`` (default [5, 11, 17, 23]) are captured by forward hooks
   (cls tokens removed) and, with ``feat_norm`` (default true), normalised per token by a parameter-free LayerNorm
   (the backbone has no final norm; its raw residual stream grows from ~29 to ~171 in mean token norm over depth).
4. **Overlap averaging**: per level, the per-window maps ``[D, clip_len, h14, w14]`` are summed into the slice axis and
   divided by the number of windows covering each slice; the Z padding is cropped.
5. **Grid resampling**: the stride-14 token grid (covering the padded extent) is resampled bilinearly to the
   ``vjepa_seg`` stride-16 grid ``[H/16, W/16]`` at exact raw-pixel cell centres (cell j of stride s is centred at s*j +
   s/2 in continuous pixel coordinates; for H % 14 == 0 this is ``F.interpolate(align_corners=False)``).
6. **Decoder**: the ``vjepa_seg`` ViT-FPN-3D decoder with CNN-stem skips -- this network *is* a subclass of
   :class:`anvs.models.vjepa.vjepa_seg.VJEPASegNet` (``upsample_in 1`` -> encoder stride 16), only ``_encode`` differs,
   so projections, level scales, stem, up-blocks and head are identical in structure and initialisation to
   ``vjepa_seg``.

As in ``vjepa_seg``, the frozen pretrained encoder is not written to run checkpoints (it is rebuilt from
``checkpoint``); the ``encoder_fp`` buffer (sha256 over the encoder state dict after the dtype cast) is saved and
checked on load.
"""
from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..baselines._common import TensorSegWrapper, check_params, count_params
from ..registry import register_model
from ..vjepa.vjepa_seg import ENC_ATTR, VJEPASegNet, encoder_fingerprint
from . import backbone as IB

PARAM_KEYS = ("checkpoint", "config", "out_layers", "in_channels", "clip_len", "clip_stride", "decoder_ch", "stem_ch",
              "encoder_dtype", "freeze", "pad_mode", "feat_norm", "mlp_act", "win_chunk", "tiny")
OUT_STRIDE = 16  # ``vjepa_seg`` token grid (raw in-plane px per decoder top-level cell)
_TINY_DEFAULT = dict(embed_dim=32, depth=4, num_heads=2, num_frames=16, img_size=224)


def window_starts(z: int, clip_len: int, stride: int) -> List[int]:
    """Start indices of sliding windows of ``clip_len`` over ``z >= clip_len`` slices; the last one ends at ``z``."""
    if z < clip_len:
        raise ValueError(f"z={z} < clip_len={clip_len}")
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    starts = list(range(0, z - clip_len + 1, stride))
    if starts[-1] != z - clip_len:
        starts.append(z - clip_len)
    return starts


def resample_grid(f: torch.Tensor, src_stride: float, out_hw: Sequence[int], out_stride: float) -> torch.Tensor:
    """Bilinear resampling of a token map ``[B, D, Z, h, w]`` whose cell i is centred at raw px ``src_stride*(i+0.5)``
    onto the grid ``out_hw`` with centres ``out_stride*(j+0.5)`` (border clamped). Returns ``[B, D, Z, *out_hw]``."""
    B, D, Z, h, w = f.shape
    oh, ow = int(out_hw[0]), int(out_hw[1])
    if h * src_stride == oh * out_stride and w * src_stride == ow * out_stride:  # same extent: plain interpolation
        g = f.permute(0, 2, 1, 3, 4).reshape(B * Z, D, h, w)
        y = F.interpolate(g.float(), size=(oh, ow), mode="bilinear", align_corners=False)
        return y.reshape(B, Z, D, oh, ow).permute(0, 2, 1, 3, 4)
    dev = f.device

    def _norm(n_out: int, n_in: int) -> torch.Tensor:
        c = (torch.arange(n_out, device=dev, dtype=torch.float32) + 0.5) * out_stride  # raw px centre
        u = c / src_stride - 0.5  # source index coordinate
        return (2.0 * u + 1.0) / n_in - 1.0  # grid_sample, align_corners=False

    gy, gx = _norm(oh, h), _norm(ow, w)
    grid = torch.stack(torch.meshgrid(gy, gx, indexing="ij")[::-1], -1)  # [oh, ow, 2] as (x, y)
    g = f.permute(0, 2, 1, 3, 4).reshape(B * Z, D, h, w).float()
    y = F.grid_sample(g, grid[None].expand(B * Z, oh, ow, 2), mode="bilinear", padding_mode="border",
                      align_corners=False)
    return y.reshape(B, Z, D, oh, ow).permute(0, 2, 1, 3, 4)


class IVNextSegNet(VJEPASegNet):
    """The ``vjepa_seg`` network with the V-JEPA encoder pass replaced by sliding-window InternVideo-Next features."""

    def __init__(self, encoder: nn.Module, meta: Dict[str, Any], out_layers: Sequence[int], in_channels: int = 2,
                 clip_len: int = 16, clip_stride: int = 8, decoder_ch: int = 192,
                 stem_ch: Sequence[int] = (24, 48, 96), persist_encoder: bool = False,
                 encoder_fingerprint: Optional[str] = None, feat_norm: bool = True, win_chunk: int = 4) -> None:
        meta = {**meta, "out_layers": [int(i) for i in out_layers]}
        super().__init__(encoder, meta, in_channels=in_channels, upsample_in=1, frame_dup=2, decoder_ch=decoder_ch,
                         stem_ch=stem_ch, freeze=True, persist_encoder=persist_encoder,
                         encoder_fingerprint=encoder_fingerprint)
        if clip_len < 1 or clip_len % int(getattr(encoder, "tubelet_size", 1)):
            raise ValueError(f"clip_len {clip_len} must be a positive multiple of the tubelet size")
        if not 1 <= clip_stride <= clip_len:
            raise ValueError(f"clip_stride must be in 1..clip_len, got {clip_stride}")
        self.out_layers = [int(i) for i in out_layers]
        self.clip_len, self.clip_stride = int(clip_len), int(clip_stride)
        self.feat_norm = bool(feat_norm)
        self.win_chunk = max(1, int(win_chunk))
        self.patch = int(encoder.patch)
        assert self.enc_stride == OUT_STRIDE

    def _enc_amp(self, x: torch.Tensor):
        if x.is_cuda and self.enc_dtype in (torch.bfloat16, torch.float16):
            return torch.autocast("cuda", dtype=self.enc_dtype)
        if x.is_cuda:
            return torch.autocast("cuda", enabled=False)
        if self.enc_dtype in (torch.bfloat16, torch.float16):
            return torch.autocast("cpu", dtype=self.enc_dtype)
        return nullcontext()

    def _encode(self, x: torch.Tensor) -> List[torch.Tensor]:
        """x [B,C_in,Z,H,W] -> list of level maps [B,D,Z,H/16,W/16] (float32)."""
        B, _, Z, H, W = x.shape
        L, P = self.clip_len, self.patch
        with torch.no_grad():
            a = self.adapter(x.float() if not torch.is_autocast_enabled() else x).float()
            zp0 = max(0, L - Z) // 2
            zp1 = max(0, L - Z) - zp0
            hp, wp = (-H) % P, (-W) % P
            if zp0 or zp1 or hp or wp:
                a = F.pad(a, (0, wp, 0, hp, zp0, zp1), mode="replicate")
            Zp, Hp, Wp = a.shape[2:]
            h, w = Hp // P, Wp // P
            starts = window_starts(Zp, L, self.clip_stride)
            clips = [(b, s) for b in range(B) for s in starts]
            D = int(self.meta["embed_dim"])
            acc = [torch.zeros(B, D, Zp, h, w, device=x.device, dtype=torch.float32) for _ in self.out_layers]
            cnt = torch.zeros(Zp, device=x.device, dtype=torch.float32)
            for s in starts:
                cnt[s:s + L] += 1.0
            enc = self.encoder
            for i in range(0, len(clips), self.win_chunk):
                chunk = clips[i:i + self.win_chunk]
                xin = torch.stack([a[b, :, s:s + L] for b, s in chunk], 0).to(self.enc_dtype)
                with self._enc_amp(xin):
                    outs = IB.intermediate_tokens(enc, xin, self.out_layers)
                for lv, o in enumerate(outs):
                    o = o.float()
                    if self.feat_norm:
                        o = F.layer_norm(o, (o.shape[-1],))
                    m = IB.tokens_to_map(o, L, h, w)
                    for k, (b, s) in enumerate(chunk):
                        acc[lv][b, :, s:s + L] += m[k]
            feats = []
            for f in acc:
                f = f / cnt.view(1, 1, -1, 1, 1)
                f = f[:, :, zp0:zp0 + Z]
                feats.append(resample_grid(f, P, (H // OUT_STRIDE, W // OUT_STRIDE), OUT_STRIDE))
        return feats


def _int_list(v: Any) -> List[int]:
    return [int(t) for t in v]


@register_model("ivnext_seg")
def build_ivnext_seg(params: Dict[str, Any]) -> nn.Module:
    """params: checkpoint (safetensors; default pretrained/internvideo_next/model.safetensors), config (config.json
    next to it), out_layers=[5,11,17,23], in_channels=2, clip_len=16, clip_stride=8, decoder_ch=192, stem_ch=[24,48,96],
    encoder_dtype=fp16 (the stored dtype; bf16/fp32 allowed), freeze=true (only), pad_mode=replicate, feat_norm=true,
    mlp_act=gelu_tanh (flash_attn FusedMLP default; 'gelu' = reference unfused path), win_chunk=4 (clips per encoder
    call); hidden test-only ``tiny`` (True or {embed_dim, depth, num_heads, num_frames, img_size[, persist]})."""
    check_params(params, PARAM_KEYS, "ivnext_seg")
    if params.get("freeze", True) is not True:
        raise ValueError("ivnext_seg: only freeze: true (frozen encoder) is implemented")
    tiny = params.get("tiny")
    if tiny is True:
        tiny = dict(_TINY_DEFAULT)
    elif tiny in (None, False):
        tiny = None
    elif isinstance(tiny, dict):
        tiny = {**_TINY_DEFAULT, **tiny}
    else:
        raise ValueError(f"ivnext_seg: tiny must be true/false or a dict, got {tiny!r}")
    tiny_persist = True
    if tiny is not None:
        tiny_persist = bool(tiny.pop("persist", True))
    enc_dtype = str(params.get("encoder_dtype", "fp16"))
    encoder, meta = IB.build_internvideo_next(
        checkpoint=params.get("checkpoint") or IB.DEFAULT_CKPT, config=params.get("config") or IB.DEFAULT_CONFIG,
        dtype=enc_dtype, freeze=True, mlp_act=str(params.get("mlp_act", "gelu_tanh")), tiny=tiny)
    depth = meta["depth"]
    out_layers = _int_list(params.get("out_layers") or
                           ([5, 11, 17, 23] if depth == 24 else sorted({max(0, (k + 1) * depth // 4 - 1)
                                                                        for k in range(4)})))
    if min(out_layers) < 0 or max(out_layers) >= depth:
        raise ValueError(f"ivnext_seg: out_layers {out_layers} out of range for depth {depth}")
    clip_len = int(params.get("clip_len", meta["num_frames"]))
    clip_stride = int(params.get("clip_stride", max(1, clip_len // 2)))
    cin = int(params.get("in_channels", 2))
    persist = tiny is not None and tiny_persist
    fp = None if persist else encoder_fingerprint(encoder)
    net = IVNextSegNet(encoder, meta, out_layers, in_channels=cin, clip_len=clip_len, clip_stride=clip_stride,
                       decoder_ch=int(params.get("decoder_ch", 192)),
                       stem_ch=_int_list(params.get("stem_ch", [24, 48, 96])), persist_encoder=persist,
                       encoder_fingerprint=fp, feat_norm=bool(params.get("feat_norm", True)),
                       win_chunk=int(params.get("win_chunk", 4)))
    hw_div = max(OUT_STRIDE, 2 ** (len(net.stem_ch) - 1))
    n_frozen = sum(p.numel() for p in net.parameters() if not p.requires_grad)
    n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
    model = TensorSegWrapper(net, cin, (1, hw_div, hw_div), "ivnext_seg",
                             spec={"backbone": meta["backbone"], "embed_dim": meta["embed_dim"], "depth": depth,
                                   "out_layers": out_layers, "checkpoint": meta.get("checkpoint"),
                                   "clip_len": clip_len, "clip_stride": clip_stride, "patch_size": meta["patch_size"],
                                   "decoder_ch": int(params.get("decoder_ch", 192)), "stem_ch": net.stem_ch,
                                   "encoder_dtype": meta["dtype"], "feat_norm": net.feat_norm,
                                   "mlp_act": meta["mlp_act"], "freeze": True, "encoder_in_state_dict": persist,
                                   "encoder_sha256": fp, "checkpoint_sha256": (None if tiny is not None
                                                                               else IB.CHECKPOINT_SHA256),
                                   "params_frozen": int(n_frozen), "params_trainable": int(n_train),
                                   "params_total": int(count_params(net))},
                             min_size=(1, 2 * OUT_STRIDE, 2 * OUT_STRIDE), pad_mode=params.get("pad_mode", "replicate"))
    if not persist:
        prefix = f".{ENC_ATTR}."

        def _ignore_encoder_keys(module: nn.Module, incompatible: Any) -> None:
            incompatible.missing_keys[:] = [k for k in incompatible.missing_keys if prefix not in f".{k}"]

        model.register_load_state_dict_post_hook(_ignore_encoder_keys)
    return model
