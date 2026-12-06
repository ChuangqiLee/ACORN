"""``vjepa_seg``: frozen V-JEPA 2.1 dense video features + light ViT-FPN-3D decoder.

The MRI slice stack is read as a video clip (slices = frames). Forward of the inner network on ``x [B, C_in, Z, H, W]``
(``dual_resampled``: [ref, aux on the ref grid], robust z-scored; already padded by the wrapper):

1. **Adapter** ``Conv3d(C_in -> 3, k=1)``, init (ref, ref, aux) (C_in = 1: (ref, ref, ref)), weights 1, bias 0.
2. **Resolution lift**: in-plane trilinear upsample by ``upsample_in`` (Z untouched). The default is 1, so one 16-px
   token covers 16 raw voxels in-plane.
3. **Frame duplication** ``frame_dup`` (2): every slice repeated twice along T, so with tubelet 2 each temporal token is
   exactly one slice.
4. **Frozen encoder** (``backbone.build_vjepa21_encoder`` + ``backbone.encode_clip``; no grad, eval mode, bf16
   weights) -> four normalised hierarchical token maps ``[B, D, Z, H*u/16, W*u/16]``.
5. **Decoder ViT-FPN-3D** (trainable): per level ``Conv3d(D -> decoder_ch, 1)`` + GN + GELU, summed with one learnable
   scalar per level (init 1); a CNN stem on the raw input gives skips at in-plane strides 1, 2, 4 (``stem_ch``); up-blocks
   (in-plane x2, concat skip, conv (1,3,3) + conv (3,3,3), GN + GELU) from the encoder stride (16/u) down to 1 with
   output channels decoder_ch (strides >= 8), 128 (4), 96 (2), 64 (1); head ``Conv3d(64 -> 1, 1)``; float32 logits.

Frozen mode (``freeze: true``, the default): the encoder runs under ``torch.no_grad()``, so no gradient reaches the
adapter; the adapter is therefore also frozen at its identity-like init (requires_grad False). It becomes trainable
together with the encoder when ``freeze: false`` (full fine-tune). The frozen pretrained encoder is *not* written to the
state dict (it is rebuilt from ``checkpoint`` on every ``build_model``), which keeps run checkpoints small;
``load_state_dict`` accepts state dicts with or without the encoder keys. Because the encoder is rebuilt from a mutable
path, a non-persisted encoder is fingerprinted: the buffer ``encoder_fp`` (sha256 over the encoder's state dict after
the dtype cast, i.e. over exactly the weights that run) is saved in every run checkpoint, and loading a checkpoint whose
fingerprint differs from the freshly rebuilt encoder raises (a replaced/re-downloaded file or another ``checkpoint_key``
can no longer load silently). Checkpoints written before the fingerprint existed load with a warning.

LoRA mode (``freeze: lora`` + ``lora: {rank, alpha, targets, dropout}``): the pretrained encoder stays frozen (bf16
weights, eval mode, not saved) but every ``blocks.*.attn.{qkv,proj}`` linear gets a LoRA branch (:mod:`.lora`, B = 0 at
init); the encoder then runs WITH grad under bf16 autocast and the official ``use_activation_checkpointing``
(``activation_checkpointing``, default true in this mode), so gradients reach the LoRA weights and the input adapter
(trainable). Run checkpoints keep LoRA + adapter + decoder + the base-encoder fingerprint (computed over the pre-LoRA
base weights, i.e. the same digest as in frozen mode); a strict load requires every LoRA key. Evaluation uses the
unmerged, exact ``W x + s B(A x)``; :func:`.lora.merge_lora_` is an optional fold.

Inference memory: a no-grad forward (validation, ``anvs.evaluate``) runs the samples of a batch one at a time
(sliding-window inference calls the model with ``sw_batch_size = 2`` windows), which halves the peak activation memory
so that the frozen model fits a 6 GB GPU memory cap; per-sample ops only (GroupNorm, attention), so the output equals
the batched forward up to kernel rounding. Training forwards (grad enabled) are batched as usual.

Multi-resolution option (``multires: {hr_lift: 2, hr_layers: [17, 23], ctx: true, hr_chunk: 32}``; frozen mode with
``upsample_in 1`` only): a second, **image-mode** pass of the SAME frozen encoder reads every slice on its own at
in-plane lift ``hr_lift``. The adapter output is lifted in-plane (trilinear, ``align_corners=False``, Z untouched) and
the ``B*Z`` slices are fed as ``[n, 3, 1, H*L, W*L]`` clips in balanced chunks of at most ``hr_chunk`` slices. A 5-D
input with ``T == img_temporal_dim_size (1)`` makes the official ``VisionTransformer.forward`` use ``patch_embed_img``
(Conv3d kernel (1,16,16)), add ``img_mod_embed`` and run the blocks with ``T = 1`` (RoPE depth position 0 for every
token); with ``out_layers`` set it returns the normalised ``norms_block`` outputs of the requested blocks, one ``[n,
(H*L/16)*(W*L/16), D]`` tensor each, tokens (H', W') row-major. They are reshaped to ``[B, D, Z, H*L/16, W*L/16]``
(stride 16/L = 8 raw px at L = 2). Decoder: per hr layer ``Conv3d(D -> decoder_ch, 1)`` + GN + GELU, summed; the context
path (``ctx: true``) is the single-resolution video pass and its level projections (stride 16), in-plane upsampled by
``L`` (trilinear, ``align_corners=False``); both are concatenated and fused by ``Conv3d 1x1`` + GN + GELU at stride 8,
then the usual up-blocks 8 -> 4 -> 2 -> 1 with the stem skips. Token ``j`` of the hr map is centred at raw pixel ``8j +
3.5`` (the stride-8 stem/decoder grid), and so is cell ``j`` of the upsampled context map. ``multires: null`` builds
exactly the single-resolution model (same modules, same initialisation, same outputs).

Grid alignment: the stride-2 stem stages downsample with ``AvgPool (1,2,2)`` followed by a stride-1 conv, so stem cell
``j`` at stride ``s`` is centred at raw pixel ``s*j + (s-1)/2`` -- the same centre as cell ``j`` of the decoder features
upsampled with ``align_corners=False`` (a strided conv with padding 1 would centre it at ``s*j``, off by up to 1.5 px).
"""
from __future__ import annotations

import hashlib
import math
import warnings
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from contextlib import nullcontext

from ..baselines._common import TensorSegWrapper, check_params, count_params
from ..registry import register_model
from . import backbone as BB
from . import lora as LORA

PARAM_KEYS = ("backbone", "checkpoint", "checkpoint_key", "out_layers", "in_channels", "upsample_in", "frame_dup",
              "decoder_ch", "stem_ch", "encoder_dtype", "freeze", "pad_mode", "tiny", "lora",
              "activation_checkpointing", "multires")
MULTIRES_KEYS = ("hr_lift", "hr_layers", "ctx", "hr_chunk")
UP_CH = {4: 128, 2: 96, 1: 64}  # up-block output channels at in-plane stride 4 / 2 / 1
ENC_ATTR = "vjepa_encoder"  # attribute name of the encoder holder (used to filter state-dict keys)
_TINY_DEFAULT = dict(embed_dim=32, depth=2, num_heads=2)
FP_KEY = "encoder_fp"  # buffer name of the frozen-encoder fingerprint (sha256 digest, uint8[32])
# optimiser param-group hint for LoRA mode (``train.param_groups[].match``, searched in the wrapper's parameter names
# ``net.adapter.*`` and ``net.vjepa_encoder.encoder.blocks.<i>.attn.<qkv|proj>.lora_<A|B>.weight``)
LORA_ADAPTER_GROUP_RE = r"(^|\.)lora_[AB]\.|^net\.adapter\."


def encoder_fingerprint(encoder: nn.Module) -> str:
    """sha256 hex digest over the encoder's state dict (sorted keys; name, dtype, shape and raw bytes of every tensor)."""
    h = hashlib.sha256()
    for k, v in sorted(encoder.state_dict().items()):
        t = v.detach().cpu().contiguous()
        h.update(f"{k}|{t.dtype}|{tuple(t.shape)}|".encode())
        if t.numel():
            h.update(t.reshape(-1).view(torch.uint8).numpy().data)
    return h.hexdigest()


def _gn(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(math.gcd(8, int(c)), int(c))


def _cgg(cin: int, cout: int, k: Sequence[int], stride: Sequence[int] = (1, 1, 1)) -> nn.Sequential:
    pad = tuple(int(v) // 2 for v in k)
    return nn.Sequential(nn.Conv3d(cin, cout, tuple(k), stride=tuple(stride), padding=pad, bias=False), _gn(cout),
                         nn.GELU())


class StemStage(nn.Module):
    """[AvgPool (1,2,2) for stages > 0] -> Conv (1,3,3) -> GN -> GELU -> Conv (3,1,1) -> GN -> GELU.

    The pool-then-stride-1-conv downsampling keeps cell centres at ``s*j + (s-1)/2`` (consistent with the decoder's
    ``align_corners=False`` upsampling); a stride-2 conv with padding 1 would centre them at ``s*j``."""

    def __init__(self, cin: int, cout: int, down: bool) -> None:
        super().__init__()
        self.pool = nn.AvgPool3d((1, 2, 2), stride=(1, 2, 2)) if down else nn.Identity()
        self.inplane = _cgg(cin, cout, (1, 3, 3))
        self.through = _cgg(cout, cout, (3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.through(self.inplane(self.pool(x)))


class UpBlock(nn.Module):
    """In-plane trilinear x2, concat skip (optional), conv (1,3,3) + conv (3,3,3), each GN + GELU."""

    def __init__(self, cin: int, cskip: int, cout: int) -> None:
        super().__init__()
        self.c1 = _cgg(cin + cskip, cout, (1, 3, 3))
        self.c2 = _cgg(cout, cout, (3, 3, 3))

    def forward(self, x: torch.Tensor, skip: Optional[torch.Tensor]) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=(1, 2, 2), mode="trilinear", align_corners=False)
        if skip is not None:
            x = torch.cat([x, skip.to(x.dtype)], 1)
        return self.c2(self.c1(x))


class _EncoderHolder(nn.Module):
    """Holds the V-JEPA encoder; with ``persist=False`` its weights are left out of ``state_dict`` except the keys
    (relative to the holder) for which ``keep(key)`` is true (LoRA mode: the LoRA weights)."""

    def __init__(self, encoder: nn.Module, persist: bool, keep: Optional[Any] = None) -> None:
        super().__init__()
        self.encoder = encoder
        self.persist = bool(persist)
        self.keep = keep

    def state_dict(self, *args: Any, destination: Any = None, prefix: str = "", keep_vars: bool = False):  # type: ignore[override]
        if self.persist:
            return super().state_dict(*args, destination=destination, prefix=prefix, keep_vars=keep_vars)
        if destination is None:
            destination = OrderedDict()
        if self.keep is not None:
            full = super().state_dict(prefix=prefix, keep_vars=keep_vars)
            for k, v in full.items():
                if self.keep(k[len(prefix):]):
                    destination[k] = v
        return destination


def multires_config(raw: Any, hierarchical_layers: Sequence[int]) -> Optional[Dict[str, Any]]:
    """Normalise the ``multires`` param (None -> None). Defaults: hr_lift 2, hr_layers = the last two hierarchical
    layers of the encoder ([17, 23] for ViT-L), ctx true, hr_chunk 32 slices per encoder call."""
    if raw is None or raw is False:
        return None
    if raw is True:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"vjepa_seg: multires must be null or a dict, got {raw!r}")
    bad = sorted(set(raw) - set(MULTIRES_KEYS))
    if bad:
        raise ValueError(f"vjepa_seg: unknown multires keys {bad}; allowed {list(MULTIRES_KEYS)}")
    hier = [int(v) for v in hierarchical_layers]
    hr_lift = int(raw.get("hr_lift", 2))
    if hr_lift not in (1, 2, 4):
        raise ValueError(f"vjepa_seg: multires.hr_lift must be 1, 2 or 4, got {hr_lift}")
    layers = raw.get("hr_layers", hier[-2:])
    layers = sorted({int(v) for v in layers})
    if not layers:
        raise ValueError("vjepa_seg: multires.hr_layers must not be empty")
    missing = [v for v in layers if v not in hier]
    if missing:
        raise ValueError(f"vjepa_seg: multires.hr_layers {missing} not in the encoder's hierarchical layers {hier}")
    ctx = raw.get("ctx", True)
    if not isinstance(ctx, bool):
        raise ValueError(f"vjepa_seg: multires.ctx must be true/false, got {ctx!r}")
    chunk = int(raw.get("hr_chunk", 32))
    if chunk < 1:
        raise ValueError(f"vjepa_seg: multires.hr_chunk must be >= 1, got {chunk}")
    return {"hr_lift": hr_lift, "hr_layers": layers, "ctx": ctx, "hr_chunk": chunk}


def encode_images(encoder: nn.Module, imgs: torch.Tensor, out_layers: Sequence[int], chunk: int) -> List[torch.Tensor]:
    """Image-mode forward of ``imgs [N, 3, 1, H, W]`` (H, W multiples of 16) in balanced chunks of <= ``chunk`` images.

    ``T == 1 == img_temporal_dim_size`` selects ``patch_embed_img`` + ``img_mod_embed`` in the official encoder.
    Returns one ``[N, D, 1, H//16, W//16]`` map per layer of ``out_layers`` (ascending block order, as the official
    forward appends them). The caller sets no_grad/autocast; the encoder's ``out_layers`` are restored afterwards."""
    N, C, T, H, W = imgs.shape
    if T != 1 or H % BB.PATCH_SIZE or W % BB.PATCH_SIZE:
        raise ValueError(f"images {tuple(imgs.shape)}: need T == 1 and H, W divisible by {BB.PATCH_SIZE}")
    if getattr(encoder, "img_temporal_dim_size", None) != 1 or getattr(encoder, "patch_embed_img", None) is None:
        raise ValueError("vjepa_seg multires: the encoder has no image path (img_temporal_dim_size != 1)")
    h, w = H // BB.PATCH_SIZE, W // BB.PATCH_SIZE
    n_chunks = -(-N // int(chunk))
    size = -(-N // n_chunks)
    prev = encoder.out_layers
    encoder.out_layers = list(out_layers)
    try:
        per: List[List[torch.Tensor]] = [[] for _ in out_layers]
        for s in range(0, N, size):
            outs = encoder(imgs[s:s + size])
            if len(outs) != len(out_layers):
                raise RuntimeError(f"image-mode encoder returned {len(outs)} maps for out_layers {list(out_layers)}")
            for k, o in enumerate(outs):
                per[k].append(BB.tokens_to_map(o, 1, h, w))
    finally:
        encoder.out_layers = prev
    return [torch.cat(p, 0) for p in per]


class VJEPASegNet(nn.Module):
    def __init__(self, encoder: nn.Module, meta: Dict[str, Any], in_channels: int = 2, upsample_in: int = 1,
                 frame_dup: int = 2, decoder_ch: int = 192, stem_ch: Sequence[int] = (24, 48, 96),
                 freeze: Any = True, persist_encoder: bool = False,
                 encoder_fingerprint: Optional[str] = None, lora: Optional[Dict[str, Any]] = None,
                 multires: Optional[Dict[str, Any]] = None) -> None:
        super().__init__()
        if upsample_in not in (1, 2):
            raise ValueError(f"upsample_in must be 1 or 2, got {upsample_in}")
        if frame_dup < 1:
            raise ValueError(f"frame_dup must be >= 1, got {frame_dup}")
        if len(stem_ch) < 1:
            raise ValueError("stem_ch needs at least one stage")
        self.in_channels, self.upsample_in, self.frame_dup = int(in_channels), int(upsample_in), int(frame_dup)
        if freeze == "lora":
            if lora is None:
                raise ValueError("vjepa_seg: freeze=lora needs a lora config")
            self.freeze_mode = "lora"
        elif isinstance(freeze, bool):
            if lora is not None:
                raise ValueError("vjepa_seg: a lora config needs freeze=lora")
            self.freeze_mode = "frozen" if freeze else "full"
        else:
            raise ValueError(f"vjepa_seg: freeze must be true, false or 'lora', got {freeze!r}")
        self.freeze = self.freeze_mode == "frozen"  # encoder runs under no_grad
        self.multires = None if multires is None else dict(multires)
        if self.multires is not None:
            if self.freeze_mode != "frozen":
                raise ValueError("vjepa_seg: multires is implemented for the frozen encoder (freeze: true) only")
            if self.upsample_in != 1:
                raise ValueError("vjepa_seg: multires needs upsample_in 1 (the context path runs at stride 16)")
        self.meta = dict(meta)
        D = int(meta["embed_dim"])
        n_levels = len(meta["out_layers"])
        # 1. adapter (identity-like init)
        self.adapter = nn.Conv3d(self.in_channels, 3, 1)
        with torch.no_grad():
            self.adapter.weight.zero_()
            self.adapter.bias.zero_()
            src = (0, 0, 1) if self.in_channels >= 2 else (0, 0, 0)
            for o, c in enumerate(src):
                self.adapter.weight[o, c] = 1.0
        if self.freeze:
            self.adapter.requires_grad_(False)  # no gradient can reach it through the no-grad encoder
        # 4. encoder (LoRA is applied at the end of __init__, after the decoder, so the decoder init is unchanged)
        self.enc_dtype = next(encoder.parameters()).dtype  # base weights dtype (input cast, autocast choice)
        setattr(self, ENC_ATTR, _EncoderHolder(encoder, persist=persist_encoder,
                                               keep=LORA.is_lora_key if self.freeze_mode == "lora" else None))
        # fingerprint of a non-persisted encoder (saved in run checkpoints, checked on load)
        self.encoder_fingerprint = None if persist_encoder else encoder_fingerprint
        if self.encoder_fingerprint is not None:
            self.register_buffer(FP_KEY, torch.tensor(list(bytes.fromhex(self.encoder_fingerprint)), dtype=torch.uint8))
        # 5. decoder
        mr = self.multires
        if mr is None or mr["ctx"]:  # single-resolution level projections (multires: the context path)
            self.proj = nn.ModuleList([nn.Sequential(nn.Conv3d(D, decoder_ch, 1, bias=False), _gn(decoder_ch),
                                                     nn.GELU()) for _ in range(n_levels)])
            self.level_scale = nn.Parameter(torch.ones(n_levels))
        self.stem = nn.ModuleList()
        c = self.in_channels
        for k, sc in enumerate(stem_ch):
            self.stem.append(StemStage(c, int(sc), down=k > 0))
            c = int(sc)
        self.stem_ch = [int(s) for s in stem_ch]
        enc_stride = BB.PATCH_SIZE // self.upsample_in  # in raw in-plane pixels
        self.enc_stride = enc_stride
        # in-plane stride of the decoder's top level: the encoder stride, or the hr stride 16 / hr_lift (multires)
        self.dec_stride = enc_stride if mr is None else BB.PATCH_SIZE // int(mr["hr_lift"])
        n_up = int(round(math.log2(self.dec_stride)))
        self.up = nn.ModuleList()
        self.up_skip_stage: List[Optional[int]] = []
        cin = decoder_ch
        for i in range(n_up):
            s_out = self.dec_stride // (2 ** (i + 1))
            k = int(round(math.log2(s_out)))
            skip_stage = k if k < len(self.stem_ch) else None
            cout = UP_CH.get(s_out, decoder_ch)
            self.up.append(UpBlock(cin, self.stem_ch[skip_stage] if skip_stage is not None else 0, cout))
            self.up_skip_stage.append(skip_stage)
            cin = cout
        self.head = nn.Conv3d(cin, 1, 1)
        if mr is not None:  # multires: hr level projections (summed) + stride-8 fusion with the upsampled context
            self.hr_proj = nn.ModuleList([nn.Sequential(nn.Conv3d(D, decoder_ch, 1, bias=False), _gn(decoder_ch),
                                                        nn.GELU()) for _ in mr["hr_layers"]])
            self.fuse = _cgg(decoder_ch * (2 if mr["ctx"] else 1), decoder_ch, (1, 1, 1))
        self.lora_cfg = None
        self.lora_wrapped: List[str] = []
        if self.freeze_mode == "lora":
            self.lora_cfg = LORA.lora_config(lora)
            self.lora_wrapped = LORA.apply_lora(self.encoder, **self.lora_cfg)

    # ---------------------------------------------------------------- frozen-encoder plumbing
    @property
    def encoder(self) -> nn.Module:
        return getattr(self, ENC_ATTR).encoder

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                              error_msgs):  # type: ignore[override]
        if self.encoder_fingerprint is not None:
            key = prefix + FP_KEY
            if key in state_dict:
                got = bytes(state_dict[key].detach().cpu().to(torch.uint8).tolist()).hex()
                if got != self.encoder_fingerprint:
                    raise RuntimeError(
                        f"vjepa_seg: frozen-encoder fingerprint mismatch: the checkpoint was trained with encoder "
                        f"sha256 {got[:16]}..., the encoder rebuilt from '{self.meta.get('checkpoint')}' "
                        f"[{self.meta.get('checkpoint_key')}] has {self.encoder_fingerprint[:16]}... -- the pretrained "
                        f"file or checkpoint_key changed; restore the original file")
            elif self.freeze_mode == "lora":  # LoRA checkpoints always carry the fingerprint: no legacy path
                raise RuntimeError("vjepa_seg: LoRA state dict has no frozen-encoder fingerprint "
                                   f"'{key}' -- the base encoder cannot be verified; refusing to load")
            else:
                warnings.warn("vjepa_seg: state dict has no frozen-encoder fingerprint (checkpoint written before "
                              "fingerprinting existed); the rebuilt encoder cannot be verified", stacklevel=2)
                state_dict[key] = getattr(self, FP_KEY).detach().clone()
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                                      error_msgs)

    def train(self, mode: bool = True) -> "VJEPASegNet":
        super().train(mode)
        if self.freeze_mode in ("frozen", "lora"):
            self.encoder.eval()  # stays in eval mode even when the wrapper trains
            for m in LORA.lora_modules(self.encoder):  # LoRA dropout follows the wrapper's mode
                m.train(mode)
        return self

    def _enc_amp(self, x: torch.Tensor):
        """Same autocast rule as ``backbone.encode_clip``: bf16 on CUDA; on CPU the weights' dtype when bf16/fp16."""
        if x.is_cuda:
            return torch.autocast("cuda", dtype=torch.bfloat16)
        if self.enc_dtype in (torch.bfloat16, torch.float16):
            return torch.autocast("cpu", dtype=self.enc_dtype)
        return nullcontext()

    def _encode(self, x: torch.Tensor) -> List[torch.Tensor]:
        """x [B,C_in,Z,H,W] -> list of level maps [B,D,Z',h,w] (Z' = Z*frame_dup/2)."""
        def _clip(t: torch.Tensor) -> torch.Tensor:
            a = self.adapter(t.to(self.adapter.weight.dtype) if not torch.is_autocast_enabled() else t)
            if self.upsample_in > 1:
                a = F.interpolate(a, scale_factor=(1, self.upsample_in, self.upsample_in), mode="trilinear",
                                  align_corners=False)
            if self.frame_dup > 1:
                a = torch.repeat_interleave(a, self.frame_dup, dim=2)
            return a

        if self.freeze:
            with torch.no_grad():
                clip = _clip(x)
                return BB.encode_clip(self.encoder, clip)
        if self.freeze_mode == "lora":  # frozen base + LoRA, with grad (into LoRA and the adapter)
            clip = _clip(x)
            B, _, T, H, W = clip.shape
            if T < 2 or T % BB.TUBELET_SIZE or H % BB.PATCH_SIZE or W % BB.PATCH_SIZE:
                raise ValueError(f"clip {tuple(clip.shape)}: need even T >= 2 and H, W divisible by {BB.PATCH_SIZE}")
            xin = clip.to(self.enc_dtype)
            with self._enc_amp(xin):
                outs = self.encoder(xin)
            return [BB.tokens_to_map(o, T // BB.TUBELET_SIZE, H // BB.PATCH_SIZE, W // BB.PATCH_SIZE) for o in outs]
        clip = _clip(x)
        B, _, T, H, W = clip.shape
        p = next(self.encoder.parameters())
        outs = self.encoder(clip.to(p.dtype) if not torch.is_autocast_enabled() else clip)
        return [BB.tokens_to_map(o, T // BB.TUBELET_SIZE, H // BB.PATCH_SIZE, W // BB.PATCH_SIZE) for o in outs]

    def _hr_images(self, x: torch.Tensor) -> torch.Tensor:
        """x [B,C_in,Z,H,W] -> adapter -> in-plane lift hr_lift -> [B*Z, 3, 1, H*L, W*L] (b-major, then z)."""
        a = self.adapter(x.to(self.adapter.weight.dtype) if not torch.is_autocast_enabled() else x)
        L = int(self.multires["hr_lift"])
        if L > 1:
            a = F.interpolate(a, scale_factor=(1, L, L), mode="trilinear", align_corners=False)
        B, C, Z, H, W = a.shape
        return a.permute(0, 2, 1, 3, 4).reshape(B * Z, C, 1, H, W)

    def _encode_hr(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Image-mode (per-slice) pass of the frozen encoder -> one map [B, D, Z, H*L/16, W*L/16] per hr layer."""
        B, Z = x.shape[0], x.shape[2]
        with torch.no_grad():
            imgs = self._hr_images(x)
            p = next(self.encoder.parameters())
            imgs = imgs.to(device=p.device, dtype=p.dtype)
            with self._enc_amp(imgs):
                maps = encode_images(self.encoder, imgs, self.multires["hr_layers"], self.multires["hr_chunk"])
        out = []
        for m in maps:  # [B*Z, D, 1, h, w] -> [B, D, Z, h, w]
            n, D, _, h, w = m.shape
            out.append(m.reshape(B, Z, D, h, w).permute(0, 2, 1, 3, 4))
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        if x.shape[0] > 1 and not torch.is_grad_enabled():
            # inference: one sample at a time halves the peak activation memory (sliding window: sw_batch_size 2)
            return torch.cat([self._forward(x[i:i + 1]) for i in range(x.shape[0])], 0)
        return self._forward(x)

    def _ctx_fused(self, x: torch.Tensor) -> torch.Tensor:
        """Video pass -> per-level projection x level scale, summed -> [B, decoder_ch, Z, H/16*u, W/16*u]."""
        Z = x.shape[2]
        feats = self._encode(x)
        amp = torch.is_autocast_enabled()
        fused = None
        for i, (f, pr) in enumerate(zip(feats, self.proj)):
            if not amp:
                f = f.float()
            if f.shape[2] != Z:  # frame_dup != 2: temporal tokens != slices
                f = F.interpolate(f.float(), size=(Z,) + tuple(f.shape[3:]), mode="trilinear", align_corners=False)
            y = pr(f) * self.level_scale[i]
            fused = y if fused is None else fused + y
        return fused

    def _top(self, x: torch.Tensor) -> torch.Tensor:
        """Decoder top-level features at in-plane stride ``dec_stride`` (single-resolution: the summed encoder levels)."""
        if self.multires is None:
            return self._ctx_fused(x)
        amp = torch.is_autocast_enabled()
        hr = None
        for f, pr in zip(self._encode_hr(x), self.hr_proj):
            if not amp:
                f = f.float()
            y = pr(f)
            hr = y if hr is None else hr + y
        parts = [hr]
        if self.multires["ctx"]:
            c = self._ctx_fused(x)
            L = int(self.multires["hr_lift"])
            if L > 1:
                c = F.interpolate(c, scale_factor=(1, L, L), mode="trilinear", align_corners=False)
            parts.append(c.to(hr.dtype))
        return self.fuse(torch.cat(parts, 1))

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        fused = self._top(x)
        skips: List[torch.Tensor] = []
        h = x
        for st in self.stem:
            h = st(h)
            skips.append(h)
        y = fused
        for blk, k in zip(self.up, self.up_skip_stage):
            y = blk(y, skips[k] if k is not None else None)
        return self.head(y).float()


def _int_list(v: Any) -> List[int]:
    return [int(t) for t in v]


@register_model("vjepa_seg")
def build_vjepa_seg(params: Dict[str, Any]) -> nn.Module:
    """params: backbone (vjepa2_1_vit_large_384 | vjepa2_1_vit_base_384), checkpoint (path; default per backbone),
    checkpoint_key=ema_encoder, out_layers (default per backbone), in_channels=2, upsample_in=1, frame_dup=2,
    decoder_ch=192, stem_ch=[24,48,96], encoder_dtype=bf16, freeze=True (true | false | lora), lora (with freeze=lora:
    {rank: 16, alpha: 32, targets: [qkv, proj], dropout: 0.0}), activation_checkpointing (default: true with
    freeze=lora, else false), pad_mode=replicate, multires (null = single resolution; {hr_lift: 2, hr_layers: [17, 23],
    ctx: true, hr_chunk: 32}; frozen + upsample_in 1 only); hidden test-only
    ``tiny`` (True or {embed_dim, depth, num_heads[, persist]}) builds a small randomly initialised encoder of the same
    class (``persist: false`` exercises the non-persisted / fingerprinted path of a pretrained frozen encoder)."""
    check_params(params, PARAM_KEYS, "vjepa_seg")
    backbone = str(params.get("backbone", "vjepa2_1_vit_large_384"))
    tiny = params.get("tiny")
    if tiny is True:
        tiny = dict(_TINY_DEFAULT)
    elif tiny in (None, False):
        tiny = None
    elif isinstance(tiny, dict):
        tiny = {**_TINY_DEFAULT, **tiny}
    else:
        raise ValueError(f"vjepa_seg: tiny must be true/false or a dict, got {tiny!r}")
    tiny_persist = True
    if tiny is not None:
        tiny_persist = bool(tiny.pop("persist", True))
    freeze_raw = params.get("freeze", True)
    if isinstance(freeze_raw, str) and freeze_raw.strip().lower() == "lora":
        freeze_raw = "lora"
    elif not isinstance(freeze_raw, bool):
        raise ValueError(f"vjepa_seg: freeze must be true, false or 'lora', got {freeze_raw!r}")
    is_lora = freeze_raw == "lora"
    lora_cfg = LORA.lora_config(params.get("lora")) if is_lora else None
    if not is_lora and params.get("lora") is not None:
        raise ValueError("vjepa_seg: 'lora' needs freeze: lora")
    freeze = True if is_lora else bool(freeze_raw)  # LoRA: the base encoder is built frozen
    act_ckpt = bool(params.get("activation_checkpointing", is_lora))
    enc_dtype = str(params.get("encoder_dtype", "bf16"))
    if not freeze and BB._dtype(enc_dtype) != torch.float32:
        raise ValueError("vjepa_seg: freeze=false (trainable encoder) needs encoder_dtype fp32 (AMP handles bf16)")
    out_layers = params.get("out_layers")
    encoder, meta = BB.build_vjepa21_encoder(
        backbone=backbone, checkpoint=params.get("checkpoint"),
        checkpoint_key=str(params.get("checkpoint_key", "ema_encoder")),
        out_layers=None if out_layers is None else _int_list(out_layers), dtype=enc_dtype, freeze=freeze, tiny=tiny,
        activation_checkpointing=act_ckpt)
    if not freeze:
        encoder.to(torch.float32)
    cin = int(params.get("in_channels", 2))
    u = int(params.get("upsample_in", 1))
    fd = int(params.get("frame_dup", 2))
    # the frozen pretrained encoder is rebuilt from its checkpoint, so it is left out of run checkpoints; a random tiny
    # encoder or a trainable one is saved
    persist = (tiny is not None and tiny_persist) or (not freeze)
    fp = None if persist else encoder_fingerprint(encoder)  # LoRA: over the pre-LoRA base weights
    mr = multires_config(params.get("multires"), encoder.hierarchical_layers)
    net = VJEPASegNet(encoder, meta, in_channels=cin, upsample_in=u, frame_dup=fd,
                      decoder_ch=int(params.get("decoder_ch", 192)),
                      stem_ch=_int_list(params.get("stem_ch", [24, 48, 96])),
                      freeze="lora" if is_lora else freeze, persist_encoder=persist, encoder_fingerprint=fp,
                      lora=lora_cfg, multires=mr)
    z_div = 1 if (fd % 2 == 0) else 2
    # stem/decoder strides need H, W % 2^(len(stem)-1) and % enc_stride; RoPE interpolation needs >= 2 tokens per axis
    hw_div = max(16, 2 ** (len(net.stem_ch) - 1))
    min_hw = 2 * net.enc_stride
    if mr is not None:  # >= 2 hr tokens per axis (and >= 2 context tokens with ctx)
        min_hw = max(2 * net.enc_stride if mr["ctx"] else 0, -(-2 * BB.PATCH_SIZE // int(mr["hr_lift"])))
    n_frozen = sum(p.numel() for p in net.parameters() if not p.requires_grad)
    n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
    spec_mr = {} if mr is None else {"multires": dict(mr), "dec_stride": net.dec_stride}
    model = TensorSegWrapper(net, cin, (z_div, hw_div, hw_div), "vjepa_seg",
                             spec={**spec_mr, "backbone": meta["backbone"], "embed_dim": meta["embed_dim"],
                                   "depth": meta["depth"], "out_layers": meta["out_layers"],
                                   "checkpoint": meta.get("checkpoint"), "upsample_in": u, "frame_dup": fd,
                                   "decoder_ch": int(params.get("decoder_ch", 192)), "stem_ch": net.stem_ch,
                                   "encoder_dtype": meta["dtype"], "freeze": "lora" if is_lora else freeze,
                                   "lora": net.lora_cfg, "lora_wrapped": len(net.lora_wrapped),
                                   "activation_checkpointing": act_ckpt,
                                   "param_groups_hint": ({"lora_adapter": LORA_ADAPTER_GROUP_RE} if is_lora else None),
                                   "encoder_in_state_dict": persist, "encoder_sha256": fp,
                                   "params_frozen": int(n_frozen),
                                   "params_trainable": int(n_train), "params_total": int(count_params(net))},
                             min_size=(1, min_hw, min_hw), pad_mode=params.get("pad_mode", "replicate"))
    if not persist:
        prefix = f".{ENC_ATTR}."

        def _ignore_encoder_keys(module: nn.Module, incompatible: Any) -> None:
            # the frozen base weights are rebuilt, never loaded; LoRA weights must be present
            incompatible.missing_keys[:] = [k for k in incompatible.missing_keys
                                            if prefix not in f".{k}" or (is_lora and LORA.is_lora_key(k))]

        model.register_load_state_dict_post_hook(_ignore_encoder_keys)
    return model
