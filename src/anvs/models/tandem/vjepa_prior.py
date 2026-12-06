"""Optional frozen V-JEPA 2.1 token prior for TANDEM.

``TandemConfig.vjepa_prior`` (a dict, ``None`` = plain TANDEM) adds one :class:`VJEPAPrior` to :class:`TandemNet`. For each
native-grid stream that is actually used in a forward (ref and/or aux; a dropped stream contributes nothing):

1. the stream's padded image ``x [B,1,Z,Hp,Wp]`` (TANDEM pads H, W at the high end to a multiple of 16, the same pad the
   stream's encoder sees) goes through a frozen 1-channel adapter ``Conv3d(1 -> 3, k=1)`` initialised to (x, x, x)
   (frozen exactly as the ``vjepa_seg`` adapter: no gradient can reach it through the no-grad encoder);
2. in-plane trilinear lift by ``upsample_in`` (1 = the ``vjepa_seg`` default), frame duplication ``frame_dup`` (2: one temporal token per
   slice), in-plane replicate padding to at least 2 tokens per axis (the official interpolated RoPE needs >= 2) that is
   cropped away again after encoding;
3. ONE frozen V-JEPA 2.1 encoder shared by both streams (``backbone.build_vjepa21_encoder`` + ``backbone.encode_clip``:
   no grad, eval mode, bf16 weights on the GPU / fp32 on the CPU, optionally pinned to a GPU for CPU inputs via
   ``ANVS_VJEPA_PRIOR_DEVICE``) -> normalised hierarchical token maps ``[B, D, Z, Hp*u/16, Wp*u/16]`` of the
   ``out_layers`` (ViT-L: 17 and 23); optional Z chunking (``encoder_chunk_z`` slices, ``encoder_chunk_overlap`` overlap,
   overlapping slices averaged) bounds the attention cost and temporal context of long volumes (e.g. 24 / 4);
4. per TANDEM level ``l`` in ``levels`` (paired in order with ``out_layers``: 17 -> level 3, 23 -> level 4): a trainable
   1x1x1 projection ``P_l = Conv3d(D -> C_l, bias=False) + GroupNorm`` (``C_l`` = TANDEM channel of level ``l``), then a
   trilinear resize (``align_corners=False``) to the TANDEM feature grid of that level, ``(Z, Hp/2^l, Wp/2^l)``; Z is
   unchanged. Token ``j`` covers pixels ``16j .. 16j+15`` (centre ``16j + 7.5``) and TANDEM level-``l`` voxel ``u`` is
   centred at ``s*u + (s-1)/2`` (``s = 2^l``, see ``encoder.py``), so the level-4 grid is the token grid itself and the
   level-3 resize lands exactly on the level-3 voxel centres;
5. the gated maps ``tanh(g_l) * P_l(f_l)`` are returned and :class:`Encoder2p5D` adds them to its features of level ``l``
   right after that stage (``inject=``), i.e. BEFORE world-space alignment and inside the stream's encoder, so the
   level-3 prior also feeds the level-4 stage. ``g_l`` is ONE learnable scalar per level shared by both streams (and
   ``P_l`` is shared by both streams too: the formula has no stream index), initialised to ``gate_init`` = 0, so
   the network starts as plain TANDEM (bit-identical outputs). At ``g_l = 0`` the
   gradient w.r.t. ``P_l`` is exactly zero and only ``g_l`` receives a gradient in the first step.

Option ``multires`` (``None`` = the single-pass prior above: same modules, same initialisation, same
outputs): a second, **image-mode** pass of the SAME frozen encoder on the ``hr_streams`` (default ``[t1]``: the stream that
feeds TANDEM's t1-family encoder, whatever its role; the other stream keeps the ctx path only), using the multi-resolution helpers of ``vjepa_seg`` by import
(``multires_config`` for hr_lift / hr_layers / hr_chunk, ``encode_images`` and ``VJEPASegNet._hr_images`` /
``._encode_hr`` / ``._enc_amp`` for the adapter -> in-plane lift ``hr_lift`` -> ``[B*Z, 3, 1, Hp*L, Wp*L]`` images ->
chunked image-mode forward (<= ``hr_chunk`` images per call) -> ``[B, D, Z, Hp*L/16, Wp*L/16]`` maps):

6. the stream's padded image ``[B,1,Z,Hp,Wp]`` (Hp, Wp multiples of 16, so the lifted image has >= 2 tokens per axis
   at ``hr_lift`` 2) is encoded slab by slab along Z (each slab holds <= ``hr_chunk`` images, so at most one chunk of
   token maps lives on the encoder device; the maps of each slab go to the input's device); the encoder's blocks are
   truncated after ``max(hr_layers)`` for this pass only (``hr_layers [11, 17]`` skips blocks 18-23; the outputs of
   the kept blocks are unchanged);
7. per TANDEM level ``l`` in ``hr_levels`` (default [2, 3]): ``Q_l = Conv3d(len(hr_layers)*D -> C_l, 1, bias=False)``
   on the concatenated hr layer maps + GroupNorm, then a trilinear resize (``align_corners=False``) to the level grid
   ``(Z, Hp/2^l, Wp/2^l)``. hr token ``j`` covers lifted pixels ``16j .. 16j+15``, i.e. raw pixels centred at
   ``8j + 3.5`` at lift 2 -- exactly TANDEM's level-3 voxel centre ``8u + 3.5`` (no resize at level 3), and the x2
   resize lands on the level-2 centres ``4u + 1.5``;
8. ``tanh(h_l) * Q_l(f_hr)`` (``h_l`` = ``hr_gate``, one zero-initialised scalar per hr level, shared by both streams)
   is added to the stream's injection of level ``l`` (level 3 then carries ctx + hr, level 2 hr only, level 4 ctx only)
   through the same ``Encoder2p5D(inject=)`` hook as above, i.e. before WSA. At all gates 0 the network is plain TANDEM.

``hr_streams`` values: ``t1`` / ``t2`` (by the sequence FAMILY of the encoder the stream feeds, i.e. TANDEM's
``encoder_assignment``; default ``[t1]``), ``ref`` / ``aux`` (by role), or ``primary`` (the ref stream when it is used,
otherwise the aux stream). Family keying keeps train and test consistent: with ref = T1 in training, a
role-keyed ``[ref]`` trains hr only on the t1 encoder but hands it to the t2 encoder (and takes it from the T1c aux) on
data whose reference is T2; with ``[t1]`` the encoder that learned the hr injection always gets it. Family and role values
cannot be mixed.

Step cache: in training mode the no-grad ``encode`` / ``encode_hr`` outputs of the last
``CACHE_SIZE`` stream inputs are kept and reused when an input is equal (same shape / dtype / device / autocast state
and ``torch.equal``), so the cross-input student pass (same samples, a stream dropped) does not re-run the frozen encoder on
the stream the teacher already encoded in that step. The encoder is frozen and deterministic per input, so outputs are
unchanged; the cache is emptied on every ``train()`` / ``eval()`` call and never used in eval mode.

Checkpoints: the frozen pretrained encoder is rebuilt from ``checkpoint`` by every ``build_model`` and left out of the
state dict (``_EncoderHolder(persist=False)``, as in ``vjepa_seg``); the buffer ``vjepa_prior.encoder_fp`` (sha256 of the
rebuilt encoder's state dict after the dtype cast, the same digest as ``vjepa_seg``) is saved and checked on load (a
mismatch or a missing fingerprint raises). A tiny
random test encoder is saved unless ``tiny.persist`` is false.
"""
from __future__ import annotations

import math
import os
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["PRIOR_KEYS", "MULTIRES_KEYS", "VJEPAPrior", "build_vjepa_prior", "validate_prior_params",
           "prior_multires_config"]

PRIOR_KEYS = ("backbone", "checkpoint", "checkpoint_key", "out_layers", "levels", "upsample_in", "frame_dup", "proj_ch",
              "gate_init", "encoder_dtype", "encoder_chunk_z", "encoder_chunk_overlap", "multires", "tiny")
#: ``vjepa_prior.multires`` keys (hr_lift / hr_layers / hr_chunk are validated by ``vjepa_seg.multires_config``)
MULTIRES_KEYS = ("hr_lift", "hr_layers", "hr_chunk", "hr_streams", "hr_levels")
HR_STREAMS = ("ref", "aux", "primary", "t1", "t2")
HR_FAMILY = ("t1", "t2")
CACHE_SIZE = 4                      # stream inputs whose frozen maps are kept for reuse within a training step
ENC_ATTR = "vjepa_encoder"   # attribute of the encoder holder (state-dict keys '...vjepa_prior.vjepa_encoder.encoder.*')
FP_KEY = "encoder_fp"        # fingerprint buffer (sha256 digest, uint8[32])
_TINY_DEFAULT = dict(embed_dim=32, depth=2, num_heads=2)


def _gn(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(math.gcd(8, int(c)), int(c))


def _int_list(v: Any, name: str) -> List[int]:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        v = [v]
    try:
        return [int(t) for t in v]
    except TypeError:
        raise ValueError(f"vjepa_prior.{name} must be a list of integers, got {v!r}") from None


def _multires_raw(raw: Any) -> Optional[Dict[str, Any]]:
    """Structural checks of ``vjepa_prior.multires`` (None/False -> None, True -> defaults)."""
    if raw is None or raw is False:
        return None
    if raw is True:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"vjepa_prior.multires must be null or a mapping, got {raw!r}")
    bad = sorted(set(raw) - set(MULTIRES_KEYS))
    if bad:
        raise ValueError(f"unknown vjepa_prior.multires keys {bad}; known: {list(MULTIRES_KEYS)}")
    return dict(raw)


def prior_multires_config(raw: Any, hierarchical_layers: Sequence[int], n_levels: int) -> Optional[Dict[str, Any]]:
    """Normalise ``vjepa_prior.multires``. Defaults: hr_lift 2, hr_layers = the 2nd- and 3rd-last hierarchical
    layers ([11, 17] for ViT-L), hr_chunk 32, hr_streams [t1], hr_levels [2, 3]. hr_lift / hr_layers / hr_chunk go
    through ``vjepa_seg.multires_config`` (same rules; hr_lift 1 is refused here: stride 16 is the ctx path)."""
    from ..vjepa.vjepa_seg import multires_config
    raw = _multires_raw(raw)
    if raw is None:
        return None
    hier = [int(v) for v in hierarchical_layers]
    sub = {k: raw[k] for k in ("hr_lift", "hr_layers", "hr_chunk") if k in raw}
    sub.setdefault("hr_layers", hier[-3:-1] if len(hier) >= 3 else hier[:1])
    try:
        mr = multires_config(dict(sub, ctx=False), hier)
    except ValueError as e:
        raise ValueError(str(e).replace("vjepa_seg: multires", "vjepa_prior.multires")) from None
    if mr["hr_lift"] < 2:
        raise ValueError("vjepa_prior.multires.hr_lift must be 2 or 4 (lift 1 = stride 16 = the ctx path)")
    streams = raw.get("hr_streams", ["t1"])
    streams = [streams] if isinstance(streams, str) else list(streams or [])
    n_fam = sum(s in HR_FAMILY for s in streams)
    if not streams or len(set(streams)) != len(streams) or any(s not in HR_STREAMS for s in streams) or (
            "primary" in streams and len(streams) > 1) or 0 < n_fam < len(streams):
        raise ValueError(f"vjepa_prior.multires.hr_streams must be a non-empty subset of ['t1', 't2'] (family) or of "
                         f"['ref', 'aux'] (role), or ['primary'], got {raw.get('hr_streams')!r}")
    levels = sorted(_int_list(raw.get("hr_levels", [2, 3]), "multires.hr_levels"))
    if not levels or len(set(levels)) != len(levels) or any(not 0 <= lv < n_levels for lv in levels):
        raise ValueError(f"vjepa_prior.multires.hr_levels must be distinct TANDEM levels in 0..{n_levels - 1}, "
                         f"got {raw.get('hr_levels')!r}")
    return {"hr_lift": int(mr["hr_lift"]), "hr_layers": list(mr["hr_layers"]), "hr_chunk": int(mr["hr_chunk"]),
            "hr_streams": streams, "hr_levels": levels}


@contextmanager
def _blocks_upto(encoder: nn.Module, last: int) -> Iterator[None]:
    """Run the encoder with its blocks truncated after block ``last`` (the hr pass needs nothing deeper; the outputs
    of blocks <= ``last`` are unchanged because the blocks are applied in sequence). Restored on exit."""
    blocks = encoder.blocks
    n = int(last) + 1
    if n >= len(blocks):
        yield
        return
    encoder.blocks = blocks[:n]   # nn.ModuleList slice: the same block modules, no copy
    try:
        yield
    finally:
        encoder.blocks = blocks


def validate_prior_params(p: Any, channels: Sequence[int], fusion: str) -> None:
    """Fail loudly on an invalid ``vjepa_prior`` block (called from ``TandemConfig.validate``)."""
    if p is None:
        return
    if not isinstance(p, dict):
        raise ValueError(f"vjepa_prior must be null or a mapping, got {type(p).__name__}")
    extra = sorted(set(p) - set(PRIOR_KEYS))
    if extra:
        raise ValueError(f"unknown vjepa_prior params {extra}; known: {sorted(PRIOR_KEYS)}")
    if fusion != "wsa":
        raise ValueError("vjepa_prior needs fusion='wsa' (per-stream native-grid encoders)")
    n = len(channels)
    levels = _int_list(p.get("levels", [3, 4]), "levels")
    if not levels or len(set(levels)) != len(levels) or any(not 0 <= lv < n for lv in levels):
        raise ValueError(f"vjepa_prior.levels must be distinct TANDEM levels in 0..{n - 1}, got {levels}")
    if p.get("out_layers") is not None and len(_int_list(p["out_layers"], "out_layers")) != len(levels):
        raise ValueError("vjepa_prior.out_layers must pair one-to-one with vjepa_prior.levels")
    if int(p.get("upsample_in", 1)) not in (1, 2):
        raise ValueError("vjepa_prior.upsample_in must be 1 or 2")
    fd = int(p.get("frame_dup", 2))
    if fd < 2 or fd % 2:
        raise ValueError("vjepa_prior.frame_dup must be an even integer >= 2 (tubelet 2: whole slices per token)")
    pc = p.get("proj_ch")
    if pc is not None:
        pcs = _int_list(pc, "proj_ch")
        if len(pcs) == 1:
            pcs = pcs * len(levels)
        if pcs != [int(channels[lv]) for lv in levels]:
            raise ValueError(f"vjepa_prior.proj_ch must be null or the TANDEM channels of the levels "
                             f"{[int(channels[lv]) for lv in levels]}, got {pc!r}")
    float(p.get("gate_init", 0.0))
    from ..vjepa import backbone as BB
    BB._dtype(str(p.get("encoder_dtype", "bf16")))
    cz = p.get("encoder_chunk_z")
    if cz is not None:
        ov = int(p.get("encoder_chunk_overlap", 4))
        if int(cz) < 1 or not 0 <= ov < int(cz):
            raise ValueError("vjepa_prior.encoder_chunk_z must be >= 1 and encoder_chunk_overlap in [0, chunk)")
    tiny = p.get("tiny")
    if tiny not in (None, False, True) and not isinstance(tiny, dict):
        raise ValueError("vjepa_prior.tiny must be true/false or a dict (test only)")
    if tiny in (None, False) and str(p.get("backbone", "vjepa2_1_vit_large_384")) not in BB.BACKBONES:
        raise ValueError(f"unknown vjepa_prior.backbone {p.get('backbone')!r}; known: {sorted(BB.BACKBONES)}")
    mraw = _multires_raw(p.get("multires"))
    if mraw is not None:
        if tiny in (None, False):
            hier = list(BB.BACKBONES[str(p.get("backbone", "vjepa2_1_vit_large_384"))]["out_layers"])
        else:  # tiny test encoder: its hierarchical layers are known only at build (build_vjepa_prior re-checks)
            hier = _int_list(mraw.get("hr_layers", [0]), "multires.hr_layers")
        prior_multires_config(mraw, hier, n)


class VJEPAPrior(nn.Module):
    """Frozen V-JEPA 2.1 encoder + per-level projections and zero-init tanh gates (see the module docstring)."""

    def __init__(self, encoder: nn.Module, meta: Dict[str, Any], levels: Sequence[int], level_channels: Sequence[int],
                 upsample_in: int = 1, frame_dup: int = 2, gate_init: float = 0.0, persist_encoder: bool = False,
                 encoder_fingerprint: Optional[str] = None, chunk_z: Optional[int] = None, chunk_overlap: int = 4,
                 multires: Optional[Dict[str, Any]] = None, hr_level_channels: Optional[Sequence[int]] = None
                 ) -> None:
        super().__init__()
        from ..vjepa.vjepa_seg import _EncoderHolder
        self.levels = [int(v) for v in levels]
        self.upsample_in, self.frame_dup = int(upsample_in), int(frame_dup)
        self.chunk_z = int(chunk_z) if chunk_z else None
        self.chunk_overlap = int(chunk_overlap)
        # dtype the frozen encoder was built in (bf16); on the CPU it runs in fp32 instead (see encode)
        self.encoder_dtype = next(encoder.parameters()).dtype
        self.meta = dict(meta)
        D = int(meta["embed_dim"])
        # 1-channel adapter (x, x, x), frozen (no gradient can reach it through the no-grad encoder)
        self.adapter = nn.Conv3d(1, 3, 1)
        with torch.no_grad():
            self.adapter.weight.fill_(1.0)
            self.adapter.bias.zero_()
        self.adapter.requires_grad_(False)
        setattr(self, ENC_ATTR, _EncoderHolder(encoder, persist=persist_encoder))
        self.encoder_fingerprint = None if persist_encoder else encoder_fingerprint
        if self.encoder_fingerprint is not None:
            self.register_buffer(FP_KEY, torch.tensor(list(bytes.fromhex(self.encoder_fingerprint)), dtype=torch.uint8))
        self.proj = nn.ModuleDict({str(lv): nn.Sequential(nn.Conv3d(D, int(c), 1, bias=False), _gn(int(c)))
                                   for lv, c in zip(self.levels, level_channels)})
        self.gate = nn.Parameter(torch.full((len(self.levels),), float(gate_init)))
        # multires (built after the single-pass modules: a seeded multires build has the same projections / gates)
        self.multires = None if multires is None else dict(multires)
        self.hr_levels: List[int] = []
        if self.multires is not None:
            self.hr_levels = [int(v) for v in self.multires["hr_levels"]]
            if hr_level_channels is None or len(hr_level_channels) != len(self.hr_levels):
                raise ValueError("vjepa_prior: hr_level_channels must give one TANDEM channel per hr level")
            n_in = D * len(self.multires["hr_layers"])
            self.hr_proj = nn.ModuleDict({str(lv): nn.Sequential(nn.Conv3d(n_in, int(c), 1, bias=False), _gn(int(c)))
                                          for lv, c in zip(self.hr_levels, hr_level_channels)})
            self.hr_gate = nn.Parameter(torch.full((len(self.hr_levels),), float(gate_init)))
        prefix = f".{ENC_ATTR}."

        def _ignore_encoder_keys(module: nn.Module, incompatible: Any) -> None:
            if not getattr(module, ENC_ATTR).persist:
                incompatible.missing_keys[:] = [k for k in incompatible.missing_keys if prefix not in f".{k}"]

        self.register_load_state_dict_post_hook(_ignore_encoder_keys)

    # ---------------------------------------------------------------- frozen-encoder plumbing
    @property
    def encoder(self) -> nn.Module:
        return getattr(self, ENC_ATTR).encoder

    @property
    def inject_levels(self) -> List[int]:
        """TANDEM levels that receive a prior (ctx ``levels`` plus the ``hr_levels``), ascending."""
        return sorted(set(self.levels) | set(self.hr_levels))

    def use_hr(self, role: str, ref_used: bool = True, fam: Optional[str] = None) -> bool:
        """Whether a stream takes the hr path (``multires.hr_streams``): by ``fam`` ('t1' | 't2', the TANDEM encoder
        the stream feeds) for family values, by ``role`` ('ref' | 'aux') for role values / 'primary'."""
        if self.multires is None:
            return False
        st = self.multires["hr_streams"]
        if st[0] in HR_FAMILY:
            if fam not in HR_FAMILY:
                raise ValueError(f"vjepa_prior: hr_streams {st} are by encoder family; pass fam ('t1'|'t2'), got {fam!r}")
            return fam in st
        if "primary" in st:
            return role == "ref" or not ref_used
        return role in st

    @property
    def enc_dtype(self) -> torch.dtype:
        """Current dtype of the frozen encoder (bf16 on CUDA, fp32 on the CPU; ``vjepa_seg``'s ``_enc_amp`` reads it)."""
        return next(self.encoder.parameters()).dtype

    def train(self, mode: bool = True) -> "VJEPAPrior":
        super().train(mode)
        self.encoder.eval()  # frozen: always eval
        self._cache = []     # step cache: emptied on every mode switch
        return self

    def _cached(self, kind: str, x: torch.Tensor, fn) -> List[torch.Tensor]:
        """``fn(x)`` (a no-grad frozen-encoder pass), reused from the step cache in training mode when an equal input
        of the same ``kind`` was encoded (see the module docstring)."""
        if not self.training or CACHE_SIZE <= 0:
            return fn(x)
        cache = self.__dict__.setdefault("_cache", [])
        amp = (torch.is_autocast_enabled("cuda"), torch.is_autocast_enabled("cpu"),
               torch.get_autocast_dtype("cuda"), torch.get_autocast_dtype("cpu"))
        for i, (k, xr, ver, a, out) in enumerate(cache):
            if (k == kind and a == amp and xr.shape == x.shape and xr.dtype == x.dtype and xr.device == x.device
                    and xr._version == ver and torch.equal(xr, x)):
                cache.append(cache.pop(i))                  # most recently used last
                self.cache_hits = getattr(self, "cache_hits", 0) + 1
                return out
        out = fn(x)
        cache.append((kind, x.detach(), x._version, amp, out))
        del cache[:-CACHE_SIZE]
        return out

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                              error_msgs):  # type: ignore[override]
        if self.encoder_fingerprint is not None:
            key = prefix + FP_KEY
            if key in state_dict:
                got = bytes(state_dict[key].detach().cpu().to(torch.uint8).tolist()).hex()
                if got != self.encoder_fingerprint:
                    raise RuntimeError(
                        f"vjepa_prior: frozen-encoder fingerprint mismatch: the checkpoint was trained with encoder "
                        f"sha256 {got[:16]}..., the encoder rebuilt from '{self.meta.get('checkpoint')}' "
                        f"[{self.meta.get('checkpoint_key')}] has {self.encoder_fingerprint[:16]}... -- the pretrained "
                        f"file or checkpoint_key changed; restore the original file")
            else:  # every checkpoint carries the fingerprint (no legacy checkpoints): refuse
                raise RuntimeError(f"vjepa_prior: state dict has no frozen-encoder fingerprint '{key}' -- the rebuilt "
                                   f"encoder cannot be verified; refusing to load")
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                                      error_msgs)

    # ---------------------------------------------------------------- forward
    def _clip(self, x: torch.Tensor) -> torch.Tensor:
        """``[B,1,Z,H,W]`` -> adapter -> lift -> frame dup -> ``[B,3,Z*fd,H*u,W*u]`` (no grad)."""
        a = self.adapter(x.to(self.adapter.weight.dtype))
        if self.upsample_in > 1:
            a = F.interpolate(a, scale_factor=(1, self.upsample_in, self.upsample_in), mode="trilinear",
                              align_corners=False)
        return torch.repeat_interleave(a, self.frame_dup, dim=2)

    def _encode_clip(self, clip: torch.Tensor) -> List[torch.Tensor]:
        from ..vjepa import backbone as BB
        P = BB.PATCH_SIZE
        H, W = clip.shape[-2:]
        ht, wt = -(-H // P), -(-W // P)                   # tokens covering the stream's own grid
        Hc, Wc = max(ht, 2) * P, max(wt, 2) * P           # >= 2 tokens per axis (interpolated RoPE)
        if (Hc, Wc) != (H, W):
            clip = F.pad(clip, [0, Wc - W, 0, Hc - H, 0, 0], mode="replicate")
        outs = BB.encode_clip(self.encoder, clip)          # runs on the encoder's device (see _encoder_device)
        return [o[..., :ht, :wt].to(clip.device) for o in outs]

    @staticmethod
    def _encoder_device(x_device: torch.device) -> torch.device:
        """Device the frozen encoder runs on for an input on ``x_device``.

        Default: the input's device. ``ANVS_VJEPA_PRIOR_DEVICE=cuda[:i]`` keeps the frozen encoder on that GPU when the rest of the model runs on the CPU (the ``--oom cpu``
        fallback and CPU-only evaluation): only the no-grad token maps go back to the CPU, so the CPU forward is
        plain TANDEM cost and the prior uses the same bf16 GPU numerics as the GPU cases. Ignored without CUDA."""
        pin = os.environ.get("ANVS_VJEPA_PRIOR_DEVICE", "").strip()
        if pin and x_device.type == "cpu" and torch.cuda.is_available():
            return torch.device(pin)
        return x_device

    def _sync_encoder_dtype(self, device: torch.device) -> bool:
        """Put the frozen encoder in the dtype for ``device``; returns True when it runs in fp32 on the CPU.

        CPU: bf16 matmuls have no hardware support on many hosts (no avx512_bf16 / AMX) and are ~5x slower
        than fp32, so on the CPU the encoder is cast to fp32 (exact: bf16 -> fp32 is lossless) and runs without
        autocast, like TANDEM's own fp32 CPU path. On CUDA it is cast back to the build dtype (fp32 -> bf16 restores
        the identical bf16 weights), so the GPU path is unchanged. ``ANVS_VJEPA_CPU_BF16=1`` keeps bf16 on the CPU.
        The fingerprint was computed at build time over the bf16 weights and is not affected."""
        enc = self.encoder
        low = self.encoder_dtype in (torch.bfloat16, torch.float16)
        cpu32 = device.type == "cpu" and low and os.environ.get("ANVS_VJEPA_CPU_BF16", "0") != "1"
        want = torch.float32 if cpu32 else self.encoder_dtype
        p = next(enc.parameters())
        if p.dtype != want or p.device != device:
            enc.to(device=device, dtype=want)
        return cpu32

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Frozen token maps ``[B, D, Z*fd/2, ceil(H*u/16), ceil(W*u/16)]`` of one stream (one per out layer)."""
        if self._sync_encoder_dtype(self._encoder_device(x.device)):
            with torch.autocast("cpu", enabled=False):
                return self._encode(x)
        return self._encode(x)

    def _encode(self, x: torch.Tensor) -> List[torch.Tensor]:
        Z = x.shape[2]
        cz = self.chunk_z
        if cz is None or Z <= cz:
            return self._encode_clip(self._clip(x))
        tpz = self.frame_dup // 2                         # temporal tokens per slice
        step = max(cz - self.chunk_overlap, 1)
        starts = list(range(0, max(Z - cz, 0) + 1, step))
        if starts[-1] + cz < Z:
            starts.append(Z - cz)
        acc: Optional[List[torch.Tensor]] = None
        cnt = torch.zeros(Z * tpz, device=x.device, dtype=torch.float32)
        for s0 in starts:
            outs = self._encode_clip(self._clip(x[:, :, s0:s0 + cz]))
            if acc is None:
                acc = [o.new_zeros(o.shape[:2] + (Z * tpz,) + o.shape[3:], dtype=torch.float32) for o in outs]
            for a, o in zip(acc, outs):
                a[:, :, s0 * tpz:(s0 + cz) * tpz] += o.float()
            cnt[s0 * tpz:(s0 + cz) * tpz] += 1.0
        dt = outs[0].dtype  # type: ignore[possibly-undefined]
        return [(a / cnt.view(1, 1, -1, 1, 1)).to(dt) for a in acc]  # type: ignore[union-attr]

    # ---------------------------------------------------------------- hr (image-mode) path, vjepa_seg helpers
    def _hr_images(self, x: torch.Tensor) -> torch.Tensor:
        from ..vjepa.vjepa_seg import VJEPASegNet
        return VJEPASegNet._hr_images(self, x)  # type: ignore[arg-type]

    def _enc_amp(self, x: torch.Tensor):
        from ..vjepa.vjepa_seg import VJEPASegNet
        return VJEPASegNet._enc_amp(self, x)  # type: ignore[arg-type]

    @torch.no_grad()
    def encode_hr(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Frozen image-mode token maps ``[B, D, Z, Hp*L/16, Wp*L/16]`` of one stream (one per ``hr_layers``), on the
        input's device. Same encoder device / dtype rules as :meth:`encode` (``ANVS_VJEPA_PRIOR_DEVICE``, CPU fp32)."""
        if self.multires is None:
            raise RuntimeError("vjepa_prior: encode_hr needs the multires option")
        if self._sync_encoder_dtype(self._encoder_device(x.device)):
            with torch.autocast("cpu", enabled=False):
                return self._encode_hr(x)
        return self._encode_hr(x)

    def _encode_hr(self, x: torch.Tensor) -> List[torch.Tensor]:
        from ..vjepa.vjepa_seg import VJEPASegNet
        B, Z = x.shape[0], x.shape[2]
        chunk = int(self.multires["hr_chunk"])  # type: ignore[index]
        n_slabs = -(-(B * Z) // chunk)                       # slabs of <= chunk images (balanced along Z)
        zs = max(-(-Z // n_slabs), 1)
        parts: List[List[torch.Tensor]] = []
        with _blocks_upto(self.encoder, max(self.multires["hr_layers"])):  # type: ignore[index]
            for z0 in range(0, Z, zs):
                maps = VJEPASegNet._encode_hr(self, x[:, :, z0:z0 + zs])  # type: ignore[arg-type]
                parts.append([m.to(x.device) for m in maps])
        if len(parts) == 1:
            return parts[0]
        return [torch.cat([p[k] for p in parts], 2) for k in range(len(parts[0]))]

    def forward(self, x: torch.Tensor, level_shapes: Dict[int, Sequence[int]], hr: bool = False
                ) -> Dict[int, torch.Tensor]:
        """``x [B,1,Z,Hp,Wp]`` (the stream's padded encoder input) -> ``{level: tanh(g_l) * P_l(f_l)}`` on the TANDEM
        feature grid ``level_shapes[level] = (Z, Hp/2^l, Wp/2^l)``; with ``hr`` (a stream in ``hr_streams``)
        ``tanh(h_l) * Q_l(f_hr)`` is added at the ``hr_levels``."""
        Z = x.shape[2]
        maps = self._cached("ctx", x, self.encode)
        amp = torch.is_autocast_enabled()
        res: Dict[int, torch.Tensor] = {}
        for i, (lv, f) in enumerate(zip(self.levels, maps)):
            if not amp:
                f = f.float()
            if f.shape[2] != Z:                           # frame_dup > 2: several temporal tokens per slice
                f = F.interpolate(f.float(), size=(Z,) + tuple(f.shape[3:]), mode="trilinear", align_corners=False)
            y = self.proj[str(lv)](f)
            tgt = tuple(int(v) for v in level_shapes[lv])
            if tuple(y.shape[2:]) != tgt:
                y = F.interpolate(y, size=tgt, mode="trilinear", align_corners=False)
            res[lv] = torch.tanh(self.gate[i]).to(y.dtype) * y
        if hr and self.multires is not None:
            hmaps = self._cached("hr", x, self.encode_hr)
            f = hmaps[0] if len(hmaps) == 1 else torch.cat(hmaps, 1)
            if not amp:
                f = f.float()
            for i, lv in enumerate(self.hr_levels):
                y = self.hr_proj[str(lv)](f)
                tgt = tuple(int(v) for v in level_shapes[lv])
                if tuple(y.shape[2:]) != tgt:
                    y = F.interpolate(y, size=tgt, mode="trilinear", align_corners=False)
                y = torch.tanh(self.hr_gate[i]).to(y.dtype) * y
                res[lv] = y if lv not in res else res[lv] + y.to(res[lv].dtype)
        return res


def build_vjepa_prior(p: Dict[str, Any], channels: Sequence[int]) -> VJEPAPrior:
    """Build the prior from a validated ``vjepa_prior`` block (``channels`` = TANDEM channels per level)."""
    from ..vjepa import backbone as BB
    from ..vjepa.vjepa_seg import encoder_fingerprint
    p = dict(p)
    levels = _int_list(p.get("levels", [3, 4]), "levels")
    tiny = p.get("tiny")
    if tiny is True:
        tiny = dict(_TINY_DEFAULT)
    elif tiny in (None, False):
        tiny = None
    else:
        tiny = {**_TINY_DEFAULT, **tiny}
    persist = False
    if tiny is not None:
        persist = bool(tiny.pop("persist", True))
    backbone = str(p.get("backbone", "vjepa2_1_vit_large_384"))
    out_layers = p.get("out_layers")
    if out_layers is None:
        if tiny is not None:
            enc0, _ = BB.build_vjepa21_encoder(tiny=dict(tiny), dtype=torch.float32)
            out_layers = list(enc0.hierarchical_layers)[-len(levels):]
            del enc0
        else:
            out_layers = list(BB.BACKBONES[backbone]["out_layers"])[-len(levels):]
    out_layers = _int_list(out_layers, "out_layers")
    encoder, meta = BB.build_vjepa21_encoder(
        backbone=backbone, checkpoint=p.get("checkpoint"), checkpoint_key=str(p.get("checkpoint_key", "ema_encoder")),
        out_layers=out_layers, dtype=str(p.get("encoder_dtype", "bf16")), freeze=True, tiny=tiny)
    fp = None if persist else encoder_fingerprint(encoder)
    mr = prior_multires_config(p.get("multires"), encoder.hierarchical_layers, len(channels))
    prior = VJEPAPrior(encoder, meta, levels, [int(channels[lv]) for lv in levels],
                       upsample_in=int(p.get("upsample_in", 1)), frame_dup=int(p.get("frame_dup", 2)),
                       gate_init=float(p.get("gate_init", 0.0)), persist_encoder=persist, encoder_fingerprint=fp,
                       chunk_z=p.get("encoder_chunk_z"), chunk_overlap=int(p.get("encoder_chunk_overlap", 4)),
                       multires=mr, hr_level_channels=None if mr is None else [int(channels[lv]) for lv in mr["hr_levels"]])
    if mr is not None:
        prior.meta.update(multires=dict(mr))
    prior.meta.update(levels=levels, encoder_sha256=fp, encoder_in_state_dict=persist,
                      params_frozen=int(sum(t.numel() for t in prior.parameters() if not t.requires_grad)),
                      params_trainable=int(sum(t.numel() for t in prior.parameters() if t.requires_grad)))
    return prior
