"""V-JEPA 2.1 encoder construction.

The official code (MIT, facebookresearch/vjepa2) is a local clone at ``VJEPA_REPO`` (default
``$ACORN_WORK/third_party/vjepa2``) and is imported lazily: the repo root is put on
``sys.path`` only inside :func:`build_vjepa21_encoder`, so ``import anvs`` never touches it. The encoder kwargs mirror
``src/hub/backbones.py::_make_vjepa2_1_model`` verbatim (including the ``use_SiLU``/``wide_SiLU`` spelling, which the
constructor swallows via ``**kwargs``; its defaults ``use_silu=False, wide_silu=True`` are what the checkpoints use).
Pretrained checkpoints are read from ``pretrained/vjepa2_1/`` under the repository root (``$ACORN_REPO``).

Token order (verified empirically with a one-hot tubelet):
``PatchEmbed3D`` = Conv3d(k=s=(2,16,16)) followed by ``flatten(2).transpose(1,2)``, i.e. tokens are (T', H', W') row-major,
so ``tokens.transpose(1,2).reshape(B, D, T', H', W')`` restores the grid.
"""
from __future__ import annotations

import os
import sys
from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

_REPO_ROOT = os.environ.get("ACORN_REPO", os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir] * 4)))
VJEPA_REPO = os.path.join(os.environ.get("ACORN_WORK", "/tmp/acorn_work"), "third_party", "vjepa2")
_PRETRAINED = os.path.join(_REPO_ROOT, "pretrained", "vjepa2_1")

BACKBONES: Dict[str, Dict[str, Any]] = {
    "vjepa2_1_vit_large_384": dict(arch="vit_large", embed_dim=1024, depth=24, out_layers=[5, 11, 17, 23],
                                   default_ckpt=os.path.join(_PRETRAINED, "vjepa2_1_vitl_dist_vitG_384.pt")),
    "vjepa2_1_vit_base_384": dict(arch="vit_base", embed_dim=768, depth=12, out_layers=[2, 5, 8, 11],
                                  default_ckpt=os.path.join(_PRETRAINED, "vjepa2_1_vitb_dist_vitG_384.pt")),
}

# depth -> hierarchical layers hard-coded in the official VisionTransformer (only these depths are supported there)
_HIER = {12: [2, 5, 8, 11], 24: [5, 11, 17, 23], 40: [9, 19, 29, 39], 48: [11, 23, 37, 47]}

PATCH_SIZE = 16
TUBELET_SIZE = 2


def _hub_encoder_kwargs() -> Dict[str, Any]:
    """Verbatim copy of ``vit_encoder_kwargs`` in ``_make_vjepa2_1_model`` (img_size 384, patch 16, 64 frames)."""
    return dict(
        patch_size=PATCH_SIZE,
        img_size=(384, 384),
        num_frames=64,
        tubelet_size=TUBELET_SIZE,
        use_sdpa=True,
        use_SiLU=False,
        wide_SiLU=True,
        uniform_power=False,
        use_rope=True,
        img_temporal_dim_size=1,
        interpolate_rope=True,
    )


def _import_vit():
    if VJEPA_REPO not in sys.path:
        sys.path.insert(0, VJEPA_REPO)
    from app.vjepa_2_1.models import vision_transformer as vit_encoder  # noqa: E402
    return vit_encoder


def _clean_backbone_key(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Same as the hub's ``_clean_backbone_key``: strip "module." and "backbone."."""
    return {k.replace("module.", "").replace("backbone.", ""): v for k, v in state_dict.items()}


def _dtype(d) -> torch.dtype:
    if isinstance(d, torch.dtype):
        return d
    return {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16, "fp16": torch.float16, "float16": torch.float16,
            "fp32": torch.float32, "float32": torch.float32}[str(d)]


def build_vjepa21_encoder(backbone: str = "vjepa2_1_vit_large_384", checkpoint: Optional[str] = None,
                          checkpoint_key: str = "ema_encoder", out_layers: Optional[Sequence[int]] = None,
                          dtype=torch.bfloat16, freeze: bool = True, tiny: Optional[Dict[str, int]] = None,
                          activation_checkpointing: bool = False) -> Tuple[nn.Module, Dict[str, Any]]:
    """Build the official V-JEPA 2.1 ``VisionTransformer`` and load ``checkpoint[checkpoint_key]`` with ``strict=True``.

    ``tiny={'embed_dim', 'depth', 'num_heads'}`` builds a small randomly initialised encoder of the same class (no
    checkpoint) for CPU tests. The official class only defines ``hierarchical_layers`` for depths 12/24/40/48; a tiny
    depth in 1..12 is built as 12 blocks and truncated, with up to four evenly spaced hierarchical layers.

    ``activation_checkpointing`` sets the official constructor flag ``use_activation_checkpointing`` (every block is
    recomputed in backward via non-reentrant ``torch.utils.checkpoint``; the ``out_layers`` norms run outside the
    checkpointed block, so the flag composes with ``out_layers``).
    """
    vit = _import_vit()
    kw = _hub_encoder_kwargs()
    kw["use_activation_checkpointing"] = bool(activation_checkpointing)
    load_report: Dict[str, Any] = {}
    if tiny is not None:
        from functools import partial
        ed, dp, nh = int(tiny["embed_dim"]), int(tiny["depth"]), int(tiny["num_heads"])
        if dp in _HIER:
            hier = list(_HIER[dp])
            build_depth = dp
        else:  # the official class only knows depths 12/24/40/48: build 12 blocks and truncate
            if not 1 <= dp <= 12:
                raise ValueError(f"tiny depth must be in 1..12 or one of {sorted(_HIER)}; got {dp}")
            hier = sorted({int(round((k + 1) * dp / 4)) - 1 for k in range(4)} - {-1})
            build_depth = 12
        outl = list(out_layers) if out_layers is not None else list(hier)
        encoder = vit.VisionTransformer(embed_dim=ed, depth=build_depth, num_heads=nh, mlp_ratio=4, qkv_bias=True,
                                        norm_layer=partial(nn.LayerNorm, eps=1e-6), out_layers=outl, **kw)
        if build_depth != dp:
            encoder.blocks = encoder.blocks[:dp]
            encoder.hierarchical_layers = hier
            encoder.out_layers_distillation = [hier[-1]]
            encoder.norms_block = encoder.norms_block[:len(hier)]
        ckpt_path = None
    else:
        if backbone not in BACKBONES:
            raise ValueError(f"unknown backbone '{backbone}'. Known: {sorted(BACKBONES)}")
        spec = BACKBONES[backbone]
        outl = list(out_layers) if out_layers is not None else list(spec["out_layers"])
        encoder = vit.__dict__[spec["arch"]](out_layers=outl, **kw)
        ed, dp = spec["embed_dim"], spec["depth"]
        ckpt_path = checkpoint or spec["default_ckpt"]
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
        if checkpoint_key not in ck:
            raise KeyError(f"checkpoint {ckpt_path} has no key '{checkpoint_key}' (keys: {sorted(ck)})")
        sd = _clean_backbone_key(ck[checkpoint_key])
        res = encoder.load_state_dict(sd, strict=True)  # raises on any missing/unexpected key
        load_report = dict(missing_keys=list(res.missing_keys), unexpected_keys=list(res.unexpected_keys),
                           n_tensors=len(sd))
        del ck, sd
    bad = [i for i in outl if i not in encoder.hierarchical_layers]
    if bad:
        raise ValueError(f"out_layers {bad} not in the encoder's hierarchical layers {encoder.hierarchical_layers}")
    if freeze:
        encoder.requires_grad_(False)
        encoder.eval()
        encoder.to(_dtype(dtype))
    meta = dict(backbone=("tiny" if tiny is not None else backbone), embed_dim=ed, depth=dp, out_layers=outl,
                patch_size=PATCH_SIZE, tubelet_size=TUBELET_SIZE,
                n_params=int(sum(p.numel() for p in encoder.parameters())), checkpoint=ckpt_path,
                checkpoint_key=(checkpoint_key if tiny is None else None), dtype=str(_dtype(dtype)) if freeze else
                "float32", activation_checkpointing=bool(activation_checkpointing), **load_report)
    return encoder, meta


def tokens_to_map(tokens: torch.Tensor, t: int, h: int, w: int) -> torch.Tensor:
    """``[B, N=t*h*w, D]`` -> ``[B, D, t, h, w]`` (token order (T', H', W') row-major, as PatchEmbed3D.flatten(2))."""
    B, N, D = tokens.shape
    if N != t * h * w:
        raise ValueError(f"token count {N} != t*h*w = {t}*{h}*{w}")
    return tokens.transpose(1, 2).reshape(B, D, t, h, w)


def encode_clip(encoder: nn.Module, clip: torch.Tensor, out_layers: Optional[Sequence[int]] = None
                ) -> List[torch.Tensor]:
    """Frozen forward of a video clip ``[B,3,T,H,W]`` (T >= 2, even; H, W multiples of 16).

    Returns one ``[B, D, T//2, H//16, W//16]`` map per requested out layer (same order as ``out_layers``).
    Runs under ``torch.no_grad()`` and bf16 autocast on CUDA (on CPU: autocast in the weights' dtype when bf16/fp16).
    """
    B, C, T, H, W = clip.shape
    if T < 2 or T % TUBELET_SIZE or H % PATCH_SIZE or W % PATCH_SIZE:
        raise ValueError(f"clip {tuple(clip.shape)}: need even T >= 2 and H, W divisible by {PATCH_SIZE}")
    if out_layers is not None and list(out_layers) != list(encoder.out_layers):
        prev = encoder.out_layers
        encoder.out_layers = list(out_layers)
    else:
        prev = None
    p = next(encoder.parameters())
    x = clip.to(device=p.device, dtype=p.dtype)
    if x.is_cuda:
        amp = torch.autocast("cuda", dtype=torch.bfloat16)
    elif p.dtype in (torch.bfloat16, torch.float16):  # CPU: RoPE rotates q/k in fp32, autocast re-unifies q/k/v dtypes
        amp = torch.autocast("cpu", dtype=p.dtype)
    else:
        amp = nullcontext()
    try:
        with torch.no_grad(), amp:
            outs = encoder(x)
    finally:
        if prev is not None:
            encoder.out_layers = prev
    t, h, w = T // TUBELET_SIZE, H // PATCH_SIZE, W // PATCH_SIZE
    return [tokens_to_map(o, t, h, w) for o in outs]
