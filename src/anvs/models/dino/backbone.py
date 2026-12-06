"""DINOv2 / DINOv3 image encoders for ``dino_seg``.

The official code is cloned (not pip-installed) at ``DINOV2_REPO`` (Apache-2.0, facebookresearch/dinov2) and
``DINOV3_REPO`` (DINOv3 License, facebookresearch/dinov3), by default under ``$ACORN_WORK/third_party/``. The pretrained
models are built through the repos' own torch.hub entry points (``torch.hub.load(<repo>, 'dinov2_vitl14' |
'dinov3_vitl16', source='local', pretrained=False)``, i.e. offline, nothing is fetched) and the weights are then loaded
from the local file with ``strict=True``. The hub cache of this module is ``HUB_DIR`` (= ``pretrained/dinov2`` under the
repository root ``$ACORN_REPO``; torch.hub's layout ``<hub_dir>/checkpoints/<file>``), see
:func:`download_dinov2_weights`.

Geometry (the one non-obvious part): a slice of in-plane size ``H`` (raw pixels) is lifted by ``L`` (bilinear,
``align_corners=False``), padded at the high end (replicate) to a multiple of the patch ``P`` and encoded; token ``i``
then covers lifted pixels ``[P i, P i + P)``, whose centre is raw pixel ``(P i + P/2) / L - 1/2``. The decoder grid has
stride ``S = 16 / L`` raw pixels, cell ``j`` centred at ``S j + (S - 1)/2`` (the stem/decoder convention of
:mod:`anvs.models.vjepa.vjepa_seg`). Solving for the token coordinate gives ``u(j) = (j + 1/2) * 16 / P - 1/2`` for both
lifts -- independent of the padding and exact for ``P = 16`` (``u = j``, identity). :func:`resample_tokens` samples the
token map bilinearly at ``u(j)`` (separable interpolation matrices; always interior, no extrapolation).
"""
from __future__ import annotations

import os
import sys
from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.environ.get("ACORN_REPO", os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir] * 4)))
_THIRD_PARTY = os.path.join(os.environ.get("ACORN_WORK", "/tmp/acorn_work"), "third_party")
DINOV2_REPO = os.path.join(_THIRD_PARTY, "dinov2")
DINOV3_REPO = os.path.join(_THIRD_PARTY, "dinov3")
HUB_DIR = os.path.join(_REPO_ROOT, "pretrained", "dinov2")
DINOV2_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth"
# sha256 of the downloaded file (1 217 586 395 bytes); checked by :func:`download_dinov2_weights`
DINOV2_VITL14_SHA256 = "d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428"
GRID = 16  # V-JEPA decoder token stride in raw pixels at lift 1 (the decoder grid is GRID / lift)

BACKBONES: Dict[str, Dict[str, Any]] = {
    "dinov2_vitl14": dict(family="dinov2", repo=DINOV2_REPO, hub_fn="dinov2_vitl14", patch_size=14, embed_dim=1024,
                          depth=24, num_heads=16, out_layers=[5, 11, 17, 23], n_extra_tokens=0,
                          default_ckpt=os.path.join(HUB_DIR, "checkpoints", "dinov2_vitl14_pretrain.pth")),
    # gated weights: no default file, ``checkpoint`` is required and must be the ORIGINAL-format .pth
    # (dinov3_vitl16_pretrain_lvd1689m-*.pth from Meta's DINOv3 download form). The Hugging Face repo
    # facebook/dinov3-vitl16-pretrain-lvd1689m ships Transformers-format model.safetensors (DINOv3ViTModel key
    # names), which this native hub DinoVisionTransformer cannot load; such files are rejected explicitly.
    "dinov3_vitl16": dict(family="dinov3", repo=DINOV3_REPO, hub_fn="dinov3_vitl16", patch_size=16, embed_dim=1024,
                          depth=24, num_heads=16, out_layers=[5, 11, 17, 23], n_extra_tokens=4, default_ckpt=None),
}


def _dtype(d) -> torch.dtype:
    if isinstance(d, torch.dtype):
        return d
    return {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16, "fp16": torch.float16, "float16": torch.float16,
            "fp32": torch.float32, "float32": torch.float32}[str(d)]


def _import_repo(repo: str) -> None:
    if not os.path.isdir(repo):
        raise FileNotFoundError(f"DINO code repo not found at {repo} (git clone the official repository there)")
    if repo not in sys.path:
        sys.path.insert(0, repo)


def download_dinov2_weights() -> str:
    """One-off: fetch the DINOv2 ViT-L/14 weights into the hub cache ``HUB_DIR/checkpoints`` and verify the sha256."""
    import hashlib

    path = BACKBONES["dinov2_vitl14"]["default_ckpt"]
    if not os.path.isfile(path):
        torch.hub.set_dir(HUB_DIR)
        torch.hub.load_state_dict_from_url(DINOV2_URL, model_dir=os.path.dirname(path), map_location="cpu",
                                           progress=False)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    if h.hexdigest() != DINOV2_VITL14_SHA256:
        raise RuntimeError(f"{path}: sha256 {h.hexdigest()} != recorded {DINOV2_VITL14_SHA256}")
    return path


def _tiny_encoder(family: str, patch_size: int, tiny: Dict[str, int]) -> nn.Module:
    ed, dp, nh = int(tiny["embed_dim"]), int(tiny["depth"]), int(tiny["num_heads"])
    if family == "dinov2":
        _import_repo(DINOV2_REPO)
        from functools import partial

        from dinov2.layers import MemEffAttention  # noqa: E402
        from dinov2.layers.block import NestedTensorBlock  # noqa: E402
        from dinov2.models.vision_transformer import DinoVisionTransformer  # noqa: E402

        # same constructor arguments as the hub's vit_large (img 518, init_values 1, mlp ffn, offset 0.1)
        enc = DinoVisionTransformer(img_size=518, patch_size=patch_size, embed_dim=ed, depth=dp, num_heads=nh,
                                    mlp_ratio=4, init_values=1.0, ffn_layer="mlp", block_chunks=0,
                                    num_register_tokens=0, interpolate_antialias=False, interpolate_offset=0.1,
                                    block_fn=partial(NestedTensorBlock, attn_class=MemEffAttention))
        enc.init_weights()
        return enc
    _import_repo(DINOV3_REPO)
    from dinov3.models.vision_transformer import DinoVisionTransformer  # noqa: E402

    # same constructor arguments as the hub's dinov3_vitl16 except the size
    enc = DinoVisionTransformer(img_size=224, patch_size=patch_size, in_chans=3, pos_embed_rope_base=100,
                                pos_embed_rope_normalize_coords="separate", pos_embed_rope_rescale_coords=2,
                                pos_embed_rope_dtype="fp32", embed_dim=ed, depth=dp, num_heads=nh, ffn_ratio=4,
                                qkv_bias=True, drop_path_rate=0.0, layerscale_init=1.0e-05,
                                norm_layer="layernormbf16", ffn_layer="mlp", ffn_bias=True, proj_bias=True,
                                n_storage_tokens=4, mask_k_bias=True)
    enc.init_weights()
    return enc


def build_dino_encoder(backbone: str = "dinov2_vitl14", checkpoint: Optional[str] = None,
                       out_layers: Optional[Sequence[int]] = None, dtype=torch.bfloat16,
                       tiny: Optional[Dict[str, int]] = None) -> Tuple[nn.Module, Dict[str, Any]]:
    """Build a frozen DINO ViT (eval, requires_grad False, ``dtype`` weights).

    Pretrained: the hub entry point of the local repo with ``pretrained=False`` + ``load_state_dict(strict=True)`` from
    ``checkpoint`` (default per backbone; DINOv3 has none -- gated). ``tiny={'embed_dim','depth','num_heads'}`` builds
    a small randomly initialised encoder of the same class and patch size (tests; DINOv3 code path)."""
    if backbone not in BACKBONES:
        raise ValueError(f"unknown dino backbone '{backbone}'. Known: {sorted(BACKBONES)}")
    spec = BACKBONES[backbone]
    P = int(spec["patch_size"])
    load_report: Dict[str, Any] = {}
    if tiny is not None:
        enc = _tiny_encoder(spec["family"], P, tiny)
        ed, dp = int(tiny["embed_dim"]), int(tiny["depth"])
        default_outl = sorted({int(round((k + 1) * dp / 4)) - 1 for k in range(4)} - {-1})
        ckpt_path = None
    else:
        ckpt_path = checkpoint or spec["default_ckpt"]
        if not ckpt_path:
            raise ValueError(f"dino backbone '{backbone}' has gated weights and no default file: set "
                             f"params.checkpoint to the downloaded .pth")
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"dino checkpoint not found: {ckpt_path}")
        if str(ckpt_path).endswith(".safetensors"):
            raise ValueError(f"dino checkpoint {ckpt_path}: .safetensors (Hugging Face Transformers format, e.g. "
                             f"facebook/dinov3-vitl16-pretrain-lvd1689m) is not supported; pass the original-format "
                             f".pth from the official download (DINOv3: Meta's download form; DINOv2: "
                             f"dl.fbaipublicfiles.com), whose keys match the native hub model")
        _import_repo(spec["repo"])
        enc = torch.hub.load(spec["repo"], spec["hub_fn"], source="local", pretrained=False, trust_repo=True)
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
        if isinstance(sd, dict) and "model" in sd and not any(k.startswith("blocks.") for k in sd):
            sd = sd["model"]
        sd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()}
        res = enc.load_state_dict(sd, strict=True)  # raises on any missing/unexpected key
        load_report = dict(missing_keys=list(res.missing_keys), unexpected_keys=list(res.unexpected_keys),
                           n_tensors=len(sd))
        del sd
        ed, dp = int(spec["embed_dim"]), int(spec["depth"])
        default_outl = list(spec["out_layers"])
    outl = [int(i) for i in (out_layers if out_layers is not None else default_outl)]
    bad = [i for i in outl if not 0 <= i < len(enc.blocks)]
    if bad or not outl:
        raise ValueError(f"out_layers {outl}: need block indices in [0, {len(enc.blocks)})")
    if getattr(enc, "chunked_blocks", False):
        raise ValueError("chunked DINOv2 blocks are not supported (hub models use block_chunks=0)")
    enc.requires_grad_(False)
    enc.eval()
    enc.to(_dtype(dtype))
    meta = dict(backbone=("tiny_" + spec["family"] if tiny is not None else backbone), family=spec["family"],
                embed_dim=ed, depth=dp, out_layers=outl, patch_size=P,
                n_params=int(sum(p.numel() for p in enc.parameters())), checkpoint=ckpt_path,
                dtype=str(_dtype(dtype)), **load_report)
    return enc, meta


def _interp_matrix(n_dst: int, n_src: int, patch: int, device, dtype=torch.float32) -> torch.Tensor:
    """[n_dst, n_src] bilinear weights sampling the token axis at ``u(j) = (j + 1/2) * GRID / patch - 1/2``."""
    j = torch.arange(n_dst, device=device, dtype=torch.float64)
    u = ((j + 0.5) * GRID / patch - 0.5).clamp(0.0, n_src - 1.0)
    i0 = u.floor().long().clamp(max=n_src - 1)
    i1 = (i0 + 1).clamp(max=n_src - 1)
    w1 = u - i0.double()
    M = torch.zeros(n_dst, n_src, device=device, dtype=torch.float64)
    M[torch.arange(n_dst, device=device), i0] += 1.0 - w1
    M[torch.arange(n_dst, device=device), i1] += w1
    return M.to(dtype)


def resample_tokens(tok: torch.Tensor, out_hw: Tuple[int, int], patch: int) -> torch.Tensor:
    """``[N, D, h, w]`` token map (stride ``patch`` in lifted px) -> ``[N, D, out_h, out_w]`` on the decoder grid
    (float32). Identity for ``patch == GRID``."""
    oh, ow = int(out_hw[0]), int(out_hw[1])
    if patch == GRID:
        return tok[..., :oh, :ow].float()
    Mh = _interp_matrix(oh, tok.shape[-2], patch, tok.device)
    Mw = _interp_matrix(ow, tok.shape[-1], patch, tok.device)
    return torch.einsum("ndhw,Hh,Ww->ndHW", tok.float(), Mh, Mw)


def encode_slices(encoder: nn.Module, img: torch.Tensor, out_layers: Sequence[int], patch: int, lift: int,
                  out_hw: Tuple[int, int]) -> List[torch.Tensor]:
    """Frozen per-image forward. ``img [N, 3, H, W]`` (raw resolution) -> one ``[N, D, out_h, out_w]`` float32 map per
    out layer, on the decoder grid of stride ``GRID / lift``. Lift (bilinear), high-end replicate pad to a multiple of
    ``patch``, ``get_intermediate_layers(n=out_layers, reshape=True, norm=True)``, :func:`resample_tokens`. Runs under
    ``no_grad`` and bf16 autocast on CUDA (CPU: the weights' dtype when bf16/fp16)."""
    p = next(encoder.parameters())
    x = img.to(device=p.device, dtype=torch.float32)
    if lift > 1:
        x = F.interpolate(x, scale_factor=(lift, lift), mode="bilinear", align_corners=False)
    H, W = x.shape[-2:]
    ph, pw = (-H) % patch, (-W) % patch
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="replicate")
    x = x.to(p.dtype)
    if x.is_cuda:
        amp = torch.autocast("cuda", dtype=torch.bfloat16)
    elif p.dtype in (torch.bfloat16, torch.float16):
        amp = torch.autocast("cpu", dtype=p.dtype)
    else:
        amp = nullcontext()
    with torch.no_grad(), amp:
        outs = encoder.get_intermediate_layers(x, n=list(out_layers), reshape=True, norm=True)
    return [resample_tokens(o, out_hw, patch) for o in outs]
