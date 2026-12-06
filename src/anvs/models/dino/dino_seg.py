"""``dino_seg``: frozen DINOv2-L/14 (or DINOv3-L/16) per-slice dense features + the ``vjepa_seg`` decoder.

DINO has no temporal axis, so every slice is encoded as an independent image (a 2D counterpart of the video encoder of
:mod:`anvs.models.vjepa.vjepa_seg`, called "the video model" below):

1. **Adapter** ``Conv3d(C_in -> 3, k=1)``, init (ref, ref, aux) and frozen -- inherited from the video model.
2. The ``B*Z`` slices are encoded in chunks of ``slice_chunk`` images by :func:`.backbone.encode_slices`: in-plane lift
   ``dino_lift`` (1: stride 14 raw px, default, like-for-like token budget with the video model; 2: stride 7), high-end
   replicate pad to a multiple of the patch, ``get_intermediate_layers(n=out_layers, reshape=True)`` (final norm
   applied), and an exact centre-aligned bilinear resampling of the token grid onto the video model's decoder grid of
   stride ``16 / dino_lift`` (16 = its default grid; 8 with lift 2, where the decoder then starts at stride 8). For
   DINOv3 (patch 16) the resampling is the identity.
3. **Decoder**: :class:`anvs.models.vjepa.vjepa_seg.VJEPASegNet` itself (this net subclasses it and overrides only
   ``_encode``), so the level projections, level scales, CNN stem, up-blocks and head -- and their initialisation -- are
   the video model's (with ``dino_lift 2`` the up-path is its ``upsample_in 2`` path, starting at stride 8). The
   frozen-encoder plumbing (no state-dict persistence of the pretrained encoder, sha256 fingerprint buffer
   ``net.encoder_fp`` checked on load, eval mode kept while the wrapper trains, one-sample-at-a-time no-grad inference)
   is inherited too.

Because each slice is encoded independently, permuting the slices permutes the encoder feature maps exactly (the
decoder's (3,3,3) convolutions then mix neighbouring slices, as in the video model).
"""
from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn as nn

from ..baselines._common import TensorSegWrapper, check_params, count_params
from ..registry import register_model
from ..vjepa.vjepa_seg import ENC_ATTR, VJEPASegNet, encoder_fingerprint
from . import backbone as DB

PARAM_KEYS = ("backbone", "checkpoint", "out_layers", "in_channels", "dino_lift", "decoder_ch", "stem_ch",
              "encoder_dtype", "freeze", "pad_mode", "slice_chunk", "tiny")
_TINY_DEFAULT = dict(embed_dim=32, depth=2, num_heads=2)


class DinoSegNet(VJEPASegNet):
    """The ``vjepa_seg`` net with the video encoder replaced by a per-slice DINO image encoder (``_encode`` only)."""

    def __init__(self, encoder: nn.Module, meta: Dict[str, Any], dino_lift: int = 1, slice_chunk: int = 32,
                 **kw: Any) -> None:
        if dino_lift not in (1, 2):
            raise ValueError(f"dino_seg: dino_lift must be 1 or 2, got {dino_lift}")
        if slice_chunk < 1:
            raise ValueError(f"dino_seg: slice_chunk must be >= 1, got {slice_chunk}")
        # upsample_in = dino_lift makes the inherited decoder start at stride 16 / dino_lift (the lift-2 path)
        super().__init__(encoder, meta, upsample_in=int(dino_lift), frame_dup=1, freeze=True, **kw)
        self.dino_lift = int(dino_lift)
        self.slice_chunk = int(slice_chunk)
        self.patch_size = int(meta["patch_size"])
        self.out_layers = [int(i) for i in meta["out_layers"]]

    def _encode(self, x: torch.Tensor) -> List[torch.Tensor]:  # type: ignore[override]
        """x [B,C_in,Z,H,W] -> list of level maps [B,D,Z,H/s,W/s] (s = 16 / dino_lift), float32."""
        B, _, Z, H, W = x.shape
        s = self.enc_stride
        if H % s or W % s:
            raise ValueError(f"dino_seg: H, W must be multiples of {s}, got {tuple(x.shape)}")
        out_hw = (H // s, W // s)
        with torch.no_grad():
            a = self.adapter(x.float() if not torch.is_autocast_enabled() else x).float()  # [B,3,Z,H,W]
            img = a.permute(0, 2, 1, 3, 4).reshape(B * Z, 3, H, W)
            levels: List[List[torch.Tensor]] = [[] for _ in self.out_layers]
            for c0 in range(0, B * Z, self.slice_chunk):
                outs = DB.encode_slices(self.encoder, img[c0:c0 + self.slice_chunk], self.out_layers,
                                        self.patch_size, self.dino_lift, out_hw)
                for lv, o in zip(levels, outs):
                    lv.append(o)
            maps = []
            for lv in levels:
                m = torch.cat(lv, 0)  # [B*Z, D, h, w]
                maps.append(m.reshape(B, Z, m.shape[1], out_hw[0], out_hw[1]).permute(0, 2, 1, 3, 4).contiguous())
        return maps


def _int_list(v: Any) -> List[int]:
    return [int(t) for t in v]


@register_model("dino_seg")
def build_dino_seg(params: Dict[str, Any]) -> nn.Module:
    """params: backbone (dinov2_vitl14 | dinov3_vitl16), checkpoint (default: the DINOv2 hub-cache file; required
    for DINOv3), out_layers=[5,11,17,23], in_channels=2, dino_lift=1 (1 | 2), decoder_ch=192, stem_ch=[24,48,96],
    encoder_dtype=bf16, freeze=true (only), pad_mode=replicate, slice_chunk=32 (images per encoder call); hidden
    test-only ``tiny`` (True or {embed_dim, depth, num_heads[, persist]}) builds a small random encoder of the
    backbone's class and patch size."""
    check_params(params, PARAM_KEYS, "dino_seg")
    backbone = str(params.get("backbone", "dinov2_vitl14"))
    if params.get("freeze", True) is not True:
        raise ValueError("dino_seg: only the frozen encoder is implemented (freeze: true)")
    tiny = params.get("tiny")
    if tiny is True:
        tiny = dict(_TINY_DEFAULT)
    elif tiny in (None, False):
        tiny = None
    elif isinstance(tiny, dict):
        tiny = {**_TINY_DEFAULT, **tiny}
    else:
        raise ValueError(f"dino_seg: tiny must be true/false or a dict, got {tiny!r}")
    tiny_persist = True
    if tiny is not None:
        tiny_persist = bool(tiny.pop("persist", True))
    out_layers = params.get("out_layers")
    enc_dtype = str(params.get("encoder_dtype", "bf16"))
    encoder, meta = DB.build_dino_encoder(backbone=backbone, checkpoint=params.get("checkpoint"),
                                          out_layers=None if out_layers is None else _int_list(out_layers),
                                          dtype=enc_dtype, tiny=tiny)
    cin = int(params.get("in_channels", 2))
    lift = int(params.get("dino_lift", 1))
    persist = tiny is not None and tiny_persist  # the pretrained encoder is rebuilt from its file, never saved
    fp = None if persist else encoder_fingerprint(encoder)
    decoder_ch = int(params.get("decoder_ch", 192))
    net = DinoSegNet(encoder, meta, dino_lift=lift, slice_chunk=int(params.get("slice_chunk", 32)),
                     in_channels=cin, decoder_ch=decoder_ch, stem_ch=_int_list(params.get("stem_ch", [24, 48, 96])),
                     persist_encoder=persist, encoder_fingerprint=fp)
    hw_div = max(16, 2 ** (len(net.stem_ch) - 1))
    min_hw = 2 * net.enc_stride
    n_frozen = sum(p.numel() for p in net.parameters() if not p.requires_grad)
    n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
    model = TensorSegWrapper(net, cin, (1, hw_div, hw_div), "dino_seg",
                             spec={"backbone": meta["backbone"], "family": meta["family"],
                                   "embed_dim": meta["embed_dim"], "depth": meta["depth"],
                                   "out_layers": meta["out_layers"], "patch_size": meta["patch_size"],
                                   "checkpoint": meta.get("checkpoint"), "dino_lift": lift,
                                   "token_stride_raw": meta["patch_size"] / lift, "decoder_stride": net.enc_stride,
                                   "decoder_ch": decoder_ch, "stem_ch": net.stem_ch, "encoder_dtype": meta["dtype"],
                                   "freeze": True, "slice_chunk": net.slice_chunk,
                                   "encoder_in_state_dict": persist, "encoder_sha256": fp,
                                   "params_frozen": int(n_frozen), "params_trainable": int(n_train),
                                   "params_total": int(count_params(net))},
                             min_size=(1, min_hw, min_hw), pad_mode=params.get("pad_mode", "replicate"))
    if not persist:
        prefix = f".{ENC_ATTR}."

        def _ignore_encoder_keys(module: nn.Module, incompatible: Any) -> None:
            # the frozen pretrained weights are rebuilt from the file, never loaded from a run checkpoint
            incompatible.missing_keys[:] = [k for k in incompatible.missing_keys if prefix not in f".{k}"]

        model.register_load_state_dict_post_hook(_ignore_encoder_keys)
    return model
