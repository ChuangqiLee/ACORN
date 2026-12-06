"""TANDEM network: native-grid dual 2.5D encoders + world-space alignment (NGE+WSA), spacing-aware slice
SSM (SAS), sequence-as-rater heads (RATER), sub-slice occupancy (SOV), SSN uncertainty (CAL) and a laterality prompt
(SIDE). Registered in ``anvs.models.registry`` as ``'tandem'``.
ACORN-K (:mod:`.tandem_k`) is built on its modules.

Forward contract (``anvs.contracts``): ``out = model(batch)`` with ``batch`` a python list of sample dicts. Each sample's
``ref`` and optional ``aux`` stay on their own grids; ``aux_to_ref`` is the voxel(aux)->voxel(ref) matrix in the project's
(x, y, z) = (W, H, Z) index order. Returns a dict:

=================  =====================================================================================================
``ref_logits``     ``[B,1,Z,H,W]`` ref-style (e.g. T1-style) logits on the ref grid
``aux_logits``     ``[B,1,Z',H',W']`` aux-style logits on the aux grid (``None`` if no sample has an aux grid)
``latent_logits``  ``[B,1,Z,H,W]`` latent consensus logits ``L`` on the ref grid
``occ``            ``[B,1,Z,H,W]`` sub-slice occupancy in [0,1] (``None`` when ``sov`` is off); ``occ_logits`` its logits
``ssn``            ``{'mean','cov_factor','cov_diag','scale'}`` (``None`` when ``ssn`` is off); see ``heads.ssn_sample``
``rater``          ``{'D_ref','D_aux'}`` rater offsets (``None`` when ``rater`` is off)
``ref_shapes``     per-sample (Z,H,W) of the ref grid; ``aux_shapes`` the same for aux (``None`` entries when absent)
``aux_to_ref_eff`` ``[B,4,4]`` float64 effective aux->ref voxel map (incl. learned delta; detached)
``drop``           per-sample sequence state: ``'none'`` | ``'ref'`` (ref image not used) | ``'aux'`` (aux image not used)
``ds_logits``      ``deep_supervision``: ``[logits_s2, logits_s4]`` (fine -> coarse) ``[B,1,Z,ceil(H/2^k),ceil(W/2^k)]``
                   raw decoder logits of ``d_1`` / ``d_2`` on the ref grid (``None`` when off)
=================  =====================================================================================================

Only with ``model(batch, return_latent=True | [levels])`` (``train.xinput_distill.latent``; default off, outputs
otherwise unchanged): ``latent_feats`` ``{l: [B,C_l,Z,ceil(H/2^l),ceil(W/2^l)]}`` -- the fused ref-grid encoder features of
level ``l`` exactly as the decoder reads them (after WSA fusion, the SAS stage of that level and, at the last level, the
side FiLM), cropped to the part of the level grid that covers the sample's ref grid -- and ``latent_shapes``
``{l: [per-sample (Z, H_l, W_l)]}``. ``True`` means levels ``LATENT_LEVELS`` = (3, 4).

When the samples of a batch have different shapes, every output is stacked with zero padding at the high end of each
axis (the engine convention; crop with ``ref_shapes``/``aux_shapes``).  Samples with identical geometry and sequence
state are processed together; the network has no batch-coupled layers, so grouping does not change the result.

Acquisition student: a sample may carry ``ref_native`` (a SeqDict:
the reference series re-sliced onto its OWN grid, e.g. a simulated thick or oblique acquisition) and
``ref_native_to_ref`` (voxel(ref_native) -> voxel(ref), (x, y, z)). The reference grid (``ref``: shape, affine, spacing,
z_mm, labels) stays the canvas -- the ``drop='ref'`` semantics -- and ``ref['image']`` is NOT read: the reference
family's encoder reads ``ref_native`` on its native grid (its own slice spacing for the spacing gate) and its features
are warped onto the canvas by WSA like the aux stream's (valid map, nearest-slab z; the fusion's z-offset channel takes
the aux offset when the aux is used, else the reference's). An identity map with the canvas shape reads
``ref_native['image']`` on the canvas directly (bit for bit the ordinary path with that image). Without ``ref_native``
nothing changes. Not supported with ``learned_delta`` or ``fusion='input_concat'`` (raises).

Sequence handling. Encoders, absent embeddings and rater heads are keyed by sequence *family* (``t1`` / ``t2``, see
:func:`seq_family`) rather than by role, so a T2-only case whose reference grid is its T2 grid reads
exactly like a "T1 dropped" training sample.  With ref = T1 and aux = T2 this is the same as separate ref/aux
encoders.  Sequence dropout (training only, both present): both 0.6 / ref-only 0.2 / aux-only 0.2.  When the ref
image is dropped (or ``drop='ref'`` at evaluation) the model still outputs ``ref_logits`` on the ref grid from the aux
features warped onto it; when the aux image is dropped it still outputs ``aux_logits`` on the aux grid.

Option ``vjepa_prior`` (``vjepa_prior.py``; ``None`` = plain TANDEM): a frozen V-JEPA 2.1
encoder (one instance shared by both streams) encodes every *used* stream on its own padded native grid; per level in
``vjepa_prior.levels`` (3, 4) a projection + GroupNorm, resized to that level's feature grid and scaled by
``tanh(g_l)`` (one zero-initialised scalar per level, shared by both streams), is added inside the stream's encoder right
after that level's stage, i.e. before world-space alignment. A dropped stream contributes no prior.
Option ``vjepa_prior.multires``: the streams in ``multires.hr_streams`` (default [t1]: by the
family of the encoder the stream feeds, so the encoder trained with the hr prior always gets it, whatever the ref
sequence; role values ref/aux/primary are also accepted) also get the stride-8 image-mode prior at
``multires.hr_levels`` (2, 3) through the same injection hook; ``_encode_stream`` passes the encoder family and role. Outputs are otherwise unchanged (all gates 0 = plain TANDEM).

Pseudo-3-D options (all off by default = the network above, state_dict unchanged):
``conv3d_from_level`` (P3D residual blocks in both encoders and P3D convs in the decoder at levels >= L0; z stride stays 1),
``tp_gate`` ('none' | 'spacing': per-block slice-thickness gate ``exp(a log(s/s_ref) + b)`` of the through-plane conv; the
ref encoder, the shared input-concatenation encoder and the decoder get the ref spacing ``ref.spacing[2]``, the aux encoder the aux spacing
``aux.spacing[2]``, both per sample) and ``deep_supervision`` (1x1x1 logit heads on the stride-2/4 decoder outputs ->
``out['ds_logits']``, supervised by the ``tandem`` loss term ``seg_ds``).
"""
from __future__ import annotations

import dataclasses
import math
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..registry import register_model
from .encoder import Encoder2p5D
from .heads import Decoder2D, OccupancyHead, RaterHead, SideFiLM, SSNHead, ssn_sample
from .sas import SASStage, SAS_VARIANTS
from .wsa import (AVAIL_BOTH, AVAIL_T1_ONLY, AVAIL_T2_ONLY, FAMILIES, DeltaHead, FusionBlock, delta_voxel_map,
                  inv_affine, theta_from_voxel_map, to_xyz_order, valid_map, warp)

__all__ = ["TandemConfig", "TandemNet", "build_tandem", "seq_family", "count_parameters"]

Shape3 = Tuple[int, int, int]
LATENT_LEVELS: Tuple[int, ...] = (3, 4)   # default levels of ``return_latent=True``


# --------------------------------------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------------------------------------
@dataclass
class TandemConfig:
    """All ``model.params`` of the ``tandem`` model (unknown keys raise)."""

    # encoder (NGE)
    channels: Tuple[int, ...] = (32, 64, 128, 256, 320)
    blocks: Tuple[int, ...] = (1, 2, 2, 3, 4)
    tp_conv: bool = True                  # residual depthwise 3x1x1 after every encoder stage
    decoder_convs: int = 2
    encoder_assignment: str = "family"    # 'family' (encoder per sequence family) | 'role' (ref encoder / aux encoder)
    # alignment / fusion (WSA)
    fusion: str = "wsa"                   # 'wsa' | 'input_concat' (ablation: aux resampled + concatenated at input)
    wsa_z: str = "linear"                 # 'linear' (trilinear) | 'nearest' (bilinear in-plane, nearest slab, +|dz| channel)
    avail_embed: bool = True
    learned_delta: bool = False
    delta_max_rot_deg: float = 5.0
    delta_max_trans_mm: float = 5.0
    seq_dropout: Tuple[float, float, float] = (0.6, 0.2, 0.2)   # P(both), P(ref only), P(aux only)
    # SAS
    sas: str = "ssm"                      # 'ssm' | 'attn' | 'conv3d' | 'gatedcnn' | 'none'
    sas_levels: Tuple[int, ...] = (3, 4)
    sas_depth: int = 1
    sas_state: int = 16
    sas_expand: float = 1.0
    sas_spacing_aware: bool = True
    sas_discretization: str = "zoh"       # 'zoh' (exact hold, default) | 'euler' (dt*B*x, Mamba's simplified rule)
    sas_abs_pe: bool = True
    s_ref: float = 6.5
    sas_chunk: int = 16
    dt_min: float = 0.02
    dt_max: float = 0.5
    # RATER
    rater: bool = True
    rater_max_offset: float = 3.0
    rater_band: bool = False
    rater_anchor: Optional[str] = None    # None (symmetric) | 't1' / 't2' (that family's offset fixed to 0)
    # SOV / CAL / SIDE
    sov: bool = True
    ssn: bool = True
    ssn_rank: int = 10
    ssn_scale: int = 4
    side: bool = True
    side_dropout: float = 0.0             # extra in-model side dropout; the dataset already applies p_side_unknown=0.3
    side_frame: str = "image"             # 'image' (token = image half containing the tumour) | 'patient' (L/R)
    side_axis: str = "raw"                # 'raw' (argmax of the spacing-weighted world-x row; can pick the z axis on oblique
                                          # thick slabs) | 'cosine' (direction cosines)
    # misc
    index_order: str = "xyz"              # voxel-vector order of affines/aux_to_ref ('xyz' = project convention)
    checkpoint: bool = False              # activation checkpointing of encoders/decoder (saves memory, ~30 % slower)
    # optional frozen V-JEPA 2.1 token prior (None = plain TANDEM); keys: vjepa_prior.PRIOR_KEYS
    vjepa_prior: Optional[Dict[str, Any]] = None
    # pseudo-3-D body; all off by default
    conv3d_from_level: Optional[int] = None   # P3D blocks (in-plane + through-plane conv) at levels >= this
    tp_gate: str = "none"                     # 'none' | 'spacing' (slice-thickness gate of the through-plane convs)
    deep_supervision: bool = False            # logit heads on decoder d_1 / d_2 -> out['ds_logits']
    # 'none' (default) | 'reliability' (per-voxel softmax weights over the
    # family slots in every FusionBlock, zero-initialised = the default block at init; needs fusion='wsa')
    fusion_gate: str = "none"

    @classmethod
    def from_params(cls, params: Optional[Dict[str, Any]]) -> "TandemConfig":
        params = dict(params or {})
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(params) - names)
        if unknown:
            raise ValueError(f"unknown tandem params {unknown}; known: {sorted(names)}")
        for k in ("channels", "blocks", "sas_levels", "seq_dropout"):
            if k in params and params[k] is not None:
                params[k] = tuple(params[k])
        cfg = cls(**params)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if len(self.channels) != len(self.blocks):
            raise ValueError("channels/blocks length mismatch")
        if self.fusion not in ("wsa", "input_concat"):
            raise ValueError(f"fusion must be 'wsa' or 'input_concat', got {self.fusion!r}")
        if self.encoder_assignment not in ("family", "role"):
            raise ValueError("encoder_assignment must be 'family' or 'role'")
        if self.wsa_z not in ("linear", "nearest"):
            raise ValueError("wsa_z must be 'linear' or 'nearest'")
        if self.sas not in SAS_VARIANTS:
            raise ValueError(f"sas must be one of {SAS_VARIANTS}")
        if self.sas_discretization not in ("zoh", "euler"):
            raise ValueError("sas_discretization must be 'zoh' or 'euler'")
        if any(not 0 <= lv < len(self.channels) for lv in self.sas_levels):
            raise ValueError("sas_levels out of range")
        if self.learned_delta and self.fusion != "wsa":
            raise ValueError("learned_delta requires fusion='wsa'")
        if self.rater_anchor not in (None, "t1", "t2"):
            raise ValueError("rater_anchor must be null, 't1' or 't2'")
        if self.side_frame not in ("image", "patient"):
            raise ValueError("side_frame must be 'image' or 'patient'")
        if self.side_axis not in ("raw", "cosine"):
            raise ValueError("side_axis must be 'raw' or 'cosine'")
        if self.ssn_scale & (self.ssn_scale - 1) or not 1 <= self.ssn_scale <= 2 ** (len(self.channels) - 2):
            raise ValueError("ssn_scale must be a power of two available in the decoder")
        p = self.seq_dropout
        if len(p) != 3 or min(p) < 0 or sum(p) <= 0:
            raise ValueError("seq_dropout must be 3 non-negative probabilities (both, ref-only, aux-only)")
        if self.conv3d_from_level is not None:
            if isinstance(self.conv3d_from_level, bool) or not isinstance(self.conv3d_from_level, int) \
                    or not 0 <= self.conv3d_from_level < len(self.channels):
                raise ValueError(f"conv3d_from_level must be null or an int in 0..{len(self.channels) - 1}")
            if self.decoder_convs < 2:
                raise ValueError("conv3d_from_level needs decoder_convs >= 2")
        if self.tp_gate not in ("none", "spacing"):
            raise ValueError("tp_gate must be 'none' or 'spacing'")
        if self.tp_gate != "none" and self.conv3d_from_level is None:
            raise ValueError("tp_gate requires conv3d_from_level (there is no P3D block to gate)")
        if not isinstance(self.deep_supervision, bool):
            raise ValueError("deep_supervision must be a bool")
        if self.deep_supervision and len(self.channels) < 4:
            raise ValueError("deep_supervision needs >= 4 levels (decoder outputs d_1 and d_2)")
        if self.fusion_gate not in ("none", "reliability"):
            raise ValueError(f"fusion_gate must be 'none' or 'reliability', got {self.fusion_gate!r}")
        if self.fusion_gate != "none" and self.fusion != "wsa":
            raise ValueError("fusion_gate='reliability' requires fusion='wsa'")
        if self.vjepa_prior is not None:
            from .vjepa_prior import validate_prior_params
            validate_prior_params(self.vjepa_prior, self.channels, self.fusion)


def seq_family(seq: Optional[str], role: str) -> str:
    """Sequence family ('t1' or 't2') of a contract sequence name; unknown names fall back to the role (ref->t1)."""
    s = (seq or "").strip().lower()
    if s.startswith("t1"):
        return "t1"
    if s.startswith("t2") or s.startswith("hrt2") or "t2" in s:
        return "t2"
    return "t1" if role == "ref" else "t2"


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------------------------------------------------
# Small tensor helpers
# --------------------------------------------------------------------------------------------------------------------
def _pad_high(x: torch.Tensor, shape: Shape3) -> torch.Tensor:
    """Pad ``[B,C,Z,H,W]`` at the high end to ``shape`` (replicate, or per-volume minimum for pads >= size)."""
    dz, dh, dw = (int(t) - int(s) for t, s in zip(shape, x.shape[-3:]))
    if dz == dh == dw == 0:
        return x
    pads = [0, dw, 0, dh, 0, dz]
    if dw < x.shape[-1] and dh < x.shape[-2] and dz < x.shape[-3]:
        return F.pad(x, pads, mode="replicate")
    mn = x.amin(dim=(2, 3, 4), keepdim=True)
    out = F.pad(x - mn, pads, mode="constant", value=0.0)
    return out + mn


def _stack_pad(items: Sequence[Optional[torch.Tensor]]) -> Optional[torch.Tensor]:
    """Stack ``[1,C,Z,H,W]`` tensors (``None`` -> zeros) into ``[B,C,Zm,Hm,Wm]`` with zero padding at the high end."""
    present = [t for t in items if t is not None]
    if not present:
        return None
    C = present[0].shape[1]
    zm = max(t.shape[2] for t in present)
    hm = max(t.shape[3] for t in present)
    wm = max(t.shape[4] for t in present)
    if all(t is not None and tuple(t.shape[2:]) == (zm, hm, wm) for t in items):
        return torch.cat(list(items), dim=0)  # type: ignore[arg-type]
    out = present[0].new_zeros(len(items), C, zm, hm, wm)
    for i, t in enumerate(items):
        if t is not None:
            out[i, :, :t.shape[2], :t.shape[3], :t.shape[4]] = t[0]
    return out


def _refn_key(p: Dict[str, Any]) -> Optional[Shape3]:
    """Grouping key of an acquisition-student ``ref_native`` read on its own grid (None without one, or for an identity map with the
    canvas shape, which is read like the ordinary reference image)."""
    r = p.get("refn")
    return None if r is None or r["ident"] else r["shape"]


def _crop(x: torch.Tensor, shape: Shape3) -> torch.Tensor:
    return x[..., :shape[0], :shape[1], :shape[2]]


def _ceil_to(n: int, m: int) -> int:
    return int(math.ceil(n / m) * m)


# --------------------------------------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------------------------------------
class TandemNet(nn.Module):
    """TANDEM segmentation network; see the module docstring for the forward contract."""

    expects_tensor = False
    supports_ref_native = True   # acquisition student: the reference may be read on its own grid (ref_native)

    def __init__(self, cfg: TandemConfig) -> None:
        super().__init__()
        self.cfg = cfg
        ch = cfg.channels
        self.n_levels = len(ch)
        self.multiple = 2 ** (self.n_levels - 1)
        p3d = dict(conv3d_from_level=cfg.conv3d_from_level, tp_gate=cfg.tp_gate, s_ref=cfg.s_ref)  # pseudo-3-D options (off: None)
        # spacing reaches the encoders/decoder only when a spacing gate exists (default path: plain calls)
        self._use_spacing = cfg.conv3d_from_level is not None and cfg.tp_gate == "spacing"
        if cfg.fusion == "wsa":
            self.encoders = nn.ModuleDict({f: Encoder2p5D(1, ch, cfg.blocks, cfg.tp_conv, **p3d) for f in FAMILIES})
            self.fusions = nn.ModuleList([FusionBlock(c, use_avail_embed=cfg.avail_embed,
                                                      zoff_channel=cfg.wsa_z == "nearest", gate=cfg.fusion_gate)
                                          for c in ch])
            self.input_absent = None
        else:
            self.encoders = nn.ModuleDict({"shared": Encoder2p5D(2, ch, cfg.blocks, cfg.tp_conv, **p3d)})
            self.fusions = None
            self.input_absent = nn.Parameter(torch.zeros(2))
        self.delta_head = DeltaHead(ch[-1], max_rot_deg=cfg.delta_max_rot_deg,
                                    max_trans_mm=cfg.delta_max_trans_mm) if cfg.learned_delta else None
        self.sas = nn.ModuleDict({
            str(lv): SASStage(cfg.sas, ch[lv], depth=cfg.sas_depth, d_state=cfg.sas_state, s_ref=cfg.s_ref,
                              spacing_aware=cfg.sas_spacing_aware, pe=cfg.sas_abs_pe, chunk=cfg.sas_chunk,
                              dt_min=cfg.dt_min, dt_max=cfg.dt_max, expand=cfg.sas_expand,
                              discretization=cfg.sas_discretization)
            for lv in cfg.sas_levels})
        self.side_film = SideFiLM(ch[-1], n_tokens=7 if cfg.side_frame == "image" else 3) if cfg.side else None
        self.decoder = Decoder2D(ch, cfg.decoder_convs, **p3d)
        self.latent_head = nn.Conv3d(ch[0], 1, 1)
        self.raters = nn.ModuleDict({f: RaterHead(ch[0], max_offset=cfg.rater_max_offset, band=cfg.rater_band)
                                     for f in FAMILIES}) if cfg.rater else None
        self.occ_head = OccupancyHead(ch[0]) if cfg.sov else None
        self.ssn_level = int(round(math.log2(cfg.ssn_scale)))
        self.ssn_head = SSNHead(ch[self.ssn_level], rank=cfg.ssn_rank, scale=cfg.ssn_scale) if cfg.ssn else None
        # deep supervision: 1x1x1 logit heads on d_1 (stride 2) and d_2 (stride 4); built only when on
        self.ds_heads = None
        if cfg.deep_supervision:
            self.ds_heads = nn.ModuleList([nn.Conv3d(ch[k], 1, 1) for k in (1, 2)])
            for h in self.ds_heads:
                nn.init.zeros_(h.bias)
        # V-JEPA prior: built LAST, so the TANDEM parameters of a seeded build are identical to plain TANDEM's
        self.vjepa_prior = None
        if cfg.vjepa_prior is not None:
            from .vjepa_prior import build_vjepa_prior
            self.vjepa_prior = build_vjepa_prior(cfg.vjepa_prior, ch)
        self._warned: set = set()

    # ---------------------------------------------------------------- utilities
    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _warn_once(self, key: str, msg: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            warnings.warn(msg, stacklevel=3)

    def _ck(self, fn, *args):
        if self.cfg.checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def _encode_stream(self, fam: str, x: torch.Tensor, role: str = "ref", ref_used: bool = True,
                       spacing: Optional[torch.Tensor] = None) -> List[torch.Tensor]:
        """Native-grid encoder of one used stream (+ the V-JEPA prior injected at its levels, if configured;
        + the hr prior when ``fam`` ('t1' | 't2', family values) or ``role`` ('ref' | 'aux', role values) is in
        ``vjepa_prior.multires.hr_streams``). ``spacing`` (``tp_gate='spacing'``): this stream's per-sample
        through-plane spacing ``[B]`` (mm), the encoder's 3rd positional argument; ``None`` = the plain call."""
        if self.vjepa_prior is None:
            if spacing is None:
                return self._ck(self.encoders[fam], x)
            return self._ck(self.encoders[fam], x, None, spacing)
        Z, H, W = x.shape[-3:]
        shapes = {lv: (Z, H // 2 ** lv, W // 2 ** lv) for lv in self.vjepa_prior.inject_levels}
        hr = self.vjepa_prior.use_hr(role, ref_used, fam)
        if spacing is None:
            return self._ck(self.encoders[fam], x, self.vjepa_prior(x, shapes, hr=hr))
        return self._ck(self.encoders[fam], x, self.vjepa_prior(x, shapes, hr=hr), spacing)

    def _side_token(self, s: Dict[str, Any], affine_xyz: Optional[torch.Tensor]) -> int:
        side = int(s.get("side", 0) or 0)
        if side not in (1, 2):
            return 0
        if self.training and self.cfg.side_dropout > 0 and float(torch.rand(())) < self.cfg.side_dropout:
            return 0
        if self.cfg.side_frame == "patient":
            return side
        if affine_xyz is None:
            return 0
        M = affine_xyz[:3, :3].to(torch.float64)            # columns = voxel axes in world xyz (RAS: +x = patient right)
        if self.cfg.side_axis == "cosine":                   # direction cosines: the spacing-weighted row picks the z axis on
            M = M / M.norm(dim=0, keepdim=True).clamp_min(1e-9)   # oblique thick slabs ('raw' keeps the original behaviour)
        xcomp = M[0]
        ax = int(xcomp.abs().argmax())
        right_is_high = bool(xcomp[ax] > 0)
        high = (side == 2) == right_is_high
        return 1 + 2 * ax + int(high)

    def _prepare(self, s: Dict[str, Any], drop: Optional[str]) -> Dict[str, Any]:
        """Normalise one sample: geometry, sequence state, families."""
        ref = s.get("ref")
        if ref is None:
            raise ValueError(f"sample {s.get('case_id')} has no 'ref'")
        aux = s.get("aux")
        ref_img = ref.get("image")
        if ref_img is not None:
            ref_shape = tuple(int(v) for v in ref_img.shape[-3:])
        elif ref.get("mask") is not None:
            ref_shape = tuple(int(v) for v in ref["mask"].shape[-3:])
        elif ref.get("shape") is not None:
            ref_shape = tuple(int(v) for v in ref["shape"][-3:])
        else:
            raise ValueError("ref needs an image, a mask or a 'shape' to define the reference grid")
        aux_img = aux.get("image") if aux is not None else None
        aux_shape: Optional[Shape3] = None
        if aux is not None:
            if aux_img is not None:
                aux_shape = tuple(int(v) for v in aux_img.shape[-3:])
            elif aux.get("mask") is not None:
                aux_shape = tuple(int(v) for v in aux["mask"].shape[-3:])
        rn = s.get("ref_native")  # acquisition student: the reference re-sliced onto its own grid; None = unchanged
        rn_img = rn.get("image") if isinstance(rn, dict) else None
        ref_present, aux_present = (ref_img is not None or rn_img is not None), aux_img is not None
        if drop is None and self.training and ref_present and aux_present:
            p = torch.tensor(self.cfg.seq_dropout, dtype=torch.float64)
            r = int(torch.multinomial(p / p.sum(), 1))
            drop = ("none", "aux", "ref")[r]           # both / ref-only (aux dropped) / aux-only (ref dropped)
        drop = drop or "none"
        if drop not in ("none", "ref", "aux"):
            raise ValueError(f"drop must be None/'none'/'ref'/'aux', got {drop!r}")
        ref_used = ref_present and drop != "ref"
        aux_used = aux_present and drop != "aux"
        if not ref_used and not aux_used:
            if ref_present:
                self._warn_once("drop_ref_noaux", "drop='ref' requested but no aux image: using ref")
                ref_used, drop = True, "none"
            else:
                raise ValueError("neither ref nor aux image available")
        if not ref_used and aux_used:
            drop = "ref"
        elif ref_used and not aux_used:
            drop = "aux" if aux_present else "none"
        fam_ref = seq_family(ref.get("seq"), "ref")
        fam_aux = seq_family(aux.get("seq"), "aux") if aux is not None else ("t2" if fam_ref == "t1" else "t1")
        if self.cfg.encoder_assignment == "role" or fam_aux == fam_ref:
            if fam_aux == fam_ref and aux is not None and self.cfg.encoder_assignment == "family":
                self._warn_once("famclash", f"ref and aux are both family {fam_ref}: using role assignment")
            fam_ref, fam_aux = "t1", "t2"
        T = None
        if aux_shape is not None:
            T = s.get("aux_to_ref")
            if T is None:
                if ref.get("affine") is not None and aux.get("affine") is not None:
                    T = inv_affine(torch.as_tensor(ref["affine"], dtype=torch.float64).cpu()) @ \
                        torch.as_tensor(aux["affine"], dtype=torch.float64).cpu()
                else:
                    self._warn_once("noT", "aux present without aux_to_ref/affines: assuming identity voxel map")
                    T = torch.eye(4, dtype=torch.float64)
            T = to_xyz_order(torch.as_tensor(T, dtype=torch.float64).cpu(), self.cfg.index_order)
        aff = ref.get("affine")
        aff_xyz = None
        if aff is not None:
            aff_xyz = torch.as_tensor(aff, dtype=torch.float64).cpu()
            if self.cfg.index_order == "zyx":
                aff_xyz = aff_xyz[:, [2, 1, 0, 3]]
        z_mm = ref.get("z_mm")
        if z_mm is None:
            sz = float(torch.as_tensor(ref.get("spacing", [1, 1, self.cfg.s_ref]), dtype=torch.float64)[2])
            z_mm = torch.arange(ref_shape[0], dtype=torch.float64) * sz
        z_mm = torch.as_tensor(z_mm, dtype=torch.float64).reshape(-1).cpu()
        if z_mm.numel() != ref_shape[0]:
            raise ValueError(f"ref z_mm has {z_mm.numel()} entries for {ref_shape[0]} slices")
        # spacing is (x, y, z) mm by contract, independent of index_order
        spacing = torch.as_tensor(ref.get("spacing", [1.0, 1.0, self.cfg.s_ref]), dtype=torch.float64).reshape(-1)[:3]
        refn: Optional[Dict[str, Any]] = None
        if rn_img is not None and ref_used:  # acquisition student: geometry of the reference read on its own grid
            M = s.get("ref_native_to_ref")
            if M is None:
                raise ValueError(f"{s.get('case_id')}: ref_native without ref_native_to_ref")
            Tn = to_xyz_order(torch.as_tensor(M, dtype=torch.float64).cpu(), self.cfg.index_order)
            shp_n = tuple(int(v) for v in rn_img.shape[-3:])
            if shp_n == ref_shape and torch.allclose(Tn, torch.eye(4, dtype=torch.float64), atol=1e-6):
                refn = {"ident": True}
            else:
                spn = rn.get("spacing")
                if spn is None and rn.get("affine") is not None:
                    spn = torch.as_tensor(rn["affine"], dtype=torch.float64)[:3, :3].pow(2).sum(0).sqrt()
                spn = torch.as_tensor(spn, dtype=torch.float64).reshape(-1) if spn is not None else None
                refn = {"ident": False, "shape": shp_n, "T": Tn,
                        "spacing": float(spn[2]) if spn is not None and spn.numel() >= 3 else float(self.cfg.s_ref)}
        prep = {"sample": s, "ref_shape": ref_shape, "aux_shape": aux_shape, "ref_used": ref_used,
                "aux_used": aux_used, "drop": drop, "fam_ref": fam_ref, "fam_aux": fam_aux, "T": T, "z_mm": z_mm,
                "spacing": spacing.cpu(), "side_token": self._side_token(s, aff_xyz)}
        if refn is not None:
            prep["refn"] = refn
        if self._use_spacing:  # spacing gate: the aux stream is gated by its own slice spacing
            aux_sp = None
            if aux is not None:
                a = aux.get("spacing")
                a = torch.as_tensor(a, dtype=torch.float64).reshape(-1) if a is not None else None
                aux_sp = float(a[2]) if a is not None and a.numel() >= 3 else float(self.cfg.s_ref)
            prep["aux_spacing"] = aux_sp
        return prep

    # ---------------------------------------------------------------- forward
    def latent_levels(self, return_latent: Union[None, bool, Sequence[int]]) -> Tuple[int, ...]:
        """Levels requested by ``return_latent`` (``()`` = off); raises on an invalid level."""
        if return_latent is None or return_latent is False:
            return ()
        lv = LATENT_LEVELS if return_latent is True else tuple(int(v) for v in return_latent)
        if not lv or len(set(lv)) != len(lv) or any(not 0 <= v < self.n_levels for v in lv):
            raise ValueError(f"return_latent levels must be distinct values in 0..{self.n_levels - 1}, got {return_latent!r}")
        return lv

    def latent_channels(self, levels: Sequence[int] = LATENT_LEVELS) -> Dict[int, int]:
        """Channel width ``C_l`` of the ``latent_feats`` of each level (for the latent distillation predictors)."""
        return {int(lv): int(self.cfg.channels[lv]) for lv in self.latent_levels(list(levels))}

    def forward(self, batch: Union[List[Dict[str, Any]], Dict[str, Any]],
                drop: Union[None, str, Sequence[Optional[str]]] = None,
                return_latent: Union[None, bool, Sequence[int]] = False) -> Dict[str, Any]:
        lat_levels = self.latent_levels(return_latent)
        if isinstance(batch, dict):
            batch = [batch]
        if not isinstance(batch, (list, tuple)) or not batch:
            raise TypeError("tandem expects a non-empty list of sample dicts (anvs.contracts)")
        if drop is None or isinstance(drop, str):
            drops = [drop] * len(batch)
        else:
            drops = list(drop)
            if len(drops) != len(batch):
                raise ValueError("drop list length must equal the batch size")
        preps = []
        for s, d in zip(batch, drops):
            meta = s.get("meta")
            if d is None and isinstance(meta, dict):
                d = meta.get("drop")  # optional per-sample evaluation override ('ref' | 'aux')
            preps.append(self._prepare(s, d))
        groups: Dict[Tuple, List[int]] = {}
        for i, p in enumerate(preps):
            key = (p["ref_shape"], p["aux_shape"], p["ref_used"], p["aux_used"], p["fam_ref"], p["fam_aux"],
                   _refn_key(p))
            groups.setdefault(key, []).append(i)
        per: List[Optional[Dict[str, Any]]] = [None] * len(batch)
        for idx in groups.values():
            res = self._forward_group([preps[i] for i in idx], lat_levels)
            for j, i in enumerate(idx):
                per[i] = {k: (v[j:j + 1] if isinstance(v, torch.Tensor) else v) for k, v in res.items()}
        out = self._assemble(preps, per)  # type: ignore[arg-type]
        if lat_levels:
            out["latent_feats"] = {lv: _stack_pad([r[f"latent_feat_{lv}"] for r in per]) for lv in lat_levels}
            out["latent_shapes"] = {lv: [tuple(r[f"latent_feat_{lv}"].shape[-3:]) for r in per] for lv in lat_levels}
        return out

    def forward_features(self, batch: Union[List[Dict[str, Any]], Dict[str, Any]],
                         drop: Union[None, str, Sequence[Optional[str]]] = None
                         ) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
        """Self-supervised pre-training hook (``forward`` is unchanged): the decoder's full-resolution
        features ``d_0`` ``[B, C0, Zmax, Hpad, Wpad]`` on each sample's PADDED ref grid (``Hpad``/``Wpad`` = ref H/W rounded
        up to ``self.multiple``; zero-stacked at the high end when samples differ) and the per-sample ``prep`` dicts
        (``prep['ref_shape']`` = the valid (Z, H, W) to crop to). Same sample normalisation, sequence handling, grouping
        and RNG use as :meth:`forward`; ``d_0`` is captured as the input of ``latent_head`` by a forward-pre-hook that
        exists only during this call (it is outside activation checkpointing, so recomputation never re-enters it)."""
        if isinstance(batch, dict):
            batch = [batch]
        if not isinstance(batch, (list, tuple)) or not batch:
            raise TypeError("tandem expects a non-empty list of sample dicts (anvs.contracts)")
        if drop is None or isinstance(drop, str):
            drops = [drop] * len(batch)
        else:
            drops = list(drop)
            if len(drops) != len(batch):
                raise ValueError("drop list length must equal the batch size")
        preps = []
        for s, d in zip(batch, drops):
            meta = s.get("meta")
            if d is None and isinstance(meta, dict):
                d = meta.get("drop")
            preps.append(self._prepare(s, d))
        groups: Dict[Tuple, List[int]] = {}
        for i, p in enumerate(preps):
            key = (p["ref_shape"], p["aux_shape"], p["ref_used"], p["aux_used"], p["fam_ref"], p["fam_aux"],
                   _refn_key(p))
            groups.setdefault(key, []).append(i)
        per: List[Optional[torch.Tensor]] = [None] * len(batch)
        for idx in groups.values():
            cap: Dict[str, torch.Tensor] = {}

            def _grab(_mod: nn.Module, args: Tuple[Any, ...]) -> None:
                cap["d0"] = args[0]

            h = self.latent_head.register_forward_pre_hook(_grab)
            try:
                self._forward_group([preps[i] for i in idx])
            finally:
                h.remove()
            d0 = cap["d0"]
            for j, i in enumerate(idx):
                per[i] = d0[j:j + 1]
        return _stack_pad(per), preps  # type: ignore[return-value]

    def _stack_images(self, preps: List[Dict[str, Any]], part: str) -> torch.Tensor:
        dev = self.device
        xs = [torch.as_tensor(p["sample"]["ref_native" if (part == "ref" and p.get("refn") is not None) else part]["image"]
                              ).to(dev, non_blocking=True).float() for p in preps]
        return torch.stack([x if x.ndim == 4 else x[None] for x in xs], dim=0)

    def _forward_group(self, preps: List[Dict[str, Any]], lat_levels: Sequence[int] = ()) -> Dict[str, Any]:
        cfg = self.cfg
        dev = self.device
        B = len(preps)
        p0 = preps[0]
        ref_shape: Shape3 = p0["ref_shape"]
        aux_shape: Optional[Shape3] = p0["aux_shape"]
        ref_used, aux_used = p0["ref_used"], p0["aux_used"]
        fam_ref, fam_aux = p0["fam_ref"], p0["fam_aux"]
        m = self.multiple
        ref_pad: Shape3 = (ref_shape[0], _ceil_to(ref_shape[1], m), _ceil_to(ref_shape[2], m))
        aux_pad: Optional[Shape3] = None
        if aux_shape is not None:
            aux_pad = (aux_shape[0], _ceil_to(aux_shape[1], m), _ceil_to(aux_shape[2], m))
        z_mm = torch.stack([p["z_mm"] for p in preps]).to(dev, torch.float32)
        # geometry stays on the CPU in float64 (tiny matrices; no device syncs) unless the learned delta needs grads
        T = torch.stack([p["T"] for p in preps]) if aux_shape is not None else None
        tokens = torch.tensor([p["side_token"] for p in preps], dtype=torch.long, device=dev)
        refn0 = p0.get("refn")
        warp_ref = bool(ref_used and refn0 is not None and not refn0["ident"])  # acquisition student: ref read on its own grid
        refn_shape: Optional[Shape3] = None
        refn_pad: Optional[Shape3] = None
        Tn_inv = None
        if warp_ref:
            if cfg.fusion != "wsa" or self.delta_head is not None:
                raise ValueError("ref_native (reference on its own grid) needs fusion='wsa' and no learned_delta")
            refn_shape = refn0["shape"]
            refn_pad = (refn_shape[0], _ceil_to(refn_shape[1], m), _ceil_to(refn_shape[2], m))
            Tn_inv = inv_affine(torch.stack([p["refn"]["T"] for p in preps]))
            x_ref = _pad_high(self._stack_images(preps, "ref"), refn_pad)
        else:
            x_ref = _pad_high(self._stack_images(preps, "ref"), ref_pad) if ref_used else None
        x_aux = _pad_high(self._stack_images(preps, "aux"), aux_pad) if aux_used else None  # type: ignore[arg-type]
        znear = cfg.wsa_z == "nearest"
        # spacing gate inputs: per-sample through-plane spacing [B] (groups do not key on spacing)
        sp_ref = sp_aux = sp_refn = None
        if self._use_spacing:
            sp_ref = torch.tensor([float(p["spacing"][2]) for p in preps], dtype=torch.float32, device=dev)
            if warp_ref:  # the reference encoder is gated by the spacing of the grid it reads
                sp_refn = torch.tensor([float(p["refn"]["spacing"]) for p in preps], dtype=torch.float32, device=dev)
            if aux_used:
                sp_aux = torch.tensor([float(p["aux_spacing"]) for p in preps], dtype=torch.float32, device=dev)

        def lvl_shape(shape: Shape3, lv: int) -> Shape3:
            s = 2 ** lv
            return (shape[0], shape[1] // s, shape[2] // s)

        delta = None
        T_eff = T
        F_ref0: Optional[torch.Tensor]
        F_aux0: Optional[torch.Tensor] = None
        lvl_ctx: List[Tuple[Dict[str, Any], Dict[str, Any], Optional[torch.Tensor]]] = []  # _extra_heads hook
        if cfg.fusion == "wsa":
            feats_ref = self._encode_stream(fam_ref, x_ref, "ref", ref_used, sp_refn if warp_ref else sp_ref) \
                if ref_used else None
            feats_aux = self._encode_stream(fam_aux, x_aux, "aux", ref_used, sp_aux) if aux_used else None
            if aux_used and ref_used and self.delta_head is not None:
                lv = self.n_levels - 1
                th = theta_from_voxel_map(inv_affine(T), lvl_shape(ref_pad, lv), lvl_shape(aux_pad, lv), 2 ** lv)
                fa, _ = warp(feats_aux[lv], th, lvl_shape(ref_pad, lv))
                delta = self.delta_head(feats_ref[lv], fa)
                spacing = torch.stack([p["spacing"] for p in preps]).to(dev)
                T_eff = delta_voxel_map(delta, spacing, ref_shape) @ T.to(dev)
            avail = AVAIL_BOTH if (ref_used and aux_used) else (
                AVAIL_T1_ONLY if ("t1" == (fam_ref if ref_used else fam_aux)) else AVAIL_T2_ONLY)
            avail_idx = torch.full((B,), avail, dtype=torch.long, device=dev)
            T_inv = inv_affine(T_eff) if aux_used else None
            fused: List[torch.Tensor] = []
            for lv in range(self.n_levels):
                s = 2 ** lv
                rs = lvl_shape(ref_pad, lv)
                slots: Dict[str, Optional[torch.Tensor]] = {fam_ref: None, fam_aux: None}
                valid: Dict[str, Optional[torch.Tensor]] = {fam_ref: None, fam_aux: None}
                zoff = None
                zref = None
                if warp_ref:  # acquisition student: reference features warped onto the canvas like the aux stream's
                    thr = theta_from_voxel_map(Tn_inv, rs, lvl_shape(refn_pad, lv), s)
                    slots[fam_ref], zref = warp(feats_ref[lv], thr, rs, z_nearest=znear)
                    valid[fam_ref], _ = warp(valid_map(refn_shape, refn_pad, s, B, dev), thr, rs, z_nearest=znear)
                elif ref_used:
                    slots[fam_ref] = feats_ref[lv]
                    valid[fam_ref] = valid_map(ref_shape, ref_pad, s, B, dev)
                if aux_used:
                    th = theta_from_voxel_map(T_inv, rs, lvl_shape(aux_pad, lv), s)
                    fa, zoff = warp(feats_aux[lv], th, rs, z_nearest=znear)
                    va, _ = warp(valid_map(aux_shape, aux_pad, s, B, dev), th, rs, z_nearest=znear)
                    slots[fam_aux], valid[fam_aux] = fa, va
                if warp_ref and zoff is None:
                    zoff = zref
                fused.append(self.fusions[lv](slots, valid, avail_idx, zoff))
                lvl_ctx.append((slots, valid, zoff))
            if warp_ref:  # level-0 reference features on the canvas (absent embedding outside its field of view)
                f0 = lvl_ctx[0][0][fam_ref]
                v0 = lvl_ctx[0][1][fam_ref].to(f0.dtype)
                F_ref0 = f0 * v0 + self.fusions[0].absent_like(fam_ref, f0) * (1.0 - v0)
            else:
                F_ref0 = feats_ref[0] if ref_used else self.fusions[0].absent_like(fam_ref, fused[0])
            if aux_pad is not None:
                if aux_used:
                    F_aux0 = feats_aux[0]
                else:
                    F_aux0 = self.fusions[0].absent[fam_aux].to(fused[0].dtype).view(1, -1, 1, 1, 1).expand(
                        B, -1, *aux_pad)
        else:  # input-concatenation ablation: aux image resampled onto the ref grid and concatenated at the input (no feature WSA)
            slot_img: Dict[str, torch.Tensor] = {}
            if ref_used:
                slot_img[fam_ref] = x_ref
            if aux_used:
                th = theta_from_voxel_map(inv_affine(T), ref_pad, aux_pad, 1)
                xa, _ = warp(x_aux, th, ref_pad, z_nearest=znear)
                va, _ = warp(valid_map(aux_shape, aux_pad, 1, B, dev), th, ref_pad, z_nearest=znear)
                ia = FAMILIES.index(fam_aux)
                slot_img[fam_aux] = xa * va + self.input_absent[ia] * (1.0 - va)
            chans = []
            for i, f in enumerate(FAMILIES):
                if f in slot_img:
                    chans.append(slot_img[f])
                else:
                    chans.append(self.input_absent[i].view(1, 1, 1, 1, 1).expand(B, 1, *ref_pad))
            if sp_ref is None:
                fused = list(self._ck(self.encoders["shared"], torch.cat(chans, dim=1)))
            else:  # the shared encoder runs on the ref grid -> ref spacing
                fused = list(self._ck(self.encoders["shared"], torch.cat(chans, dim=1), None, sp_ref))
            F_ref0 = fused[0]
            if aux_pad is not None:
                th_inv = theta_from_voxel_map(T, aux_pad, ref_pad, 1)
                F_aux0, _ = warp(fused[0], th_inv, aux_pad)

        for lv_s, stage in self.sas.items():
            lv = int(lv_s)
            fused[lv] = stage(fused[lv], z_mm)
        if self.side_film is not None:
            fused[-1] = self.side_film(fused[-1], tokens)
        # the decoder runs on the ref grid -> ref spacing (also for drop='ref' samples)
        dec = self._ck(self.decoder, fused) if sp_ref is None else self._ck(self.decoder, fused, sp_ref)
        lat_feats = {}
        for lv in lat_levels:  # latent distillation: the exact tensors the decoder just read, cropped to the ref grid's coverage
            s = 2 ** lv
            lat_feats[f"latent_feat_{lv}"] = fused[lv][..., :ref_shape[0], :-(-ref_shape[1] // s), :-(-ref_shape[2] // s)]
        d0 = dec[-1]
        L = self.latent_head(d0).float()
        res: Dict[str, Any] = {}
        D_ref = D_aux = None
        if self.raters is not None:
            D_ref = (torch.zeros_like(L) if cfg.rater_anchor == fam_ref else self.raters[fam_ref](F_ref0, L))
            ref_logits = L + D_ref
        else:
            ref_logits = L
        aux_logits = None
        if aux_pad is not None:
            th_inv = theta_from_voxel_map(T_eff, aux_pad, ref_pad, 1)
            L_aux, _ = warp(L, th_inv, aux_pad)
            if self.raters is not None:
                D_aux = (torch.zeros_like(L_aux) if cfg.rater_anchor == fam_aux
                         else self.raters[fam_aux](F_aux0, L_aux))
                aux_logits = L_aux + D_aux
            else:
                aux_logits = L_aux
        res["ref_logits"] = _crop(ref_logits, ref_shape)
        res["latent_logits"] = _crop(L, ref_shape)
        res["aux_logits"] = _crop(aux_logits, aux_shape) if aux_logits is not None else None
        res["D_ref"] = _crop(D_ref, ref_shape) if D_ref is not None else None
        res["D_aux"] = _crop(D_aux, aux_shape) if D_aux is not None else None
        if self.occ_head is not None:
            res["occ_logits"] = _crop(self.occ_head(d0), ref_shape)
        if self.ssn_head is not None:
            ss = self.ssn_head(dec[len(dec) - 1 - self.ssn_level])
            res["cov_factor"], res["cov_diag"] = ss["cov_factor"], ss["cov_diag"]
        if self.ds_heads is not None:  # per-level tensor keys (the per-sample split only slices tensors)
            for k in (1, 2):
                s = 2 ** k
                lg = self.ds_heads[k - 1](dec[len(dec) - 1 - k]).float()
                res[f"ds_logit_{k}"] = lg[..., :ref_shape[0], :-(-ref_shape[1] // s), :-(-ref_shape[2] // s)]
        res["T_eff"] = T_eff.detach() if T_eff is not None else None
        res["delta"] = delta
        res.update(lat_feats)
        self._extra_heads(res, {"levels": lvl_ctx, "d0": d0, "B": B, "z_mm": z_mm, "tokens": tokens, "sp_ref": sp_ref,
                                "ref_shape": ref_shape, "ref_used": ref_used, "aux_used": aux_used,
                                "fam_ref": fam_ref, "fam_aux": fam_aux})
        return res

    def _extra_heads(self, res: Dict[str, Any], ctx: Dict[str, Any]) -> None:
        """Hook for subclasses (e.g. ``evidential.py``): may add per-group keys to ``res`` from ``ctx`` (the
        per-level fusion inputs ``(slots, valid, zoff)``, the decoder output ``d0``, ...). No-op here."""
        return None

    def _assemble(self, preps: List[Dict[str, Any]], per: List[Dict[str, Any]]) -> Dict[str, Any]:
        def col(k: str) -> List[Optional[torch.Tensor]]:
            return [r.get(k) for r in per]

        out: Dict[str, Any] = {
            "ref_logits": _stack_pad(col("ref_logits")),
            "aux_logits": _stack_pad(col("aux_logits")),
            "latent_logits": _stack_pad(col("latent_logits")),
            "occ": None, "occ_logits": None, "ssn": None, "rater": None,
            "ref_shapes": [p["ref_shape"] for p in preps],
            "aux_shapes": [p["aux_shape"] for p in preps],
            "drop": [p["drop"] for p in preps],
            "families": [(p["fam_ref"], p["fam_aux"]) for p in preps],
            "ds_logits": None,
        }
        if self.ds_heads is not None:
            out["ds_logits"] = [_stack_pad(col("ds_logit_1")), _stack_pad(col("ds_logit_2"))]
        if self.occ_head is not None:
            ol = _stack_pad(col("occ_logits"))
            out["occ_logits"] = ol
            out["occ"] = torch.sigmoid(ol) if ol is not None else None
        if self.ssn_head is not None:
            out["ssn"] = {"mean": out["latent_logits"], "cov_factor": _stack_pad(col("cov_factor")),
                          "cov_diag": _stack_pad(col("cov_diag")), "scale": self.cfg.ssn_scale}
        if self.raters is not None:
            out["rater"] = {"D_ref": _stack_pad(col("D_ref")), "D_aux": _stack_pad(col("D_aux"))}
        eye = torch.eye(4, dtype=torch.float64)
        out["aux_to_ref_eff"] = torch.stack([
            (r["T_eff"][0].cpu() if r.get("T_eff") is not None else eye) for r in per])
        deltas = [r.get("delta") for r in per]
        out["delta"] = (torch.cat([d if d is not None else torch.zeros(1, 6, device=self.device) for d in deltas])
                        if any(d is not None for d in deltas) else None)
        return out

    # ---------------------------------------------------------------- inference helpers
    def sample_logits(self, out: Dict[str, Any], K: int = 16, index: int = 0, style: str = "ref") -> torch.Tensor:
        """``K`` SSN samples of ref-style (``style='ref'``: ``eta + D_ref``) or latent (``'latent'``) logits of one sample,
        ``[K,1,1,Z,H,W]`` on the ref grid."""
        if out.get("ssn") is None:
            raise RuntimeError("model was built with ssn=False")
        shape = out["ref_shapes"][index]
        eta = ssn_sample(out["ssn"], K, index=index, out_shape=shape)
        if style == "ref" and out.get("rater") is not None and out["rater"]["D_ref"] is not None:
            eta = eta + _crop(out["rater"]["D_ref"][index:index + 1], shape).float().unsqueeze(0)
        return eta

    @torch.no_grad()
    def ssn_sample(self, out: Dict[str, Any], K: int = 16, style: str = "ref") -> torch.Tensor:
        """Engine hook (``anvs.evaluate.ssn_volumes``): ``K`` SSN logit samples ``[K,B,1,Z,H,W]`` for every sample of
        the batch (ref-style ``eta + D_ref`` by default; ``style='latent'`` for ``eta``), zero-padded at the high end
        when shapes differ. Use the ref-grid shapes in ``out['ref_shapes']`` to crop."""
        per = [self.sample_logits(out, K, index=i, style=style) for i in range(len(out["ref_shapes"]))]
        zm = max(t.shape[3] for t in per)
        hm = max(t.shape[4] for t in per)
        wm = max(t.shape[5] for t in per)
        res = per[0].new_zeros(K, len(per), 1, zm, hm, wm)
        for i, t in enumerate(per):
            res[:, i:i + 1, :, :t.shape[3], :t.shape[4], :t.shape[5]] = t
        return res

    @torch.no_grad()
    def predict(self, batch: List[Dict[str, Any]], K: int = 32, drop: Union[None, str, Sequence[Optional[str]]] = None
                ) -> List[Dict[str, Any]]:
        """Inference outputs per sample: probabilities (consensus, ref-style, aux-style), the
        disagreement map ``|m_ref - warp(m_aux)|`` on the ref grid, occupancy volume (mL), binary consensus / ref-style
        volumes (mL) and, when the SSN is on, ``K`` ref-style volume samples (mL)."""
        from .wsa import warp_volume
        was_training = self.training
        self.eval()
        try:
            out = self(batch, drop=drop)
        finally:
            self.train(was_training)
        res = []
        for i, s in enumerate(batch):
            rs, as_ = out["ref_shapes"][i], out["aux_shapes"][i]
            sp = torch.as_tensor(s["ref"].get("spacing", [1.0, 1.0, 1.0]), dtype=torch.float64).reshape(-1)[:3]
            vml = float(sp.prod()) / 1000.0
            lat = _crop(out["latent_logits"][i:i + 1], rs).float()
            pr = torch.sigmoid(_crop(out["ref_logits"][i:i + 1], rs).float())
            r: Dict[str, Any] = {"consensus_prob": torch.sigmoid(lat)[0], "ref_prob": pr[0],
                                 "consensus_volume_ml": float((lat > 0).sum()) * vml,
                                 "ref_volume_ml": float((pr > 0.5).sum()) * vml}
            if as_ is not None and out["aux_logits"] is not None:
                pa = torch.sigmoid(_crop(out["aux_logits"][i:i + 1], as_).float())
                r["aux_prob"] = pa[0]
                pa_ref = warp_volume(pa, out["aux_to_ref_eff"][i].to(pa.device), rs, direction="aux_to_ref")
                r["disagreement"] = (pr - pa_ref).abs()[0]
                if s.get("aux") is not None and s["aux"].get("spacing") is not None:
                    spa = torch.as_tensor(s["aux"]["spacing"], dtype=torch.float64).reshape(-1)[:3]
                    r["aux_volume_ml"] = float((pa > 0.5).sum()) * float(spa.prod()) / 1000.0
            if out.get("occ") is not None:
                occ = _crop(out["occ"][i:i + 1], rs).float()
                r["occ"] = occ[0]
                r["occ_volume_ml"] = float(occ.sum()) * vml
            if out.get("ssn") is not None and K > 0:
                eta = self.sample_logits(out, K, index=i, style="ref")
                r["ssn_volume_samples_ml"] = ((eta > 0).flatten(1).sum(1).double() * vml).cpu()
            res.append(r)
        return res


# --------------------------------------------------------------------------------------------------------------------
# Registry entry
# --------------------------------------------------------------------------------------------------------------------
@register_model("tandem")
def build_tandem(params: Optional[Dict[str, Any]] = None) -> TandemNet:
    """``build_model({'name': 'tandem', 'params': {...}})`` -> :class:`TandemNet` (see :class:`TandemConfig`)."""
    return TandemNet(TandemConfig.from_params(params))
