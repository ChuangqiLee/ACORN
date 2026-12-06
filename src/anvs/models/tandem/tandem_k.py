"""TandemKNet (``tandem_k``): the K-family network of ACORN-K.

A class next to the two-source ``TandemNet`` (built on its modules): families are a list, not ref/aux roles. Every family has its
own native-grid 2.5D encoder (``Encoder2p5D``), every used family is warped onto the REFERENCE grid with its own voxel
map (the WSA functions of ``wsa.py``: ``theta_from_voxel_map``, ``warp``, ``valid_map``; skipped when the map is the
identity and the shapes are equal, which is exact), fused per level by ``FusionBlockK``, and SAS, the side FiLM, the
decoder and the R-region heads run on the reference grid. The reference grid is the label grid; it exists even when
the reference family's image is withheld (TANDEM's ``drop='ref'`` semantics).

Sample contract: ``anvs.contracts`` K extension: ``families``, ``ref_family``, ``sources``,
``src_to_ref``, ``avail``, ``ref`` (= the canvas: shape, affine, spacing, z_mm, labels), ``meta['withhold']``.
Settings that re-slice the reference: when a sample carries
``ref_native`` (the degraded reference on its own thick grid) and ``ref_native_to_ref``, the resampled reference image
in ``sources[ref_family]`` is NOT read; the label grid stays the canvas and the reference family's encoder reads
``ref_native`` on its native grid, warped like any other family. With an identity map and the canvas shape this is the
ordinary path, bit for bit (tested).

Forward: ``model(batch, drop=None | 'none' | family | Sequence[family] | per-sample list, return_latent=False)``.
``drop`` names the WITHHELD families: a string or a list of family-name strings applies to every sample; a list whose
entries are None / 'none' / tuples / lists / sets is per sample. ``drop=None`` reads ``meta['withhold']`` and, in
training, applies ``subset_dropout`` (``uniform``: one uniform non-empty subset of the present families per sample,
torch RNG). Outputs:

=================  ====================================================================================================
``ref_logits``     ``[B,R,Z,H,W]`` region logits on the reference grid (R = len(regions); no raters on public data)
``latent_logits``  None (no rater offset: ``ref_logits`` is the latent; avoids double counting in ``distill_loss``)
``aux_logits``     None; ``rater`` None
``occ``            ``[B,R,...]`` occupancy in [0, 1] (``occ_logits`` the logits), None when ``sov`` is off
``ssn``            ``{'mean' = ref_logits, 'cov_factor' [B,rank*R,Z,h,w], 'cov_diag' [B,R,Z,h,w], 'scale', 'n_regions'}``
``ds_logits``      ``[stride-2, stride-4]`` R-channel deep-supervision logits (None when off)
``ref_shapes``     per-sample (Z,H,W); ``aux_shapes`` [None]*B
``used``           per-sample tuple of used families; ``drop`` per-sample tuple of withheld families
``subset_code``    per-sample subset code (bits of the used families); ``families``; ``regions``
``src_to_ref_eff`` ``{family: [B,4,4] float64}`` voxel maps actually used (identity for unused families)
``latent_feats``   with ``return_latent`` (levels), as in ``TandemNet``
=================  ====================================================================================================

Hooks for subclasses (e.g. the evidential heads): ``_extra_heads(res, ctx)`` with ctx keys ``levels`` (one ``(slots, valid,
zoff)`` per level, dicts over ALL K families, None when unused), ``d0``, ``B``, ``z_mm``, ``tokens``, ``sp_ref``,
``ref_shape``, ``used``, ``families``, ``ref_family``, ``subset_code``, ``n_regions`` (plus internal keys);
``_subset_d0(ctx, keep)`` = fusion + SAS + FiLM + decoder with only ``keep``, reusing the encoder features (equal to a
forward with the complement withheld); ``subset_code(keep)``. ``predict_subsets(sample, subsets)`` encodes every
family once and yields the output of every subset (evaluation; equal to the per-subset forward).
"""
from __future__ import annotations

import dataclasses
import math
import warnings
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from ..registry import register_model
from .encoder import Encoder2p5D
from .heads import Decoder2D, SideFiLM
from .heads_k import OccupancyHeadK, SSNHeadK, ssn_sample_k
from .sas import SASStage
from .tandem import LATENT_LEVELS, TandemConfig, TandemNet, _ceil_to, _crop, _pad_high, _stack_pad
from .wsa import inv_affine, theta_from_voxel_map, to_xyz_order, valid_map, warp
from .wsa_k import FusionBlockK, n_subsets, subset_code as _subset_code

__all__ = ["TandemKConfig", "TandemKNet", "build_tandem_k"]

Shape3 = Tuple[int, int, int]
_TANDEM_DEFAULT_SEQ_DROPOUT = TandemConfig().seq_dropout


@dataclass
class TandemKConfig(TandemConfig):
    """``model.params`` of ``tandem_k``: every body / fusion / SAS / head key of :class:`TandemConfig` plus the K keys
    below; raters, the learned delta, the V-JEPA prior, role encoders and the two-source sequence dropout are refused."""

    families: Tuple[str, ...] = ()
    ref_family: str = ""
    regions: Tuple[str, ...] = ("lesion",)
    subset_dropout: str = "none"              # 'none' | 'uniform' (training-time draw when drop is None)
    avail_embed_mode: str = "subset"          # 'subset' (Embedding(2^K - 1)) | 'additive' (sum of K presence vectors)
    skip_identity_warp: bool = True
    # changed defaults for public data (no raters, no laterality prompt; reliability fusion gate)
    rater: bool = False
    side: bool = False
    fusion_gate: str = "reliability"

    @classmethod
    def from_params(cls, params: Optional[Dict[str, Any]]) -> "TandemKConfig":
        p = dict(params or {})
        if p.get("seq_dropout") is not None and tuple(p["seq_dropout"]) != tuple(_TANDEM_DEFAULT_SEQ_DROPOUT):
            raise ValueError("tandem_k: seq_dropout is the two-source dropout; use subset_dropout")
        p.pop("seq_dropout", None)
        if p.get("rater"):
            raise ValueError("tandem_k: rater heads need one label per family grid; public data has one label")
        if p.get("learned_delta"):
            raise ValueError("tandem_k: learned_delta is not supported")
        if p.get("vjepa_prior") is not None:
            raise ValueError("tandem_k: vjepa_prior is not supported")
        if p.get("rater_anchor") is not None:
            raise ValueError("tandem_k: rater_anchor needs raters")
        if p.get("encoder_assignment", "family") != "family":
            raise ValueError("tandem_k: encoders are per family (encoder_assignment 'role' is refused)")
        for k in ("families", "regions"):
            if k in p and p[k] is not None:
                p[k] = tuple(str(v) for v in p[k])
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(p) - names)
        if unknown:
            raise ValueError(f"unknown tandem_k params {unknown}; known: {sorted(names)}")
        for k in ("channels", "blocks", "sas_levels"):
            if k in p and p[k] is not None:
                p[k] = tuple(p[k])
        cfg = cls(**p)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        super().validate()
        fams = tuple(self.families)
        if len(fams) < 2 or len(set(fams)) != len(fams):
            raise ValueError(f"tandem_k needs >= 2 unique families, got {fams}")
        if self.ref_family not in fams:
            raise ValueError(f"ref_family {self.ref_family!r} must be one of {fams}")
        if not self.regions or len(set(self.regions)) != len(self.regions):
            raise ValueError(f"regions must be unique and non-empty, got {self.regions}")
        if self.subset_dropout not in ("none", "uniform"):
            raise ValueError("subset_dropout must be 'none' or 'uniform'")
        if self.avail_embed_mode not in FusionBlockK.EMBED_MODES:
            raise ValueError(f"avail_embed_mode must be one of {FusionBlockK.EMBED_MODES}")
        if self.rater or self.learned_delta or self.vjepa_prior is not None or self.rater_anchor is not None:
            raise ValueError("tandem_k refuses rater / learned_delta / vjepa_prior / rater_anchor")
        if len(fams) > 10:
            raise ValueError("tandem_k supports at most 10 families (subset embedding size 2^K - 1)")


class TandemKNet(nn.Module):
    """K-family TANDEM backbone (``tandem_k``); see the module docstring for the contract."""

    expects_tensor = False
    supports_subset_drop = True
    supports_ref_native = True   # acquisition student (ref_native path; attribute only)

    def __init__(self, cfg: TandemKConfig) -> None:
        super().__init__()
        self.cfg = cfg
        ch = cfg.channels
        self.families: Tuple[str, ...] = tuple(cfg.families)
        self.ref_family = cfg.ref_family
        self.regions: Tuple[str, ...] = tuple(cfg.regions)
        self.n_regions = R = len(self.regions)
        self.n_levels = len(ch)
        self.multiple = 2 ** (self.n_levels - 1)
        p3d = dict(conv3d_from_level=cfg.conv3d_from_level, tp_gate=cfg.tp_gate, s_ref=cfg.s_ref)
        self._use_spacing = cfg.conv3d_from_level is not None and cfg.tp_gate == "spacing"
        K = len(self.families)
        if cfg.fusion == "wsa":
            self.encoders = nn.ModuleDict({f: Encoder2p5D(1, ch, cfg.blocks, cfg.tp_conv, **p3d) for f in self.families})
            self.fusions = nn.ModuleList([FusionBlockK(c, self.families, use_avail_embed=cfg.avail_embed,
                                                       avail_embed_mode=cfg.avail_embed_mode,
                                                       zoff_channel=cfg.wsa_z == "nearest", gate=cfg.fusion_gate)
                                          for c in ch])
            self.input_absent = None
        else:  # input_concat ablation: every family resampled onto the reference grid at the input
            self.encoders = nn.ModuleDict({"shared": Encoder2p5D(K, ch, cfg.blocks, cfg.tp_conv, **p3d)})
            self.fusions = None
            self.input_absent = nn.Parameter(torch.zeros(K))
        self.sas = nn.ModuleDict({
            str(lv): SASStage(cfg.sas, ch[lv], depth=cfg.sas_depth, d_state=cfg.sas_state, s_ref=cfg.s_ref,
                              spacing_aware=cfg.sas_spacing_aware, pe=cfg.sas_abs_pe, chunk=cfg.sas_chunk,
                              dt_min=cfg.dt_min, dt_max=cfg.dt_max, expand=cfg.sas_expand,
                              discretization=cfg.sas_discretization)
            for lv in cfg.sas_levels})
        self.side_film = SideFiLM(ch[-1], n_tokens=7 if cfg.side_frame == "image" else 3) if cfg.side else None
        self.decoder = Decoder2D(ch, cfg.decoder_convs, **p3d)
        self.latent_head = nn.Conv3d(ch[0], R, 1)
        self.occ_head = OccupancyHeadK(ch[0], R) if cfg.sov else None
        self.ssn_level = int(round(math.log2(cfg.ssn_scale)))
        self.ssn_head = SSNHeadK(ch[self.ssn_level], rank=cfg.ssn_rank, scale=cfg.ssn_scale, n_regions=R) \
            if cfg.ssn else None
        self.ds_heads = None
        if cfg.deep_supervision:
            self.ds_heads = nn.ModuleList([nn.Conv3d(ch[k], R, 1) for k in (1, 2)])
            for h in self.ds_heads:
                nn.init.zeros_(h.bias)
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

    def subset_code(self, keep: Sequence[str]) -> int:
        return _subset_code(self.families, keep)

    latent_levels = TandemNet.latent_levels
    latent_channels = TandemNet.latent_channels

    def _side_token(self, s: Dict[str, Any], affine_xyz: Optional[torch.Tensor]) -> int:
        return TandemNet._side_token(self, s, affine_xyz)  # uses only self.cfg / self.training

    # ---------------------------------------------------------------- withholding
    def _norm_withheld(self, d: Any) -> Optional[Tuple[str, ...]]:
        if d is None:
            return None
        if isinstance(d, str):
            return () if d == "none" else (d,)
        return tuple(str(v) for v in d)

    def _withheld_per_sample(self, batch: Sequence[Dict[str, Any]], drop: Any) -> List[Optional[Tuple[str, ...]]]:
        B = len(batch)
        if drop is None or isinstance(drop, str):
            return [self._norm_withheld(drop)] * B
        drop = list(drop)
        if all(isinstance(d, str) and d != "none" for d in drop) and set(drop) <= set(self.families):
            return [tuple(drop)] * B  # one withheld set for every sample
        if len(drop) != B:
            raise ValueError(f"per-sample drop list has {len(drop)} entries for {B} samples")
        return [self._norm_withheld(d) for d in drop]

    def _present(self, s: Dict[str, Any]) -> List[str]:
        src = s.get("sources") or {}
        av = s.get("avail")
        a = [True] * len(self.families) if av is None else [bool(v) for v in torch.as_tensor(av).reshape(-1).tolist()]
        return [f for f, ok in zip(self.families, a) if ok and (src.get(f) or {}).get("image") is not None]

    def _draw_uniform(self, present: Sequence[str]) -> Tuple[str, ...]:
        """Training ``subset_dropout: uniform``: the withheld complement of a uniform non-empty subset (torch RNG)."""
        n = len(present)
        if n <= 1:
            return ()
        c = int(torch.randint(1, 2 ** n, (1,)).item())
        return tuple(f for j, f in enumerate(present) if not (c >> j) & 1)

    # ---------------------------------------------------------------- per-sample preparation
    def _prepare(self, s: Dict[str, Any], withheld: Optional[Tuple[str, ...]]) -> Dict[str, Any]:
        fams, rf = self.families, self.ref_family
        if tuple(s.get("families") or fams) != fams:
            raise ValueError(f"{s.get('case_id')}: sample families {tuple(s.get('families') or ())} != model {fams}")
        if s.get("ref_family", rf) != rf:
            raise ValueError(f"{s.get('case_id')}: ref_family {s.get('ref_family')!r} != model {rf!r}")
        ref = s.get("ref")
        if ref is None:
            raise ValueError(f"sample {s.get('case_id')} has no 'ref' (the reference grid)")
        present = self._present(s)
        if withheld is None:
            meta = s.get("meta") if isinstance(s.get("meta"), dict) else {}
            wh = meta.get("withhold")
            if wh:
                withheld = tuple(wh)
            elif self.training and self.cfg.subset_dropout == "uniform":
                withheld = self._draw_uniform(present)
            else:
                withheld = ()
        bad = set(withheld) - set(fams)
        if bad:
            raise ValueError(f"unknown withheld families {sorted(bad)}; families {fams}")
        used = tuple(f for f in present if f not in set(withheld))
        if not used:
            raise ValueError(f"{s.get('case_id')}: no family left (present {present}, withheld {tuple(withheld)})")
        for k in ("image", "mask", "region_masks"):
            if ref.get(k) is not None:
                ref_shape = tuple(int(v) for v in ref[k].shape[-3:])
                break
        else:
            if ref.get("shape") is None:
                raise ValueError("ref needs an image, a mask, region_masks or a 'shape' to define the reference grid")
            ref_shape = tuple(int(v) for v in ref["shape"][-3:])
        src = s["sources"]
        s2r = s.get("src_to_ref") or {}
        eye = torch.eye(4, dtype=torch.float64)
        sd: Dict[str, Dict[str, Any]] = {}
        T: Dict[str, torch.Tensor] = {}
        shapes: Dict[str, Shape3] = {}
        ident: Dict[str, bool] = {}
        for f in used:
            d = src[f]
            if f == rf and s.get("ref_native") is not None:  # the genuine thick reference on its own grid
                d = s["ref_native"]
                M = s.get("ref_native_to_ref")
                if M is None:
                    raise ValueError(f"{s.get('case_id')}: ref_native without ref_native_to_ref")
                Tf = to_xyz_order(torch.as_tensor(M, dtype=torch.float64).cpu(), self.cfg.index_order)
                shp = tuple(int(v) for v in d["image"].shape[-3:])
                ident[f] = bool(self.cfg.skip_identity_warp and shp == ref_shape and torch.allclose(Tf, eye, atol=1e-6))
            elif f == rf:  # the canvas itself: never warped
                Tf, shp = eye, tuple(int(v) for v in d["image"].shape[-3:])
                if shp != ref_shape:
                    raise ValueError(f"{s.get('case_id')}: reference image {shp} vs reference grid {ref_shape}")
                ident[f] = True
            else:
                M = s2r.get(f)
                if M is None:
                    if ref.get("affine") is None or d.get("affine") is None:
                        raise ValueError(f"{s.get('case_id')}: family {f} has no src_to_ref and no affines")
                    M = inv_affine(torch.as_tensor(ref["affine"], dtype=torch.float64).cpu()) @ \
                        torch.as_tensor(d["affine"], dtype=torch.float64).cpu()
                Tf = to_xyz_order(torch.as_tensor(M, dtype=torch.float64).cpu(), self.cfg.index_order)
                shp = tuple(int(v) for v in d["image"].shape[-3:])
                ident[f] = bool(self.cfg.skip_identity_warp and shp == ref_shape and torch.allclose(Tf, eye, atol=1e-6))
            sd[f], T[f], shapes[f] = d, Tf, shp
        aff = ref.get("affine")
        aff_xyz = None
        if aff is not None:
            aff_xyz = torch.as_tensor(aff, dtype=torch.float64).cpu()
            if self.cfg.index_order == "zyx":
                aff_xyz = aff_xyz[:, [2, 1, 0, 3]]
        spacing = torch.as_tensor(ref.get("spacing", [1.0, 1.0, self.cfg.s_ref]), dtype=torch.float64).reshape(-1)[:3]
        z_mm = ref.get("z_mm")
        if z_mm is None:
            z_mm = torch.arange(ref_shape[0], dtype=torch.float64) * float(spacing[2])
        z_mm = torch.as_tensor(z_mm, dtype=torch.float64).reshape(-1).cpu()
        if z_mm.numel() != ref_shape[0]:
            raise ValueError(f"ref z_mm has {z_mm.numel()} entries for {ref_shape[0]} slices")
        sp_f = {}
        if self._use_spacing:
            for f in used:
                a = sd[f].get("spacing")
                a = torch.as_tensor(a, dtype=torch.float64).reshape(-1) if a is not None else None
                sp_f[f] = float(a[2]) if a is not None and a.numel() >= 3 else float(self.cfg.s_ref)
        return {"sample": s, "ref_shape": ref_shape, "present": tuple(present), "withheld": tuple(withheld),
                "used": used, "sd": sd, "T": T, "shapes": shapes, "ident": ident, "z_mm": z_mm,
                "spacing": spacing.cpu(), "sp_f": sp_f, "side_token": self._side_token(s, aff_xyz)}

    @staticmethod
    def _group_key(p: Dict[str, Any]) -> Tuple:
        return (p["ref_shape"], tuple((f, p["shapes"][f], p["ident"][f]) for f in p["used"]))

    # ---------------------------------------------------------------- encode / fuse / decode / heads
    def _encode_group(self, preps: List[Dict[str, Any]], families: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        """Encoders (each used family on its own padded grid) and the per-level fusion inputs on the reference grid
        (warped features, warped validity, z offsets) of ``families`` (default the group's used families)."""
        cfg, dev = self.cfg, self.device
        B, p0 = len(preps), preps[0]
        enc_f = tuple(p0["used"] if families is None else families)
        ref_shape: Shape3 = p0["ref_shape"]
        m = self.multiple
        ref_pad: Shape3 = (ref_shape[0], _ceil_to(ref_shape[1], m), _ceil_to(ref_shape[2], m))
        z_mm = torch.stack([p["z_mm"] for p in preps]).to(dev, torch.float32)
        tokens = torch.tensor([p["side_token"] for p in preps], dtype=torch.long, device=dev)
        sp_ref = None
        if self._use_spacing:
            sp_ref = torch.tensor([float(p["spacing"][2]) for p in preps], dtype=torch.float32, device=dev)
        znear = cfg.wsa_z == "nearest"

        def lvl_shape(shape: Shape3, lv: int) -> Shape3:
            s = 2 ** lv
            return (shape[0], shape[1] // s, shape[2] // s)

        def images(f: str, pad: Shape3) -> torch.Tensor:
            xs = [torch.as_tensor(p["sd"][f]["image"]).to(dev, non_blocking=True).float() for p in preps]
            return _pad_high(torch.stack([x if x.ndim == 4 else x[None] for x in xs], dim=0), pad)

        ctx: Dict[str, Any] = {"B": B, "ref_shape": ref_shape, "ref_pad": ref_pad, "z_mm": z_mm, "tokens": tokens,
                               "sp_ref": sp_ref, "used": enc_f, "families": self.families,
                               "ref_family": self.ref_family, "n_regions": self.n_regions, "preps": preps}
        if cfg.fusion == "wsa":
            feats: Dict[str, Tuple[List[torch.Tensor], Shape3, Shape3]] = {}
            for f in enc_f:
                shp = p0["shapes"][f]
                pad = (shp[0], _ceil_to(shp[1], m), _ceil_to(shp[2], m))
                x = images(f, pad)
                if sp_ref is None:
                    F_f = self._ck(self.encoders[f], x)
                else:
                    spf = torch.tensor([float(p["sp_f"][f]) for p in preps], dtype=torch.float32, device=dev)
                    F_f = self._ck(self.encoders[f], x, None, spf)
                feats[f] = (F_f, shp, pad)
            T_inv = {f: inv_affine(torch.stack([p["T"][f] for p in preps])) for f in enc_f if not p0["ident"][f]}
            levels = []
            for lv in range(self.n_levels):
                s = 2 ** lv
                rs = lvl_shape(ref_pad, lv)
                raw: Dict[str, Optional[torch.Tensor]] = {f: None for f in self.families}
                val: Dict[str, Optional[torch.Tensor]] = {f: None for f in self.families}
                zof: Dict[str, Optional[torch.Tensor]] = {f: None for f in self.families}
                for f in enc_f:
                    F_f, shp, pad = feats[f]
                    if p0["ident"][f]:
                        raw[f] = F_f[lv]
                        val[f] = valid_map(shp, pad, s, B, dev)
                    else:
                        th = theta_from_voxel_map(T_inv[f], rs, lvl_shape(pad, lv), s)
                        raw[f], zof[f] = warp(F_f[lv], th, rs, z_nearest=znear)
                        val[f], _ = warp(valid_map(shp, pad, s, B, dev), th, rs, z_nearest=znear)
                levels.append((raw, val, zof))
            ctx["levels"] = levels
        else:
            imgs: Dict[str, torch.Tensor] = {}
            for f in enc_f:
                shp = p0["shapes"][f]
                pad = (shp[0], _ceil_to(shp[1], m), _ceil_to(shp[2], m))
                x = images(f, pad)
                if p0["ident"][f]:
                    imgs[f] = (x, valid_map(shp, pad, 1, B, dev))
                else:
                    th = theta_from_voxel_map(inv_affine(torch.stack([p["T"][f] for p in preps])), ref_pad, pad, 1)
                    xa, _ = warp(x, th, ref_pad, z_nearest=znear)
                    va, _ = warp(valid_map(shp, pad, 1, B, dev), th, ref_pad, z_nearest=znear)
                    imgs[f] = (xa, va)
            ctx["images"] = imgs
            ctx["levels"] = None
        return ctx

    def _fuse(self, ctx: Dict[str, Any], keep: Sequence[str]) -> List[torch.Tensor]:
        keep = tuple(f for f in self.families if f in set(keep))
        if not keep or not set(keep) <= set(ctx["used"]):
            raise ValueError(f"keep {keep} must be a non-empty subset of the encoded families {ctx['used']}")
        B, dev = ctx["B"], self.device
        if self.cfg.fusion == "wsa":
            codes = torch.full((B,), self.subset_code(keep), dtype=torch.long, device=dev)
            fused = []
            for lv, (raw, val, zof) in enumerate(ctx["levels"]):
                sl = {f: (raw[f] if f in keep else None) for f in self.families}
                vl = {f: (val[f] if f in keep else None) for f in self.families}
                zl = {f: (zof[f] if f in keep else None) for f in self.families}
                fused.append(self.fusions[lv](sl, vl, codes, zl))
            return fused
        rp = ctx["ref_pad"]
        chans = []
        for k, f in enumerate(self.families):
            if f in keep:
                x, v = ctx["images"][f]
                chans.append(x * v + self.input_absent[k] * (1.0 - v))
            else:
                chans.append(self.input_absent[k].view(1, 1, 1, 1, 1).expand(B, 1, *rp))
        xin = torch.cat(chans, dim=1)
        if ctx["sp_ref"] is None:
            return list(self._ck(self.encoders["shared"], xin))
        return list(self._ck(self.encoders["shared"], xin, None, ctx["sp_ref"]))

    def _decode(self, ctx: Dict[str, Any], fused: List[torch.Tensor]) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        fused = list(fused)
        for lv_s, stage in self.sas.items():
            lv = int(lv_s)
            fused[lv] = stage(fused[lv], ctx["z_mm"])
        if self.side_film is not None:
            fused[-1] = self.side_film(fused[-1], ctx["tokens"])
        sp_ref = ctx["sp_ref"]
        dec = self._ck(self.decoder, fused) if sp_ref is None else self._ck(self.decoder, fused, sp_ref)
        return dec, fused

    def _subset_d0(self, ctx: Dict[str, Any], keep: Sequence[str]) -> torch.Tensor:
        """Fusion + SAS + FiLM + decoder with only ``keep`` (encoder features of ``ctx`` reused): the full-resolution
        decoder features ``d_0`` of a forward with the complement withheld."""
        dec, _ = self._decode(ctx, self._fuse(ctx, keep))
        return dec[-1]

    def _heads(self, ctx: Dict[str, Any], dec: List[torch.Tensor], fused: List[torch.Tensor],
               lat_levels: Sequence[int]) -> Dict[str, Any]:
        ref_shape = ctx["ref_shape"]
        d0 = dec[-1]
        Lg = self.latent_head(d0).float()
        res: Dict[str, Any] = {"ref_logits": _crop(Lg, ref_shape)}
        if self.occ_head is not None:
            res["occ_logits"] = _crop(self.occ_head(d0), ref_shape)
        if self.ssn_head is not None:
            ss = self.ssn_head(dec[len(dec) - 1 - self.ssn_level])
            res["cov_factor"], res["cov_diag"] = ss["cov_factor"], ss["cov_diag"]
        if self.ds_heads is not None:
            for k in (1, 2):
                s = 2 ** k
                lg = self.ds_heads[k - 1](dec[len(dec) - 1 - k]).float()
                res[f"ds_logit_{k}"] = lg[..., :ref_shape[0], :-(-ref_shape[1] // s), :-(-ref_shape[2] // s)]
        for lv in lat_levels:
            s = 2 ** lv
            res[f"latent_feat_{lv}"] = fused[lv][..., :ref_shape[0], :-(-ref_shape[1] // s), :-(-ref_shape[2] // s)]
        return res

    def _run(self, ctx: Dict[str, Any], keep: Sequence[str], lat_levels: Sequence[int] = ()) -> Dict[str, Any]:
        keep = tuple(f for f in self.families if f in set(keep))
        dec, fused = self._decode(ctx, self._fuse(ctx, keep))
        res = self._heads(ctx, dec, fused, lat_levels)
        hook = dict(ctx, d0=dec[-1], keep=keep, subset_code=self.subset_code(keep))
        hook["used"] = keep
        self._extra_heads(res, hook)
        return res

    def _extra_heads(self, res: Dict[str, Any], ctx: Dict[str, Any]) -> None:
        """Hook for subclasses (e.g. the K evidential heads); no-op here."""
        return None

    # ---------------------------------------------------------------- forward
    def forward(self, batch: Union[List[Dict[str, Any]], Dict[str, Any]], drop: Any = None,
                return_latent: Union[None, bool, Sequence[int]] = False) -> Dict[str, Any]:
        lat_levels = self.latent_levels(return_latent)
        if isinstance(batch, dict):
            batch = [batch]
        if not isinstance(batch, (list, tuple)) or not batch:
            raise TypeError("tandem_k expects a non-empty list of K-family sample dicts (anvs.contracts)")
        withheld = self._withheld_per_sample(batch, drop)
        preps = [self._prepare(s, w) for s, w in zip(batch, withheld)]
        groups: Dict[Tuple, List[int]] = {}
        for i, p in enumerate(preps):
            groups.setdefault(self._group_key(p), []).append(i)
        per: List[Optional[Dict[str, Any]]] = [None] * len(batch)
        for idx in groups.values():
            gp = [preps[i] for i in idx]
            ctx = self._encode_group(gp)
            res = self._run(ctx, gp[0]["used"], lat_levels)
            for j, i in enumerate(idx):
                per[i] = {k: (v[j:j + 1] if isinstance(v, torch.Tensor) else v) for k, v in res.items()}
        out = self._assemble(preps, per)  # type: ignore[arg-type]
        if lat_levels:
            out["latent_feats"] = {lv: _stack_pad([r[f"latent_feat_{lv}"] for r in per]) for lv in lat_levels}
            out["latent_shapes"] = {lv: [tuple(r[f"latent_feat_{lv}"].shape[-3:]) for r in per] for lv in lat_levels}
        return out

    def _assemble(self, preps: List[Dict[str, Any]], per: List[Dict[str, Any]]) -> Dict[str, Any]:
        def col(k: str) -> List[Optional[torch.Tensor]]:
            return [r.get(k) for r in per]

        ref_logits = _stack_pad(col("ref_logits"))
        out: Dict[str, Any] = {
            "ref_logits": ref_logits, "aux_logits": None, "latent_logits": None, "occ": None, "occ_logits": None,
            "ssn": None, "rater": None, "ds_logits": None, "delta": None,
            "ref_shapes": [p["ref_shape"] for p in preps], "aux_shapes": [None] * len(preps),
            "used": [p["used"] for p in preps], "drop": [p["withheld"] for p in preps],
            "subset_code": [self.subset_code(p["used"]) for p in preps], "families": self.families,
            "regions": self.regions,
        }
        if self.ds_heads is not None:
            out["ds_logits"] = [_stack_pad(col("ds_logit_1")), _stack_pad(col("ds_logit_2"))]
        if self.occ_head is not None:
            ol = _stack_pad(col("occ_logits"))
            out["occ_logits"] = ol
            out["occ"] = torch.sigmoid(ol) if ol is not None else None
        if self.ssn_head is not None:
            out["ssn"] = {"mean": ref_logits, "cov_factor": _stack_pad(col("cov_factor")),
                          "cov_diag": _stack_pad(col("cov_diag")), "scale": self.cfg.ssn_scale,
                          "n_regions": self.n_regions}
        eye = torch.eye(4, dtype=torch.float64)
        out["src_to_ref_eff"] = {f: torch.stack([p["T"].get(f, eye) if f in p["used"] else eye for p in preps])
                                 for f in self.families}
        for k in per[0]:  # extra per-group keys of subclasses (_extra_heads), stacked when they are tensors
            if k in out or k.startswith(("ds_logit_", "latent_feat_")) or k in ("occ_logits", "cov_factor",
                                                                                 "cov_diag", "ref_logits"):
                continue
            vals = col(k)
            out[k] = _stack_pad(vals) if all(isinstance(v, torch.Tensor) and v.ndim == 5 for v in vals) else vals
        return out

    # ---------------------------------------------------------------- evaluation helpers
    @torch.no_grad()
    def predict_subsets(self, sample: Dict[str, Any], subsets: Sequence[Sequence[str]]
                        ) -> Iterator[Tuple[Tuple[str, ...], Optional[Dict[str, Any]]]]:
        """Encode every present family of ONE sample once and yield ``(subset, out)`` for each requested subset
        (``out`` as ``forward([sample], drop=<complement>)``; ``None`` when the subset is not available)."""
        prep = self._prepare(sample, ())
        ctx = self._encode_group([prep])
        for S in subsets:
            keep = tuple(f for f in self.families if f in set(S))
            if not keep or not set(keep) <= set(prep["used"]):
                yield tuple(S), None
                continue
            p2 = dict(prep, used=keep, withheld=tuple(f for f in prep["present"] if f not in keep))
            res = self._run(ctx, keep)
            yield keep, self._assemble([p2], [res])

    def sample_logits(self, out: Dict[str, Any], K: int = 16, index: int = 0) -> torch.Tensor:
        """``K`` SSN samples of the region logits of one sample, ``[K,1,R,Z,H,W]`` on the reference grid."""
        if out.get("ssn") is None:
            raise RuntimeError("model was built with ssn=False")
        return ssn_sample_k(out["ssn"], K, index=index, out_shape=out["ref_shapes"][index])

    @torch.no_grad()
    def ssn_sample(self, out: Dict[str, Any], K: int = 16, style: str = "ref") -> torch.Tensor:
        """``K`` SSN logit samples ``[K,B,R,Z,H,W]`` of every sample (zero-padded at the high end)."""
        per = [self.sample_logits(out, K, index=i) for i in range(len(out["ref_shapes"]))]
        zm, hm, wm = (max(t.shape[3 + a] for t in per) for a in range(3))
        res = per[0].new_zeros(K, len(per), self.n_regions, zm, hm, wm)
        for i, t in enumerate(per):
            res[:, i:i + 1, :, :t.shape[3], :t.shape[4], :t.shape[5]] = t
        return res

    @torch.no_grad()
    def predict(self, batch: List[Dict[str, Any]], K: int = 32, drop: Any = None) -> List[Dict[str, Any]]:
        """Per sample: region probabilities ``[R,Z,H,W]``, binary volumes (mL, p > 0.5), occupancy volumes and, with
        the SSN, ``K`` binary volume samples per region ``[K,R]`` (mL)."""
        was = self.training
        self.eval()
        try:
            out = self(batch, drop=drop)
        finally:
            self.train(was)
        res = []
        for i, s in enumerate(batch):
            rs = out["ref_shapes"][i]
            sp = torch.as_tensor(s["ref"].get("spacing", [1.0, 1.0, 1.0]), dtype=torch.float64).reshape(-1)[:3]
            vml = float(sp.prod()) / 1000.0
            pr = torch.sigmoid(_crop(out["ref_logits"][i:i + 1], rs).float())[0]
            r: Dict[str, Any] = {"prob": pr, "volume_ml": {g: float((pr[c] > 0.5).sum()) * vml
                                                           for c, g in enumerate(self.regions)},
                                 "used": out["used"][i]}
            if out.get("occ") is not None:
                occ = _crop(out["occ"][i:i + 1], rs).float()[0]
                r["occ"] = occ
                r["occ_volume_ml"] = {g: float(occ[c].sum()) * vml for c, g in enumerate(self.regions)}
            if out.get("ssn") is not None and K > 0:
                eta = self.sample_logits(out, K, index=i)[:, 0]
                r["ssn_volume_samples_ml"] = ((eta > 0).flatten(2).sum(2).double() * vml).cpu()
            res.append(r)
        return res


@register_model("tandem_k")
def build_tandem_k(params: Optional[Dict[str, Any]] = None) -> TandemKNet:
    """``build_model({'name': 'tandem_k', 'params': {...}})`` -> :class:`TandemKNet` (see :class:`TandemKConfig`)."""
    return TandemKNet(TandemKConfig.from_params(params))


# the K loss registers with the model (configs may still list anvs.losses_tandem_k in extra_imports)
from ... import losses_tandem_k as _losses_tandem_k  # noqa: E402,F401
