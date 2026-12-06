"""Evidential (Dirichlet) observation heads on the K-family backbone ``TandemKNet``.
Registered as ``'tandem_k_evidential'`` (configs list this module in ``extra_imports``); importing it also registers the
losses ``'tandem_k_evidential'`` and ``'evidential_k'`` (:mod:`anvs.losses_evidential_k`).

The point prediction is unchanged: :class:`TandemKENet` is :class:`~anvs.models.tandem.tandem_k.TandemKNet` (same
parameters, same forward, same ``ref_logits`` / occupancy / SSN) plus an evidential layer computed in the
``_extra_heads(res, ctx)`` hook of ``TandemKNet._run``. It is the two-family layer of :mod:`.evidential`
generalised to K families and R regions:

* **Per-source opinions** (``evid_source='decoder'``). For every USED family f of an output with |S| >= 2, fusion + SAS
  + side FiLM + decoder run once more with only f (``TandemKNet._subset_d0(ctx, (f,))``: the encoder features are
  reused; the computation of a forward with every other family withheld), under ``torch.no_grad()`` unless
  ``evid_src_grad``; ``EvidenceHead_f`` (:class:`EvidenceHeadK`: Conv(1,3,3) C0->16, InstanceNorm, LeakyReLU, 1x1
  16->2R, softplus in float32, clamp ``evid_max``) reads the (detached, with ``evid_detach``) ``d0_f``. With |S| = 1
  the present family's head reads the output's own ``d0``. Families outside S (absent on disk or withheld) are vacuous
  (u = 1). Evaluation (no gradient): the per-source evidence of f depends only on the encoder features and f, so it is
  computed once per encoded group and reused by every subset containing f (``ctx['evid_cache']``; identical numbers,
  |K| instead of sum_S |S| extra decoder passes in ``predict_subsets``).
* **Regions.** ``EvidenceHeadK`` outputs 2R channels, channel ``2r`` = e+ and ``2r + 1`` = e- of region r (the
  model's ``regions`` order). Opinion, Dempster's rule, the vacuous identity and the projected probability stay binary
  and act per region channel (:func:`opinion_k` = :func:`.evidential.opinion` per region; R = 1 is the two-source layout).
* **Combination** over the used families in canonical order (``evid_combine``): ``'ds'`` = sequential Dempster's rule
  (:func:`.evidential.ds_combine`; associative and commutative, the vacuous opinion is its exact identity, so absent
  families need no special case), ``'average'`` = mean of the present opinions (ablation).
  The fused opinion is the combination of the per-source opinions (``evid_fused_from='sources'``; a fused-feature
  pseudo-source is not implemented for K families and is refused here).
* **Conflict.** ``conflict_total`` = 1 - prod_j (1 - C_j) over the steps j of the sequential Dempster combination
  (C_j = b_acc d_j + d_acc b_j; one step: C_tot = C_1 exactly, which is the two-source per-source conflict for K = 2),
  ``conflict_pair_mean`` / ``conflict_pair_max`` = voxel-wise mean / maximum of the pairwise conflicts
  C_fg = b_f d_g + d_f b_g over the K(K-1)/2 used pairs; all three are 0 with one used family. The conflicts are always
  those of the per-source Dempster combination, also under ``'average'`` (as in the two-source layer).

Outputs: ``out['evid']`` (built by :meth:`TandemKENet._assemble`; every other key is the ``tandem_k`` one):

======================  ==============================================================================================
``e``                   ``{family: [B,2R,Z,H,W] | None}`` per-source evidence on the reference grid (zeros for samples
                        that do not use the family; None when no sample of the batch uses it)
``b`` / ``d`` / ``u``   fused opinion ``[B,R,Z,H,W]`` float32
``conflict_total``      ``[B,R,...]``; ``conflict_pair_mean`` / ``conflict_pair_max`` ``[B,R,...]``
``present``             per sample, per family (canonical order): the family is used by this output
``families``, ``regions``, ``step`` (``evid_step`` buffer), ``combine``, ``eps``, ``fused_from``
======================  ==============================================================================================

:meth:`TandemKENet.evidential_summary_k` turns one subset output into the evaluator's rows and per-region columns
(:func:`summarise_evidence_k`; ``anvs.evaluate_kfam`` calls it when present).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..registry import register_model
from .encoder import ConvNormAct
from .evidential import (COMBINE_RULES, EVID_SOURCES, ROI_DILATE, ROI_THR, ROI_THR_FALLBACK, EvidenceHead, ds_combine,
                         projected_prob, source_conflict)
from .tandem import _crop, _stack_pad
from .tandem_k import TandemKConfig, TandemKNet

__all__ = ["TandemKEConfig", "EvidenceHeadK", "TandemKENet", "build_tandem_k_evidential", "opinion_k",
           "combine_opinions_k", "total_conflict", "pairwise_conflicts", "evidence_maps_k", "summarise_evidence_k",
           "SUMMARY_COLUMNS", "FUSED_FROM_K", "SRC_MODES"]

Opinion = Tuple[torch.Tensor, torch.Tensor, torch.Tensor]   # (b, d, u), each [B,R,Z,H,W]
FUSED_FROM_K = ("sources",)
SRC_MODES = ("all",)
#: per-region scalar columns (``<f>`` = every model family); written on the 'fused' and 'evid*' rows by anvs.evaluate_kfam
SUMMARY_COLUMNS = ("evid_u", "evid_u_<f>", "evid_u_ml", "evid_conflict", "evid_conflict_p95", "evid_conflict_pair_mean",
                   "evid_conflict_pair_max", "vol_evid_soft_ml", "vol_evid_<f>_ml", "evid_roi_ml", "evid_roi_src",
                   "evid_present")


# --------------------------------------------------------------------------------------------------------------------
# Subjective-logic helpers for K families x R regions (pure functions; float32)
# --------------------------------------------------------------------------------------------------------------------
def opinion_k(e: torch.Tensor) -> Opinion:
    """Per-region Beta opinions of evidence ``e`` ``[B,2R,...]`` (channel 2r = e+, 2r+1 = e- of region r):
    ``S = e+ + e- + 2``, ``(b, d, u) = (e+/S, e-/S, 2/S)``, each ``[B,R,...]`` (R = 1: :func:`.evidential.opinion`)."""
    e = e.float()
    ep, en = e[:, 0::2], e[:, 1::2]
    S = ep + en + 2.0
    return ep / S, en / S, 2.0 / S


def combine_opinions_k(ops: Sequence[Opinion], rule: str = "ds", eps: float = 1e-6
                       ) -> Tuple[Opinion, List[torch.Tensor]]:
    """Combination of the PRESENT opinions ``ops`` (canonical family order) and the per-step Dempster conflicts
    ``[C_1, ..., C_{n-1}]`` of the sequential rule. ``'ds'``: ``acc = ds_combine(acc, o)`` step by step (the same
    arithmetic as :func:`.evidential.combine_opinions`); ``'average'``: the mean of (b, d, u) (the step conflicts are
    still those of the sequential Dempster rule). One opinion: returned unchanged, no conflict step."""
    if not ops:
        raise ValueError("combine_opinions_k needs at least one opinion")
    if rule not in COMBINE_RULES:
        raise ValueError(f"evid_combine must be one of {COMBINE_RULES}, got {rule!r}")
    if len(ops) == 1:
        return ops[0], []
    acc = ops[0]
    cs: List[torch.Tensor] = []
    for o in ops[1:]:
        acc, C = ds_combine(acc, o, eps)
        cs.append(C)
    if rule == "average":
        n = float(len(ops))
        acc = (sum(o[0] for o in ops) / n, sum(o[1] for o in ops) / n, sum(o[2] for o in ops) / n)
    return acc, cs


def total_conflict(cs: Sequence[torch.Tensor], like: torch.Tensor) -> torch.Tensor:
    """``C_tot = 1 - prod_j (1 - C_j)`` (0 without a step; one step: ``C_1`` itself, exactly)."""
    if not cs:
        return torch.zeros_like(like, dtype=torch.float32)
    if len(cs) == 1:
        return cs[0]
    keep = 1.0 - cs[0]
    for c in cs[1:]:
        keep = keep * (1.0 - c)
    return 1.0 - keep


def pairwise_conflicts(ops: Sequence[Opinion], like: torch.Tensor,
                       present: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Voxel-wise mean and maximum of ``C_fg = b_f d_g + d_f b_g`` over the unordered pairs of ``ops``.

    ``present`` (``[B, len(ops)]`` bool; tensor models with per-sample availability): the opinions of absent families
    are vacuous (their pair conflicts are exactly 0), the mean divides by the number of PRESENT pairs per sample and is
    0 with fewer than two present families. Without ``present`` every listed opinion is present."""
    n = len(ops)
    if n < 2:
        z = torch.zeros_like(like, dtype=torch.float32)
        return z, z
    pairs = [source_conflict(ops[i], ops[j]) for i in range(n) for j in range(i + 1, n)]
    if len(pairs) == 1:
        return pairs[0], pairs[0]
    st = torch.stack(pairs, 0)
    mx = st.amax(0)
    if present is None:
        return st.mean(0), mx
    m = present.float().sum(1)                                  # [B] present families per sample
    npairs = (m * (m - 1.0) / 2.0).clamp_min(1.0).view(-1, *([1] * (like.ndim - 1)))
    return st.sum(0) / npairs, mx


def evidence_maps_k(e: Mapping[str, torch.Tensor], order: Sequence[str], rule: str = "ds", eps: float = 1e-6
                    ) -> Dict[str, Any]:
    """Fused opinion and conflict maps of the evidence ``e`` of the used families ``order`` (canonical order; every
    listed family present in every sample): ``{'ops': {f: (b, d, u)}, 'b', 'd', 'u', 'conflict_total',
    'conflict_pair_mean', 'conflict_pair_max'}`` (``[B,R,...]`` float32)."""
    fams = [f for f in order if e.get(f) is not None]
    if not fams:
        raise ValueError("evidence_maps_k needs the evidence of at least one family")
    ops = {f: opinion_k(e[f]) for f in fams}
    lst = [ops[f] for f in fams]
    (b, d, u), cs = combine_opinions_k(lst, rule, eps)
    pm, px = pairwise_conflicts(lst, b)
    return {"ops": ops, "b": b, "d": d, "u": u, "conflict_total": total_conflict(cs, b), "conflict_pair_mean": pm,
            "conflict_pair_max": px}


# --------------------------------------------------------------------------------------------------------------------
# Configuration and heads
# --------------------------------------------------------------------------------------------------------------------
@dataclass
class TandemKEConfig(TandemKConfig):
    """``model.params`` of ``tandem_k_evidential``: every :class:`TandemKConfig` key plus the ``evid_*`` keys of the two-source
    layer (:class:`.evidential.TandemEConfig`; unknown keys raise through ``TandemKConfig.from_params``)."""

    evid_source: str = "decoder"        # per-source opinions from per-source decoder passes
    evid_src_grad: bool = False         # False: per-source passes under no_grad
    evid_combine: str = "ds"            # 'ds' (sequential Dempster) | 'average' (ablation)
    evid_hidden: int = 16
    evid_bias_init: float = -2.0        # evidence softplus(-2) = 0.127 at init (u ~ 0.89)
    evid_max: float = 1.0e4             # evidence clamp
    evid_fused_from: str = "sources"    # K: only 'sources' (fused opinion = combination of the per-source opinions)
    evid_conflict_eps: float = 1.0e-6   # clamp of 1 - C in Dempster's rule (= loss.evidential.conflict_eps)
    evid_detach: bool = False           # True: pure trust layer (head inputs detached, heads clipped separately)
    evid_src_mode: str = "all"          # only 'all' (every used family at every pass) is implemented

    def validate(self) -> None:
        super().validate()
        if self.evid_source not in EVID_SOURCES:
            raise ValueError(f"evid_source must be one of {EVID_SOURCES}, got {self.evid_source!r}")
        if not isinstance(self.evid_src_grad, bool) or not isinstance(self.evid_detach, bool):
            raise ValueError("evid_src_grad and evid_detach must be bools")
        if self.evid_combine not in COMBINE_RULES:
            raise ValueError(f"evid_combine must be one of {COMBINE_RULES}, got {self.evid_combine!r}")
        if self.evid_fused_from not in FUSED_FROM_K:
            raise ValueError(f"tandem_k_evidential: evid_fused_from must be one of {FUSED_FROM_K} (a fused-feature "
                             f"pseudo-source is not part of the K layer), got "
                             f"{self.evid_fused_from!r}")
        if self.evid_src_mode not in SRC_MODES:
            raise ValueError(f"tandem_k_evidential: evid_src_mode must be one of {SRC_MODES} ('one' is not "
                             f"implemented: every used family is computed), got "
                             f"{self.evid_src_mode!r}")
        if int(self.evid_hidden) < 1 or not float(self.evid_max) > 0 or not 0 < float(self.evid_conflict_eps) < 1:
            raise ValueError("evid_hidden >= 1, evid_max > 0 and 0 < evid_conflict_eps < 1 required")
        if self.evid_detach and self.evid_src_grad:
            raise ValueError("evid_detach=True contradicts evid_src_grad=True")
        if self.fusion != "wsa":
            raise ValueError("tandem_k_evidential needs fusion='wsa' (per-source passes re-use the family slots; "
                             "input_concat has no per-family features)")


class EvidenceHeadK(EvidenceHead):
    """:class:`.evidential.EvidenceHead` with ``2R`` outputs (``e+``, ``e-`` per region, interleaved): the same
    layers, initialisation and forward (softplus in float32 with autocast disabled, clamp ``e_max``). With R = 1 a
    build from the same RNG state has exactly the parameters of ``EvidenceHead``."""

    def __init__(self, ch: int, n_regions: int = 1, hidden: int = 16, bias_init: float = -2.0,
                 e_max: float = 1.0e4) -> None:
        nn.Module.__init__(self)
        self.body = ConvNormAct(ch, hidden)
        self.out = nn.Conv3d(hidden, 2 * int(n_regions), 1)
        nn.init.normal_(self.out.weight, std=0.01)
        nn.init.constant_(self.out.bias, float(bias_init))
        self.e_max = float(e_max)
        self.n_regions = int(n_regions)


# --------------------------------------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------------------------------------
class TandemKENet(TandemKNet):
    """TandemKNet + the K evidential trust layer (module docstring). The TandemKNet parameters of a seeded build are
    those of plain ``tandem_k``: the evidence heads are built afterwards inside a forked RNG."""

    def __init__(self, cfg: TandemKEConfig) -> None:
        super().__init__(cfg)
        c0 = int(cfg.channels[0])
        with torch.random.fork_rng(devices=[]):   # built on the CPU (anvs.train moves the model afterwards)
            self.evid_heads = nn.ModuleDict({f: EvidenceHeadK(c0, self.n_regions, int(cfg.evid_hidden),
                                                              float(cfg.evid_bias_init), float(cfg.evid_max))
                                             for f in self.families})
        self.register_buffer("evid_step", torch.zeros((), dtype=torch.long))   # persistent (saved / resumed)

    # ---------------------------------------------------------------- forward
    def forward(self, batch: Union[List[Dict[str, Any]], Dict[str, Any]], drop: Any = None,
                return_latent: Union[None, bool, Sequence[int]] = False) -> Dict[str, Any]:
        if self.training and drop is None:   # teacher passes only (student / hinge passes pass drop explicitly)
            with torch.no_grad():
                self.evid_step.add_(1)
        return super().forward(batch, drop=drop, return_latent=return_latent)

    def separate_clip_params(self) -> List[nn.Parameter]:
        """``evid_detach``: the evidence-head parameters (clipped by ``anvs.train`` separately from the backbone)."""
        return list(self.evid_heads.parameters()) if self.cfg.evid_detach else []  # type: ignore[attr-defined]

    def _encode_group(self, preps: List[Dict[str, Any]], families: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        ctx = super()._encode_group(preps, families)
        ctx["evid_cache"] = {}   # per-source evidence of this group, reused across subsets when no gradient is taken
        return ctx

    def _source_evidence(self, ctx: Dict[str, Any], f: str, n_used: int) -> torch.Tensor:
        cfg: TandemKEConfig = self.cfg  # type: ignore[assignment]
        if n_used == 1:
            d0 = ctx["d0"].detach() if cfg.evid_detach else ctx["d0"]
            return _crop(self.evid_heads[f](d0), ctx["ref_shape"])
        if cfg.evid_src_grad:
            d0f = self._subset_d0(ctx, (f,))
        else:
            with torch.no_grad():
                d0f = self._subset_d0(ctx, (f,))
        if cfg.evid_detach:
            d0f = d0f.detach()
        e = _crop(self.evid_heads[f](d0f), ctx["ref_shape"])
        del d0f
        return e

    def _extra_heads(self, res: Dict[str, Any], ctx: Dict[str, Any]) -> None:
        cfg: TandemKEConfig = self.cfg  # type: ignore[assignment]
        used = tuple(f for f in self.families if f in set(ctx["used"]))
        cache = ctx.get("evid_cache") if not torch.is_grad_enabled() else None
        ev: Dict[str, torch.Tensor] = {}
        for f in used:
            if cache is not None and f in cache:
                ev[f] = cache[f]
                continue
            ev[f] = self._source_evidence(ctx, f, len(used))
            if cache is not None:
                cache[f] = ev[f]
        maps = evidence_maps_k(ev, used, cfg.evid_combine, float(cfg.evid_conflict_eps))
        for f in used:
            res[f"evid_e_{f}"] = ev[f]
        res.update(evid_b=maps["b"], evid_d=maps["d"], evid_u=maps["u"], evid_Ctot=maps["conflict_total"],
                   evid_Cpm=maps["conflict_pair_mean"], evid_Cpx=maps["conflict_pair_max"])

    def _assemble(self, preps: List[Dict[str, Any]], per: List[Dict[str, Any]]) -> Dict[str, Any]:
        base = [{k: v for k, v in r.items() if not k.startswith("evid_")} for r in per]
        out = super()._assemble(preps, base)

        def st(k: str) -> Optional[torch.Tensor]:
            return _stack_pad([r.get(k) for r in per])

        cfg: TandemKEConfig = self.cfg  # type: ignore[assignment]
        out["evid"] = {
            "e": {f: st(f"evid_e_{f}") for f in self.families},
            "b": st("evid_b"), "d": st("evid_d"), "u": st("evid_u"),
            "conflict_total": st("evid_Ctot"), "conflict_pair_mean": st("evid_Cpm"), "conflict_pair_max": st("evid_Cpx"),
            "present": [tuple(r.get(f"evid_e_{f}") is not None for f in self.families) for r in per],
            "families": self.families, "regions": self.regions, "step": int(self.evid_step.item()),
            "combine": cfg.evid_combine, "eps": float(cfg.evid_conflict_eps), "fused_from": cfg.evid_fused_from,
        }
        return out

    # ---------------------------------------------------------------- evaluation summary
    @torch.no_grad()
    def evidence_of_output(self, out: Dict[str, Any], index: int = 0) -> Optional[Dict[str, Any]]:
        """Maps of batch element ``index`` cropped to its reference grid: ``{'e': {f: [1,2R,Z,H,W]} (used families),
        'used', 'b', 'd', 'u', 'conflict_total', 'conflict_pair_mean', 'conflict_pair_max'}`` (float32)."""
        ev = out.get("evid")
        if ev is None:
            return None
        Z, H, W = (int(v) for v in out["ref_shapes"][index])

        def cr(t: torch.Tensor) -> torch.Tensor:
            return t[index:index + 1, :, :Z, :H, :W].float()

        used = [f for k, f in enumerate(self.families) if ev["present"][index][k]]
        res = {"e": {f: cr(ev["e"][f]) for f in used}, "used": used}
        for k in ("b", "d", "u", "conflict_total", "conflict_pair_mean", "conflict_pair_max"):
            res[k] = cr(ev[k])
        return res

    @torch.no_grad()
    def evidential_summary_k(self, out: Dict[str, Any], sample: Dict[str, Any], index: int = 0
                             ) -> Optional[Dict[str, Any]]:
        """Rows and per-region columns of one subset output (``anvs.evaluate_kfam``; :func:`summarise_evidence_k`)."""
        m = self.evidence_of_output(out, index)
        if m is None:
            return None
        return summarise_evidence_k(m["e"], m["used"], self.families, self.regions, sample,
                                    self.cfg.evid_combine, float(self.cfg.evid_conflict_eps), maps=m)  # type: ignore


# --------------------------------------------------------------------------------------------------------------------
# Per-case summary (shared by TandemKENet and the tensor wrapper anvs.models.baselines.evidential_tensor_k)
# --------------------------------------------------------------------------------------------------------------------
def _voxel_ml(sample: Dict[str, Any]) -> float:
    sp = torch.as_tensor(sample["ref"]["spacing"], dtype=torch.float64).reshape(-1)[:3]
    return float(sp.prod()) / 1000.0


@torch.no_grad()
def summarise_evidence_k(e: Mapping[str, torch.Tensor], used: Sequence[str], families: Sequence[str],
                         regions: Sequence[str], sample: Dict[str, Any], rule: str = "ds", eps: float = 1e-6,
                         maps: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """``{'probs': {'evid': p [R,Z,H,W], 'evid_<f>': p_f [R,Z,H,W] (used f only)}, 'scalars': {region: {...}}}``
    (numpy float32) of one subset of one case, from the per-source evidence ``e`` ``{f: [1,2R,Z,H,W]}`` of the used
    families (``maps``: the model's fused / conflict maps of that output, else computed by :func:`evidence_maps_k`).

    Per region (the two-source definitions of :func:`.evidential.summarise_evidence`, applied per region channel): ROI = union
    of the fused and per-source ``p > 0.5`` masks dilated by ``ROI_DILATE`` (z, y, x) = (1, 3, 3) voxels (fallback
    ``p > 0.05``, then the whole grid; ``evid_roi_src`` p50 | p05 | all). ``evid_u`` / ``evid_u_<f>`` = ROI means of the
    fused / per-source uncertainty mass (1.0 for a family absent or withheld in this subset), ``evid_u_ml`` = ROI
    integral of the fused u (mL), ``evid_conflict`` / ``evid_conflict_p95`` = ROI mean / 95th percentile of the total
    Dempster conflict, ``evid_conflict_pair_mean`` / ``evid_conflict_pair_max`` = ROI means of the voxel-wise mean /
    maximum pairwise conflict (0 with one used family), ``vol_evid_soft_ml`` = ROI sum of the fused p (mL),
    ``vol_evid_<f>_ml`` = binary ``p_f > 0.5`` volume (whole grid; None for an unused family), ``evid_roi_ml``,
    ``evid_present`` ('+'-joined used families)."""
    with torch.autocast(device_type=next(iter(e.values())).device.type, enabled=False):
        used = [f for f in families if f in set(used) and e.get(f) is not None]
        if maps is None:
            maps = evidence_maps_k({f: e[f] for f in used}, used, rule, eps)
        vml = _voxel_ml(sample)
        b, d, u = (maps[k].float() for k in ("b", "d", "u"))
        p = projected_prob((b, d, u))                                   # [1,R,Z,H,W]
        Ct, Cm, Cx = (maps[k].float() for k in ("conflict_total", "conflict_pair_mean", "conflict_pair_max"))
        ops = {f: opinion_k(e[f]) for f in used}
        p_f = {f: projected_prob(o) for f, o in ops.items()}
        u_f = {f: o[2] for f, o in ops.items()}
        scalars: Dict[str, Dict[str, Any]] = {}
        dz, dy, dx = ROI_DILATE
        for r, reg in enumerate(regions):
            pr = p[:, r:r + 1]
            roi, src = None, "all"
            for thr, name in ((ROI_THR, "p50"), (ROI_THR_FALLBACK, "p05")):
                m = pr > thr
                for v in p_f.values():
                    m = m | (v[:, r:r + 1] > thr)
                if bool(m.any()):
                    roi = F.max_pool3d(m.float(), kernel_size=(2 * dz + 1, 2 * dy + 1, 2 * dx + 1), stride=1,
                                       padding=(dz, dy, dx)) > 0
                    src = name
                    break
            if roi is None:
                roi = torch.ones_like(pr, dtype=torch.bool)
            n_roi = int(roi.sum())

            def rmean(t: torch.Tensor) -> float:
                return float(t[:, r:r + 1][roi].double().mean())

            c_roi = Ct[:, r:r + 1][roi].double().cpu().numpy()
            sc: Dict[str, Any] = {"evid_u": rmean(u)}
            for f in families:
                sc[f"evid_u_{f}"] = rmean(u_f[f]) if f in u_f else 1.0
            sc.update({
                "evid_u_ml": float(u[:, r:r + 1][roi].double().sum()) * vml,
                "evid_conflict": float(c_roi.mean()) if c_roi.size else 0.0,
                "evid_conflict_p95": float(np.percentile(c_roi, 95)) if c_roi.size else 0.0,
                "evid_conflict_pair_mean": rmean(Cm),
                "evid_conflict_pair_max": rmean(Cx),
                "vol_evid_soft_ml": float(pr[roi].double().sum()) * vml,
            })
            for f in families:
                sc[f"vol_evid_{f}_ml"] = float((p_f[f][:, r:r + 1] > 0.5).sum()) * vml if f in p_f else None
            sc.update(evid_roi_ml=n_roi * vml, evid_roi_src=src, evid_present="+".join(used))
            scalars[str(reg)] = sc
        probs = {"evid": p[0].cpu().numpy().astype(np.float32)}
        for f in used:
            probs[f"evid_{f}"] = p_f[f][0].cpu().numpy().astype(np.float32)
    return {"scalars": scalars, "probs": probs}


# --------------------------------------------------------------------------------------------------------------------
# Registry entries (model here, losses in anvs.losses_evidential_k)
# --------------------------------------------------------------------------------------------------------------------
@register_model("tandem_k_evidential")
def build_tandem_k_evidential(params: Optional[Dict[str, Any]] = None) -> TandemKENet:
    """``build_model({'name': 'tandem_k_evidential', 'params': {...}})`` -> :class:`TandemKENet`."""
    return TandemKENet(TandemKEConfig.from_params(params))


from ... import losses_evidential_k as _losses_evidential_k  # noqa: E402,F401  (registers the K evidential losses)
