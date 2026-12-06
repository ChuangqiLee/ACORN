"""Evidential (Dirichlet) observation heads on the TANDEM backbone. Registered as ``'tandem_evidential'`` (configs list this module in
``extra_imports``); importing it also registers the loss ``'tandem_evidential'`` (:mod:`anvs.losses_evidential`).

The point prediction is unchanged: :class:`TandemENet` is :class:`~anvs.models.tandem.tandem.TandemNet` (same
parameters, same forward, same ``ref_logits``; feature-level fusion) plus an evidential layer computed in the
``_extra_heads`` hook of ``TandemNet._forward_group``:

* Per-source opinions (``evid_source='decoder'``). In a dual-input pass, for each family ``f`` the fusion blocks, the
  SAS stages, the side FiLM and the decoder run once more with the other family's slot absent (exactly the computation
  of the cross-input student pass with that family dropped; the encoders are not re-run, their level features are
  reused), under ``torch.no_grad()`` unless ``evid_src_grad``; ``EvidenceHead_f`` (Conv(1,3,3) 32->16, InstanceNorm,
  LeakyReLU, 1x1 16->2, softplus in float32, clamped at ``evid_max``) reads the detached ``d0_f``. In a single-source
  pass the present family's head reads the main ``d0`` (with gradients) and the absent family's opinion is vacuous.
* Fused-feature opinion (``evid_fused_from='all'`` or ``'head'``): ``EvidenceHead_fused`` on the main, feature-fused
  ``d0`` of a dual-input pass (with gradients into the backbone). Not used in single-source passes.
* Beta opinions over {tumour, background}: ``e = (e+, e-) >= 0``, ``S = e+ + e- + 2``, ``b = e+/S``, ``d = e-/S``,
  ``u = 2/S`` (:func:`opinion`); projected probability ``p = b + u/2 = alpha+/S``.
* Combination (``evid_combine``): ``'ds'`` = Dempster's rule (:func:`ds_combine`; conflict ``C = b1 d2 + d1 b2``,
  normaliser ``clamp(1 - C, evid_conflict_eps)``; the vacuous opinion (0, 0, 1) is its identity); ``'average'``
  (ablation) = arithmetic mean of the present opinions' (b, d, u). The fused opinion of a pass is the combination of
  the opinions selected by ``evid_fused_from``: ``'all'`` (default) = the per-source opinions and, in a dual pass, the
  fused-feature opinion (a pseudo-source, as in Han et al., TPAMI 2022); ``'sources'`` = the per-source opinions only
  (no fused-feature head is built); ``'head'`` = the fused-feature opinion alone in a dual pass (per-source opinions
  still give ``U_f`` and the conflict). In a single-source pass every rule returns the present source's opinion.
* The reported conflict map is always the per-source one, ``C = b_t1 d_t2 + d_t1 b_t2`` (0 in single-source passes).
* ``evid_detach`` (pure trust layer, typically with ``evid_fused_from='sources'``): every head reads
  detached features, also the main ``d0`` of a single-source pass, so no evidential gradient reaches the backbone, and
  :meth:`TandemENet.separate_clip_params` returns the head parameters, which ``anvs.train`` then clips separately from the
  backbone (the backbone's gradient-norm clip is unchanged). With the same seed the backbone is trained exactly as plain
  TANDEM (up to GPU non-determinism); the heads only observe it.

Outputs: ``out['evid']`` (added by :meth:`TandemENet._assemble`; every other key is the TANDEM one):

=============  =====================================================================================================
``e_t1/e_t2``  per-source evidence ``[B,2,Z,H,W]`` float32 on the ref grid (zeros = vacuous for absent samples;
               ``None`` when no sample of the batch has that family)
``e_m``        fused-feature evidence ``[B,2,Z,H,W]`` (dual samples; ``None`` when not computed)
``b/d/u``      fused opinion ``[B,1,Z,H,W]`` float32 (with gradients in training)
``conflict``   per-source conflict ``C`` ``[B,1,Z,H,W]`` (zeros in single-source samples)
``present``    per sample ``(t1 present, t2 present)``; ``pseudo`` per sample: fused-feature opinion used
``step``       value of the persistent buffer ``evid_step`` (training passes with ``drop=None``, i.e. the teacher
               passes, increment it; drives the KL annealing of the loss); ``combine``, ``eps``: the rule and its clamp
=============  =====================================================================================================

:meth:`TandemENet.evidential_summary` turns one sample's ``out['evid']`` into the per-case evaluation columns and the
probability maps of the ``evid`` / ``evid_t1`` / ``evid_t2`` rows (:mod:`anvs.evaluate`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..registry import register_model
from .encoder import ConvNormAct
from .tandem import TandemConfig, TandemNet, _crop, _stack_pad
from .wsa import AVAIL_T1_ONLY, AVAIL_T2_ONLY, FAMILIES

__all__ = ["TandemEConfig", "EvidenceHead", "TandemENet", "build_tandem_evidential", "opinion", "vacuous_like",
           "ds_combine", "source_conflict", "combine_opinions", "opinion_to_alpha", "projected_prob",
           "evidence_maps", "summarise_evidence", "COMBINE_RULES", "FUSED_FROM", "ROI_DILATE", "LN_EPS_ML"]

Opinion = Tuple[torch.Tensor, torch.Tensor, torch.Tensor]   # (b, d, u), each [B,1,Z,H,W]

COMBINE_RULES = ("ds", "average")
FUSED_FROM = ("all", "sources", "head")
EVID_SOURCES = ("decoder",)
#: ROI of the per-case summary: union of the p > 0.5 masks (fused and per source) dilated by (z, y, x) voxels
ROI_DILATE = (1, 3, 3)
ROI_THR, ROI_THR_FALLBACK = 0.5, 0.05
#: eps (mL) of ``evid_lnratio_t1t2 = ln((V_t1 + eps) / (V_t2 + eps))`` (= anvs.evaluate.SSN_LOG_EPS_ML)
LN_EPS_ML = 1e-3
#: lower bound of the fused uncertainty mass when an opinion is turned back into Dirichlet parameters (S <= 2e8)
U_MIN = 1e-8


# --------------------------------------------------------------------------------------------------------------------
# Subjective-logic helpers (pure functions; float32)
# --------------------------------------------------------------------------------------------------------------------
def opinion(e: torch.Tensor) -> Opinion:
    """Beta opinion of evidence ``e`` ``[B,2,...]`` (channel 0 = tumour ``e+``, 1 = background ``e-``):
    ``S = e+ + e- + 2``, ``(b, d, u) = (e+/S, e-/S, 2/S)``, each ``[B,1,...]``."""
    e = e.float()
    ep, en = e[:, 0:1], e[:, 1:2]
    S = ep + en + 2.0
    return ep / S, en / S, 2.0 / S


def vacuous_like(t: torch.Tensor) -> Opinion:
    """The vacuous opinion (0, 0, 1) shaped like ``t`` ``[B,1,...]``."""
    z = torch.zeros_like(t, dtype=torch.float32)
    return z, z, torch.ones_like(t, dtype=torch.float32)


def source_conflict(o1: Opinion, o2: Opinion) -> torch.Tensor:
    """Dempster conflict ``C = b1 d2 + d1 b2`` in [0, 1]."""
    return o1[0] * o2[1] + o1[1] * o2[0]


def ds_combine(o1: Opinion, o2: Opinion, eps: float = 1e-6) -> Tuple[Opinion, torch.Tensor]:
    """Dempster's rule for two Beta opinions: ``b = (b1 b2 + b1 u2 + b2 u1)/N``, ``d = (d1 d2 + d1 u2 + d2 u1)/N``,
    ``u = u1 u2 / N`` with ``N = clamp(1 - C, eps)``; returns ``((b, d, u), C)``. Commutative; the vacuous opinion is
    its identity (C = 0, N = 1)."""
    b1, d1, u1 = o1
    b2, d2, u2 = o2
    C = source_conflict(o1, o2)
    N = (1.0 - C).clamp_min(float(eps))
    return ((b1 * b2 + b1 * u2 + b2 * u1) / N, (d1 * d2 + d1 * u2 + d2 * u1) / N, (u1 * u2) / N), C


def combine_opinions(ops: Sequence[Opinion], rule: str = "ds", eps: float = 1e-6) -> Opinion:
    """Combination of the PRESENT opinions ``ops`` (absent sources are simply not listed; for ``'ds'`` listing their
    vacuous opinion would give the same result): ``'ds'`` = sequential Dempster's rule (associative), ``'average'`` =
    mean of (b, d, u). One opinion is returned unchanged by both rules."""
    if not ops:
        raise ValueError("combine_opinions needs at least one opinion")
    if rule not in COMBINE_RULES:
        raise ValueError(f"evid_combine must be one of {COMBINE_RULES}, got {rule!r}")
    if len(ops) == 1:
        return ops[0]
    if rule == "average":
        n = float(len(ops))
        return (sum(o[0] for o in ops) / n, sum(o[1] for o in ops) / n, sum(o[2] for o in ops) / n)
    acc = ops[0]
    for o in ops[1:]:
        acc, _ = ds_combine(acc, o, eps)
    return acc


def opinion_to_alpha(o: Opinion, u_min: float = U_MIN) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dirichlet parameters of an opinion: ``S = 2/u``, ``alpha+ = b S + 1``, ``alpha- = d S + 1`` (``u`` clamped at
    ``u_min``)."""
    b, d, u = o
    uc = u.clamp_min(float(u_min))
    return 2.0 * b / uc + 1.0, 2.0 * d / uc + 1.0


def projected_prob(o: Opinion) -> torch.Tensor:
    """``p = b + u/2`` (base rate 1/2) = ``alpha+ / S``."""
    return o[0] + 0.5 * o[2]


# --------------------------------------------------------------------------------------------------------------------
# Configuration and heads
# --------------------------------------------------------------------------------------------------------------------
@dataclass
class TandemEConfig(TandemConfig):
    """``model.params`` of ``tandem_evidential``: every :class:`TandemConfig` key plus the ``evid_*`` keys
    (unknown keys raise, through ``TandemConfig.from_params``)."""

    evid_source: str = "decoder"        # per-source opinions from per-source decoder passes (variant (b))
    evid_src_grad: bool = False         # False: per-source passes under no_grad (heads train on the detached d0_f)
    evid_combine: str = "ds"            # 'ds' (Dempster) | 'average' (ablation)
    evid_hidden: int = 16
    evid_bias_init: float = -2.0        # bias of the last 1x1 conv: evidence softplus(-2) = 0.127 at init (u ~ 0.89)
    evid_max: float = 1.0e4             # evidence clamp
    evid_fused_from: str = "all"        # 'all' | 'sources' | 'head' (which opinions form the fused opinion; see module doc)
    evid_conflict_eps: float = 1.0e-6   # clamp of 1 - C in Dempster's rule (loss.evidential.conflict_eps must equal it)
    evid_detach: bool = False           # True: pure trust layer (all head inputs detached, heads clipped separately)

    def validate(self) -> None:
        super().validate()
        if self.evid_source not in EVID_SOURCES:
            raise ValueError(f"evid_source must be one of {EVID_SOURCES}, got {self.evid_source!r}")
        if not isinstance(self.evid_src_grad, bool):
            raise ValueError("evid_src_grad must be a bool")
        if self.evid_combine not in COMBINE_RULES:
            raise ValueError(f"evid_combine must be one of {COMBINE_RULES}, got {self.evid_combine!r}")
        if self.evid_fused_from not in FUSED_FROM:
            raise ValueError(f"evid_fused_from must be one of {FUSED_FROM}, got {self.evid_fused_from!r}")
        if int(self.evid_hidden) < 1 or not float(self.evid_max) > 0 or not 0 < float(self.evid_conflict_eps) < 1:
            raise ValueError("evid_hidden >= 1, evid_max > 0 and 0 < evid_conflict_eps < 1 required")
        if not isinstance(self.evid_detach, bool):
            raise ValueError("evid_detach must be a bool")
        if self.evid_detach and self.evid_src_grad:
            raise ValueError("evid_detach=True contradicts evid_src_grad=True")
        if self.fusion != "wsa":
            raise ValueError("tandem_evidential needs fusion='wsa' (per-source passes re-use the family slots)")
        if self.learned_delta:
            raise ValueError("tandem_evidential: learned_delta is not supported (the per-source aux pass would use the "
                             "delta-corrected warp, which a single-source student pass does not)")
        if self.vjepa_prior is not None:
            raise ValueError("tandem_evidential: vjepa_prior is not supported (its hr prior depends on ref_used)")


class EvidenceHead(nn.Module):
    """``softplus(Conv1x1(LeakyReLU(IN(Conv(1,3,3)(x)))))`` -> non-negative evidence ``[B,2,Z,H,W]`` (float32; the
    last conv and the softplus run with autocast disabled), clamped at ``e_max``."""

    def __init__(self, ch: int, hidden: int = 16, bias_init: float = -2.0, e_max: float = 1.0e4) -> None:
        super().__init__()
        self.body = ConvNormAct(ch, hidden)
        self.out = nn.Conv3d(hidden, 2, 1)
        nn.init.normal_(self.out.weight, std=0.01)
        nn.init.constant_(self.out.bias, float(bias_init))
        self.e_max = float(e_max)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.body(x)
        with torch.autocast(device_type=h.device.type, enabled=False):
            return F.softplus(self.out(h.float())).clamp_max(self.e_max)


# --------------------------------------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------------------------------------
class TandemENet(TandemNet):
    """TANDEM + evidential trust layer (see the module docstring). The TANDEM parameters of a seeded build are the
    same as plain TANDEM's: the evidence heads are built afterwards inside a forked RNG."""

    def __init__(self, cfg: TandemEConfig) -> None:
        super().__init__(cfg)
        c0 = int(cfg.channels[0])
        names = list(FAMILIES) + ([] if cfg.evid_fused_from == "sources" else ["fused"])
        with torch.random.fork_rng(devices=[]):   # built on the CPU (anvs.train moves the model afterwards)
            self.evid_heads = nn.ModuleDict({n: EvidenceHead(c0, int(cfg.evid_hidden), float(cfg.evid_bias_init),
                                                             float(cfg.evid_max)) for n in names})
        self.register_buffer("evid_step", torch.zeros((), dtype=torch.long))   # persistent (saved / resumed)

    # ---------------------------------------------------------------- forward
    def forward(self, batch: Union[List[Dict[str, Any]], Dict[str, Any]],
                drop: Union[None, str, Sequence[Optional[str]]] = None,
                return_latent: Union[None, bool, Sequence[int]] = False) -> Dict[str, Any]:
        if self.training and drop is None:   # teacher passes only (student / hinge passes pass drop explicitly)
            with torch.no_grad():
                self.evid_step.add_(1)
        return super().forward(batch, drop=drop, return_latent=return_latent)

    def separate_clip_params(self) -> List[nn.Parameter]:
        """Parameters that ``anvs.train`` clips separately from the rest (``evid_detach``: the evidence heads, so that
        their gradients do not change the backbone's gradient-norm clip); empty otherwise."""
        return list(self.evid_heads.parameters()) if self.cfg.evid_detach else []  # type: ignore[attr-defined]

    def _source_d0(self, ctx: Dict[str, Any], fam: str) -> torch.Tensor:
        """``d_0`` of the single-source pass of family ``fam`` (padded ref grid): the student-pass computation with the
        other family absent, from the level slots of the current pass."""
        B = int(ctx["B"])
        dev = ctx["d0"].device
        avail_idx = torch.full((B,), AVAIL_T1_ONLY if fam == "t1" else AVAIL_T2_ONLY, dtype=torch.long, device=dev)
        fused: List[torch.Tensor] = []
        for lv, (slots, valid, zoff) in enumerate(ctx["levels"]):
            s_f = {f: (slots.get(f) if f == fam else None) for f in FAMILIES}
            v_f = {f: (valid.get(f) if f == fam else None) for f in FAMILIES}
            fused.append(self.fusions[lv](s_f, v_f, avail_idx, zoff if fam == ctx["fam_aux"] else None))
        for lv_s, stage in self.sas.items():
            lv = int(lv_s)
            fused[lv] = stage(fused[lv], ctx["z_mm"])
        if self.side_film is not None:
            fused[-1] = self.side_film(fused[-1], ctx["tokens"])
        sp = ctx["sp_ref"]
        dec = self._ck(self.decoder, fused) if sp is None else self._ck(self.decoder, fused, sp)
        return dec[-1]

    def _extra_heads(self, res: Dict[str, Any], ctx: Dict[str, Any]) -> None:
        cfg: TandemEConfig = self.cfg  # type: ignore[assignment]
        rs = ctx["ref_shape"]
        fams = [f for f, used in ((ctx["fam_ref"], ctx["ref_used"]), (ctx["fam_aux"], ctx["aux_used"])) if used]
        ev: Dict[str, torch.Tensor] = {}
        e_m: Optional[torch.Tensor] = None
        d0 = ctx["d0"].detach() if cfg.evid_detach else ctx["d0"]
        if len(fams) == 2:
            for f in fams:
                if cfg.evid_src_grad:
                    d0f = self._source_d0(ctx, f)
                else:
                    with torch.no_grad():
                        d0f = self._source_d0(ctx, f)
                ev[f] = _crop(self.evid_heads[f](d0f), rs)
                del d0f
            if "fused" in self.evid_heads:
                e_m = _crop(self.evid_heads["fused"](d0), rs)
        else:
            ev[fams[0]] = _crop(self.evid_heads[fams[0]](d0), rs)
        ops = {f: opinion(e) for f, e in ev.items()}
        if len(ops) == 2:
            C = source_conflict(ops["t1"], ops["t2"])
        else:
            C = torch.zeros_like(next(iter(ops.values()))[0])
        if cfg.evid_fused_from == "head" and e_m is not None:
            members = [opinion(e_m)]
        else:
            members = [ops[f] for f in FAMILIES if f in ops] + ([opinion(e_m)] if e_m is not None else [])
        b, d, u = combine_opinions(members, cfg.evid_combine, float(cfg.evid_conflict_eps))
        res.update(evid_e_t1=ev.get("t1"), evid_e_t2=ev.get("t2"), evid_e_m=e_m, evid_b=b, evid_d=d, evid_u=u,
                   evid_C=C)

    def _assemble(self, preps: List[Dict[str, Any]], per: List[Dict[str, Any]]) -> Dict[str, Any]:
        out = super()._assemble(preps, per)

        def col(k: str) -> List[Optional[torch.Tensor]]:
            return [r.get(k) for r in per]

        cfg: TandemEConfig = self.cfg  # type: ignore[assignment]
        out["evid"] = {
            "e_t1": _stack_pad(col("evid_e_t1")), "e_t2": _stack_pad(col("evid_e_t2")),
            "e_m": _stack_pad(col("evid_e_m")),
            "b": _stack_pad(col("evid_b")), "d": _stack_pad(col("evid_d")), "u": _stack_pad(col("evid_u")),
            "conflict": _stack_pad(col("evid_C")),
            "present": [(r.get("evid_e_t1") is not None, r.get("evid_e_t2") is not None) for r in per],
            "pseudo": [r.get("evid_e_m") is not None for r in per],
            "step": int(self.evid_step.item()), "combine": cfg.evid_combine, "eps": float(cfg.evid_conflict_eps),
            "fused_from": cfg.evid_fused_from,
        }
        return out

    # ---------------------------------------------------------------- evaluation summary
    @torch.no_grad()
    def evidential_summary(self, out: Dict[str, Any], sample: Dict[str, Any], index: int = 0
                           ) -> Optional[Dict[str, Any]]:
        """Per-case evidential columns and row maps of batch element ``index`` (see :func:`summarise_evidence`)."""
        maps = evidence_maps(out, index, sample)
        return None if maps is None else summarise_evidence(maps, sample)


# --------------------------------------------------------------------------------------------------------------------
# Per-case maps and summary (shared by TandemENet and the tensor-model wrapper anvs.models.baselines.evidential_tensor)
# --------------------------------------------------------------------------------------------------------------------
def _sample_shape(sample: Dict[str, Any]) -> Tuple[int, int, int]:
    ref = sample["ref"]
    t = ref.get("image") if ref.get("image") is not None else ref.get("mask")
    return tuple(int(v) for v in t.shape[-3:])  # type: ignore[return-value]


def evidence_maps(out: Dict[str, Any], index: int = 0, sample: Optional[Dict[str, Any]] = None
                  ) -> Optional[Dict[str, Any]]:
    """Float32 ``[1,1|2,Z,H,W]`` maps of batch element ``index`` on its cached ref grid: fused ``b, d, u``, the
    per-source conflict ``C`` and per-source evidence ``e_t1`` / ``e_t2`` (None when absent), from ``out['evid']``
    (list-batch and tensor models) or, after sliding-window inference (which keeps only the 5-D tensors), from the
    ``evid_*`` 5-D keys of the tensor wrapper (a family is absent when its evidence is zero everywhere)."""
    ev = out.get("evid")
    if ev is not None:
        src = {"b": ev["b"], "d": ev["d"], "u": ev["u"], "C": ev["conflict"], "e_t1": ev.get("e_t1"),
               "e_t2": ev.get("e_t2")}
        pres = ev["present"][index]
    elif out.get("evid_u") is not None:
        src = {"b": out["evid_b"], "d": out["evid_d"], "u": out["evid_u"], "C": out["evid_conflict"],
               "e_t1": out.get("evid_e_t1"), "e_t2": out.get("evid_e_t2")}
        pres = None
    else:
        return None
    if out.get("ref_shapes"):
        Z, H, W = (int(v) for v in out["ref_shapes"][index])
    elif sample is not None:
        Z, H, W = _sample_shape(sample)
    else:
        Z, H, W = (int(v) for v in src["u"].shape[-3:])
    res: Dict[str, Any] = {}
    for k, t in src.items():
        res[k] = None if t is None else t[index:index + 1, :, :Z, :H, :W].float()
    for i, f in enumerate(FAMILIES):
        e = res[f"e_{f}"]
        present = bool(pres[i]) if pres is not None else (e is not None and bool((e != 0).any()))
        if not present:
            res[f"e_{f}"] = None
    return res


@torch.no_grad()
def summarise_evidence(maps: Dict[str, Any], sample: Dict[str, Any]) -> Dict[str, Any]:
    """``{'scalars': {...}, 'probs': {'evid': p, 'evid_t1': p_t1 | None, 'evid_t2': p_t2 | None}}`` (numpy float32
    ``[Z,H,W]``) of one case. ROI = union of the fused and per-source ``p > 0.5`` masks dilated by :data:`ROI_DILATE`
    (fallback ``p > 0.05``, then the whole grid; ``evid_roi_src`` = p50 | p05 | all). Scalars: ``evid_u`` /
    ``evid_u_t1`` / ``evid_u_t2`` = ROI means of the fused / per-source uncertainty mass (1 for an absent source),
    ``evid_u_ml`` = ROI integral of the fused ``u`` (mL), ``evid_conflict`` / ``evid_conflict_p95`` = ROI mean and
    95th percentile of the per-source conflict (0 with one source), ``vol_evid_soft_ml`` = ROI sum of the fused
    ``p`` (mL), ``vol_evid_t1_ml`` / ``vol_evid_t2_ml`` = binary ``p_f > 0.5`` volumes (whole grid; None when
    absent), ``evid_lnratio_t1t2`` = ln((V_t1 + eps) / (V_t2 + eps)), ``evid_roi_ml``, ``evid_roi_src``,
    ``evid_present`` (t1+t2 | t1 | t2)."""
    sp = torch.as_tensor(sample["ref"]["spacing"], dtype=torch.float64).reshape(-1)[:3]
    vml = float(sp.prod()) / 1000.0
    fused = (maps["b"], maps["d"], maps["u"])
    p = projected_prob(fused)
    u = fused[2]
    C = maps["C"]
    p_f: Dict[str, torch.Tensor] = {}
    u_f: Dict[str, torch.Tensor] = {}
    for f in FAMILIES:
        if maps.get(f"e_{f}") is not None:
            o = opinion(maps[f"e_{f}"])
            p_f[f], u_f[f] = projected_prob(o), o[2]
    roi, src = None, "all"
    for thr, name in ((ROI_THR, "p50"), (ROI_THR_FALLBACK, "p05")):
        m = p > thr
        for v in p_f.values():
            m = m | (v > thr)
        if bool(m.any()):
            dz, dy, dx = ROI_DILATE
            roi = F.max_pool3d(m.float(), kernel_size=(2 * dz + 1, 2 * dy + 1, 2 * dx + 1), stride=1,
                               padding=(dz, dy, dx)) > 0
            src = name
            break
    if roi is None:
        roi = torch.ones_like(p, dtype=torch.bool)
    n_roi = int(roi.sum())

    def rmean(t: torch.Tensor) -> float:
        return float(t[roi].double().mean())

    c_roi = C[roi].double().cpu().numpy()
    v_f = {f: float((v > 0.5).sum()) * vml for f, v in p_f.items()}
    lnr = None
    if "t1" in v_f and "t2" in v_f:
        lnr = math.log((v_f["t1"] + LN_EPS_ML) / (v_f["t2"] + LN_EPS_ML))
    scalars = {
        "evid_u": rmean(u),
        "evid_u_t1": rmean(u_f["t1"]) if "t1" in u_f else 1.0,
        "evid_u_t2": rmean(u_f["t2"]) if "t2" in u_f else 1.0,
        "evid_u_ml": float(u[roi].double().sum()) * vml,
        "evid_conflict": float(c_roi.mean()) if c_roi.size else 0.0,
        "evid_conflict_p95": float(np.percentile(c_roi, 95)) if c_roi.size else 0.0,
        "vol_evid_soft_ml": float(p[roi].double().sum()) * vml,
        "vol_evid_t1_ml": v_f.get("t1"), "vol_evid_t2_ml": v_f.get("t2"),
        "evid_lnratio_t1t2": lnr, "evid_roi_ml": n_roi * vml, "evid_roi_src": src,
        "evid_present": "+".join(f for f in FAMILIES if f in p_f),
    }
    probs = {"evid": p[0, 0].cpu().numpy().astype(np.float32)}
    for f in FAMILIES:
        probs[f"evid_{f}"] = p_f[f][0, 0].cpu().numpy().astype(np.float32) if f in p_f else None
    return {"scalars": scalars, "probs": probs}


# --------------------------------------------------------------------------------------------------------------------
# Registry entries (model here, loss in anvs.losses_evidential)
# --------------------------------------------------------------------------------------------------------------------
@register_model("tandem_evidential")
def build_tandem_evidential(params: Optional[Dict[str, Any]] = None) -> TandemENet:
    """``build_model({'name': 'tandem_evidential', 'params': {...}})`` -> :class:`TandemENet`."""
    return TandemENet(TandemEConfig.from_params(params))


from ... import losses_evidential as _losses_evidential  # noqa: E402,F401  (registers the 'tandem_evidential' loss)
