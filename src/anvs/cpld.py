"""Alternative divergence, supervision and volume terms for the cross-input self-distillation, and a tensor-loop
variant of it. Nothing imports this module unless a config sets one of the keys below to a non-default value.

The cross-input self-distillation (:mod:`anvs.distill`) trains a student pass on a subset of the sources with
``L_sup(student) + weight * D + vol_weight * L_vol``, where D = BCE + soft Dice to the stop-gradient teacher
probabilities and L_vol a log soft-volume term. Soft Dice is not a proper scoring rule: its minimiser is a sharpened
mask, not the conditional expectation of the teacher probabilities given the student inputs. This module keeps every
other part of the step and offers:

``train.xinput_distill`` (list-batch engine, :func:`anvs.train._xd_student_step` -> :func:`cpld_student_step`)
    ``divergence``  ``bce_dice`` (default, :func:`anvs.distill.distill_loss`) | ``bce``: soft-target binary cross-entropy
                    to the teacher probabilities only (:func:`bce_divergence`; per region channel, mean over regions).
    ``student_sup`` ``full`` (default, ``anvs.losses.compute``) | ``proper``: the same loss with ``dice_weight = 0`` (every
                    Dice-type term of ``tandem`` / ``tandem_k`` / ``dice_ce_regions`` is scaled by ``dice_weight``; CE,
                    deep-supervision CE, occupancy, SSN log-likelihood, consistency stay) | ``none``: no supervised term
                    on the student pass (labels act through the teacher pass and the hinge only). With ``none`` the full
                    supervised loss is still evaluated WITHOUT gradient (logged as ``xd_seg_ng``) so that the torch
                    random stream (SSN sampling) is consumed exactly as with ``full``.
    ``vol_term``    ``log`` (default, :func:`anvs.distill.soft_volume_loss`) | ``cbrt``: per sample and region
                    ``((V_S + eps)^(1/3) - (sg V_T + eps)^(1/3))^2`` with V = sum of the sigmoid probabilities x voxel mL
                    over the sample's whole grid (the evaluator's ``vol_soft_ml``), eps = ``vol_eps_ml``
                    (:func:`cbrt_volume_loss`) | ``none``: no volume term.
    Presets (:data:`PRESETS`): ``cpld`` = bce / none / cbrt; ``cpld_s`` = bce / proper / cbrt. The options are stored in
    the validated xd dict as ``xd['cpld']`` only when one differs from its default (:func:`cpld_options`), so a config
    with the keys absent or at their defaults runs the unchanged code path. Refused together with the acquisition
    student (:mod:`anvs.acq_student`).

``train.lattice_distill`` (tensor-batch K-family models with loop-side subset dropout; :func:`lattice_config`)
    ``{enabled: false, p: 0.75, divergence, student_sup, vol_term, weight: 0.5, vol_weight: 0.5, teacher_sup: false}``.
    With probability ``p`` (one draw of the student RNG per step) an extra forward pass on the FULL source stack of the
    same cropped batch (:func:`kfam_tensor_batch_pair`; no gradient) gives teacher probabilities for the samples whose
    normal training input is a strict subset of their present families; the loss of the step is
    :func:`lattice_loss`. ``teacher_sup: true`` (not in the presets) runs that teacher pass WITH gradient and adds
    its supervised loss (labels on the full source set at every teacher step). Absent / ``enabled: false`` = ``None`` =
    the unchanged loop.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

DIVERGENCES = ("bce_dice", "bce")
STUDENT_SUPS = ("full", "proper", "none")
VOL_TERMS = ("log", "cbrt", "none")
#: the option keys of ``train.xinput_distill`` (also listed in :data:`anvs.distill.CPLD_KEYS`) and their defaults
DEFAULT_OPTIONS: Dict[str, str] = {"divergence": "bce_dice", "student_sup": "full", "vol_term": "log"}
PRESETS: Dict[str, Dict[str, str]] = {
    "cpld": {"divergence": "bce", "student_sup": "none", "vol_term": "cbrt"},
    "cpld_s": {"divergence": "bce", "student_sup": "proper", "vol_term": "cbrt"},
}
#: losses whose every Dice-type term is scaled by ``loss.params.dice_weight`` (``student_sup: proper``)
PROPER_LOSSES = ("tandem", "tandem_k", "dice_ce_regions")
SUP_CODE = {"full": 1.0, "proper": 2.0, "none": 0.0}
LATTICE_DEFAULTS: Dict[str, Any] = {"enabled": False, "p": 0.75, "divergence": "bce_dice", "student_sup": "full",
                                    "vol_term": "log", "weight": 0.5, "vol_weight": 0.5, "teacher_sup": False}
#: constants of the log soft-volume term in the tensor loop (the train.cxd values)
LATTICE_VOL = {"vol_eps_ml": 0.1, "vol_roi_dilate": [1, 3, 3], "vol_roi_thr": 0.05}


# ============================================================================================================ config
def _check_options(o: Dict[str, Any], where: str) -> Dict[str, str]:
    out = {}
    for k, allowed in (("divergence", DIVERGENCES), ("student_sup", STUDENT_SUPS), ("vol_term", VOL_TERMS)):
        v = str(o.get(k, DEFAULT_OPTIONS[k]))
        if v not in allowed:
            raise ValueError(f"{where}.{k} must be one of {allowed}, got {o.get(k)!r}")
        out[k] = v
    return out


def cpld_options(raw: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """Validated divergence / supervision / volume options of ``train.xinput_distill`` (keys of
    :data:`DEFAULT_OPTIONS`; missing ones take the default). ``None`` when every option equals its default (then the
    engine runs its unchanged code path)."""
    unknown = sorted(set(raw) - set(DEFAULT_OPTIONS))
    if unknown:
        raise ValueError(f"unknown train.xinput_distill option keys {unknown}; known: {sorted(DEFAULT_OPTIONS)}")
    o = _check_options(raw, "train.xinput_distill")
    return None if o == DEFAULT_OPTIONS else o


def lattice_config(tcfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Validated ``train.lattice_distill`` (defaults filled) or ``None`` when absent / null / ``enabled: false``."""
    raw = (tcfg or {}).get("lattice_distill")
    if raw is None or raw is False:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"train.lattice_distill must be a mapping or null, got {raw!r}")
    unknown = sorted(set(raw) - set(LATTICE_DEFAULTS))
    if unknown:
        raise ValueError(f"unknown train.lattice_distill keys {unknown}; known: {sorted(LATTICE_DEFAULTS)}")
    c = dict(LATTICE_DEFAULTS, **raw)
    for k in ("enabled", "teacher_sup"):
        if not isinstance(c[k], bool):
            raise ValueError(f"train.lattice_distill.{k} must be true or false, got {c[k]!r}")
    c.update(_check_options(c, "train.lattice_distill"))
    for k in ("p", "weight", "vol_weight"):
        c[k] = float(c[k])
    if not 0.0 <= c["p"] <= 1.0 or c["weight"] < 0.0 or c["vol_weight"] < 0.0:
        raise ValueError(f"train.lattice_distill needs 0 <= p <= 1, weight >= 0, vol_weight >= 0, got {raw}")
    if not c["enabled"]:
        return None
    return c


def check_proper_loss(cfg: Dict[str, Any], where: str) -> None:
    name = str(((cfg or {}).get("loss") or {}).get("name", ""))
    if name not in PROPER_LOSSES:
        raise ValueError(f"{where}.student_sup 'proper' needs a loss whose Dice terms are scaled by dice_weight "
                         f"({PROPER_LOSSES}), got loss {name!r}")


def check_xd(cfg: Dict[str, Any], xd: Dict[str, Any]) -> None:
    """Engine checks of the ``xd['cpld']`` options of ``train.xinput_distill`` (called by ``anvs.train.train``)."""
    o = xd.get("cpld")
    if o is None:
        return
    if float(xd.get("acq_p", 0.0)) > 0.0:
        raise ValueError("the options divergence / student_sup / vol_term are not implemented for the acquisition "
                         "student (acq_p > 0)")
    if o["student_sup"] == "proper":
        check_proper_loss(cfg, "train.xinput_distill")


def check_lattice(cfg: Dict[str, Any], model: torch.nn.Module, xd: Any, cxd: Any, ld: Dict[str, Any]) -> None:
    """Engine checks of ``train.lattice_distill`` (called by ``anvs.train.train`` once the model exists)."""
    from . import train as T

    dcfg = cfg.get("data") or {}
    if not getattr(model, "expects_tensor", False):
        raise ValueError("train.lattice_distill is for tensor-batch models (list-batch models use train.xinput_distill)")
    if dcfg.get("mode") != "kfam_resampled":
        raise ValueError("train.lattice_distill needs data.mode: kfam_resampled (K-family tensor stack)")
    if T.kfam_subset_dropout(cfg) != "uniform":
        raise ValueError("train.lattice_distill needs data.subset_dropout: uniform (the loop draws the student subset; "
                         "models that draw it internally, e.g. HeMIS / RFNet / mmFormer, are not supported)")
    if dcfg.get("input_families"):
        raise ValueError("train.lattice_distill is not defined for dedicated subset networks (data.input_families)")
    if xd is not None or cxd is not None:
        raise ValueError("train.lattice_distill is exclusive with train.xinput_distill / train.cxd")
    for m in model.modules():
        if getattr(m, "track_running_stats", False) and getattr(m, "running_mean", None) is not None:
            raise ValueError(f"train.lattice_distill: {type(m).__name__} tracks running statistics; the no-grad "
                             "train-mode teacher pass would update them")
    if ld["student_sup"] == "proper":
        check_proper_loss(cfg, "train.lattice_distill")


def proper_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """``cfg`` with ``loss.params.dice_weight = 0`` (shallow copies; ``cfg`` itself is not modified)."""
    loss = dict(cfg.get("loss") or {})
    loss["params"] = dict(loss.get("params") or {}, dice_weight=0.0)
    return dict(cfg, loss=loss)


# ============================================================================================================ terms
def _bce_pairs(out_s: Dict[str, Any], targets: Dict[str, List[Optional[torch.Tensor]]], XD: Any):
    for k, tg in targets.items():
        st = XD._per_sample(out_s, k)
        pairs = [(s, t) for s, t in zip(st, tg) if s is not None and t is not None and s.shape == t.shape]
        if not pairs or len(st) != len(tg):  # the matching rule of anvs.distill.distill_loss
            continue
        yield pairs


def _ent(t: torch.Tensor) -> torch.Tensor:
    """Summed binary entropy of probabilities ``t`` (0 log 0 = 0)."""
    return -(torch.special.xlogy(t, t) + torch.special.xlogy(1.0 - t, 1.0 - t)).sum()


def bce_divergence(out_s: Dict[str, Any], targets: Dict[str, List[Optional[torch.Tensor]]], XD: Any = None,
                   diag: Optional[Dict[str, float]] = None) -> Optional[torch.Tensor]:
    """Soft-target BCE of the student logits against the (detached) teacher probabilities: per output key present in
    both (same matching rule as :func:`anvs.distill.distill_loss`) the batch mean over voxels of
    ``-(t log sigmoid(z) + (1 - t) log(1 - sigmoid(z)))``; R > 1 region channels: that mean per region, then the mean over
    regions; then the mean over keys. ``d/dz`` of the summed BCE is ``sigmoid(z) - t`` (a strictly proper score: minimised
    in expectation by ``sigmoid(z) = E[t | student inputs]``). With ``diag``, ``diag['kl']`` = the same aggregate of
    ``BCE - H(t)`` (the KL part, >= 0; no gradient). ``None`` when no key matches."""
    if XD is None:
        from . import distill as XD
    terms, kls = [], []
    for pairs in _bce_pairs(out_s, targets, XD):
        R = int(pairs[0][0].shape[0])
        per, per_kl = [], []
        for c in (range(R) if R > 1 else [None]):
            bce, ent, nvox = None, 0.0, 0
            for s, t in pairs:
                sc = (s.float() if c is None else s[c].float())
                tc = (t if c is None else t[c]).detach().float()  # stop-gradient teacher (already detached in use)
                b = F.binary_cross_entropy_with_logits(sc, tc, reduction="sum")
                bce = b if bce is None else bce + b
                if diag is not None:
                    with torch.no_grad():
                        ent += float(_ent(tc))
                nvox += tc.numel()
            per.append(bce / max(nvox, 1))
            if diag is not None:
                per_kl.append((float(bce.detach()) - ent) / max(nvox, 1))
        terms.append(per[0] if len(per) == 1 else torch.stack(per).mean())
        if diag is not None:
            kls.append(float(np.mean(per_kl)))
    if not terms:
        return None
    if diag is not None:
        diag["kl"] = float(np.mean(kls))
    return terms[0] if len(terms) == 1 else torch.stack(terms).mean()


def divergence(out_s: Dict[str, Any], targets: Dict[str, List[Optional[torch.Tensor]]], kind: str, XD: Any,
               diag: Optional[Dict[str, float]] = None) -> Optional[torch.Tensor]:
    if kind == "bce_dice":
        return XD.distill_loss(out_s, targets)
    if kind == "bce":
        return bce_divergence(out_s, targets, XD, diag)
    raise ValueError(f"unknown divergence {kind!r}")


def cbrt_volume_loss(out_s: Dict[str, Any], targets: Dict[str, List[Optional[torch.Tensor]]],
                     batch: Sequence[Dict[str, Any]], eps_ml: float = 0.1, XD: Any = None
                     ) -> Tuple[Optional[torch.Tensor], List[torch.Tensor]]:
    """Cube-root soft-volume term, float32 with autocast disabled. Per sample i and region c:
    ``V_S = sum sigmoid(student ref logits) * voxel_mL`` and ``V_T = sum p_T * voxel_mL`` over the sample's whole ref grid
    (``p_T`` detached; voxel volume from ``batch[i]['ref']['spacing']``), ``L_i = mean_c ((V_S + eps)^(1/3) -
    (V_T + eps)^(1/3))^2``. Returns ``(mean_i L_i, [L_i])`` or ``(None, [])`` when no sample has a ref prediction."""
    if XD is None:
        from . import distill as XD
    st = XD._per_sample(out_s, "ref_logits")
    tg = targets.get("ref_logits") or []
    if not st or not tg:
        return None, []
    if len(st) != len(tg) or len(st) != len(batch):
        raise ValueError(f"cbrt_volume_loss: {len(st)} student / {len(tg)} teacher / {len(batch)} samples")
    eps = float(eps_ml)
    if not eps > 0.0:
        raise ValueError("cbrt_volume_loss needs eps_ml > 0 (finite derivative at an empty prediction)")
    vals: List[torch.Tensor] = []
    dev_type = st[0].device.type if st[0] is not None else "cpu"
    with torch.autocast(device_type=dev_type, enabled=False):
        for s, t, smp in zip(st, tg, batch):
            if s is None or t is None:
                continue
            if tuple(s.shape) != tuple(t.shape):
                raise ValueError(f"cbrt_volume_loss: student {tuple(s.shape)} vs teacher {tuple(t.shape)}")
            vv = XD._voxel_ml(smp)
            v_s = torch.sigmoid(s.float()).flatten(1).sum(1) * vv
            v_t = t.detach().float().flatten(1).sum(1) * vv
            vals.append(((v_s + eps).pow(1.0 / 3.0) - (v_t + eps).pow(1.0 / 3.0)).pow(2).mean())
    if not vals:
        return None, []
    return torch.stack(vals).mean(), vals


def student_sup_loss(out_s: Dict[str, Any], sub: List[Dict[str, Any]], cfg: Dict[str, Any], L: Any, kind: str
                     ) -> Tuple[Optional[torch.Tensor], Optional[float]]:
    """Supervised term of a student pass: ``(term in the objective or None, no-grad diagnostic or None)``.
    full = ``L.compute``; proper = ``L.compute`` with dice_weight 0; none = no term, the full loss evaluated without
    gradient as the diagnostic (same random draws as ``full``)."""
    if kind == "full":
        return L.compute(out_s, sub, cfg)[0], None
    if kind == "proper":
        return L.compute(out_s, sub, proper_cfg(cfg))[0], None
    if kind == "none":
        with torch.no_grad():
            v, _ = L.compute(out_s, sub, cfg)
        return None, float(v)
    raise ValueError(f"unknown student_sup {kind!r}")


def _add(a: Optional[torch.Tensor], b: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if a is None:
        return b
    if b is None:
        return a
    return a + b


# ======================================================================================= list-batch student (TANDEM / K)
def cpld_student_step(model: torch.nn.Module, lb: List[Dict[str, Any]], targets: Dict[str, Any], xd: Dict[str, Any],
                      rng: np.random.Generator, cfg: Dict[str, Any], device: torch.device, dtype: torch.dtype,
                      amp: bool, scaler: Any, parts: Dict[str, Any], rl: Any, step: int, L: Any, XD: Any,
                      latent_targets: Optional[Dict[int, List[torch.Tensor]]] = None,
                      predictor: Optional[torch.nn.Module] = None, *, teacher_seg: Optional[float] = None) -> float:
    """The subset / ref / aux student of :func:`anvs.train._xd_student_step` with the options ``xd['cpld']``;
    called by it AFTER the ``p`` draw (and after the acquisition-student branch), so it consumes the same draws (mode,
    then the withheld sets). Everything except the three options is the original step: the student forward, the
    optional latent term, the weights, and the fusion hinge (teacher seg_ref-only loss vs the student's, computed
    without gradient; on firing the full-input pass is re-run and back-propagated, gradient into the full-input path
    only; unchanged under ``student_sup: none``).
    Parts: the original keys (``xd_applied``, ``xd_mode``, ``xd_loss`` = D, ``xd_seg`` = the supervised term when present,
    ``xd_vol`` / ``xd_vol_<mode>`` for the log term, latent and hinge keys) plus ``xd_seg_ng`` (none: full supervised loss
    without gradient), ``xd_kl`` (bce: D minus the teacher entropy), ``xd_vcbrt`` / ``xd_vcbrt_<mode>`` (cbrt) and
    ``xd_seg_ref`` (the student's seg_ref-only loss without gradient, every mode)."""
    from . import train as T

    o = xd["cpld"]
    lat = xd.get("latent")
    vol_w = float(xd.get("vol_weight", 0.0))
    hinge_w = float(xd.get("hinge_weight", 0.0))
    hinge_m = float(xd.get("hinge_margin", 0.0))
    mode = xd["modes"][int(rng.integers(len(xd["modes"])))]
    idx = [i for i, s in enumerate(lb) if XD.has_both(s)]
    if not idx:
        return 0.0
    sub = [lb[i] for i in idx]
    drop_arg: Any = mode
    if mode == "subset":
        drop_arg = [XD.draw_withheld(s, rng) for s in sub]
    lat_l: Optional[torch.Tensor] = None
    lat_parts: Dict[int, torch.Tensor] = {}
    lat_diag: Dict[str, float] = {}
    d_diag: Dict[str, float] = {}
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=amp):
        out_s, _ = T.model_forward(model, sub, cfg, train=True, drop=drop_arg,
                                   return_latent=lat["levels"] if lat is not None else None)
        tsel = XD.select(targets, idx)
        seg, seg_ng = student_sup_loss(out_s, sub, cfg, L, o["student_sup"])
        d = divergence(out_s, tsel, o["divergence"], XD, d_diag if o["divergence"] == "bce" else None)
        loss_s = _add(seg, None if d is None else xd["weight"] * d)
        if lat is not None:
            lat_sel = XD.select_latents(latent_targets, idx)
            fg_m = XD.latent_fg_masks(tsel, lat_sel)
            lat_l, lat_parts = XD.latent_loss(out_s, lat_sel, predictor, lat["loss"], fg_masks=fg_m, diag=lat_diag)
            loss_s = _add(loss_s, lat["weight"] * lat_l)
    vol_l: Optional[torch.Tensor] = None
    vol_c: Optional[torch.Tensor] = None
    if vol_w > 0 and o["vol_term"] == "log":
        vol_l, _ = XD.soft_volume_loss(out_s, tsel, sub, eps_ml=float(XD.xd_opt(xd, "vol_eps_ml")),
                                       dilate_zyx=XD.xd_opt(xd, "vol_roi_dilate"), thr=float(XD.xd_opt(xd, "vol_roi_thr")))
        if vol_l is not None:
            loss_s = _add(loss_s, vol_w * vol_l)
    elif vol_w > 0 and o["vol_term"] == "cbrt":
        vol_c, _ = cbrt_volume_loss(out_s, tsel, sub, eps_ml=float(XD.xd_opt(xd, "vol_eps_ml")), XD=XD)
        if vol_c is not None:
            loss_s = _add(loss_s, vol_w * vol_c)
    if loss_s is None:
        rl.log(f"student at step {step} (mode {mode}): no loss term (no matching output); student pass skipped")
        return 0.0
    if not torch.isfinite(loss_s):
        rl.log(f"non-finite student loss at step {step} (mode {mode}); student pass skipped")
        return 0.0
    with torch.no_grad():
        ls_t = XD.ref_seg_loss(out_s, sub, cfg)  # the hinge's sg(L_seg(student)) and the label-based diagnostic
    scaler.scale(loss_s).backward()
    parts.update(xd_applied=1.0, xd_mode=XD.MODE_CODE_K[mode], xd_loss=float(d.detach()) if d is not None else 0.0)
    if seg is not None:
        parts["xd_seg"] = float(seg.detach())
    if seg_ng is not None:
        parts["xd_seg_ng"] = seg_ng
    if "kl" in d_diag:
        parts["xd_kl"] = d_diag["kl"]
    if ls_t is not None:
        parts["xd_seg_ref"] = float(ls_t)
    if lat_l is not None:
        parts["xd_latent"] = float(lat_l.detach())
        for lv, v in lat_parts.items():
            parts[f"xd_latent_l{lv}"] = float(v.detach())
        for k, v in lat_diag.items():
            parts[f"xd_latent_{k}"] = float(v)
    total_s = float(loss_s.detach())
    if vol_l is not None:
        parts["xd_vol"] = float(vol_l.detach())
        parts[f"xd_vol_{mode}"] = float(vol_l.detach())
    if vol_c is not None:
        parts["xd_vcbrt"] = float(vol_c.detach())
        parts[f"xd_vcbrt_{mode}"] = float(vol_c.detach())
    if (hinge_w > 0 and teacher_seg is not None and ls_t is not None
            and float(teacher_seg) > float(ls_t) + hinge_m):
        del out_s, loss_s  # student graph already freed by its backward
        lab = [s for s in sub if (s.get("ref") or {}).get("mask") is not None]
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=amp):
            out_d, _ = T.model_forward(model, lab, cfg, train=True, drop="none")
        ld = XD.ref_seg_loss(out_d, lab, cfg)
        if ld is not None and torch.isfinite(ld):
            lh = XD.fusion_hinge(ld, ls_t, hinge_m)
            parts.update(xd_hinge_on=1.0, xd_hinge=float(lh.detach()))
            if float(lh.detach()) > 0:
                scaler.scale(hinge_w * lh).backward()
                total_s += hinge_w * float(lh.detach())
    return total_s


# ======================================================================================= tensor loop (U-Net-K, ...)
def kfam_tensor_batch_pair(batch: List[Dict[str, Any]], cfg: Dict[str, Any], divisor: Sequence[int],
                           rng: np.random.Generator
                           ) -> Tuple[torch.Tensor, List[Dict[str, Any]], torch.Tensor, List[bool]]:
    """Training batch of :func:`anvs.train.kfam_tensor_batch` (``data.subset_dropout: uniform``; the same draws of
    ``rng``: per sample the subset, then the crop) plus, cut by the SAME crop window and padded alike, the full-source
    stack of every sample (the stack after ``meta.withhold`` and before the subset zeroing) and a flag per sample:
    True = the kept set is a strict subset of the present families (the sample is a student). Returns
    ``(x_student, loss_batch, x_full, coarsened)``. The crop window is reproduced by replaying ``random_crop`` with a
    copy of the generator state (its window depends on the shapes, the label masks and the draws only)."""
    from . import train as T

    dcfg = cfg.get("data") or {}
    if float(dcfg.get("seq_dropout_p") or 0.0) > 0.0:
        raise ValueError("data.seq_dropout_p is the two-channel (ref/aux) dropout; K-family tensor models use "
                         "data.subset_dropout: uniform")
    if T.fixed_drop_config(cfg) is not None:
        raise ValueError("data.fixed_drop is for two-source models only; dedicated K-family networks use "
                         "data.input_families")
    if T.kfam_subset_dropout(cfg) != "uniform" or dcfg.get("input_families"):
        raise ValueError("kfam_tensor_batch_pair needs data.subset_dropout: uniform and no data.input_families")
    if rng is None:
        raise ValueError("kfam_tensor_batch_pair needs the loop's numpy generator")
    patch = dcfg.get("patch")
    p_fg = float(dcfg.get("p_fg", 0.67))
    xs, xfs, lb, coarse = [], [], [], []
    for s in batch:
        x = T.sample_input(s, "kfam_resampled")
        fams = list(s.get("families") or [])
        meta = s.get("meta") or {}
        chans = list(meta.get("input_families") or fams)
        if x.ndim != 4 or x.shape[0] != len(chans):
            raise ValueError(f"{s.get('case_id')}: kfam_resampled image {tuple(x.shape)} for channels {chans}")
        wh = set(meta.get("withhold") or ())
        if wh & set(chans):
            x = x.clone()
            for k, f in enumerate(chans):
                if f in wh:
                    x[k].zero_()
        x_full = x
        pres = T.kfam_present(s, x, chans)
        keep = T.kfam_draw_subset(pres, rng)
        if not all(keep):
            x = x.clone()
            for k, kp in enumerate(keep):
                if not kp:
                    x[k].zero_()
        coarse.append(any(p and not k for p, k in zip(pres, keep)))
        ref = dict(s["ref"])
        if patch:
            parts = [(k, ref.get(k)) for k in ("mask", "region_masks", "class_map") if ref.get(k) is not None]
            mm = torch.cat([t.to(device=x.device, dtype=torch.float32) for _, t in parts], 0) if parts else None
            st0 = copy.deepcopy(rng.bit_generator.state)
            x, mm2 = T.random_crop(x, mm, patch, p_fg, rng)
            rep = np.random.Generator(type(rng.bit_generator)())
            rep.bit_generator.state = st0
            x_full, _ = T.random_crop(x_full, mm, patch, p_fg, rep)
            if rep.bit_generator.state != rng.bit_generator.state:  # pragma: no cover - guards the replay
                raise RuntimeError("kfam_tensor_batch_pair: crop replay consumed other draws")
            c0 = 0
            for k, t in parts:
                n = int(t.shape[0])
                ref[k] = mm2[c0:c0 + n].to(t.dtype)
                c0 += n
        ref["image"] = x[:1]
        s2 = {k: v for k, v in s.items() if k not in ("sources", "image", "src_to_ref")}
        s2["ref"], s2["aux"] = ref, None
        xs.append(x)
        xfs.append(x_full)
        lb.append(s2)
    pshape = list(patch) if patch else None
    return (T.pad_stack(xs, divisor, pshape if pshape else None), lb,
            T.pad_stack(xfs, divisor, pshape if pshape else None), coarse)


def _select_out(out: Dict[str, Any], sel: Sequence[int], B: int) -> Dict[str, Any]:
    """Samples ``sel`` of a tensor-model output (batch-first tensors with B rows are indexed, the rest kept)."""
    if not sel:
        raise ValueError("_select_out needs at least one sample")
    ix = None
    o: Dict[str, Any] = {}
    for k, v in out.items():
        if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == B:
            if ix is None:
                ix = torch.as_tensor(list(sel), device=v.device, dtype=torch.long)
            o[k] = v.index_select(0, ix)
        else:
            o[k] = v
    return o


def _valid_shape(s: Dict[str, Any]) -> Tuple[int, int, int]:
    """The sample's own (cropped, unpadded) grid in the tensor loop: ``ref['image']`` = channel 0 of its crop."""
    return tuple(int(v) for v in s["ref"]["image"].shape[-3:])


def lattice_loss(model: torch.nn.Module, out: Dict[str, Any], x_full: torch.Tensor, lb: List[Dict[str, Any]],
                 coarse: Sequence[bool], ld: Dict[str, Any], rng: np.random.Generator, cfg: Dict[str, Any], L: Any,
                 XD: Any) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Loss of one tensor-loop step with ``train.lattice_distill`` (called inside the loop's autocast; ``out`` = the
    normal forward on the student batch). One draw ``u`` of ``rng`` (the loop's student generator) per step; when
    ``u >= p`` or no sample is coarsened: ``L.compute(out, lb)`` (the plain loss). Otherwise, S = coarsened samples, U =
    the rest, B = batch size: teacher ``model(x_full[S])`` (no gradient unless ``teacher_sup``), targets = detached
    sigmoid cropped to each sample's grid, and

        loss = sup + weight * D(out[S], teacher) + vol_weight * V(out[S], teacher) [+ |S|/B * L_full(teacher[S])]

    with sup = ``L.compute(out, lb)`` (full), ``(|S| L_proper(out[S]) + |U| L_full(out[U])) / B`` (proper) or
    ``|U| / B * L_full(out[U])`` (none; 0 when U is empty). Parts: the usual loss parts of the whole batch (a no-grad
    diagnostic unless full) plus ``ld_applied``, ``ld_n``, ``ld_loss``, ``ld_kl`` (bce), ``ld_vol`` (log) /
    ``ld_vcbrt`` (cbrt), ``ld_sup``, ``ld_tsup`` (teacher_sup)."""
    B = len(lb)
    applied = ld["p"] > 0.0 and rng.random() < ld["p"]
    S = [i for i, c in enumerate(coarse) if c]
    if not applied or not S:
        loss, parts = L.compute(out, lb, cfg)
        parts["ld_applied"] = 0.0
        return loss, parts
    U = [i for i in range(B) if i not in set(S)]
    sub = [lb[i] for i in S]
    shapes = [_valid_shape(s) for s in sub]
    ix = torch.as_tensor(S, device=x_full.device, dtype=torch.long)
    if ld["teacher_sup"]:
        out_t = model(x_full.index_select(0, ix))
    else:
        with torch.no_grad():
            out_t = model(x_full.index_select(0, ix))
    from .contracts import validate_output
    validate_output(out_t)
    tg = XD.teacher_targets({"ref_logits": out_t["ref_logits"], "ref_shapes": shapes})
    o_s = {"ref_logits": out["ref_logits"].index_select(0, torch.as_tensor(S, device=out["ref_logits"].device,
                                                                            dtype=torch.long)), "ref_shapes": shapes}
    kind = ld["student_sup"]
    if kind == "full":
        sup, parts = L.compute(out, lb, cfg)
    else:
        with torch.no_grad():
            _, parts = L.compute(out, lb, cfg)
        sup = None
        if U:
            lu, _ = L.compute(_select_out(out, U, B), [lb[i] for i in U], cfg)
            sup = lu * (len(U) / B)
        if kind == "proper":
            lsp, _ = L.compute(_select_out(out, S, B), sub, proper_cfg(cfg))
            sup = _add(sup, lsp * (len(S) / B))
    parts = dict(parts)
    d_diag: Dict[str, float] = {}
    d = divergence(o_s, tg, ld["divergence"], XD, d_diag if ld["divergence"] == "bce" else None)
    loss = _add(sup, None if d is None else ld["weight"] * d)
    if ld["vol_weight"] > 0 and ld["vol_term"] == "log":
        v, _ = XD.soft_volume_loss(o_s, tg, sub, eps_ml=LATTICE_VOL["vol_eps_ml"],
                                   dilate_zyx=LATTICE_VOL["vol_roi_dilate"], thr=LATTICE_VOL["vol_roi_thr"])
        if v is not None:
            loss = _add(loss, ld["vol_weight"] * v)
            parts["ld_vol"] = float(v.detach())
    elif ld["vol_weight"] > 0 and ld["vol_term"] == "cbrt":
        v, _ = cbrt_volume_loss(o_s, tg, sub, eps_ml=LATTICE_VOL["vol_eps_ml"], XD=XD)
        if v is not None:
            loss = _add(loss, ld["vol_weight"] * v)
            parts["ld_vcbrt"] = float(v.detach())
    if ld["teacher_sup"]:
        lt, _ = L.compute(out_t, sub, cfg)
        loss = _add(loss, lt * (len(S) / B))
        parts["ld_tsup"] = float(lt.detach())
    if loss is None:  # e.g. student_sup none, every sample coarsened and no matching output: keep the graph defined
        loss = 0.0 * out["ref_logits"].float().sum()
    parts.update(ld_applied=1.0, ld_n=float(len(S)), ld_loss=float(d.detach()) if d is not None else 0.0,
                 ld_sup=float(sup.detach()) if sup is not None else 0.0)
    if "kl" in d_diag:
        parts["ld_kl"] = d_diag["kl"]
    return loss, parts
