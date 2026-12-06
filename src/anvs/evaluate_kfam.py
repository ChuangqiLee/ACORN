"""Evaluator for the K-family (multi-source) models: ACORN-K and the baselines, scored on every subset of sources.

    python -m anvs.evaluate_kfam --run runs/<id> [--dataset brats2024_gli] --split val|calib|test \\
        --protocol coreg|thick5|unaligned|c1|native|flair5 [--condition K|level] [--subsets all|full|singles|<a+b,...>] \\
        [--ssn-k 16] [--ckpt best] [--allow-test] [--max-cases N] [--device cuda|cpu] [--lcc] [--workers 4]

Per item (case, or case x C1 condition) every family is loaded ONCE on its native grid with the protocol applied by
the dataset; then for every subset S (full set first, then ``enumerate_subsets`` order; subsets of the families
available for that case):
  * list models (``tandem_k``): the families outside S are withheld (``meta['withhold']`` semantics); ``TandemKNet
    .predict_subsets`` encodes every family once and runs fusion + decoder per subset (bit-identical to the
    per-subset forward). Under C1 conditions that re-slice the reference, the model reads the thick reference on its
    native grid (``ref_native``) and the label grid stays the canvas;
  * tensor models: the channels outside S of the reference-grid stack are zeroed (the resampled ``ref`` under C1);
    whole-volume sliding window with ``data.patch``, overlap ``data.sw_overlap`` (0.5), gaussian; dedicated networks
    (``data.input_families``) are run once on their own input and their rows are written for every S containing it;
    the evidential tensor wrapper (``tensor_evidential_k``): logits of its base model (the backbone's own path), the
    per-source evidence of each family once per case on the single-family input, combined per subset;
  * per region: sigmoid > 0.5 on the reference grid (= the native label grid) -> ``anvs.metrics`` at the reference
    spacing; an empty reference region has no Dice / HD95 / ASSD (``gt_empty`` = 1, ``vol_pred_ml`` = the
    false-positive volume); volumes are hard voxel counts, ``vol_soft_ml`` the probability sum (secondary);
    SSN intervals (list models), gated occupancy (``occ`` rows) and, when the model provides them, evidential rows.

Rows: one per item x subset x region x output (``fused`` | ``occ`` | ``fused_lcc`` with ``--lcc`` | ``evid*``), columns
:data:`BASE_COLUMNS` + per-family condition columns (evidential columns only when present). Files:
``runs/<id>/eval_kfam/<dataset>_<split>_<protocol>[_c<condition>][_max<N>]_cases.csv`` and ``..._summary.json``
(per protocol x subset x region x output: n, mean / median / quartiles / group-clustered bootstrap CI of Dice, HD95,
RVE and |ln ratio to GT|, the subset-vs-full > 20 % rate, SSN coverage, skipped counts).

The test split is held out for reporting: it needs ``--allow-test`` (the dataset refuses it otherwise as well).

In-training validation (:func:`validate`, called by ``anvs.train.validate_epoch`` for K-family datasets):
``val_dice`` = mean over all 2^K - 1 subsets (of the families available per case) of the mean over regions of the
case-mean Dice (empty reference regions excluded); also logged: ``dice_full`` (full set, mean over regions),
``dice_<region>`` (full set), ``hd95`` (full set), ``dice_singles`` (single-source subsets), ``dice_min_subset``,
``dice_rot`` (case i scored on subset i mod (2^K - 1); log only).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

from . import train as T
from .data.public_multimodal.subsets import enumerate_subsets

EPS_ML = 1e-3          # = anvs.evaluate.SSN_LOG_EPS_ML (ln ratios)
LN_1_2 = math.log(1.2)
NESTED = ("WT", "TC", "ET")
BASE_COLUMNS = [
    "run_id", "exp_id", "model", "seed", "dataset", "split", "protocol", "condition", "condition_k", "case_id",
    "group_id", "subject_key",
    "input_mode", "subset_idx", "subset_bits", "n_sources", "ref_family", "ref_present", "ref_degraded", "input_layout",
    "cond_key",
    "output", "region", "grid", "voxel_ml",
    "dice", "hd95", "assd", "detected", "fp_components", "gt_empty", "pred_empty",
    "vol_gt_ml", "vol_pred_ml", "vol_soft_ml", "abs_vol_err_ml", "rve", "ln_ratio_gt", "ln_ratio_full", "gt20_full",
    "nest_violation_ml",
    "vol_ssn_mean", "vol_ssn_lo90", "vol_ssn_hi90", "vol_ssn_logsd", "vol_ssn_relwidth", "vol_ssn_covered",
    "vol_occ_ml", "vol_occ_raw_ml",
]
COND_FIELDS = ("present", "thickness_mm", "orientation", "tilt_deg", "spacing_z", "registration")
MISC_COLUMNS = ["infer_s", "tta", "ckpt"]
SUMMARY_METRICS = ("dice", "hd95", "rve", "abs_ln_ratio_gt", "vol_pred_ml", "abs_vol_err_ml")


# ============================================================================================================ helpers
def is_tensor_model(model: torch.nn.Module) -> bool:
    return bool(getattr(model, "expects_tensor", False))


def sample_families(s: Dict[str, Any]) -> Tuple[str, ...]:
    return tuple(s.get("families") or ())


def available(s: Dict[str, Any]) -> Tuple[str, ...]:
    fams = sample_families(s)
    av = s.get("avail")
    a = [True] * len(fams) if av is None else [bool(v) for v in torch.as_tensor(av).reshape(-1).tolist()]
    src = s.get("sources") or {}
    return tuple(f for f, ok in zip(fams, a) if ok and (src.get(f) or {}).get("image") is not None)


def subset_plan(families: Sequence[str], avail: Sequence[str], spec: str = "all") -> List[Tuple[str, ...]]:
    """Subsets to evaluate, full available set first, then ``enumerate_subsets`` order (of the available families).
    ``spec``: ``all`` | ``full`` | ``singles`` | comma-separated '+'-joined names."""
    av = tuple(f for f in families if f in set(avail))
    allsub = enumerate_subsets(av)
    if spec == "all":
        sel = allsub
    elif spec == "full":
        sel = [av]
    elif spec == "singles":
        sel = [s for s in allsub if len(s) == 1] + [av]
    else:
        want = [tuple(f for f in families if f in set(x.split("+"))) for x in str(spec).split(",") if x]
        sel = [s for s in want if s and set(s) <= set(av)]
    full = [s for s in sel if s == av]
    return full + [s for s in sel if s != av]


def subset_index(families: Sequence[str], S: Sequence[str]) -> int:
    return enumerate_subsets(tuple(families)).index(tuple(f for f in families if f in set(S)))


def subset_bits(families: Sequence[str], S: Sequence[str]) -> str:
    return "".join("1" if f in set(S) else "0" for f in families)


def _ref_spacing_zyx(s: Dict[str, Any]) -> Tuple[float, float, float]:
    sp = [float(v) for v in torch.as_tensor(s["ref"]["spacing"]).reshape(-1)[:3].tolist()]
    return (sp[2], sp[1], sp[0])


def _voxel_ml(s: Dict[str, Any]) -> float:
    z, y, x = _ref_spacing_zyx(s)
    return z * y * x / 1000.0


def region_names(cfg: Dict[str, Any], model: torch.nn.Module, R: int) -> List[str]:
    r = list(getattr(model, "regions", None) or ((cfg.get("data") or {}).get("regions") or []))
    return r if len(r) == R else [f"r{c}" for c in range(R)]


def _amp(cfg: Dict[str, Any], device: torch.device) -> Tuple[bool, torch.dtype]:
    use = bool((cfg.get("train") or {}).get("amp", True)) and device.type == "cuda"
    return use, T._amp_dtype(cfg)


def input_families_of(cfg: Dict[str, Any]) -> Optional[Tuple[str, ...]]:
    sel = (cfg.get("data") or {}).get("input_families")
    return tuple(sel) if sel else None


# ======================================================================================================= prediction
@torch.no_grad()
def _tensor_logits(model: torch.nn.Module, x: torch.Tensor, cfg: Dict[str, Any], device: torch.device) -> torch.Tensor:
    """Whole-volume logits ``[R,Z,H,W]`` of a tensor model on ``x [C,Z,H,W]`` (sliding window when larger than
    ``data.patch``), cropped to the input grid."""
    dcfg = cfg.get("data") or {}
    shp = tuple(x.shape[-3:])
    xb = T.pad_stack([x.to(device).float()], T._divisor(model, cfg))
    patch = dcfg.get("patch")
    use_amp, dt = _amp(cfg, device)
    with torch.autocast(device_type=device.type, dtype=dt, enabled=use_amp):
        if patch and any(int(a) > int(b) for a, b in zip(xb.shape[-3:], patch)):
            from monai.inferers import sliding_window_inference

            out = sliding_window_inference(xb, roi_size=list(patch), sw_batch_size=2,
                                           predictor=lambda t: model(t)["ref_logits"],
                                           overlap=float(dcfg.get("sw_overlap", 0.5)), mode="gaussian")
        else:
            out = model(xb)["ref_logits"]
    return out[0, :, :shp[0], :shp[1], :shp[2]].float()


def is_tensor_evidential(model: torch.nn.Module) -> bool:
    """Evidential tensor wrapper (``tensor_evidential_k``): per-source evidence + the base model as point model."""
    return is_tensor_model(model) and hasattr(model, "source_evidence") and hasattr(model, "summary_from_evidence")


@torch.no_grad()
def _tensor_evidence(model: torch.nn.Module, x: torch.Tensor, family: str, cfg: Dict[str, Any],
                     device: torch.device) -> torch.Tensor:
    """Whole-volume evidence ``[2R,Z,H,W]`` of ``family`` (``model.source_evidence``) on the single-family input ``x``
    ``[C,Z,H,W]`` (every other channel zero); the sliding window of :func:`_tensor_logits` (same padding, patch,
    overlap, gaussian weights, autocast)."""
    dcfg = cfg.get("data") or {}
    shp = tuple(x.shape[-3:])
    xb = T.pad_stack([x.to(device).float()], T._divisor(model, cfg))
    patch = dcfg.get("patch")
    use_amp, dt = _amp(cfg, device)
    with torch.autocast(device_type=device.type, dtype=dt, enabled=use_amp):
        if patch and any(int(a) > int(b) for a, b in zip(xb.shape[-3:], patch)):
            from monai.inferers import sliding_window_inference

            out = sliding_window_inference(xb, roi_size=list(patch), sw_batch_size=2,
                                           predictor=lambda t: model.source_evidence(t, family),
                                           overlap=float(dcfg.get("sw_overlap", 0.5)), mode="gaussian")
        else:
            out = model.source_evidence(xb, family)
    return out[0, :, :shp[0], :shp[1], :shp[2]].float()


def _tensor_family_evidence(model: torch.nn.Module, x_full: torch.Tensor, chans: Sequence[str], S: Sequence[str],
                            cfg: Dict[str, Any], device: torch.device, cache: Dict[str, torch.Tensor]
                            ) -> Dict[str, torch.Tensor]:
    """``{f: [1,2R,Z,H,W]}`` for the families of ``S``: the evidence of f is computed once per case (``cache``) on
    the input with only channel f (it does not depend on the subset)."""
    e: Dict[str, torch.Tensor] = {}
    for f in S:
        if f not in chans:
            continue
        if f not in cache:
            k = list(chans).index(f)
            xf = torch.zeros_like(x_full)
            xf[k] = x_full[k]
            cache[f] = _tensor_evidence(model, xf, f, cfg, device)[None]
        e[f] = cache[f]
    return e


@torch.no_grad()
def evidential_full_set(model: torch.nn.Module, s: Dict[str, Any], cfg: Dict[str, Any], device: torch.device
                        ) -> Optional[Tuple[Dict[str, Any], Dict[str, torch.Tensor]]]:
    """``(maps, e)`` of the FULL available set of one case for a model with evidential observation heads
    (frozen-head validation, :mod:`anvs.train_heads`): ``maps`` = fused ``b / d / u`` and conflicts ``[1,R,Z,H,W]``,
    ``e`` = per-source evidence ``{f: [1,2R,Z,H,W]}`` of the used families, on the reference grid; None for a model
    without the evidential layer."""
    if is_tensor_evidential(model):
        from .models.tandem.evidential_k import evidence_maps_k

        meta = s.get("meta") or {}
        chans = list(meta.get("input_families") or sample_families(s))
        x_full = T.sample_input(s, "kfam_resampled")
        av = set(available(s))
        S = tuple(f for f in chans if f in av)
        e = _tensor_family_evidence(model, x_full, chans, S, cfg, device, {})
        maps = evidence_maps_k(e, S, getattr(model, "combine", "ds"), float(getattr(model, "eps", 1e-6)))
        return maps, e
    if not hasattr(model, "evidence_of_output"):
        return None
    sd = T.to_device(s, device)
    use_amp, dt = _amp(cfg, device)
    with torch.autocast(device_type=device.type, dtype=dt, enabled=use_amp):
        out = model([sd])
    m = model.evidence_of_output(out, 0)
    return (None if m is None else (m, m["e"]))


def predict_subsets(model: torch.nn.Module, s: Dict[str, Any], cfg: Dict[str, Any], device: torch.device,
                    subsets: Sequence[Tuple[str, ...]], ssn_k: int = 0, want_occ: bool = True
                    ) -> Iterator[Tuple[Tuple[str, ...], Optional[Dict[str, Any]]]]:
    """Yield ``(S, rec)`` per subset: ``rec = {'prob' np [R,Z,H,W], 'occ' np | None, 'ssn_vols' np [K,R] | None,
    'infer_s', 'layout', 'evid' (model-specific) | None}``; ``None`` when the model cannot use S (a dedicated network
    whose input families are not all in S)."""
    fams = sample_families(s)
    av = available(s)
    vv = _voxel_ml(s)
    if is_tensor_model(model):
        meta = s.get("meta") or {}
        chans = list(meta.get("input_families") or fams)
        x_full = T.sample_input(s, "kfam_resampled")
        ded = input_families_of(cfg)
        cache: Optional[Dict[str, Any]] = None
        evk = is_tensor_evidential(model)   # evidential wrapper: logits of the base model, evidence per family
        lmod = getattr(model, "point_model", model) if evk else model
        ecache: Dict[str, torch.Tensor] = {}
        for S in subsets:
            t0 = time.time()
            if ded is not None:
                if not set(ded) <= set(S):
                    yield S, None
                    continue
                if cache is None:
                    x = x_full
                    if chans != list(ded):
                        x = x_full[[chans.index(f) for f in fams if f in set(ded)]]
                    lg = _tensor_logits(model, x, cfg, device)
                    cache = {"prob": torch.sigmoid(lg).cpu().numpy().astype(np.float32), "occ": None,
                             "ssn_vols": None, "evid": None, "infer_s": time.time() - t0,
                             "layout": ",".join(f"ch{k}={f}" for k, f in enumerate(ded))}
                yield S, cache
                continue
            x = x_full.clone()
            for k, f in enumerate(chans):
                if f not in set(S):
                    x[k].zero_()
            lg = _tensor_logits(lmod, x, cfg, device)
            ev = None
            if evk:
                ev = model.summary_from_evidence(_tensor_family_evidence(model, x_full, chans, S, cfg, device, ecache),
                                                 s)
            yield S, {"prob": torch.sigmoid(lg).cpu().numpy().astype(np.float32), "occ": None, "ssn_vols": None,
                      "evid": ev, "infer_s": time.time() - t0,
                      "layout": ",".join(f"ch{k}={f if f in set(S) else 'zeros'}" for k, f in enumerate(chans))}
        return
    sd = T.to_device(s, device)
    use_amp, dt = _amp(cfg, device)
    shp = tuple(int(v) for v in s["ref"]["region_masks" if s["ref"].get("region_masks") is not None else "image"]
                .shape[-3:])

    def _rec(S: Tuple[str, ...], out: Dict[str, Any], t0: float) -> Dict[str, Any]:
        lg = out["ref_logits"][0, :, :shp[0], :shp[1], :shp[2]].float()
        occ = None
        if want_occ and out.get("occ") is not None:
            occ = out["occ"][0, :, :shp[0], :shp[1], :shp[2]].float().cpu().numpy()
        ssn_v = None
        if ssn_k > 0 and out.get("ssn") is not None and hasattr(model, "ssn_sample"):
            parts = []  # chunks of 4 antithetic samples: the full-resolution [K,R,Z,H,W] stack never materialises
            for k0 in range(0, ssn_k, 4):
                eta = model.ssn_sample(out, min(4, ssn_k - k0))[:, 0, :, :shp[0], :shp[1], :shp[2]]
                parts.append(((eta > 0).flatten(2).sum(2).double() * vv).cpu())
                del eta
            ssn_v = torch.cat(parts, 0).numpy()
        ev = None
        if hasattr(model, "evidential_summary_k"):
            ev = model.evidential_summary_k(out, s)
        return {"prob": torch.sigmoid(lg).cpu().numpy().astype(np.float32), "occ": occ, "ssn_vols": ssn_v,
                "evid": ev, "infer_s": time.time() - t0,
                "layout": ",".join(f"{f}={'used' if f in set(S) else ('withheld' if f in av else 'absent')}"
                                   for f in fams)}

    with torch.autocast(device_type=device.type, dtype=dt, enabled=use_amp):
        if hasattr(model, "predict_subsets"):
            it = model.predict_subsets(sd, subsets)
            while True:
                t0 = time.time()
                try:
                    S, out = next(it)
                except StopIteration:
                    break
                yield S, (None if out is None else _rec(S, out, t0))
        else:
            for S in subsets:
                t0 = time.time()
                wh = [f for f in fams if f not in set(S)]
                with torch.no_grad():
                    out = model([sd], drop=wh if wh else "none")
                yield S, _rec(S, out, t0)


# ============================================================================================================== rows
def _metrics(pr: np.ndarray, gt: np.ndarray, sp_zyx: Sequence[float]) -> Dict[str, Any]:
    """The segmentation columns (the ``anvs.metrics.compute_all`` definitions of dice, hd95, assd, detected,
    fp_components; in-plane distances and boundary Dice are not part of the K rows). An empty reference region has no
    Dice / HD95 / ASSD."""
    from . import metrics as M

    p, g = np.asarray(pr, bool), np.asarray(gt, bool)
    pe, ge = not p.any(), not g.any()
    out: Dict[str, Any] = {"gt_empty": float(ge), "pred_empty": float(pe), "detected": M.detected(p, g),
                           "fp_components": float(M.fp_components(p, g))}
    if ge:
        out.update(dice=None, hd95=None, assd=None)
        return out
    out["dice"] = M.dice(p, g)
    if pe:
        d = M._empty_dist(p.shape, tuple(float(v) for v in sp_zyx), "diag")
        out.update(hd95=d, assd=d)
    else:
        a, b = M.surface_distances(p, g, tuple(float(v) for v in sp_zyx))
        out["hd95"] = float(max(np.percentile(a, 95), np.percentile(b, 95)))
        out["assd"] = float((a.sum() + b.sum()) / max(a.size + b.size, 1))
    return out


def _metrics_task(args: Tuple[np.ndarray, np.ndarray, Sequence[float]]) -> Dict[str, Any]:
    return _metrics(*args)


def _pool_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"


def _ln(a: float, b: float) -> float:
    return math.log((a + EPS_ML) / (b + EPS_ML))


def _cond_cols(s: Dict[str, Any], families: Sequence[str]) -> Dict[str, Any]:
    meta = s.get("meta") or {}
    cond = meta.get("conditions") or {}
    av = set(available(s))
    out: Dict[str, Any] = {"cond_key": meta.get("cond_key") or ""}
    for f in families:
        c = cond.get(f) or {}
        sp = c.get("spacing") or []
        out[f"cond_{f}_present"] = int(f in av)
        out[f"cond_{f}_thickness_mm"] = c.get("thickness_mm")
        out[f"cond_{f}_orientation"] = c.get("orientation")
        out[f"cond_{f}_tilt_deg"] = c.get("tilt_deg")
        out[f"cond_{f}_spacing_z"] = sp[2] if len(sp) >= 3 else None
        out[f"cond_{f}_registration"] = c.get("registration")
    return out


def item_rows(s: Dict[str, Any], recs: Sequence[Tuple[Tuple[str, ...], Dict[str, Any]]], regions: Sequence[str],
              ident: Dict[str, Any], lcc: bool = False, pool: Any = None) -> List[Dict[str, Any]]:
    """All rows of one item (``recs`` with the full available set first). The distance metrics of the rows are
    computed at the end, in ``pool`` (a process pool) when given."""
    from .evaluate import largest_component, occupancy_gate

    fams = sample_families(s)
    rf = s.get("ref_family")
    meta = s.get("meta") or {}
    sp = _ref_spacing_zyx(s)
    vv = _voxel_ml(s)
    rm = s["ref"].get("region_masks")
    rm = (rm if rm is not None else s["ref"]["mask"]).cpu().numpy() > 0
    targets = meta.get("targets_ml") or {}
    nested = tuple(regions) == NESTED
    base = dict(ident, dataset=meta.get("dataset") or ident.get("dataset"), protocol=meta.get("protocol"),
                condition=meta.get("condition"), condition_k=meta.get("condition_k"), case_id=s.get("case_id"),
                group_id=meta.get("group_id"), ref_family=rf,
                ref_degraded=int(bool(((meta.get("conditions") or {}).get(rf) or {}).get("resampled_to_ref"))),
                grid="ref", voxel_ml=vv, tta=0)
    base["subject_key"] = f"{base['dataset']}:{base['group_id']}"
    base.update(_cond_cols(s, fams))
    full_vol: Dict[Tuple[str, str], float] = {}
    rows: List[Dict[str, Any]] = []
    tasks: List[Tuple[Dict[str, Any], Tuple[np.ndarray, np.ndarray, Sequence[float]]]] = []
    for S, rec in recs:
        bin_all = rec["prob"] > 0.5
        sub = dict(base, input_mode="+".join(S), subset_idx=subset_index(fams, S), subset_bits=subset_bits(fams, S),
                   n_sources=len(S), ref_present=int(rf in S), input_layout=rec["layout"],
                   infer_s=round(float(rec["infer_s"]), 4))
        is_full = not full_vol
        for c, reg in enumerate(regions):
            gt = rm[c]
            v_gt = float(targets.get(reg, float(gt.sum()) * vv))
            outs = [("fused", bin_all[c], rec["prob"][c])]
            if lcc:
                outs.append(("fused_lcc", largest_component(bin_all[c])[0], None))
            ev = rec.get("evid") or {}
            for nm, pm in (ev.get("probs") or {}).items():
                outs.append((nm, pm[c] > 0.5, pm[c]))
            for name, pr, prob in outs:
                r = dict(sub, output=name, region=reg)
                tasks.append((r, (pr, gt, sp)))
                r["vol_gt_ml"] = v_gt
                vp = float(pr.sum()) * vv
                r["vol_pred_ml"] = vp
                r["abs_vol_err_ml"] = abs(vp - v_gt)
                r["rve"] = (vp - v_gt) / v_gt if v_gt > 0 else (0.0 if vp == 0 else None)
                r["vol_soft_ml"] = float(prob.sum()) * vv if prob is not None else None
                r["ln_ratio_gt"] = _ln(vp, v_gt)
                key = (name, reg)
                if is_full:
                    full_vol[key] = vp
                if key in full_vol:
                    r["ln_ratio_full"] = 0.0 if is_full else _ln(vp, full_vol[key])
                    r["gt20_full"] = int(abs(r["ln_ratio_full"]) > LN_1_2)
                if nested and c > 0 and name in ("fused", "fused_lcc"):
                    parent = bin_all[c - 1] if name == "fused" else largest_component(bin_all[c - 1])[0]
                    r["nest_violation_ml"] = float((pr & ~parent).sum()) * vv
                if name == "fused" and rec.get("ssn_vols") is not None:
                    v = np.asarray(rec["ssn_vols"], float)[:, c]
                    lo, hi = float(np.percentile(v, 5)), float(np.percentile(v, 95))
                    mu = float(v.mean())
                    r.update(vol_ssn_mean=mu, vol_ssn_lo90=lo, vol_ssn_hi90=hi,
                             vol_ssn_logsd=float(np.std(np.log(v + EPS_ML), ddof=1)) if v.size > 1 else None,
                             vol_ssn_relwidth=(hi - lo) / mu if mu > 0 else None,
                             vol_ssn_covered=float(lo <= v_gt <= hi))
                if name == "fused" or name.startswith("evid"):  # evidential per-region scalars (when provided)
                    r.update((ev.get("scalars") or {}).get(reg, {}))
                rows.append(r)
            if rec.get("occ") is not None:
                g = occupancy_gate(rec["occ"][c], rec["prob"][c], "ref")
                vo, vr = g["gated"] * vv, g["raw"] * vv
                r = dict(sub, output="occ", region=reg, vol_gt_ml=v_gt, vol_pred_ml=vo, vol_occ_ml=vo,
                         vol_occ_raw_ml=vr, abs_vol_err_ml=abs(vo - v_gt), gt_empty=float(v_gt == 0),
                         pred_empty=float(vo == 0), rve=(vo - v_gt) / v_gt if v_gt > 0 else None,
                         ln_ratio_gt=_ln(vo, v_gt))
                key = ("occ", reg)
                if is_full:
                    full_vol[key] = vo
                if key in full_vol:
                    r["ln_ratio_full"] = 0.0 if is_full else _ln(vo, full_vol[key])
                    r["gt20_full"] = int(abs(r["ln_ratio_full"]) > LN_1_2)
                rows.append(r)
    args = [t[1] for t in tasks]
    res = list(pool.map(_metrics_task, args, chunksize=4)) if pool is not None else [_metrics(*a) for a in args]
    for (r, _), m in zip(tasks, res):
        r.update(m)
    return rows


def columns(families: Sequence[str], rows: Sequence[Dict[str, Any]]) -> List[str]:
    cols = list(BASE_COLUMNS)
    i = cols.index("cond_key") + 1
    cols[i:i] = [f"cond_{f}_{k}" for f in families for k in COND_FIELDS]
    extra = sorted({k for r in rows for k in r} - set(cols) - set(MISC_COLUMNS))  # evidential columns when present
    return cols + extra + MISC_COLUMNS


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], families: Sequence[str]) -> None:
    cols = columns(families, rows)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None or (isinstance(r.get(k), float) and not math.isfinite(r[k]))
                            else r.get(k)) for k in cols})
    os.replace(tmp, path)


def summarize(rows: Sequence[Dict[str, Any]], meta: Dict[str, Any]) -> Dict[str, Any]:
    from .evaluate import describe

    groups: Dict[Tuple, List[Dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r.get("protocol"), r["input_mode"], r["region"], r["output"]), []).append(r)
    ent = []
    for (proto, mode, reg, out), rs in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), rs_idx(kv[1]),
                                                                              kv[0][2], kv[0][3])):
        cl = [r.get("subject_key") or "" for r in rs]
        cl = cl if all(cl) and len(set(cl)) < len(cl) else None
        e: Dict[str, Any] = {"protocol": proto, "input_mode": mode, "subset_idx": rs[0]["subset_idx"],
                             "n_sources": rs[0]["n_sources"], "region": reg, "output": out, "n": len(rs),
                             "n_gt_empty": int(sum(1 for r in rs if r.get("gt_empty"))), "metrics": {}}
        for m in SUMMARY_METRICS:
            vals = [abs(r["ln_ratio_gt"]) if (m == "abs_ln_ratio_gt" and r.get("ln_ratio_gt") is not None)
                    else r.get(m) for r in rs]
            if any(v is not None for v in vals):
                e["metrics"][m] = describe(vals, cl)
        g = [r["gt20_full"] for r in rs if r.get("gt20_full") is not None]
        if g:
            e["gt20_full_rate"] = float(np.mean(g))
        cv = [r["vol_ssn_covered"] for r in rs if r.get("vol_ssn_covered") is not None]
        if cv:
            e["ssn_coverage"] = float(np.mean(cv))
        ent.append(e)
    return dict(meta, entries=ent)


def rs_idx(rs: Sequence[Dict[str, Any]]) -> int:
    return int(rs[0].get("subset_idx") or 0)


# ======================================================================================================== validation
def case_indices(ds: Any, case_ids: Sequence[str]) -> List[int]:
    """Dataset indices of ``case_ids`` (KFamDataset items without a C1 condition; generic fallback: read the samples).
    Raises when a case is not in the dataset."""
    items = getattr(ds, "items", None)
    if isinstance(items, list) and items and isinstance(items[0], tuple):
        pos = {c: i for i, (c, k) in enumerate(items) if k is None}
    else:
        pos = {ds[i]["case_id"]: i for i in range(len(ds))}
    missing = [c for c in case_ids if c not in pos]
    if missing:
        raise ValueError(f"train.val_case_ids not in the validation split: {missing[:5]} ({len(missing)} missing)")
    return [pos[c] for c in case_ids]


def validation_indices(ds: Any, cfg: Dict[str, Any], max_cases: Optional[int]) -> List[int]:
    """``train.val_case_ids`` = a fixed subset of validation cases drawn once per dataset (written into the configs
    by ``results/analysis/kfam/jobs/make_val_subsets.py``); ``--smoke`` (``max_cases`` smaller than the list) keeps
    its first ``max_cases``. Without the key: :func:`anvs.train.val_subset` (whole split or evenly spread)."""
    ids = list((cfg.get("train") or {}).get("val_case_ids") or [])
    if ids:
        if max_cases is not None and 0 < int(max_cases) < len(ids):
            ids = ids[:int(max_cases)]
        return case_indices(ds, ids)
    return T.val_subset(len(ds), max_cases)


@torch.no_grad()
def validate(model: torch.nn.Module, ds: Any, cfg: Dict[str, Any], device: torch.device,
             max_cases: Optional[int] = None) -> Tuple[Dict[str, float], Optional[Tuple]]:
    """In-training validation for K-family datasets (``anvs.train.validate_epoch``; see the module docstring).
    Returns ``(metrics, first)`` with ``first`` = (reference image, WT / lesion GT, full-set prediction, case id,
    spacing) for the run overlay."""
    from . import metrics as M

    was = model.training
    model.eval()
    per: Dict[Tuple[str, ...], Dict[int, List[float]]] = {}
    hd: List[float] = []
    rot: List[float] = []
    first = None
    regions: Optional[List[str]] = None
    n_sub_all = None
    try:
        for n_i, i in enumerate(validation_indices(ds, cfg, max_cases)):
            s = ds[i]
            fams = sample_families(s)
            plan = subset_plan(fams, available(s), "all")
            n_sub_all = n_sub_all or (2 ** len(fams) - 1)
            rm = s["ref"].get("region_masks")
            rm = (rm if rm is not None else s["ref"]["mask"]).cpu().numpy() > 0
            sp = _ref_spacing_zyx(s)
            rot_S = enumerate_subsets(fams)[n_i % n_sub_all]
            for S, rec in predict_subsets(model, s, cfg, device, plan, ssn_k=0, want_occ=False):
                if rec is None:
                    continue
                if regions is None:
                    regions = region_names(cfg, model, rec["prob"].shape[0])
                pr = rec["prob"] > 0.5
                d_case = []
                for c in range(pr.shape[0]):
                    if not rm[c].any():
                        continue  # empty reference region: no Dice
                    d = float(M.dice(pr[c], rm[c]))
                    per.setdefault(S, {}).setdefault(c, []).append(d)
                    d_case.append(d)
                    if S == plan[0]:
                        hd.append(float(M.hd95(pr[c], rm[c], sp)))
                if S == rot_S and d_case:
                    rot.append(float(np.mean(d_case)))
                if first is None and S == plan[0]:
                    first = (s["ref"]["image"][0].cpu().numpy(), rm[0], pr[0], s.get("case_id"),
                             [float(v) for v in torch.as_tensor(s["ref"]["spacing"]).tolist()])
    finally:
        model.train(was)
    res: Dict[str, float] = {}
    if not per:
        return res, first
    sub_means = {S: float(np.mean([np.mean(v) for v in d.values()])) for S, d in per.items() if d}
    res["dice"] = float(np.mean(list(sub_means.values())))
    full = max(per, key=len)
    res["dice_full"] = sub_means.get(full, float("nan"))
    for c, v in per[full].items():
        res[f"dice_{regions[c] if regions else c}"] = float(np.mean(v))
    singles = [v for S, v in sub_means.items() if len(S) == 1]
    if singles:
        res["dice_singles"] = float(np.mean(singles))
    res["dice_min_subset"] = float(min(sub_means.values()))
    res["n_subsets"] = float(len(sub_means))
    if hd:
        res["hd95"] = float(np.mean(hd))
    if rot:
        res["dice_rot"] = float(np.mean(rot))
    return res, first


# ============================================================================================================ driver
def _check_test_allowed(split: str, allow_test: bool) -> None:
    if split != "test":
        return
    if not allow_test:
        raise PermissionError("the test split is held out for reporting: pass --allow-test to evaluate it")


def evaluate(run_dir: Path, split: str, protocol: Optional[str] = None, dataset: Optional[str] = None,
             subsets: str = "all", ssn_k: int = 16, ckpt: str = "best", allow_test: bool = False,
             max_cases: Optional[int] = None, device: Optional[str] = None, lcc: bool = False,
             condition: Optional[str] = None, workers: int = 4, out_dir: Optional[Path] = None,
             model: Optional[torch.nn.Module] = None, cfg: Optional[Dict[str, Any]] = None,
             amp: str = "config", metric_workers: int = 0) -> Dict[str, Any]:
    """``amp``: ``config`` (the run's train.amp / amp_dtype) | ``bf16`` | ``fp16`` (GPUs without bf16) | ``off``."""
    _check_test_allowed(split, allow_test)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if model is None:
        model, cfg, _ = T.load_model_from_run(run_dir, ckpt, dev)
    assert cfg is not None
    if amp != "config":
        cfg = dict(cfg, train=dict(cfg.get("train") or {}, amp=amp != "off",
                                   amp_dtype=amp if amp in ("bf16", "fp16") else "bf16"))
    model.to(dev).eval()
    dcfg = dict(cfg.get("data") or {})
    if dataset and dcfg.get("dataset") and dataset != dcfg["dataset"]:
        raise ValueError(f"run was trained on {dcfg['dataset']}, --dataset {dataset}")
    if protocol:
        dcfg["protocol"] = protocol
    if condition is not None:
        dcfg["condition"] = int(condition) if str(condition).isdigit() else condition
    if allow_test:
        dcfg["allow_test"] = True
    if max_cases:
        dcfg["max_cases"] = int(max_cases)
    for k in ("tensor_crop",):
        dcfg.pop(k, None)
    ds = T.kfam_build_dataset(dcfg, split, False)
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=int(workers),
                                         collate_fn=T.list_collate, worker_init_fn=T._worker_init)
    run_id = Path(run_dir).name if run_dir else str(cfg.get("exp_id"))
    ident = {"run_id": run_id, "exp_id": cfg.get("exp_id"), "model": (cfg.get("model") or {}).get("name"),
             "seed": (cfg.get("train") or {}).get("seed"), "split": split, "ckpt": ckpt, "dataset": dcfg.get("dataset")}
    rows: List[Dict[str, Any]] = []
    skipped: List[str] = []
    fams: Tuple[str, ...] = ()
    seen_cases: List[str] = []
    t0 = time.time()
    import concurrent.futures as cf
    import multiprocessing as mp

    pool = cf.ProcessPoolExecutor(max_workers=int(metric_workers), mp_context=mp.get_context("spawn"),
                                  initializer=_pool_init) if int(metric_workers) > 0 else None
    for batch in loader:
        s = batch[0]
        cid = s.get("case_id")
        if cid not in seen_cases:
            seen_cases.append(cid)
        if max_cases and len(seen_cases) > int(max_cases):
            break
        fams = sample_families(s)
        plan = subset_plan(fams, available(s), subsets)
        recs = [(S, r) for S, r in predict_subsets(model, s, cfg, dev, plan, ssn_k=ssn_k) if r is not None]
        if not recs:
            skipped.append(str(cid))
            continue
        regions = region_names(cfg, model, recs[0][1]["prob"].shape[0])
        rows.extend(item_rows(s, recs, regions, ident, lcc=lcc, pool=pool))
    if pool is not None:
        pool.shutdown()
    od = Path(out_dir) if out_dir else Path(run_dir) / "eval_kfam"
    od.mkdir(parents=True, exist_ok=True)
    proto = rows[0]["protocol"] if rows else (protocol or "default")
    tag = f"{ident['dataset']}_{split}_{proto}"
    if condition is not None:
        tag += f"_c{condition}"
    if max_cases:
        tag += f"_max{int(max_cases)}"
    write_csv(od / f"{tag}_cases.csv", rows, fams)
    meta = {"run_id": run_id, "exp_id": cfg.get("exp_id"), "dataset": ident["dataset"], "split": split,
            "protocol": proto, "condition": condition, "subsets": subsets, "ssn_k": ssn_k, "ckpt": ckpt,
            "n_items": len(set((r["case_id"], r.get("condition_k")) for r in rows)), "n_cases": len(seen_cases),
            "skipped": skipped, "n_rows": len(rows), "wall_s": round(time.time() - t0, 1), "device": str(dev),
            "amp": amp, "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
            "c1_sha256": getattr(ds, "c1_sha256", None)}
    summ = summarize(rows, meta)
    from .runlog import atomic_write_json
    atomic_write_json(str(od / f"{tag}_summary.json"), summ)
    print(f"[evaluate_kfam] {tag}: {meta['n_items']} items, {len(rows)} rows -> {od}", flush=True)
    return summ


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="K-family evaluation (all subsets x regions x outputs)")
    ap.add_argument("--run", required=True)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--split", default="val", choices=("train", "calib", "val", "test"))
    ap.add_argument("--protocol", default=None)
    ap.add_argument("--condition", default=None, help="C1: one condition index or level name")
    ap.add_argument("--subsets", default="all")
    ap.add_argument("--ssn-k", type=int, default=16)
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--allow-test", action="store_true", help="required to evaluate the held-out test split")
    ap.add_argument("--max-cases", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--lcc", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--amp", default="config", choices=("config", "bf16", "fp16", "off"))
    ap.add_argument("--metric-workers", type=int, default=8, help="processes for the distance metrics (0 = inline)")
    a = ap.parse_args(argv)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "4")
    evaluate(T.resolve_path(a.run), a.split, protocol=a.protocol, dataset=a.dataset, subsets=a.subsets,
             ssn_k=a.ssn_k, ckpt=a.ckpt, allow_test=a.allow_test, max_cases=a.max_cases, device=a.device,
             lcc=a.lcc, condition=a.condition, workers=a.workers, out_dir=Path(a.out_dir) if a.out_dir else None,
             amp=a.amp, metric_workers=a.metric_workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
