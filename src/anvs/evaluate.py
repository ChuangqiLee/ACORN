"""Evaluation of the two-series segmentation models on native (original) grids.

    python -m anvs.evaluate --run runs/<id> --cohort <name> --split <name> [--tta] [--ckpt best|last]
                            [--save-pred] [--workers 8] [--max-cases N]
    python -m anvs.evaluate --oracle --cohort <cohort>_<split>     # resampling ceiling, no model

``--cohort`` may also carry the split (``vsseg_pub_test`` -> cohort ``vsseg``, split ``pub_test``;
``vs-seg:pub_test`` -> ``vs-seg`` / ``pub_test``), see :func:`parse_eval_target`. Legal split names: :data:`EVAL_SPLITS`
(``calib`` / ``pub_calib`` = the public_v3 calibration subset for split-conformal intervals).
``--public-split public_v2|public_v3`` overrides the run config's public split file (default: ``data.split`` when it
names a public file, else ``anvs.data.datasets.DEFAULT_PUBLIC_SPLIT`` = public_v3; pub_test is identical in both).

Outputs ``runs/<id>/eval/<cohort>_<split>_cases.csv`` (one row per case per output) and
``runs/<id>/eval/<cohort>_<split>_summary.json`` (per output and metric: n, median, q1, q3, mean, sd, bootstrap 95 % CI
of the mean; plus detection rate and SSN interval coverage).

Outputs (``output`` column)
---------------------------
* ``ref``    ref-sequence prediction (``ref_logits``) vs the ref label on the ref ORIGINAL grid.
* ``aux``    aux prediction (``aux_logits``) vs the aux label on the aux original grid. For single-output models the ref
             prediction is mapped onto the aux original grid through ``aux_to_ref`` (incl. the rigid registration) and
             the row is flagged ``derived = 1``.
* ``latent`` consensus prediction (``latent_logits``, ref grid) vs the ref label.
* ``occ``    occupancy volume vs the ref label volume (volume metrics only). ``vol_pred_ml`` is the GATED occupancy
             volume ``V_occ_gated = sum_{v in G} occ_v * voxel volume`` (cached ref grid), with the gate ``G`` = the
             binary consensus ``C`` (latent probability > 0.5; ref probability for models without a latent output)
             dilated by ``OCC_GATE_DZ`` = 1 slab along z and ``OCC_GATE_INPLANE`` = 3 voxels in-plane (disk); when
             ``C`` is empty, ``C`` = the largest 26-connected component of ``occ > 0.5`` (``occ_gate_src`` = latent |
             ref | occ_cc | empty). The raw whole-volume sum ``sum occ * voxel volume`` is kept in ``vol_occ_raw_ml``
             (+ ``rve_occ_raw``). Diagnostics: ``occ_sum_in_mask_ml`` = sum of occ strictly inside ``C``,
             ``occ_sum_ring_ml`` = sum of occ in the dilation ring ``G minus C`` (gated = in_mask + ring).
* ``ref_lcc`` / ``aux_lcc``  the ``ref`` / ``aux`` rows recomputed after keeping only the largest 26-connected
             component of the binary prediction (components computed on the grid that is scored, i.e. the native
             grid after resampling + thresholding). The raw ``ref`` / ``aux`` rows are unchanged; when the raw
             prediction has <= 1 component the LCC row repeats its metrics.
Reference volume: rows with ``vol_ref_ml`` (ref/latent/occ outputs of cohorts whose meta carries ``ref_volume_ml``) also
get ``rve_ref = (vol_pred - vol_ref_ml) / vol_ref_ml`` and ``abs_err_ref_ml``; these, not ``rve``/``abs_vol_err_ml``
(vs the scored-grid label ``vol_gt_ml``), are the thick-slice volumetry endpoints.
Models with ``evidential_summary`` get rows ``evid`` (fused opinion, projected probability ``b + u/2``), ``evid_t1`` /
``evid_t2`` (per-source opinions; absent family = no row) scored like ``ref`` (ref label, ref grid), and the per-case
columns :data:`EVID_CSV_COLUMNS` on the ``ref`` and ``evid*`` rows. Not computed for z-chunked, CPU-fallback or
list-TTA passes. The columns are written only when some row carries them, so the CSV files of every other model are
unchanged.
SSN: when the model returns ``ssn`` the ref row also carries ``vol_ssn_mean/lo90/hi90/covered`` and
``vol_ssn_relwidth = (hi90 - lo90) / vol_ssn_mean`` (NaN when the mean is 0) and ``vol_ssn_logsd = std(log(v + 1e-3 mL),
ddof=1)`` (the conformal sigma_hat) from K samples. Every row carries ``subject_key`` (person identity from
``manifest_public.csv``) for subject-level de-duplication. These raw SSN 5-95 % intervals are UNCALIBRATED (they can
collapse); split-conformal calibration (score |log(V/V_ref)| / sigma_logV) is a separate step. Sample source:
(``ssn['samples']`` logits ``[K,B,1,Z,H,W]``; or ``model.ssn_sample(out, K)``; or a low-rank Gaussian
``{'mean','cov_factor','cov_diag'}`` over flattened ref logits).

Native-grid resampling: probabilities on the cached grid are interpolated (trilinear) at the voxel centres of the
original image grid via voxel(orig, ijk) -> world (stored original affine) -> voxel(cached, xyz) (inverse cached
affine), then thresholded at 0.5. The original grid/label is taken from the sample (first match wins):
``anvs.data.cache.load_original_mask(sample, part)``, ``sample[part]['orig_affine'|'orig_shape'|'orig_mask'|'mask_path']``,
``sample['meta'][part][...]`` or ``sample['meta'][f'{part}_orig_affine'...]``. Without original-grid information the
case is evaluated on the cached grid (``grid = cached``).

Input modes (``--drop``, family slots / ``--legacy-slot``)
---------------------------------------------------------
``--drop {none,ref,aux}`` (default ``none``) removes one input ROLE before the forward pass:

* list-batch models: ``sample['meta']['drop'] = 'ref'|'aux'`` (the model's own sequence-dropout path; with
  ``drop='ref'`` on a T1-ref cohort ``ref_logits`` = T1-style mask on the T1 grid predicted from T2 alone and
  ``aux_logits`` = T2-style mask on the T2 grid; ``drop='aux'`` = T1 only). Cases without an aux series cannot drop
  the ref and are skipped (counted in the summary as ``n_skipped_no_input``).
* tensor models in ``dual_resampled`` mode: the corresponding input channel is set to zeros (the dataset's
  missing-aux convention). For models trained WITHOUT sequence dropout (``data.seq_dropout_p`` = 0) a zero channel
  occurred in training only for sessions lacking that series, so it is out-of-distribution or under-represented and
  the summary carries ``ood_note``. Models trained with ``data.seq_dropout_p`` > 0 saw zeroed channels in training and
  get no ``ood_note``. The summary records ``seq_dropout_p`` for dual tensor models. Single-channel tensor models accept
  ``drop='aux'`` (no-op) and refuse ``drop='ref'``.
* single-input specialists (dual tensor models trained with ``data.fixed_drop``: 'ref' = the T1-family channel always
  zeroed -> T2-only specialist, 'aux' = the T2-family channel always zeroed -> T1-only specialist): evaluated like any
  dual tensor model (nothing is zeroed unless ``--drop`` asks for it, so the standard pipeline and file names are
  unchanged; their own input mode is ``--drop ref`` / ``--drop aux`` on T1-family-ref cohorts). The summary records
  ``fixed_drop``; rows whose input mode is not the specialist's own one get ``ood_note`` = :data:`SPECIALIST_OOD_NOTE`,
  its own mode gets none.

Family slots (tensor dual models only; the default, ``slot_by_family=True``): the T1-family series goes to channel 0
and the T2-family series to channel 1 whatever the ref/aux role of the cohort, zeros when a family is absent (e.g. a
T2-ref cohort: ref = hrT2 -> ``[T1c, hrT2]``; T2_IAC only -> ``[zeros, T2_IAC]``). T1-ref cohorts are unaffected (no
swap). ``--legacy-slot`` (keyword ``slot_by_family=False``) restores the layout in which the ref series always occupies
channel 0 (the training position of T1), i.e. T2-ref cohorts feed T2 into the T1 slot. ``--slot-by-family`` is still
accepted as a no-op. List-batch models key their encoders by family already.

Registration policy (``--aux-to-ref-policy``)
---------------------------------------------
``--aux-to-ref-policy {auto,labelqc,labelfree,rigid,affine_only}`` (default: not set = the run config's
``data.aux_to_ref_policy``, normally ``auto`` = label-free for test and calibration splits, label-QC otherwise) is passed
to the dataset as ``data.aux_to_ref_policy`` (``anvs.data.datasets._FORWARD_KEYS``; evaluation cohorts:
``anvs.data.eval_cohorts._PASS_KEYS``). ``affine_only`` = the aux->ref voxel map from the scanner geometry (the two
stored affines) only, i.e. the MI rigid correction R = identity. An explicit policy other than ``auto`` adds the
suffix ``_a2r<policy without underscores>`` to the output tag (e.g. ``<cohort>_<split>_t2only_a2raffineonly``), so
the standard files are never overwritten. Every summary records the effective policy (``aux_to_ref_policy``) and the
per-case map source counts (``aux_to_ref_source_counts``: rigid / affine_only / ..._inverted), whatever the flag.

Every row carries ``input_mode`` = ``both`` | ``t1_only`` | ``t2_only`` (sequence families the model actually saw,
after availability and dropping) and ``input_layout`` (``ref=<seq>,aux=<seq|dropped|none>`` for list-batch models,
``ch0=<seq|zeros>,ch1=<seq|zeros>`` for tensor models). With ``--drop`` the output files get a suffix
(``<cohort>_<split>_t2only_cases.csv``; ``_t2only``/``_t1only`` named after what remains for a T1- or T2-family ref,
else ``_dropref``/``_dropaux``); the standard (unsuffixed) files of a dual tensor model denote the family-slotted
layout, ``--legacy-slot`` on a dual tensor model adds ``_legacyslot``. The standard files are never overwritten by a
non-default mode.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

CSV_COLUMNS = ["run_id", "exp_id", "cohort", "split", "case_id", "patient_id", "output", "seq", "grid", "derived",
               "dice", "hd95", "assd", "hd95_inplane", "assd_inplane", "rve", "abs_vol_err_ml", "vol_pred_ml",
               "vol_gt_ml", "bdice", "detected", "fp_components", "gt_empty", "pred_empty", "vol_ssn_mean",
               "vol_ssn_lo90", "vol_ssn_hi90", "vol_ssn_covered", "side_used", "tta",
               "vol_ref_ml",  # reference volume (meta.ref_volume_ml; real-pair / degraded / cross-sequence)
               "rve_ref", "abs_err_ref_ml",  # volume error vs vol_ref_ml (volumetry endpoint)
               # occ gating diagnostics (occ rows) and SSN interval width (ref rows)
               "vol_occ_raw_ml", "rve_occ_raw", "occ_sum_in_mask_ml", "occ_sum_ring_ml", "occ_gate_src",
               "vol_ssn_relwidth",
               # which input sequences the model actually saw (see prepare_inputs)
               "input_mode", "input_layout", "infer",
               # person identity for subject-level conformal de-duplication, and the direct SD of the SSN
               # log-volumes (sigma_hat of the normalised conformal score)
               "subject_key", "vol_ssn_logsd"]
SUMMARY_METRICS = ["dice", "hd95", "assd", "hd95_inplane", "assd_inplane", "rve", "abs_vol_err_ml", "vol_pred_ml",
                   "vol_gt_ml", "bdice", "detected", "fp_components", "vol_ssn_covered", "vol_ref_ml", "rve_ref",
                   "abs_err_ref_ml", "vol_occ_raw_ml", "rve_occ_raw", "occ_sum_in_mask_ml", "occ_sum_ring_ml",
                   "vol_ssn_mean", "vol_ssn_relwidth",
                   # evidential outputs (present only for evidential models)
                   "evid_u", "evid_u_t1", "evid_u_t2", "evid_u_ml", "evid_conflict", "evid_conflict_p95",
                   "vol_evid_soft_ml", "vol_evid_t1_ml", "vol_evid_t2_ml", "evid_lnratio_t1t2", "evid_roi_ml"]
#: evidential per-case columns (``evidential_summary``), appended to CSV_COLUMNS only when a row carries them
EVID_CSV_COLUMNS = ["evid_u", "evid_u_t1", "evid_u_t2", "evid_u_ml", "evid_conflict", "evid_conflict_p95",
                    "vol_evid_soft_ml", "vol_evid_t1_ml", "vol_evid_t2_ml", "evid_lnratio_t1t2", "evid_roi_ml",
                    "evid_roi_src", "evid_present"]
#: rows that carry the evidential columns; the evid* rows are scored like ``ref``
EVID_OUTPUTS = ("evid", "evid_t1", "evid_t2")
#: eps (mL) of the SSN log-volume SD ``vol_ssn_logsd = std(log(v + eps), ddof=1)``; = the conformal score's eps
SSN_LOG_EPS_ML = 1e-3
#: occupancy gate (see module docstring): dilation of the binary consensus by this many slabs along z / voxels in-plane
OCC_GATE_DZ = 1
OCC_GATE_INPLANE = 3
#: outputs that get a largest-connected-component post-processed twin row
LCC_OUTPUTS = {"ref": "ref_lcc", "aux": "aux_lcc"}
CONVENTIONS = (
    "see anvs.metrics docstring (empty masks); bootstrap 2000x percentile CI of the mean (patient-clustered when "
    "patient ids repeat). occ rows: vol_pred_ml = GATED occupancy volume = sum(occ * voxel volume) "
    f"inside the binary consensus (latent prob > 0.5, ref prob if no latent; fallback largest 26-CC of occ > 0.5) "
    f"dilated by {OCC_GATE_DZ} slab in z and {OCC_GATE_INPLANE} voxels in-plane; vol_occ_raw_ml = raw whole-volume "
    "sum (previous definition); occ_sum_in_mask_ml / occ_sum_ring_ml = occupancy inside the consensus / in the "
    "dilation ring. ref_lcc / aux_lcc rows = ref / aux metrics after keeping the largest 26-connected component of the "
    "binary prediction on the scored (native) grid; raw rows unchanged. SSN: vol_ssn_lo90/hi90 are the raw 5-95 % "
    "quantiles of K SSN sample volumes, vol_ssn_relwidth = (hi90 - lo90) / vol_ssn_mean; these raw SSN intervals are "
    "UNCALIBRATED (vol_ssn_covered is diagnostic only); split-conformal calibration is a separate step.")


def ref_volume_errors(vol_pred: Any, vol_ref: Any) -> Tuple[Optional[float], Optional[float]]:
    """``(rve_ref, abs_err_ref_ml)`` = ``((V_pred - V_ref) / V_ref, |V_pred - V_ref|)`` against the reference volume
    ``vol_ref_ml`` (thin / IAC / real-pair reference), not the label of the scored grid. ``(None, None)`` when either
    volume is missing; ``rve_ref`` follows the ``rve`` convention for an empty reference (0 if V_pred = 0, else NaN)."""
    try:
        vp, vr = float(vol_pred), float(vol_ref)
    except (TypeError, ValueError):
        return None, None
    if not (math.isfinite(vp) and math.isfinite(vr)):
        return None, None
    rve = (vp - vr) / vr if vr > 0 else (0.0 if vp == 0 else float("nan"))
    return rve, abs(vp - vr)
# Side-token leakage guard: a non-unknown side is only allowed at test time when the dataset states
# that it comes from the radiology report (sample['meta']['side_source']); otherwise it is reset to unknown.
ALLOWED_SIDE_SOURCES = {"report", "report_text", "text", "clinical_report"}
#: split names accepted by the CLI (``anvs.data.datasets.resolve_split``)
EVAL_SPLITS = ("train", "val", "test", "calib", "pub_train", "pub_calib", "pub_test", "all")
_SPLIT_RE = re.compile(r"^(?P<cohort>.+?)_(?P<split>(?:pub_)?(?:train|val|test|calib|all)\w*)$")


def parse_eval_target(cohort: str, split: Optional[str] = None) -> Tuple[str, str]:
    """``('vsseg_pub_test', None)`` -> ``('vsseg', 'pub_test')``; ``'x:y'`` -> ``('x', 'y')``."""
    if split:
        return cohort, split
    if ":" in cohort:
        c, s = cohort.split(":", 1)
        return c, s
    from .data.eval_cohorts import default_split  # evaluation cohort ids -> their default split
    if default_split(cohort):
        return cohort, default_split(cohort)
    m = _SPLIT_RE.match(cohort)
    if not m:
        raise ValueError(f"cannot infer split from {cohort!r}; pass --split or use '<cohort>:<split>'")
    return m.group("cohort"), m.group("split")


def target_tag(cohort: str, split: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", f"{cohort}_{split}")


# ------------------------------------------------------------------ input modes (--drop / family slots / --legacy-slot)
DROP_CHOICES = ("none", "ref", "aux")
_T1_NAMES = {"t1w_ir", "t1w_gre", "t1c", "t1", "t1c_iac", "t1w"}
_INPUT_MODE = {frozenset({"t1", "t2"}): "both", frozenset({"t1"}): "t1_only", frozenset({"t2"}): "t2_only"}
OOD_NOTE = ("tensor baseline trained without sequence dropout (data.seq_dropout_p = 0): a zeroed channel (--drop, or a "
            "missing series in a single-sequence cohort) occurred in its training only for sessions lacking that "
            "series, so it is out-of-distribution or under-represented for it; compare with single-sequence or "
            "sequence-dropout baselines when available")
#: data.fixed_drop -> the input_mode a single-input specialist was trained and selected on (anvs.train data.fixed_drop)
SPECIALIST_MODE = {"ref": "t2_only", "aux": "t1_only"}
SPECIALIST_OOD_NOTE = ("single-input specialist (data.fixed_drop = {fd}): trained and selected on {keep} input only "
                       "(the other family channel always zeroed); the rows with another input mode {other} are "
                       "out-of-distribution for it. Its own input mode is --drop {fd} on T1-family-ref cohorts")


def seq_family(seq: Any) -> str:
    """``'t1'`` (T1w_IR, T1w_GRE, T1c, T1, T1c_IAC), ``'t2'`` (T2, hrT2, T2_IAC, T2_FLAIR, ...) or ``'other'``."""
    s = str(seq or "").strip().lower()
    if s in _T1_NAMES or s.startswith("t1"):
        return "t1"
    if s.startswith("t2") or s.startswith("hrt2"):
        return "t2"
    return "other"


def input_mode_of(families: Sequence[str]) -> str:
    fs = frozenset(f for f in families if f in ("t1", "t2"))
    return _INPUT_MODE.get(fs, "none" if not fs else "+".join(sorted(fs)))


def drop_suffix(drop: Optional[str], ref_family: str) -> str:
    """File-name suffix of a ``--drop`` evaluation (``''`` for none), named after what remains."""
    if not drop or drop == "none":
        return ""
    other = {"t1": "t2", "t2": "t1"}
    if drop == "ref":
        rem = other.get(ref_family)
    else:
        rem = ref_family if ref_family in other else None
    return f"_{rem}only" if rem else f"_drop{drop}"


def prepare_inputs(s: Dict[str, Any], is_tensor: bool, mode: str, drop: Optional[str] = None,
                   slot_by_family: bool = True) -> Optional[Dict[str, str]]:
    """Apply ``drop`` / family slots to sample ``s`` IN PLACE before the forward pass.

    ``slot_by_family`` (default ``True``; only used for ``dual_resampled`` tensor models): T1-family -> ch0,
    T2-family -> ch1; ``False`` = legacy layout (ref always in ch0).

    Returns ``{'input_mode', 'input_layout'}`` or ``None`` when nothing would be left (``drop='ref'`` without an aux
    series): the caller skips the case. See the module docstring ("Input modes")."""
    import torch

    drop = None if drop in (None, "", "none") else str(drop)
    if drop not in (None, "ref", "aux"):
        raise ValueError(f"drop must be one of {DROP_CHOICES}, got {drop!r}")
    meta = s.setdefault("meta", {})
    ref_seq = str((s.get("ref") or {}).get("seq", ""))
    aux = s.get("aux")
    aux_avail = aux is not None and bool(meta.get("aux_available", True))
    aux_seq = str(aux.get("seq", "")) if aux_avail else ""
    fr, fa = seq_family(ref_seq), (seq_family(aux_seq) if aux_avail else None)
    if not is_tensor:  # list-batch model: the model's own drop path
        if drop == "ref":
            if not aux_avail:
                return None
            meta["drop"] = "ref"
            fams, lay = [fa], f"ref={ref_seq}:dropped,aux={aux_seq}"
        elif drop == "aux" and aux_avail:
            meta["drop"] = "aux"
            fams, lay = [fr], f"ref={ref_seq},aux={aux_seq}:dropped"
        else:
            fams = [fr] + ([fa] if aux_avail else [])
            lay = f"ref={ref_seq},aux={aux_seq if aux_avail else 'none'}"
        return {"input_mode": input_mode_of(fams), "input_layout": lay}
    if str(mode) != "dual_resampled":  # single-channel tensor model
        if drop == "ref":
            raise ValueError("--drop ref is undefined for a single-input tensor model")
        return {"input_mode": input_mode_of([fr]), "input_layout": f"ch0={ref_seq}"}
    img = s.get("image")
    ref_img = s["ref"]["image"]
    if torch.is_tensor(img) and img.ndim == 4 and img.shape[0] >= 2:
        c_ref, c_aux = img[0:1].float(), img[1:2].float()
    else:
        c_ref, c_aux = ref_img[:1].float(), torch.zeros_like(ref_img[:1], dtype=torch.float32)
    names = [ref_seq, aux_seq if aux_avail else "zeros"]
    fams = [fr, fa if aux_avail else None]
    if drop == "ref":
        if not aux_avail:
            return None
        c_ref, names[0], fams[0] = torch.zeros_like(c_ref), "zeros", None
    elif drop == "aux":
        c_aux, names[1], fams[1] = torch.zeros_like(c_aux), "zeros", None
    chans = [c_ref, c_aux]
    if slot_by_family and fr == "t2" and fa != "t2":  # T1-family -> ch0, T2-family -> ch1
        chans, names, fams = chans[::-1], names[::-1], fams[::-1]
    s["image"] = torch.cat(chans, 0)
    s.pop("dual_image", None)
    return {"input_mode": input_mode_of([f for f in fams if f]), "input_layout": f"ch0={names[0]},ch1={names[1]}"}


# ------------------------------------------------------------------ geometry
def _np(x: Any) -> Optional[np.ndarray]:
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def spacing_of(affine: np.ndarray) -> np.ndarray:
    return np.sqrt((np.asarray(affine, float)[:3, :3] ** 2).sum(0))


def resample_prob_to_grid(prob_zyx: np.ndarray, src_from_dst: np.ndarray, dst_shape_ijk: Sequence[int]) -> np.ndarray:
    """Trilinear sample ``prob[Z,H,W]`` at every voxel (i, j, k) of a destination grid.

    ``src_from_dst`` maps destination voxel (i, j, k) to source voxel (x, y, z) (= W, H, Z index). Returns float32
    ``[I,J,K]``; points outside the source volume get 0. Processed one k-slice at a time to bound memory.
    """
    from scipy.ndimage import map_coordinates

    I, J, K = (int(s) for s in dst_shape_ijk)
    M = np.asarray(src_from_dst, dtype=np.float64)
    ii, jj = np.meshgrid(np.arange(I, dtype=np.float64), np.arange(J, dtype=np.float64), indexing="ij")
    out = np.zeros((I, J, K), dtype=np.float32)
    src = np.ascontiguousarray(prob_zyx, dtype=np.float32)
    Z, H, W = src.shape
    for k in range(K):
        x = M[0, 0] * ii + M[0, 1] * jj + M[0, 2] * k + M[0, 3]
        y = M[1, 0] * ii + M[1, 1] * jj + M[1, 2] * k + M[1, 3]
        z = M[2, 0] * ii + M[2, 1] * jj + M[2, 2] * k + M[2, 3]
        inside = (x > -0.5) & (x < W - 0.5) & (y > -0.5) & (y < H - 0.5) & (z > -0.5) & (z < Z - 0.5)
        if not inside.any():
            continue
        coords = np.stack([np.clip(z[inside], 0, Z - 1), np.clip(y[inside], 0, H - 1), np.clip(x[inside], 0, W - 1)])
        sl = out[:, :, k]
        sl[inside] = map_coordinates(src, coords, order=1, mode="nearest")
    return out


def _lookup(sample: Dict[str, Any], part: str, keys: Sequence[str]) -> Any:
    d = sample.get(part) or {}
    meta = sample.get("meta") or {}
    for k in keys:
        if isinstance(d, dict) and d.get(k) is not None:
            return d[k]
        mp_ = meta.get(part) if isinstance(meta.get(part), dict) else {}
        if mp_.get(k) is not None:
            return mp_[k]
        if meta.get(f"{part}_{k}") is not None:
            return meta[f"{part}_{k}"]
    return None


def original_grid(sample: Dict[str, Any], part: str) -> Optional[Dict[str, Any]]:
    """Original grid info ``{'affine', 'shape', 'mask'}`` (mask in NIfTI ijk order) or ``None``."""
    if sample.get(part) is None:
        return None
    try:  # data-layer hook (preferred when present)
        from .data import cache as _cache  # type: ignore

        fn = getattr(_cache, "load_original_mask", None)
        if fn is not None:
            r = fn(sample, part)
            if r is not None:
                m, aff = r
                return {"affine": np.asarray(aff, float), "shape": tuple(np.asarray(m).shape),
                        "mask": np.asarray(m) > 0}
    except Exception:
        pass
    aff = _lookup(sample, part, ("orig_affine", "original_affine"))
    shape = _lookup(sample, part, ("orig_shape", "original_shape"))
    mask = _lookup(sample, part, ("orig_mask", "original_mask"))
    path = _lookup(sample, part, ("mask_path", "label_path", "orig_mask_path"))
    if mask is None and path:
        import nibabel as nib

        img = nib.load(str(path))
        mask = np.asanyarray(img.dataobj) > 0
        if aff is None:
            aff = img.affine
    if mask is None or aff is None:
        return None
    mask = _np(mask) > 0
    if mask.ndim == 4:
        mask = mask[..., 0]
    if str(_lookup(sample, part, ("hygiene",)) or "") == "largest_component" and mask.any():
        from scipy import ndimage as ndi  # same label hygiene as the cache

        lab, n = ndi.label(mask, structure=np.ones((3, 3, 3), bool))
        if n > 1:
            mask = lab == (1 + int(np.argmax(np.bincount(lab.ravel())[1:])))
    return {"affine": np.asarray(_np(aff), float), "shape": tuple(shape) if shape is not None else mask.shape,
            "mask": mask}


# ------------------------------------------------------------------ per-case worker (CPU, process pool)
def _row_base(job: Dict[str, Any], output: str, seq: str) -> Dict[str, Any]:
    return {"run_id": job["run_id"], "exp_id": job["exp_id"], "cohort": job["cohort"], "split": job["split"],
            "case_id": job["case_id"], "patient_id": job.get("patient_id", ""),
            "subject_key": job.get("subject_key", ""), "output": output, "seq": seq,
            "tta": int(job["tta"]), "derived": 0, "side_used": job.get("side_used", 0),
            "input_mode": job.get("input_mode", ""), "input_layout": job.get("input_layout", ""),
            "infer": job.get("infer", "")}


def largest_component(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """``(mask restricted to its largest 26-connected component, number of components)``."""
    from scipy import ndimage as ndi

    m = np.asarray(mask, bool)
    if not m.any():
        return m, 0
    lab, n = ndi.label(m, structure=np.ones((3,) * m.ndim, bool))
    if n <= 1:
        return m, int(n)
    return lab == (1 + int(np.argmax(np.bincount(lab.ravel())[1:]))), int(n)


def _seg_rows(job: Dict[str, Any], output: str, part: str, prob: np.ndarray, src_from_orig: Optional[np.ndarray],
              derived: bool) -> List[Dict[str, Any]]:
    """The raw row of ``output`` and, for ``LCC_OUTPUTS``, its largest-connected-component twin (``[]`` if the case
    cannot be scored)."""
    from . import metrics as M

    info = job["orig"].get(part)
    seq = job["seq"].get(part, "")
    row = _row_base(job, output, seq)
    row["derived"] = int(derived)
    if info is not None and src_from_orig is not None:
        pr = resample_prob_to_grid(prob, src_from_orig, info["shape"]) > 0.5
        gt = info["mask"]
        if gt.shape != pr.shape:
            raise ValueError(f"{job['case_id']} {part}: orig mask {gt.shape} vs grid {pr.shape}")
        sp = spacing_of(info["affine"])
        row["grid"] = "original"
        if job.get("save_dir"):
            import nibabel as nib

            os.makedirs(job["save_dir"], exist_ok=True)
            nib.save(nib.Nifti1Image(pr.astype(np.uint8), info["affine"]),
                     os.path.join(job["save_dir"], f"{job['case_id']}_{output}.nii.gz"))
    else:
        cm = job["cached_mask"].get(part)
        if cm is None or derived:
            return []
        pr, gt = prob > 0.5, cm > 0
        s = job["cached_spacing"][part]
        sp = np.array([s[2], s[1], s[0]])
        row["grid"] = "cached"
    row.update(M.compute_all(pr, gt, sp, empty_distance=job["empty_distance"]))
    rows = [row]
    if output in LCC_OUTPUTS and job.get("lcc", True):
        pl, ncomp = largest_component(pr)
        lr = dict(row, output=LCC_OUTPUTS[output])
        if ncomp > 1:
            lr.update(M.compute_all(pl, gt, sp, empty_distance=job["empty_distance"]))
        rows.append(lr)
    return rows


def _seg_row(job: Dict[str, Any], output: str, part: str, prob: np.ndarray, src_from_orig: Optional[np.ndarray],
             derived: bool) -> Optional[Dict[str, Any]]:
    """Raw row only (backward-compatible helper)."""
    rs = _seg_rows(dict(job, lcc=False), output, part, prob, src_from_orig, derived)
    return rs[0] if rs else None


def _gate_structure(dz: int = OCC_GATE_DZ, r: int = OCC_GATE_INPLANE) -> np.ndarray:
    """Cylinder ``[2dz+1, 2r+1, 2r+1]``: ±dz slabs along z (axis 0) × an in-plane disk of radius r voxels."""
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = (yy ** 2 + xx ** 2) <= r * r + 1e-9
    return np.repeat(disk[None], 2 * dz + 1, axis=0)


def occupancy_gate(occ: np.ndarray, consensus_prob: Optional[np.ndarray], src: str = "latent"
                   ) -> Dict[str, Any]:
    """Gated occupancy sums on the cached ref grid ``[Z,H,W]`` (voxel units; multiply by the voxel volume).

    Returns ``{'gated', 'raw', 'in_mask', 'ring', 'src'}``: the binary consensus ``C = consensus_prob > 0.5`` (or, if
    empty / absent, the largest 26-connected component of ``occ > 0.5``), the gate ``G`` = ``C`` dilated by
    ``OCC_GATE_DZ`` slabs in z and ``OCC_GATE_INPLANE`` voxels in-plane, and ``Σ occ`` over the whole volume, ``G``,
    ``C`` and ``G minus C``."""
    from scipy import ndimage as ndi

    o = np.asarray(occ, np.float64)
    C = None
    if consensus_prob is not None:
        c = np.asarray(consensus_prob) > 0.5
        if c.shape == o.shape and c.any():
            C = c
    if C is None:
        C, n = largest_component(o > 0.5)
        src = "occ_cc" if n > 0 else "empty"
    if C.any():
        G = ndi.binary_dilation(C, structure=_gate_structure())
    else:
        G = C
    in_mask = float(o[C].sum())
    gated = float(o[G].sum())
    return {"gated": gated, "raw": float(o.sum()), "in_mask": in_mask, "ring": gated - in_mask, "src": src}


def case_rows(job: Dict[str, Any]) -> List[Dict[str, Any]]:
    """All CSV rows of one case (runs in a worker process; numpy only)."""
    rows: List[Dict[str, Any]] = []
    probs, A = job["probs"], job["cached_affine"]
    orig = job["orig"]

    def s_from_o(part: str, src_part: str) -> Optional[np.ndarray]:
        if orig.get(part) is None:
            return None
        o2w = orig[part]["affine"]
        m = np.linalg.inv(A[part]) @ o2w  # orig voxel -> this part's cached voxel
        if src_part == part:
            return m
        return job["aux_to_ref"] @ m  # aux cached voxel -> ref cached voxel

    if probs.get("ref") is not None:
        rs = _seg_rows(job, "ref", "ref", probs["ref"], s_from_o("ref", "ref"), False)
        if rs:
            r = rs[0]
            if job.get("ssn_vols") is not None:
                v = np.asarray(job["ssn_vols"], float)
                lo, hi = float(np.percentile(v, 5)), float(np.percentile(v, 95))
                mu = float(v.mean())
                r.update(vol_ssn_mean=mu, vol_ssn_lo90=lo, vol_ssn_hi90=hi,
                         vol_ssn_logsd=float(np.std(np.log(v + SSN_LOG_EPS_ML), ddof=1)) if v.size > 1 else float("nan"),
                         vol_ssn_covered=float(lo <= r["vol_gt_ml"] <= hi),
                         vol_ssn_relwidth=(hi - lo) / mu if mu > 0 else float("nan"))
            rows.extend(rs)
    if "aux" in A:
        if probs.get("aux") is not None:
            rs = _seg_rows(job, "aux", "aux", probs["aux"], s_from_o("aux", "aux"), False)
        elif probs.get("ref") is not None and job.get("aux_to_ref") is not None:
            rs = _seg_rows(job, "aux", "aux", probs["ref"], s_from_o("aux", "ref"), True)
        else:
            rs = []
        rows.extend(rs)
    if probs.get("latent") is not None:
        rows.extend(_seg_rows(job, "latent", "ref", probs["latent"], s_from_o("ref", "ref"), False))
    ev = job.get("evid")
    if ev is not None:  # evidential rows (scored like ref)
        for name in EVID_OUTPUTS:
            if ev["probs"].get(name) is not None:
                rows.extend(_seg_rows(job, name, "ref", ev["probs"][name], s_from_o("ref", "ref"), False))
    if probs.get("occ") is not None:
        vox = float(np.prod(job["cached_spacing"]["ref"]))
        cons, csrc = (probs["latent"], "latent") if probs.get("latent") is not None else (probs.get("ref"), "ref")
        gate = occupancy_gate(probs["occ"], cons, csrc)
        vp = gate["gated"] * vox / 1000.0
        v_raw = gate["raw"] * vox / 1000.0
        if orig.get("ref") is not None:
            vg = float(orig["ref"]["mask"].sum()) * float(np.prod(spacing_of(orig["ref"]["affine"]))) / 1000.0
            grid = "original"
        elif job["cached_mask"].get("ref") is not None:
            vg = float((job["cached_mask"]["ref"] > 0).sum()) * vox / 1000.0
            grid = "cached"
        else:
            vg = None
            grid = "cached"
        if vg is not None:
            r = _row_base(job, "occ", job["seq"].get("ref", ""))
            r.update(grid=grid, vol_pred_ml=vp, vol_gt_ml=vg, abs_vol_err_ml=abs(vp - vg),
                     rve=(vp - vg) / vg if vg > 0 else (0.0 if vp == 0 else float("nan")),
                     gt_empty=float(vg == 0), pred_empty=float(vp == 0), vol_occ_raw_ml=v_raw,
                     rve_occ_raw=(v_raw - vg) / vg if vg > 0 else (0.0 if v_raw == 0 else float("nan")),
                     occ_sum_in_mask_ml=gate["in_mask"] * vox / 1000.0,
                     occ_sum_ring_ml=gate["ring"] * vox / 1000.0, occ_gate_src=gate["src"])
            rows.append(r)
    if ev is not None:
        for r in rows:
            if r["output"] == "ref" or r["output"] in EVID_OUTPUTS:
                r.update(ev["scalars"])
    for r in rows:  # reference volume of the ref series (label-series volume / exact thin volume)
        r["vol_ref_ml"] = job.get("vol_ref_ml") if r["output"] in ("ref", "ref_lcc", "latent", "occ") + EVID_OUTPUTS \
            else None
        r["rve_ref"], r["abs_err_ref_ml"] = ref_volume_errors(r.get("vol_pred_ml"), r["vol_ref_ml"])
    return rows


# ------------------------------------------------------------------ SSN
def ssn_volumes(model: Any, out: Dict[str, Any], k: int, ref_shape: Sequence[int], voxel_ml: float
                ) -> Optional[np.ndarray]:
    """Binary volumes (mL, cached ref grid) of K SSN samples of the first batch element, or ``None``."""
    import torch

    ssn = out.get("ssn")
    if ssn is None:
        return None
    Z, H, W = (int(s) for s in ref_shape[-3:])
    samples = None
    if hasattr(model, "ssn_sample"):
        samples = model.ssn_sample(out, k)
    elif isinstance(ssn, dict) and ssn.get("samples") is not None:
        samples = ssn["samples"]
    elif isinstance(ssn, dict) and all(ssn.get(x) is not None for x in ("mean", "cov_factor", "cov_diag")):
        d = torch.distributions.LowRankMultivariateNormal(ssn["mean"][:1].float(), ssn["cov_factor"][:1].float(),
                                                          ssn["cov_diag"][:1].float())
        flat = d.sample((k,))  # [K,1,N]
        shp = out["ref_logits"].shape[-3:]
        samples = flat.reshape(k, 1, 1, *shp)
    if samples is None:
        return None
    samples = samples[:, :1] if samples.ndim == 6 else samples[:, None]
    s = samples[:, 0, 0, :Z, :H, :W]
    return ((s > 0).flatten(1).sum(1).float().cpu().numpy() * voxel_ml).astype(np.float64)


# ------------------------------------------------------------------ summary
def bootstrap_ci(x: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 2026,
                 clusters: Optional[Sequence[Any]] = None) -> Tuple[float, float]:
    """Percentile bootstrap CI of the mean. With ``clusters`` (e.g. patient ids; same length as ``x``) whole clusters
    are resampled (patient-clustered bootstrap for longitudinal cohorts). Non-finite values are dropped."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    cl = None if clusters is None else np.asarray(list(clusters), dtype=object)[ok]
    x = x[ok]
    if x.size == 0:
        return float("nan"), float("nan")
    if x.size == 1:
        return float(x[0]), float(x[0])
    rng = np.random.default_rng(seed)
    if cl is not None and len(set(cl.tolist())) < x.size:
        uniq = sorted(set(cl.tolist()), key=str)
        groups = [x[cl == u] for u in uniq]
        sums = np.array([g.sum() for g in groups])
        cnts = np.array([g.size for g in groups])
        idx = rng.integers(0, len(groups), size=(n_boot, len(groups)))
        means = sums[idx].sum(1) / cnts[idx].sum(1)
    else:
        means = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(1)
    return float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def _clusters(rows: Sequence[Dict[str, Any]]) -> Optional[List[Any]]:
    pids = [r.get("patient_id") or "" for r in rows]
    return pids if all(pids) and len(set(pids)) < len(pids) else None


def describe(x: Sequence[Any], clusters: Optional[Sequence[Any]] = None) -> Dict[str, Any]:
    vals = [np.nan if v is None or v == "" else float(v) for v in x]
    a = np.asarray(vals, float)
    fin = np.isfinite(a)
    if not fin.any():
        return {"n": 0, "median": None, "q1": None, "q3": None, "mean": None, "sd": None, "ci_low": None,
                "ci_high": None}
    lo, hi = bootstrap_ci(a, clusters=clusters)
    b = a[fin]
    return {"n": int(b.size), "median": float(np.median(b)), "q1": float(np.percentile(b, 25)),
            "q3": float(np.percentile(b, 75)), "mean": float(b.mean()),
            "sd": float(b.std(ddof=1)) if b.size > 1 else 0.0, "ci_low": lo, "ci_high": hi,
            "ci_method": "patient-clustered bootstrap" if clusters is not None else "case bootstrap"}


def summarize(rows: List[Dict[str, Any]], meta: Dict[str, Any]) -> Dict[str, Any]:
    outs: Dict[str, Any] = {}
    for o in sorted({r["output"] for r in rows}):
        rs = [r for r in rows if r["output"] == o]
        cl = _clusters(rs)
        outs[o] = {"n_cases": len(rs), "grid": sorted({r.get("grid", "") for r in rs}),
                   "metrics": {m: describe([r.get(m) for r in rs], cl) for m in SUMMARY_METRICS
                               if any(r.get(m) is not None for r in rs)}}
    return dict(meta, outputs=outs)


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    cols = CSV_COLUMNS + [c for c in EVID_CSV_COLUMNS if any(c in r for r in rows)]  # evidential columns only when present
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None or (isinstance(r.get(k), float) and not math.isfinite(r[k]))
                            else r.get(k)) for k in cols})
    os.replace(tmp, path)


# ------------------------------------------------------------------ main
def _side_guard(s: Dict[str, Any]) -> int:
    """Reset a non-report side token to unknown (leakage guard); returns the side actually used."""
    side = int(s.get("side") or 0)
    src = str((s.get("meta") or {}).get("side_source", "")).lower()
    if side != 0 and src not in ALLOWED_SIDE_SOURCES:
        s["side"] = 0
        return 0
    return side


# ------------------------------------------------------------------ z-chunked inference (list-batch models, --z-chunk)
def _zshift(n: int) -> np.ndarray:
    """Voxel translation by ``n`` slices along z (x, y, z, 1 order)."""
    t = np.eye(4)
    t[2, 3] = float(n)
    return t


def _slice_seq(d: Dict[str, Any], z0: int, z1: int) -> Dict[str, Any]:
    """SeqDict restricted to slices ``[z0, z1)`` (image/mask/occ ``[1,Z,H,W]``, ``z_mm``, affine origin shifted)."""
    out = dict(d)
    for k in ("image", "mask", "occ"):
        if d.get(k) is not None:
            out[k] = d[k][..., z0:z1, :, :]
    if d.get("z_mm") is not None:
        out["z_mm"] = d["z_mm"][z0:z1]
    if d.get("affine") is not None:
        A = _np(d["affine"]).astype(np.float64)
        A2 = A @ _zshift(z0)
        out["affine"] = A2 if not hasattr(d["affine"], "detach") else \
            __import__("torch").as_tensor(A2, dtype=d["affine"].dtype)
    return out


def _ramp(n: int, width: float, lo_edge: bool, hi_edge: bool) -> np.ndarray:
    """Blending weights along a chunk: linear ramps of ``width`` slices at internal chunk borders, 1 at true volume
    borders (``lo_edge`` / ``hi_edge``); never 0."""
    i = np.arange(n, dtype=np.float64)
    w = np.ones(n)
    width = max(1.0, float(width))
    if not lo_edge:
        w = np.minimum(w, (i + 1) / (width + 1))
    if not hi_edge:
        w = np.minimum(w, (n - i) / (width + 1))
    return np.maximum(w, 1e-3)


def zchunk_starts(Z: int, chunk: int, overlap: int) -> List[int]:
    if Z <= chunk:
        return [0]
    step = max(1, chunk - overlap)
    st = list(range(0, Z - chunk + 1, step))
    if st[-1] != Z - chunk:
        st.append(Z - chunk)
    return st


def predict_case_zchunk(model: Any, s: Dict[str, Any], cfg: Dict[str, Any], dev: Any, chunk: int, overlap: int,
                        tta: bool = False) -> Tuple[Dict[str, Any], Dict[str, Any], int]:
    """``predict_case`` on overlapping ref z-slabs of ``chunk`` slices (list-batch models whose whole thin volume does
    not fit the GPU budget). Each slab sample keeps its own geometry: ref slices ``[z0, z0+chunk)`` (affine origin
    shifted), the aux slices whose in-plane footprint maps (``aux_to_ref``) into the slab +- ``overlap`` ref slices,
    and ``aux_to_ref' = T(-z0) aux_to_ref T(a0)``. Probabilities are blended with linear ramps over the overlaps on
    the ref grid (ref / latent / occ) and on the aux grid (aux). Returns ``(probs, out_without_ssn, n_chunks)``; SSN
    samples are not produced (``out['ssn'] = None``). Volumes with ``Z <= chunk`` use ``predict_case`` unchanged."""
    from .train import predict_case

    ref = s["ref"]
    Z, H, W = (int(v) for v in ref["image"].shape[-3:])
    if Z <= chunk:
        p, o = predict_case(model, s, cfg, dev, tta=tta)
        return p, o, 1
    aux = s.get("aux")
    M = None if (aux is None or s.get("aux_to_ref") is None) else _np(s["aux_to_ref"]).astype(np.float64)
    if aux is not None:
        Za, Ha, Wa = (int(v) for v in aux["image"].shape[-3:])
        if M is not None:  # ref z of the in-plane footprint (corners + centre) of every aux slice
            xs = np.array([0, Wa - 1, 0, Wa - 1, (Wa - 1) / 2])
            ys = np.array([0, 0, Ha - 1, Ha - 1, (Ha - 1) / 2])
            zr = np.stack([(M[2, 0] * xs + M[2, 1] * ys + M[2, 2] * k + M[2, 3]) for k in range(Za)])  # [Za,5]
            zr_lo, zr_hi = zr.min(1), zr.max(1)
    acc: Dict[str, Optional[np.ndarray]] = {"ref": None, "latent": None, "occ": None, "aux": None}
    wsum = np.zeros(Z)
    wsum_a = None if aux is None else np.zeros(Za)
    starts = zchunk_starts(Z, chunk, overlap)
    out0: Dict[str, Any] = {}
    for z0 in starts:
        z1 = z0 + chunk
        sub = {k: v for k, v in s.items() if k not in ("ref", "aux", "aux_to_ref", "image", "aux_on_ref")}
        sub["meta"] = dict(s.get("meta") or {})
        sub["ref"] = _slice_seq(ref, z0, z1)
        sub["image"], sub["aux_on_ref"], sub["aux"], sub["aux_to_ref"] = None, None, None, None
        a0 = a1 = None
        if aux is not None and M is not None:
            ok = np.flatnonzero((zr_hi >= z0 - 0.5 - overlap) & (zr_lo <= z1 - 0.5 + overlap))
            if ok.size:
                a0, a1 = int(ok.min()), int(ok.max()) + 1
                sub["aux"] = _slice_seq(aux, a0, a1)
                M2 = _zshift(-z0) @ M @ _zshift(a0)
                t = s["aux_to_ref"]
                sub["aux_to_ref"] = t.new_tensor(M2) if hasattr(t, "new_tensor") else M2
        if sub["aux"] is None:
            sub["meta"]["aux_available"] = False
        p, o = predict_case(model, sub, cfg, dev, tta=tta)
        if not out0:
            out0 = {k: v for k, v in o.items() if k != "ssn"}
        w = _ramp(chunk, overlap, z0 == 0, z1 == Z)
        for k in ("ref", "latent", "occ"):
            if p.get(k) is not None:
                if acc[k] is None:
                    acc[k] = np.zeros((Z, H, W), np.float32)
                acc[k][z0:z1] += p[k] * w[:, None, None].astype(np.float32)
        wsum[z0:z1] += w
        if a0 is not None and p.get("aux") is not None:
            n_a = a1 - a0
            wa = _ramp(n_a, overlap * n_a / chunk, a0 == 0, a1 == Za)
            if acc["aux"] is None:
                acc["aux"] = np.zeros((Za, Ha, Wa), np.float32)
            acc["aux"][a0:a1] += p["aux"] * wa[:, None, None].astype(np.float32)
            wsum_a[a0:a1] += wa
    probs: Dict[str, Any] = {}
    for k in ("ref", "latent", "occ"):
        probs[k] = None if acc[k] is None else (acc[k] / np.maximum(wsum, 1e-6)[:, None, None]).astype(np.float32)
    if acc["aux"] is not None:
        cov = wsum_a > 0  # aux slices never covered by a slab keep probability 0
        a = np.zeros_like(acc["aux"])
        a[cov] = acc["aux"][cov] / wsum_a[cov][:, None, None]
        probs["aux"] = a
    else:
        probs["aux"] = None
    out0["ssn"] = None
    return probs, out0, len(starts)


# ------------------------------------------------------------------ list-batch flip TTA + side modes
#: ``--side`` choices: ``unknown`` = the leakage guard above (DEFAULT, unchanged behaviour: non-report tokens reset to
#: 0); ``oracle`` = side token from the GT mask laterality (``meta.laterality_mask``; GT-DERIVED, an ORACLE condition);
#: ``report`` = side token from the report text only (``meta.laterality_text``, whatever ``data.side_prompt`` says);
#: ``none`` = every token forced to 0 (truly side-unknown; NOTE the default keeps report-sourced tokens, which
#: samples carry when ``data.side_prompt`` is on and the cohort provides report laterality).
SIDE_MODES = ("unknown", "oracle", "report", "none")
#: aux->ref registration policies of ``anvs.data.datasets.VSDataset`` (``--aux-to-ref-policy``)
A2R_POLICIES = ("auto", "labelqc", "labelfree", "rigid", "affine_only")


def apply_side_mode(s: Dict[str, Any], side_mode: str) -> Tuple[int, int]:
    """Set ``s['side']`` for ``side_mode`` IN PLACE; returns ``(side_in, side_used)``. ``unknown`` = :func:`_side_guard`
    (the default path, byte-identical)."""
    from .data.common import laterality_to_side

    side_in = int(s.get("side") or 0)
    if side_mode in (None, "", "unknown"):
        return side_in, _side_guard(s)
    meta = s.setdefault("meta", {})
    if side_mode == "oracle":
        side = laterality_to_side(meta.get("laterality_mask", ""))
        meta["side_source"] = "oracle_mask" if side else "none"
    elif side_mode == "report":
        side = laterality_to_side(meta.get("laterality_text", ""))
        meta["side_source"] = "report" if side else "none"
    elif side_mode == "none":
        side = 0
        meta["side_source"] = "none"
    else:
        raise ValueError(f"side_mode must be one of {SIDE_MODES}, got {side_mode!r}")
    s["side"] = int(side)
    return side_in, int(side)


def _flip_matrix(axis: int, n: int) -> np.ndarray:
    """Voxel index reversal along ``axis`` (0 = x = W, 1 = y = H; xyz order) of a grid with ``n`` voxels on it."""
    f = np.eye(4)
    f[axis, axis] = -1.0
    f[axis, 3] = float(n - 1)
    return f


def _lr_axis(A: np.ndarray) -> int:
    """Voxel axis (xyz) whose DIRECTION (unit column of the affine, spacing removed) has the largest world-x
    (patient L-R) component."""
    A = np.asarray(A, float)[:3, :3]
    d = A / np.maximum(np.linalg.norm(A, axis=0, keepdims=True), 1e-12)
    return int(np.abs(d[0]).argmax())


def lr_flip_axes(s: Dict[str, Any]) -> Optional[Tuple[int, Optional[int]]]:
    """``(ref_axis, aux_axis)`` (xyz voxel axes, 0 = W, 1 = H) of the in-plane left-right flip of a list-batch sample:
    for each grid, the voxel axis whose direction cosine has the largest world-x (patient L-R) component (the aux
    affine is taken as ``ref_affine @ aux_to_ref`` so that it matches the voxel map the model uses; ``None`` without
    aux). ``None`` when the L-R axis of either grid is its slice axis (no in-plane L-R flip exists) or the affine is
    missing."""
    ref = s.get("ref") or {}
    A = _np(ref.get("affine"))
    if A is None:
        return None
    A = np.asarray(A, float)
    ax = _lr_axis(A)
    if ax > 1:
        return None
    if s.get("aux") is None:
        return ax, None
    T = _np(s.get("aux_to_ref"))
    if T is not None:
        Aa = A @ np.asarray(T, float)
    else:
        Aa = _np((s.get("aux") or {}).get("affine"))
        if Aa is None:
            return None
    axa = _lr_axis(np.asarray(Aa, float))
    if axa > 1:
        return None
    return ax, axa


def side_token_axis(s: Dict[str, Any]) -> Optional[int]:
    """Voxel axis the image-frame side token of a list-batch model refers to (``TandemNet._side_token``:
    argmax |affine[0, :3]| of
    the UNNORMALISED ref affine, i.e. spacing-weighted; can differ from :func:`_lr_axis` for thick oblique slices)."""
    A = _np((s.get("ref") or {}).get("affine"))
    if A is None:
        return None
    return int(np.abs(np.asarray(A, float)[0, :3]).argmax())


def flip_sample_lr(s: Dict[str, Any], axes: Optional[Tuple[int, Optional[int]]] = None,
                   swap_side: Optional[bool] = None) -> Optional[Dict[str, Any]]:
    """Left-right mirrored COPY of a list-batch sample (``index_order = xyz``), same convention as the training
    flip augmentation (``anvs.data.datasets`` spatial aug): image / mask / occ of ref and aux reversed along their L-R
    voxel axis (:func:`lr_flip_axes`; exact index reversal, no resampling), ``aux_to_ref' = F_ref @ aux_to_ref @ F_aux``
    (so the WSA voxel map stays consistent with the flipped voxels), affines and ``z_mm`` unchanged (world-mirror, as in
    training), side 1 <-> 2 (so the image-frame token ``1 + 2*ax + high`` of the model points at the mirrored image
    half, and a patient-frame token is mirrored as in training). ``swap_side`` = ``None`` (image-frame rule): swap
    only when the model's token axis (:func:`side_token_axis`) is the flipped axis -- otherwise the token half is
    unaffected by the flip and the side is kept; ``True`` / ``False`` force it (patient-frame models: ``True``).
    Ref-grid tensors ``image`` / ``aux_on_ref`` (if present) are reversed with the ref. Returns ``None`` when no
    in-plane L-R flip exists (see :func:`lr_flip_axes`)."""
    import torch

    axes = lr_flip_axes(s) if axes is None else axes
    if axes is None:
        return None
    ax_r, ax_a = axes
    dim_r, dim_a = -1 - ax_r, (None if ax_a is None else -1 - ax_a)

    def flip_seq(d: Optional[Dict[str, Any]], dim: Optional[int]) -> Optional[Dict[str, Any]]:
        if d is None:
            return None
        o = dict(d)
        for k in ("image", "mask", "occ"):
            if torch.is_tensor(d.get(k)):
                o[k] = torch.flip(d[k], dims=[dim])
            elif d.get(k) is not None:
                o[k] = np.flip(np.asarray(d[k]), axis=dim).copy()
        return o

    f = dict(s)
    f["meta"] = dict(s.get("meta") or {})
    f["ref"] = flip_seq(s["ref"], dim_r)
    for k in ("image", "aux_on_ref"):
        v = s.get(k)
        if torch.is_tensor(v):
            f[k] = torch.flip(v, dims=[dim_r])
        elif isinstance(v, dict):
            f[k] = flip_seq(v, dim_r)
    Z, H, W = (int(v) for v in s["ref"]["image"].shape[-3:])
    F_r = _flip_matrix(ax_r, (W, H)[ax_r])
    if s.get("aux") is not None and ax_a is not None:
        f["aux"] = flip_seq(s["aux"], dim_a)
        Za, Ha, Wa = (int(v) for v in s["aux"]["image"].shape[-3:])
        F_a = _flip_matrix(ax_a, (Wa, Ha)[ax_a])
        t = s.get("aux_to_ref")
        if t is None:
            T = np.linalg.inv(_np(s["ref"]["affine"]).astype(np.float64)) @ _np(s["aux"]["affine"]).astype(np.float64)
        else:
            T = _np(t).astype(np.float64)
        T2 = F_r @ T @ F_a
        f["aux_to_ref"] = t.new_tensor(T2) if hasattr(t, "new_tensor") else T2
    side = int(s.get("side") or 0)
    if swap_side is None:
        swap_side = side_token_axis(s) == ax_r
    f["side"] = {1: 2, 2: 1}.get(side, side) if swap_side else side
    f["meta"]["tta_lr_flip"] = {"ref_axis": ax_r, "aux_axis": ax_a, "side_swapped": bool(swap_side)}
    return f


def _unflip(p: Optional[np.ndarray], ax: Optional[int]) -> Optional[np.ndarray]:
    """Undo the voxel flip of a ``[Z,H,W]`` probability map (xyz axis 0 -> numpy axis 2, axis 1 -> numpy axis 1)."""
    if p is None or ax is None:
        return p
    return np.ascontiguousarray(np.flip(p, axis=2 - ax))


def predict_case_lr_tta(model: Any, s: Dict[str, Any], cfg: Dict[str, Any], dev: Any, predict_fn: Any = None
                        ) -> Tuple[Dict[str, Any], Dict[str, Any], int]:
    """Flip TTA for list-batch models: mean of the probabilities of the raw pass and of the left-right
    mirrored pass (:func:`flip_sample_lr`, mapped back), per output (ref / latent / occ on the ref grid, aux on the aux
    grid). ``out`` is the raw pass (SSN etc. untouched). Returns ``(probs, out, n_passes)``; ``n_passes = 1`` (raw
    only) when the sample has no in-plane L-R axis. ``predict_fn`` defaults to ``anvs.train.predict_case``."""
    if predict_fn is None:
        from .train import predict_case as predict_fn  # type: ignore[no-redef]
    p0, out0 = predict_fn(model, s, cfg, dev, tta=False)
    axes = lr_flip_axes(s)
    frame = str(getattr(getattr(model, "cfg", None), "side_frame", "image"))
    fs = flip_sample_lr(s, axes, swap_side=True if frame == "patient" else None) if axes is not None else None
    if fs is None:
        return p0, out0, 1
    p1, _ = predict_fn(model, fs, cfg, dev, tta=False)
    ax_r, ax_a = axes
    probs: Dict[str, Any] = {}
    for k, v in p0.items():
        w = p1.get(k)
        if v is None or w is None:
            probs[k] = v
            continue
        w = _unflip(w, ax_a if k == "aux" else ax_r)
        probs[k] = ((np.asarray(v, np.float32) + np.asarray(w, np.float32)) / 2.0).astype(np.float32)
    return probs, out0, 2


def _subject_key(data_cohort: str, patient_id: str) -> str:
    """Person identity of a sample (``anvs.data.splits.subject_key_of``); '' when it cannot be resolved."""
    try:
        from .data.splits import subject_key_of
        return subject_key_of(str(data_cohort), patient_id)
    except (KeyError, ImportError, OSError):
        return ""


def _make_job(s: Dict[str, Any], probs: Dict[str, Any], ssn_v: Optional[np.ndarray], run_id: str, exp_id: Any,
              cohort: str, split: str, tta: bool, empty_distance: str, save_dir: Optional[str], side_used: int
              ) -> Dict[str, Any]:
    parts = ["ref"] + (["aux"] if s.get("aux") is not None else [])
    a2r = s.get("aux_to_ref")
    meta = s.get("meta") or {}
    return {"run_id": run_id, "exp_id": exp_id, "cohort": cohort, "split": split, "case_id": s["case_id"],
            "patient_id": str(meta.get("patient_id") or ""),
            "subject_key": _subject_key(s.get("cohort") or cohort, str(meta.get("patient_id") or "")),
            "side_used": side_used, "tta": tta, "probs": probs,
            "vol_ref_ml": meta.get("ref_volume_ml"),  # reference volume
            "ssn_vols": ssn_v, "cached_affine": {p: _np(s[p]["affine"]).astype(float) for p in parts},
            "cached_spacing": {p: [float(v) for v in s[p]["spacing"]] for p in parts},
            "cached_mask": {p: (None if s[p].get("mask") is None else _np(s[p]["mask"])[0]) for p in parts},
            "seq": {p: str(s[p].get("seq", "")) for p in parts},
            "aux_to_ref": None if a2r is None else _np(a2r).astype(float),
            "orig": {p: original_grid(s, p) for p in parts}, "empty_distance": empty_distance, "save_dir": save_dir}


def evaluate(run_dir: Optional[Path], cohort: str, split: str, tta: Optional[bool] = None, ckpt: str = "best",
             save_pred: bool = False, workers: int = 8, max_cases: Optional[int] = None,
             device: Optional[str] = None, oracle: bool = False, out_dir: Optional[Path] = None,
             drop: Optional[str] = None, slot_by_family: bool = True, z_chunk: Optional[int] = None,
             z_overlap: int = 8, oom: str = "raise", case_ids: Optional[Sequence[str]] = None,
             public_split: Optional[str] = None, side_mode: str = "unknown",
             aux_to_ref_policy: Optional[str] = None, ssn_seed: Optional[int] = None) -> Tuple[Path, Path]:
    """Evaluate ``run_dir`` (ckpt_best) on ``cohort``/``split``; see the module docstring.

    ``drop`` (``none``/``ref``/``aux``) and ``slot_by_family`` (default ``True`` = family slots for dual tensor
    models; ``False`` = legacy layout, ``_legacyslot`` output suffix): see "Input modes" in the module docstring.
    ``z_chunk`` (list-batch models only): ref volumes with more slices are predicted in overlapping z-slabs
    (:func:`predict_case_zchunk`, ``z_overlap`` slices of overlap; no SSN for those cases).
    ``oom`` (GPU out of memory in a case's forward): ``raise`` (default); ``cpu`` = predict that case on the CPU
    (same full-volume computation, fp32, no autocast, no SSN; ``infer = cpu``); ``skip`` = write no rows for it and
    list it in the summary (``oom_skipped``) and in ``<tag>_oom_skipped.txt`` (evaluate those later with
    ``--device cpu --case-ids <file>`` and merge). ``case_ids``: restrict the dataset to these case ids
    (``data.case_ids``). The CSV column ``infer`` = ``gpu`` | ``cpu`` | ``gpu_zchunk<n>``. ``public_split``: public
    split file stem for public cohorts (``data.public_split``; None = the run config's choice / the default).
    ``side_mode`` (:data:`SIDE_MODES`, default ``unknown`` = unchanged behaviour): ``oracle`` = GT-mask laterality
    as the side token (ORACLE), ``report`` = report-text laterality only (:func:`apply_side_mode`); recorded in the
    summary as ``side_mode``. ``tta`` on a list-batch model = left-right flip TTA
    (:func:`predict_case_lr_tta`, 2 passes; summary ``tta_list_lr_flip``); tensor models keep the 4-pass in-plane
    flip TTA of ``anvs.train.predict_case``. List TTA is not applied in the ``z_chunk`` path.
    ``aux_to_ref_policy``: None = the config's choice (default ``auto``); else forwarded as ``data.aux_to_ref_policy``
    (see "Registration policy" in the module docstring; non-``auto`` values add a ``_a2r<policy>`` tag suffix).
    ``ssn_seed``: None (default) = the SSN samples are drawn unseeded;
    an int seeds the torch RNG right before each case's SSN sampling with ``ssn_seed + crc32(case_id)``, so the
    ``vol_ssn_*`` columns are reproducible run to run and independent of the case order (recorded in the summary).

    ``oracle=True`` needs no run: the cached labels themselves are the "prediction", which measures the resampling
    ceiling (GT -> 0.7 mm cache -> native grid) and writes to ``results/resampling_ceiling/``.
    """
    import torch

    from .runlog import atomic_write_json, now_iso
    from .train import PROJECT_ROOT, build_dataset, load_config, load_model_from_run, predict_case

    torch.set_num_threads(int(os.environ.get("ANVS_EVAL_THREADS", "4")))
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if oracle:
        model, state = None, {}
        cfg = load_config(PROJECT_ROOT / "configs" / "base.yaml") if run_dir is None else \
            load_model_from_run(run_dir, ckpt, torch.device("cpu"))[1]
        cfg["exp_id"] = "oracle_resampling_ceiling"
        run_id = "oracle"
        eval_dir = Path(out_dir) if out_dir else PROJECT_ROOT / "results" / "resampling_ceiling"
    else:
        assert run_dir is not None, "run_dir required unless oracle=True"
        model, cfg, state = load_model_from_run(run_dir, ckpt, dev)
        run_id = Path(run_dir).name
        eval_dir = Path(out_dir) if out_dir else Path(run_dir) / "eval"
    ecfg = cfg.get("eval") or {}
    tta = bool(ecfg.get("tta", False)) if tta is None else bool(tta)
    dcfg = dict(cfg.get("data") or {})
    if not dcfg.get("fake"):
        dcfg["cohorts"] = [cohort]
    if case_ids:
        dcfg["case_ids"] = [str(c) for c in case_ids]
    if public_split:
        dcfg["public_split"] = str(public_split)
    dcfg["labelled_ref"] = False  # training-only option: evaluation populations never swap ref/aux roles
    a2r_explicit = None if aux_to_ref_policy in (None, "") else str(aux_to_ref_policy)
    if a2r_explicit is not None:
        if a2r_explicit not in A2R_POLICIES:
            raise ValueError(f"aux_to_ref_policy must be one of {A2R_POLICIES}, got {a2r_explicit!r}")
        dcfg["aux_to_ref_policy"] = a2r_explicit
    ds = build_dataset(dict(cfg, data=dcfg), split, train=False)
    n = len(ds) if max_cases is None else min(len(ds), max_cases)
    eval_dir.mkdir(parents=True, exist_ok=True)
    drop = None if drop in (None, "", "none") else str(drop)
    is_tensor = bool(getattr(model, "expects_tensor", False)) if model is not None else False
    in_mode_cfg = str(dcfg.get("mode", "t1"))
    dual_tensor = is_tensor and in_mode_cfg == "dual_resampled"
    seq_dropout_trained = float(dcfg.get("seq_dropout_p") or 0.0) > 0.0  # zeroed channels seen in training
    fixed_drop = str(dcfg.get("fixed_drop") or "").strip().lower()  # single-input specialists (anvs.train data.fixed_drop)
    fixed_drop = fixed_drop if (dual_tensor and fixed_drop in SPECIALIST_MODE) else None
    if oracle and drop:
        raise ValueError("--drop is meaningless with --oracle")
    side_mode = "unknown" if side_mode in (None, "") else str(side_mode)
    if side_mode not in SIDE_MODES:
        raise ValueError(f"side_mode must be one of {SIDE_MODES}, got {side_mode!r}")
    list_tta = bool(tta) and not is_tensor and not oracle
    n_tta_single_pass = 0
    side_counts: Dict[str, int] = {}
    base_tag = target_tag(cohort, split)
    tag = base_tag
    slot_by_family = bool(slot_by_family)
    legacy_slot = dual_tensor and not slot_by_family
    if n > 0 and (drop or legacy_slot):  # suffix named after the remaining sequence family (needs the ref sequence of the cohort)
        tag = base_tag + drop_suffix(drop, seq_family(ds[0]["ref"].get("seq", ""))) + \
            ("_legacyslot" if legacy_slot else "")
    if a2r_explicit is not None and a2r_explicit != "auto":
        tag += "_a2r" + a2r_explicit.replace("_", "")
    a2r_policy_eff = getattr(ds, "policy", None)
    a2r_source_counts: Dict[str, int] = {}
    k_ssn = int(ecfg.get("ssn_samples", 16))
    empty_distance = str(ecfg.get("empty_distance", "diag"))
    print(f"[evaluate] run={run_id} cohort={cohort} split={split} cases={n} tta={tta} ckpt={ckpt} "
          f"epoch={state.get('epoch')} device={dev} oracle={oracle} drop={drop or 'none'} "
          f"slot_by_family={slot_by_family and dual_tensor} legacy_slot={legacy_slot} "
          f"aux_to_ref_policy={a2r_policy_eff} tag={tag}", flush=True)
    rows: List[Dict[str, Any]] = []
    t0 = time.time()
    n_side_reset = 0
    n_skipped_no_input = 0
    n_chunked = 0
    n_cpu_fallback = 0
    oom_skipped: List[str] = []
    mode_counts: Dict[str, int] = {}
    workers = max(0, min(int(workers), 8))
    pool = cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                  initializer=_pool_init) if workers > 0 else None
    futs: List[cf.Future] = []
    try:
        for i in range(n):
            s = ds[i]
            if (s.get("meta") or {}).get("aux_available") or s.get("aux") is not None:
                _src = str((s.get("meta") or {}).get("aux_to_ref_source", "n/a"))
                a2r_source_counts[_src] = a2r_source_counts.get(_src, 0) + 1
            if side_mode == "unknown":
                side_in = int(s.get("side") or 0)
                side_used = _side_guard(s)
                n_side_reset += int(side_in != side_used)
            else:
                side_in, side_used = apply_side_mode(s, side_mode)
                side_counts[str(side_used)] = side_counts.get(str(side_used), 0) + 1
            im = prepare_inputs(s, is_tensor, in_mode_cfg, drop, slot_by_family and dual_tensor)
            if im is None:
                n_skipped_no_input += 1
                continue
            mode_counts[im["input_mode"]] = mode_counts.get(im["input_mode"], 0) + 1
            ssn_v = None
            evid_ok = False  # evidential summary: full-volume GPU/CPU pass only (not z-chunked, CPU fallback, list TTA)
            if oracle:
                probs = {"ref": None if s["ref"].get("mask") is None else _np(s["ref"]["mask"])[0].astype(np.float32),
                         "aux": None if (s.get("aux") is None or s["aux"].get("mask") is None)
                         else _np(s["aux"]["mask"])[0].astype(np.float32), "latent": None, "occ": None}
            else:
                if z_chunk and not is_tensor:
                    probs, out, nch = predict_case_zchunk(model, s, cfg, dev, int(z_chunk), int(z_overlap), tta=tta)
                    im["infer"] = f"{dev.type if dev.type == 'cpu' else 'gpu'}_zchunk{nch}"
                    n_chunked += int(nch > 1)
                else:
                    is_oom = False
                    im["infer"] = "cpu" if dev.type == "cpu" else "gpu"
                    try:
                        if list_tta:
                            probs, out, n_pass = predict_case_lr_tta(model, s, cfg, dev, predict_case)
                            n_tta_single_pass += int(n_pass < 2)
                        else:
                            probs, out = predict_case(model, s, cfg, dev, tta=tta)
                    except torch.OutOfMemoryError:
                        if oom not in ("cpu", "skip") or dev.type != "cuda":
                            raise
                        is_oom = True
                    if is_oom and oom == "skip":
                        torch.cuda.empty_cache()
                        oom_skipped.append(str(s["case_id"]))
                        mode_counts[im["input_mode"]] -= 1
                        print(f"[evaluate] {s['case_id']}: GPU OOM -> skipped (oom=skip)", flush=True)
                        continue
                    evid_ok = not is_oom and not list_tta
                    if is_oom:  # outside the except block, so the failed attempt's tensors are released first
                        torch.cuda.empty_cache()
                        cpu = torch.device("cpu")
                        model.to(cpu)
                        try:
                            if list_tta:
                                probs, out, n_pass = predict_case_lr_tta(model, s, cfg, cpu, predict_case)
                                n_tta_single_pass += int(n_pass < 2)
                            else:
                                probs, out = predict_case(model, s, cfg, cpu, tta=tta)
                            out = dict(out, ssn=None)  # no SSN samples for CPU-fallback cases
                        finally:
                            model.to(dev)
                            torch.cuda.empty_cache()
                        im["infer"] = "cpu"
                        n_cpu_fallback += 1
                        print(f"[evaluate] {s['case_id']}: GPU OOM -> CPU forward", flush=True)
                if out.get("ssn") is not None:
                    if ssn_seed is not None:
                        torch.manual_seed((int(ssn_seed) + zlib.crc32(str(s["case_id"]).encode())) % (2 ** 63))
                    with torch.no_grad():
                        ssn_v = ssn_volumes(model, out, k_ssn, s["ref"]["image"].shape[-3:],
                                            float(np.prod([float(v) for v in s["ref"]["spacing"]])) / 1000.0)
            job = _make_job(s, probs, ssn_v, run_id, cfg.get("exp_id"), cohort, split, tta, empty_distance,
                            str(eval_dir / f"pred_{tag}") if save_pred else None, side_used)
            job.update(im)
            if evid_ok and hasattr(model, "evidential_summary"):
                job["evid"] = model.evidential_summary(out, s)
            if pool is None:
                rows.extend(case_rows(job))
            else:
                futs.append(pool.submit(case_rows, job))
                if len(futs) >= 2 * workers:  # bound memory: drain the oldest
                    rows.extend(futs.pop(0).result())
        for f in futs:
            rows.extend(f.result())
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    rows.sort(key=lambda r: (r["case_id"], r["output"]))
    csv_p = eval_dir / f"{tag}_cases.csv"
    write_csv(csv_p, rows)
    meta = {"updated": now_iso(), "run_id": run_id, "exp_id": cfg.get("exp_id"), "cohort": cohort, "split": split,
            "ckpt": None if oracle else ckpt, "ckpt_epoch": state.get("epoch"), "tta": tta, "n_cases": n,
            "oracle": oracle, "side_tokens_reset_to_unknown": n_side_reset, "elapsed_s": round(time.time() - t0, 1),
            "conventions": CONVENTIONS, "drop": drop or "none", "slot_by_family": bool(slot_by_family and dual_tensor),
            "slot_layout": ("family" if slot_by_family else "legacy") if dual_tensor else "n/a",
            "input_mode_counts": mode_counts, "n_skipped_no_input": n_skipped_no_input,
            "public_split": getattr(ds, "public_split", None), "max_cases": max_cases, "model_input": "tensor" if is_tensor else ("oracle" if oracle else "list"),
            "z_chunk": None if (not z_chunk or is_tensor) else {"chunk": int(z_chunk), "overlap": int(z_overlap),
                                                                 "n_cases_chunked": n_chunked},
            "n_cases_cpu_fallback": n_cpu_fallback, "oom_policy": oom, "oom_skipped": oom_skipped,
            "case_ids_filter": None if not case_ids else len(case_ids), "device": str(dev)}
    meta["side_mode"] = side_mode
    if ssn_seed is not None:
        meta["ssn_seed"] = int(ssn_seed)
    meta["aux_to_ref_policy"] = a2r_policy_eff
    meta["aux_to_ref_policy_cli"] = a2r_explicit
    meta["aux_to_ref_source_counts"] = a2r_source_counts
    if side_mode != "unknown":
        meta["side_counts"] = side_counts
        if side_mode == "oracle":
            meta["side_note"] = "ORACLE: side token = GT-mask laterality (meta.laterality_mask), not available at test"
    if list_tta:
        meta["tta_list_lr_flip"] = {"passes": 2, "n_cases_single_pass": n_tta_single_pass,
                                    "z_chunk_path_without_tta": bool(z_chunk)}
    if oom_skipped:
        (eval_dir / f"{tag}_oom_skipped.txt").write_text("\n".join(oom_skipped) + "\n")
    if dual_tensor:
        meta["seq_dropout_p"] = float(dcfg.get("seq_dropout_p") or 0.0)  # training regime of the zeroed-channel rows
        if fixed_drop:
            meta["fixed_drop"] = fixed_drop
    if is_tensor and (drop or any(k != "both" for k in mode_counts)) and in_mode_cfg == "dual_resampled" \
            and not seq_dropout_trained and not fixed_drop:
        meta["ood_note"] = OOD_NOTE
    if fixed_drop:  # specialist: only its own single-input mode is in-distribution
        other = {k: v for k, v in mode_counts.items() if k != SPECIALIST_MODE[fixed_drop] and v}
        if other:
            meta["ood_note"] = SPECIALIST_OOD_NOTE.format(fd=fixed_drop, keep=SPECIALIST_MODE[fixed_drop], other=other)
            print(f"[evaluate] NOTE: {meta['ood_note']}", flush=True)
    if n_side_reset:
        print(f"[evaluate] WARNING: {n_side_reset} side tokens without meta.side_source=report reset to unknown",
              flush=True)
    sum_p = eval_dir / f"{tag}_summary.json"
    atomic_write_json(str(sum_p), summarize(rows, meta))
    print(f"[evaluate] wrote {csv_p} ({len(rows)} rows) and {sum_p} in {time.time() - t0:.1f}s", flush=True)
    return csv_p, sum_p


def _pool_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate a run on one cohort/split at the native grid.")
    ap.add_argument("--run", default=None, help="runs/<run_id> (not needed with --oracle)")
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--split", default=None, choices=list(EVAL_SPLITS),
                    help="split (else inferred from --cohort; registry eval ids default to pub_test)")
    ap.add_argument("--public-split", default=None,
                    help="public split file stem (public_v3 = default, public_v2; same pub_test)")
    ap.add_argument("--ckpt", default="best", choices=["best", "last"])
    ap.add_argument("--tta", action="store_true", default=None,
                    help="flip TTA: tensor models 4 in-plane flips; list-batch models L-R flip, 2 passes")
    ap.add_argument("--save-pred", action="store_true", help="write predicted masks (NIfTI, original grid)")
    ap.add_argument("--workers", type=int, default=8, help="CPU processes for resampling + metrics (<= 8)")
    ap.add_argument("--max-cases", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--oracle", action="store_true",
                    help="resampling ceiling: cached labels as prediction -> results/resampling_ceiling/")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--drop", default="none", choices=list(DROP_CHOICES),
                    help="drop one input role before the forward pass (list-batch: meta.drop; dual tensor models: zero "
                         "the channel, out-of-distribution unless trained with data.seq_dropout_p > 0); outputs get a "
                         "_t2only/_t1only suffix")
    slot = ap.add_mutually_exclusive_group()
    slot.add_argument("--slot-by-family", action="store_true",
                      help="no-op (kept for compatibility): family slots are the default for dual tensor models")
    slot.add_argument("--legacy-slot", action="store_true",
                      help="dual tensor models: legacy layout, ref series always in channel 0 (T2-ref cohorts feed T2 "
                           "into the T1 slot); outputs get a _legacyslot suffix")
    ap.add_argument("--z-chunk", type=int, default=None,
                    help="list-batch models: predict ref volumes with more slices in overlapping z-slabs (GPU budget)")
    ap.add_argument("--z-overlap", type=int, default=8)
    ap.add_argument("--oom", default="raise", choices=["raise", "cpu", "skip"],
                    help="GPU out of memory in a forward: raise, predict that case on the CPU, or skip + list it")
    ap.add_argument("--case-ids", default=None, help="file with one case id per line (restricts the dataset)")
    ap.add_argument("--side", default="unknown", choices=list(SIDE_MODES),
                    help="side token: unknown (default; leakage guard: report-sourced tokens kept, others reset), "
                         "oracle (GT-mask laterality, ORACLE), report (report-text laterality only), none (all 0)")
    ap.add_argument("--ssn-seed", type=int, default=None,
                    help="seed of the SSN sampling (per case: seed + crc32(case_id)); default: unseeded, as before")
    ap.add_argument("--aux-to-ref-policy", default=None, choices=list(A2R_POLICIES),
                    help="aux->ref registration used by the dataset (default: config, normally auto = label-free on "
                         "test/calib splits); affine_only = scanner geometry only (R = identity). A non-auto value "
                         "adds a _a2r<policy> tag suffix")
    a = ap.parse_args(argv)
    if a.run is None and not a.oracle:
        ap.error("--run is required unless --oracle")
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    from .train import PROJECT_ROOT

    rd = None
    if a.run:
        rd = Path(a.run)
        if not rd.is_absolute() and not rd.exists():
            rd = PROJECT_ROOT / rd
        rd = rd.resolve()
    cohort, split = parse_eval_target(a.cohort, a.split)
    if split not in EVAL_SPLITS:
        ap.error(f"unknown split {split!r} (from --cohort {a.cohort!r}); choose from {', '.join(EVAL_SPLITS)}")
    evaluate(rd, cohort, split, tta=a.tta, ckpt=a.ckpt, save_pred=a.save_pred, workers=a.workers,
             max_cases=a.max_cases, device=a.device, oracle=a.oracle,
             out_dir=Path(a.out_dir) if a.out_dir else None, drop=a.drop, slot_by_family=not a.legacy_slot,
             z_chunk=a.z_chunk, z_overlap=a.z_overlap, oom=a.oom,
             case_ids=None if not a.case_ids else [x.strip() for x in open(a.case_ids) if x.strip()],
             public_split=a.public_split, side_mode=a.side, aux_to_ref_policy=a.aux_to_ref_policy,
             ssn_seed=a.ssn_seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
