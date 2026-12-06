#!/usr/bin/env python
"""ACORN change analysis on the LUMIERE cohort (second cohort).

    cd <repository root>
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
    python -I results/analysis/change_fusion/frozen/confirm_rule_c_lumiere.py --single-lumiere-reading
                                     # the LUMIERE analysis (runs once)
    python -I results/analysis/change_fusion/frozen/confirm_rule_c_lumiere.py --dry-run-discovery val|calib
                                     # DRY RUN, DISCOVERY DATA, NOT LUMIERE: the label-free part (block L5 against F)
                                     # on the BraTS validation / calibration pairs, through the guarded loader

Order of the analysis (--single-lumiere-reading):
 1. checks FREEZE_LUMIERE.json (written by lumiere/write_freeze_lumiere.py): the sha256 of this script,
    lumiere_pairs.json, rule_C_parameters.json and every helper imported (confirm_rule_c.py, analysis_k.py), plus the
    BraTS check of confirm_rule_c (FREEZE.json);
 2. refuses without --single-lumiere-reading (nothing opened), and refuses if READING_TAKEN_LUMIERE.json exists;
 3. checks from file NAMES, mtimes and column HEADERS only that each of the eleven runs has its merged coreg
    readings runs/<run>/eval_lumiere/coreg/lumiere_coreg_cases.csv, newer than ckpt_best.pt, with the wrapper's
    columns and no reference column; refuses otherwise (no marker); the same check for the sixteen further runs (the
    15 dedicated networks ded_<subset> and the full-set-only control unet_k_full): refuses when one of them fails it,
    unless --l7-runs-not-read is passed, which runs the analysis with those runs reported as not read and records
    this in the marker; a run that fails the check for any reason (file missing, older than ckpt_best.pt, or its
    header flagged) is then not loaded at all, under either protocol: nothing beyond the column header of its coreg
    file is read;
 4. writes READING_TAKEN_LUMIERE.json by exclusive create (`date` stamp, argv, host, sha256 values) and only then
    allows the audit hook to let the rating table and the automated segmentations be opened (both are read here and
    nowhere else);
 5. computes, on the set S pairs of lumiere_pairs.json, protocol coreg, cube root of the thresholded volume in mL
    (empty output = 0), per run then averaged over runs, target F = the same system's complete-source change (no
    reference is used for block L5):
      CL1 -> CL2 -> CL3 in order (ACORN with the BraTS weights against as-acquired, -10 %; against common-subset, 0;
      ACORN-R with the BraTS coefficients against common-subset, 0), each tested only if the previous one is met;
      CL4 (Spearman over the 504 settings between the as-acquired error E[R_B^2] of the setting in the BraTS
      discovery pairs, stored in FREEZE_LUMIERE.json, and in LUMIERE: >= 0.70; ratio of sums without verdict);
      CL5 (252 settings without the region's defining source: ACORN vs as-acquired below -20 %, ACORN vs
      common-subset below 0, Holm over the two);
      CL6 (ACORN with the label-free LUMIERE weight, cross-fitted by patient, 5 folds x 25 fold seeds, against
      common-subset: upper bound below 0; its difference from ACORN with the BraTS weights, with interval, no
      verdict);
    the estimators, the statistic, the bootstrap (patient-cluster, 2000 draws, seed 2026, paired) and the
    cross-fitting are the unchanged functions of the BraTS script confirm_rule_c.py (compute_variant,
    revision_arrays, fold_betas, pooled, hypotheses, c4, pct); the one function replaced is the pair structure
    (role_structure): pairs come from lumiere_pairs.json instead of consecutive BraTS time points;
 6. CL7 (block L6): the rating table, outcome PD at the later date against CR / PR / SD (other codes excluded),
    score = estimated ET change from the earlier to the later date, settings ET x complete visit first (later visit
    reduced) x the seven subsets without t1c, AUROC averaged over the seven subsets, per system, averaged over runs,
    patient-cluster bootstrap; CL7 = for ACORN-K, AUROC(ACORN) - AUROC(as-acquired): lower 95 % bound above 0;
 7. block L7, each item reported without verdict: every statistic of block L5 under 'as stored' (CL1, CL2, CL3 all
    three, CL4 Spearman and ratio, CL5 with its bootstrap and Holm-adjusted p values, CL6 with its difference from
    ACORN with the BraTS weights and that interval; the same code as the coreg analysis, each verdict replaced by
    'no verdict (L7)'); the mean absolute difference between the full-set readings under 'as stored' and 'coreg'
    per system; the statistics against the dataset's automated segmentations as an EXTERNAL AUTOMATED REFERENCE
    (label mapping below), including the C4 ratio and the C5 Holm values; set N in full; the pairs that include the
    pre-operative date; the dedicated networks and the full-set-only control (per system, the comparisons of CL1,
    CL2 and CL3 over its 84 settings against F, as the BraTS script reports them per system; protocol coreg).
 Anything else is labelled exploratory.

Label mapping of the external automated reference:
  * DeepBraTumIA (classes necrosis, enhancing tumour, oedema; atlas space <date>/DeepBraTumIA-segmentation/atlas/
    segmentation/seg_mask.nii.gz): WT = necrosis + enhancing + oedema, TC = necrosis + enhancing, ET = enhancing.
    The label VALUE of each class is identified from the tool's own measured_volumes_in_mm3.json beside the mask:
    value v is class c when the voxel volume of v equals the volume the json gives for c (within 0.5 % or one
    voxel); the mapping found at the most dates is used if it holds at >= 95 % of the dates where it can be
    determined (at least 10); otherwise the DeepBraTumIA statistics are 'not read'.
  * HD-GLIO-AUTO (<date>/HD-GLIO-AUTO-segmentation/registered/segmentation.nii.gz; documented labels 1 = non-enhancing
    T2/FLAIR abnormality, 2 = contrast-enhancing tumour): WT = 1 + 2, ET = 2 (no TC). Read only if the label values
    lie in {0, 1, 2}; when the DeepBraTumIA mapping is identified, the convention is cross-checked across dates
    (Spearman: label 2 closer to DeepBraTumIA enhancing than to oedema, label 1 closer to oedema than to enhancing);
    a failed cross-check makes the HD-GLIO statistics 'not read'.
  The segmentations are read directly from the archive (sha256 checked first); they are not extracted.

rhuh_descriptive() computes the main statistics against an expert reference for given pairs (descriptive only).
Data locations: $ACORN_WORK/public_data/lumiere (unpacked images) and $ACORN_WORK/public_data/lumiere_download
(downloaded archive and rating table); ACORN_WORK defaults to /tmp/acorn_work.
"""
from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import io
import json
import os
import re
import socket
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import confirm_rule_c as CR  # noqa: E402  (the BraTS analysis script, imported unchanged)

AK = CR.AK
PAIRS = HERE / "lumiere_pairs.json"
FREEZE_L = HERE / "FREEZE_LUMIERE.json"
MARKER = HERE / "READING_TAKEN_LUMIERE.json"
OUT = ROOT / "results/analysis/change_fusion/confirmatory_lumiere"
DRY_OUT = ROOT / "results/analysis/change_fusion/lumiere/dryrun_discovery"
WORK = Path(os.environ.get("ACORN_WORK", "/tmp/acorn_work"))                       # work root (data, caches)
LDATA = WORK / "public_data/lumiere"
LDL = WORK / "public_data/lumiere_download"
ZIP = LDL / "Imaging-v202211.zip"
RATING = LDL / "LUMIERE-ExpertRating-v202211.csv"
ZIP_SHA256 = "e8d65030f5219589f6f5ab8229960da8a69a08fc001facc8736027a790e13093"      # sha256 of the public archive
RATING_SHA256 = "2215db82453a3315d5b5f0e519849bd5079b25e6e4e555f3f7237cf77f7cd952"   # sha256 of the rating table
DED_RUNS = tuple("ded_" + c.replace("+", "-") for c in CR.SUBSETS + [CR.FULL])            # dedicated networks
RUNS = ("acorn_k", "acorn_k_s2", "rfnet_k", "rfnet_k_s2", "mmformer_k", "mmformer_k_s2", "hemis_k", "hemis_k_s2",
        "unet_k", "unet_k_full", "unet_k_s2", "dynunet_k") + DED_RUNS                  # read when present
RUNS_REQUIRED = ("acorn_k", "acorn_k_s2", "rfnet_k", "rfnet_k_s2", "mmformer_k", "mmformer_k_s2", "hemis_k",
                 "hemis_k_s2", "unet_k", "unet_k_s2", "dynunet_k")                   # the six systems' eleven runs
RUNS_L7 = ("unet_k_full",) + DED_RUNS             # the full-set-only control and the 15 dedicated networks (coreg)
FAMS, FULL, SUBSETS, MULTI, REGIONS, DIRS = CR.FAMS, CR.FULL, CR.SUBSETS, CR.MULTI, CR.REGIONS, CR.DIRS
NO_T1C = [c for c in SUBSETS if "t1c" not in c.split("+")]                          # the seven subsets of CL7
INCLUDED = ("CR", "PR", "SD", "PD")                                                  # CL7 inclusion codes
LABEL = "RULE C ADDENDUM 1: THE SINGLE LUMIERE READING"           # run label (the table generator checks it)
DRY = "DRY RUN, DISCOVERY DATA, NOT LUMIERE"
NOV = "reported without verdict"
NOVV = "no verdict (L7)"                                                             # replaces a verdict in block L7
EXPL = "exploratory (beyond the items listed above)"
CELL_STATUS = {  # column 'status' of the coreg setting table: system among the six of L5 -> status of the row's values
    True: "L5: components of CL1-CL6 (mse_naive, mse_meet, mse_W, mse_G, mse_C6, plf_naive); no per-setting verdict; "
          "mse_ff (0 against F) and plf_meet " + EXPL,
    False: NOV + " (L7, the dedicated networks / the full-set-only control): mse_naive, mse_meet, mse_W, mse_G; the "
                 "other mse_ and plf_ columns " + EXPL}
EXT = "EXTERNAL AUTOMATED REFERENCE (not ground truth), reported without verdict"
RHUH_LABEL = "descriptive, against an expert reference"
DBT_SEG = "DeepBraTumIA-segmentation/atlas/segmentation/seg_mask.nii.gz"
DBT_JSON = "DeepBraTumIA-segmentation/atlas/segmentation/measured_volumes_in_mm3.json"
HDG_SEG = "HD-GLIO-AUTO-segmentation/registered/segmentation.nii.gz"
L7_MAP = {"deepbratumia": {"WT": ("necrosis", "enhancing", "oedema"), "TC": ("necrosis", "enhancing"),
                           "ET": ("enhancing",)},
          "hdglio": {"WT": (1, 2), "ET": (2,)}}
CLASS_TOKENS = {"necrosis": ("necro",), "enhancing": ("enhanc",), "oedema": ("edema", "oedema")}
OPENED: list = []
_MODE = {"lumiere_open": False}
_SENSITIVE = re.compile(r"(seg_mask|segmentation[^/]*\.nii|measured_volumes|ExpertRating|Demographics|"
                        r"datacompleteness|Imaging-v202211\.zip)", re.IGNORECASE)


# ============================================================================================ audit, freeze
def _audit(event, args):
    """Logs every file opened under the project and the work root; refuses BraTS test-role paths always and the LUMIERE
    rating / demographics / completeness tables, segmentations and archive until the marker is written."""
    if event != "open" or not args:
        return
    p = args[0]
    if isinstance(p, int) or p is None:
        return
    try:
        p = os.path.abspath(os.fsdecode(p))
    except Exception:  # noqa: BLE001
        return
    if not (p.startswith(str(ROOT)) or p.startswith(str(WORK))):
        return
    mode = args[1] if len(args) > 1 else None
    if not p.endswith((".py", ".pyc")):
        OPENED.append({"path": CR.rel(p), "mode": str(mode)})
    if AK.is_test_path(p):
        raise AK.TestAccessError(f"LUMIERE script: BraTS test-role path refused: {CR.rel(p)}")
    if _SENSITIVE.search(os.path.basename(p)) and p.startswith(str(LDL.parent)) and not _MODE["lumiere_open"]:
        raise PermissionError(f"LUMIERE script: {p} may be opened only after the marker is written")


def install_audit():
    sys.addaudithook(_audit)


def sha256(p) -> str:
    return CR.sha256(p)


def freeze_targets() -> dict:
    """The files whose sha256 FREEZE_LUMIERE.json records (paths relative to the project)."""
    return {"confirm_rule_c_lumiere.py": HERE / "confirm_rule_c_lumiere.py", "lumiere_pairs.json": PAIRS,
            "rule_C_parameters.json": CR.PARAMS, "confirm_rule_c.py": HERE / "confirm_rule_c.py",
            "analysis_k.py": ROOT / "results/analysis/kfam/analysis_k.py", "FREEZE.json": CR.FREEZE}


def check_freeze_lumiere(freeze_path: Path | None = None) -> dict:
    freeze_path = freeze_path or FREEZE_L
    if not freeze_path.exists():
        raise SystemExit(f"{freeze_path} missing: run lumiere/write_freeze_lumiere.py first")
    fz = json.loads(freeze_path.read_text())
    bad = []
    for name, p in freeze_targets().items():
        want = (fz.get("files") or {}).get(name, {}).get("sha256")
        got = sha256(p)
        if want != got:
            bad.append(f"{name}: sha256 {got} != recorded {want}")
    if bad:
        raise SystemExit("FREEZE_LUMIERE.json check failed: " + "; ".join(bad))
    CR.check_freeze()                     # the BraTS record (parameters + confirm_rule_c.py vs FREEZE.json)
    return fz


# ============================================================================================ pairs and readings
def case_id(patient: str, date: str) -> str:
    return f"LUMIERE_{patient}_{date}"


def structure_from_pairs(pairs: list) -> dict:
    """The pair structure of CR.role_structure built from a list of pairs (dicts with patient, date_1, date_2, and
    visit_1 / visit_2 'order'): same keys, same draw matrix construction (multinomial over the patients with a pair,
    sorted, numpy default_rng(2026), 2000 draws)."""
    cases = {}
    rows = []
    for e in pairs:
        c1, c2 = case_id(e["patient"], e["date_1"]), case_id(e["patient"], e["date_2"])
        cases[c1] = (e["patient"], int(e["visit_1"]["order"]))
        cases[c2] = (e["patient"], int(e["visit_2"]["order"]))
        rows.append((c1, c2, e["patient"], int(e["visit_1"]["order"])))
    x = pd.DataFrame([(c, s, t) for c, (s, t) in cases.items()], columns=["case_id", "subject", "tp"])
    x = x.sort_values(["subject", "tp"]).reset_index(drop=True)
    idx = {c: i for i, c in enumerate(x["case_id"])}
    pp = pd.DataFrame([(idx[a], idx[b], s, t) for a, b, s, t in rows], columns=["i1", "i2", "subject", "tp1"])
    pp = pp.sort_values(["subject", "tp1"]).reset_index(drop=True)
    pats = sorted(pp["subject"].unique())
    pidx = pp["subject"].map({p: k for k, p in enumerate(pats)}).to_numpy()
    rng_b = np.random.default_rng(CR.SEED)
    W = rng_b.multinomial(len(pats), np.full(len(pats), 1.0 / len(pats)), size=CR.NB).astype(float)
    return {"cases": x, "pairs": pp, "pats": pats, "pidx": pidx, "Wp": W[:, pidx],
            "i1": pp["i1"].to_numpy(), "i2": pp["i2"].to_numpy()}


@contextlib.contextmanager
def pair_structure(S: dict):
    """Replaces CR.role_structure for the duration of one compute_variant call (this process only)."""
    old = CR.role_structure
    CR.role_structure = lambda d: S
    try:
        yield
    finally:
        CR.role_structure = old


def readings_path(run: str, protocol: str) -> Path:
    return ROOT / "runs" / f"K_brats2024_gli_{run}" / "eval_lumiere" / protocol / f"lumiere_{protocol}_cases.csv"


def usable(f: Path) -> bool:
    ck = f.parents[2] / "ckpt_best.pt"
    return f.exists() and ck.exists() and os.path.getmtime(f) > os.path.getmtime(ck)


READ_COLS = ["exp_id", "seed", "cache_case_id", "lumiere_patient", "lumiere_date", "order", "input_mode", "n_sources",
             "output", "region", "pred_empty", "vol_pred_ml", "protocol_lumiere", "real_available", "label_placeholder"]


def precheck_names(protocol: str = "coreg", runs: tuple = RUNS_REQUIRED) -> list:
    """Runs whose readings file is missing, older than ckpt_best.pt, or whose HEADER (column names only) lacks a
    needed column or carries a reference column."""
    bad = []
    for r in runs:
        f = readings_path(r, protocol)
        if not usable(f):
            bad.append(r)
            continue
        hdr = pd.read_csv(f, nrows=0).columns.tolist()
        if [c for c in READ_COLS if c not in hdr] or "vol_gt_ml" in hdr or "dice" in hdr:
            bad.append(f"{r} (columns)")
    return bad


def load_readings(protocol: str, runs=RUNS, root_fn=None, require_usable: bool = True
                  ) -> tuple[pd.DataFrame, list]:
    """Fused rows of the LUMIERE readings of every run present, in the frame layout of CR.load_role; the reference
    columns are absent by construction (the loader refuses a file that has one)."""
    parts, files = [], []
    root_fn = root_fn or readings_path
    for r in runs:
        f = root_fn(r, protocol)
        if not f.exists() or (require_usable and not usable(f)):
            continue
        hdr = pd.read_csv(f, nrows=0).columns.tolist()
        if "vol_gt_ml" in hdr or "dice" in hdr:
            raise RuntimeError(f"{f}: a reference column is present in a LUMIERE readings file")
        d = pd.read_csv(f, usecols=READ_COLS, dtype={"input_mode": str, "region": str, "exp_id": str})
        if (d["protocol_lumiere"] != protocol).any() or (d["label_placeholder"] != 1).any():
            raise RuntimeError(f"{f}: protocol or placeholder flag mismatch")
        d = d[d["output"] == CR.AK.OUTPUT].copy()
        d["method"] = d["exp_id"].map(lambda e: AK.method_of(e, CR.DS))
        parts.append(d)
        files.append({"path": CR.rel(f), "sha256": sha256(f)})
    if not parts:
        return pd.DataFrame(), files
    d = pd.concat(parts, ignore_index=True)
    ded = d[d["method"].str.startswith("ded_")]
    if len(ded):  # the dedicated pseudo-system: ded_<s> evaluated on its own subset s (as analysis_k)
        ded = ded[ded["method"].str[4:].str.replace("-", "+") == ded["input_mode"]].copy()
        ded["method"], ded["seed"] = "dedicated", 0
        d = pd.concat([d[~d["method"].str.startswith("ded_")], ded], ignore_index=True)
    v = d["vol_pred_ml"].astype(float)
    d["V"] = np.where((v <= 0) | (d["pred_empty"] == 1), 0.0, v)
    d = d.rename(columns={"cache_case_id": "case_id", "lumiere_patient": "subject", "order": "tp"})
    d["role"], d["protocol"] = "lumiere", protocol
    d["vol_gt_ml"], d["gt_empty"] = np.nan, np.nan
    keep = ["role", "protocol", "method", "seed", "exp_id", "case_id", "subject", "tp", "region", "input_mode",
            "n_sources", "V", "pred_empty", "vol_gt_ml", "gt_empty", "real_available", "lumiere_date"]
    return d[keep].reset_index(drop=True), files


def with_target_F(d: pd.DataFrame) -> pd.DataFrame:
    """Target F: the 'reference' column of compute_variant is set to the same run's full-set volume of the
    same examination and region (then D = m_top(2) - m_top(1) = F; no reference is used)."""
    full = d[d["input_mode"] == FULL][["method", "seed", "case_id", "region", "V"]].rename(columns={"V": "_F"})
    out = d.drop(columns=["vol_gt_ml"]).merge(full, on=["method", "seed", "case_id", "region"], how="left")
    out["vol_gt_ml"] = out.pop("_F")
    return out


def with_target_ref(d: pd.DataFrame, ref: dict) -> pd.DataFrame:
    """Target = an external reference volume per (case, region) (mL); regions without a reference are NaN."""
    out = d.copy()
    out["vol_gt_ml"] = [ref.get((c, r), np.nan) for c, r in zip(out["case_id"], out["region"])]
    return out


def compute(d: pd.DataFrame, P: dict, pairs: list, with_c6: bool = True, transform: str = "cube") -> tuple:
    S = structure_from_pairs(pairs)
    log: list = []
    with pair_structure(S):
        V = CR.compute_variant(d, transform, P, with_c6=with_c6, with_trim=False, log=log)
    return V, log


# ============================================================================================ L5 statistics
def cl_hypotheses(V: dict, disc: dict) -> dict:
    """CL1-CL6 (block L5) on the settings of the six systems, against F."""
    H, _ = CR.hypotheses(V)  # C1 -> C2 -> C3 sequence, C5 (Holm), C6: the BraTS code, here against F
    texts = {"C1": ("CL1", "ACORN (BraTS weights) against as-acquired: upper 95 % bound below -10 %"),
             "C2": ("CL2", "(primary) ACORN (BraTS weights) against common-subset: upper 95 % bound below 0"),
             "C3": ("CL3", "ACORN-R (BraTS coefficients) against common-subset: upper 95 % bound below 0")}
    out = {"n_cells": H["n_cells"], "n_cells_expected": 504, "complete": H["complete"],
           "target": "F (complete-source change)"}
    for k, (nk, t) in texts.items():
        out[nk] = dict(H[k], rule=t)
        if str(out[nk]["verdict"]).startswith("NOT READ"):
            out[nk]["verdict"] = "NOT READ (the previous hypothesis was not met)"
    out["not_read_gate_closed_values_" + EXPL.split(" ")[0]] = H["not_read_gate_closed_values_exploratory"]
    out["CL4"] = cl4(V, disc)
    out["CL5"] = dict(H["C5"], rule="settings without the region's defining source: ACORN vs as-acquired upper bound "
                                    "below -20 %; ACORN vs common-subset upper bound below 0; Holm over the two")
    idx = CR.sel(V, method=MULTI)
    r6 = CR.pooled(V, idx, "C6", "meet")
    rw = CR.pooled(V, idx, "W", "meet")
    dd = r6["_draws"] - rw["_draws"]
    out["CL6"] = {**CR.strip(r6), "threshold": 0.0,
                  "rule": "ACORN with the label-free cross-fitted LUMIERE weight against common-subset: upper bound "
                          "below 0",
                  "verdict": "MET" if r6["hi95"] < 0 else "NOT MET", "fold_betas": V.get("c6_betas"),
                  "difference_from_frozen_W": {"point": r6["point"] - rw["point"], "lo95": CR.pct(dd, 2.5),
                                               "hi95": CR.pct(dd, 97.5), "status": NOV,
                                               "definition": "(C6 vs meet) - (W vs meet), percentage points / 100"}}
    c4i = H["C4"]
    out["identity_check_naive_excess_equals_E_RB2"] = {
        "status": EXPL, "note": "against F the realised as-acquired excess equals E[R_B^2] by construction (ratio 1)",
        "ratio_naive": c4i["naive"]["ratio_of_sums"], "ratio_meet": c4i["meet"]["ratio_of_sums"]}
    return out


def disc_vector(V: dict, disc: dict) -> tuple[np.ndarray, np.ndarray, list]:
    c = V["cells"]
    m = c["method"].isin(MULTI).to_numpy()
    keys = [f"{r.method}|{r.region}|{r.subset}|{r.direction}" for r in c[m].itertuples()]
    lum = c.loc[m, "plf_naive"].to_numpy(float)
    bra = np.array([disc.get(k, np.nan) for k in keys], float)
    return lum, bra, keys


def cl4(V: dict, disc: dict) -> dict:
    """CL4: Spearman over the 504 settings between the BraTS discovery E[R_B^2] (stored) and LUMIERE's; ratio of
    sums."""
    lum, bra, keys = disc_vector(V, disc)
    ok = np.isfinite(lum) & np.isfinite(bra)
    rho = float(stats.spearmanr(bra[ok], lum[ok])[0]) if ok.sum() > 2 else np.nan
    return {"rule": "Spearman over the 504 settings between the as-acquired error E[R_B^2] in the BraTS discovery "
                    "pairs and in LUMIERE at least 0.70 (ratio of sums without verdict)",
            "n_cells": int(ok.sum()), "n_cells_expected": 504, "spearman": rho,
            "verdict": ("MET" if rho >= 0.70 else "NOT MET") if np.isfinite(rho) else "NOT READ (no settings)",
            "ratio_of_sums_lumiere_over_brats": float(lum[ok].sum() / bra[ok].sum()) if ok.any() else np.nan,
            "ratio_status": NOV}


def no_verdict(o):
    """A copy of a result with every 'verdict' replaced by 'no verdict (L7)' (block L7 carries no verdict)."""
    if isinstance(o, dict):
        return {k: (NOVV if k == "verdict" else no_verdict(v)) for k, v in o.items()}
    return o


def main_rule_stats(V: dict, label: str) -> dict:
    """The main statistics without verdicts (block L7: external reference, first-date pairs; expert reference): C1-C3
    comparisons, C4 ratio and Spearman, C5 (settings without the defining source, with the bootstrap and
    Holm-adjusted p values of CR.hypotheses), C6 against common-subset."""
    idx = CR.sel(V, method=MULTI)
    out = {"label": label, "n_cells": int(len(idx)), "n_pairs": V["n_pairs"], "n_patients": V["n_patients"]}
    if not len(idx):
        out["note"] = "no settings"
        return out
    for a, b in CR.RULE_CMP + (("C6", "meet"),):
        out[f"{a}_vs_{b}"] = CR.strip(CR.pooled(V, idx, a, b))
    c5 = CR.hypotheses(V)[0]["C5"]               # the same pooled values, plus p_boot_one_sided, p_holm, Holm bounds
    out["key_W_vs_naive"] = no_verdict(c5["W_vs_naive"])
    out["key_W_vs_meet"] = no_verdict(c5["W_vs_meet"])
    out["key_holm"] = c5["holm"]
    c = CR.c4(V, idx)
    out["C4_ratio"] = {s: {k: c[s][k] for k in ("ratio_of_sums", "spearman", "n_cells")} for s in ("naive", "meet")}
    return out


def l5_statistics_without_verdict(V: dict, disc: dict, label: str) -> dict:
    """Block L7, every statistic of block L5 under another protocol ('as stored'): CL1-CL6 computed by the code of the
    coreg analysis (cl_hypotheses, hence CR.hypotheses, cl4, CR.pooled), every verdict replaced by 'no verdict (L7)'.
    As no verdict is given, the CL1 -> CL2 -> CL3 sequence does not apply and all three comparisons are reported."""
    h = cl_hypotheses(V, disc)
    gated = h.get("not_read_gate_closed_values_exploratory") or {}
    out = {"label": label, "status": NOV, "n_cells": h["n_cells"], "n_cells_expected": h["n_cells_expected"],
           "complete": h["complete"], "target": h["target"], "n_pairs": V["n_pairs"], "n_patients": V["n_patients"],
           "gate": "not applied (no verdict in L7): CL1, CL2 and CL3 are all reported"}
    for k, ck, thr in (("CL1", "C1", -0.10), ("CL2", "C2", 0.0), ("CL3", "C3", 0.0)):
        r = h[k]
        out[k] = no_verdict(r if "point" in r else {**gated[ck], "threshold": thr, "rule": r["rule"],
                                                    "verdict": NOVV})
    for k in ("CL4", "CL5", "CL6"):
        out[k] = no_verdict(h[k])
    out["identity_check_naive_excess_equals_E_RB2"] = h["identity_check_naive_excess_equals_E_RB2"]
    return out


def system_of_path(p: str) -> str:
    """The system of a readings file from its run folder name (dedicated networks -> 'dedicated')."""
    run = next((q for q in Path(p).parts if q.startswith("K_")), "")
    m = AK.method_of(run, CR.DS)
    return "dedicated" if m.startswith("ded_") else m


def extra_systems_item(rp: dict, V: dict, files: list, missing: list) -> dict:
    """Block L7, the dedicated networks and the full-set-only control, reported without verdict, protocol coreg: per
    system the comparisons of CL1, CL2 and CL3 over its 84 settings against F, as the BraTS script reports them per
    system (confirm_rule_c.reported 'per_system')."""
    out = {"status": NOV,
           "statistics": "per system, over its 84 settings (3 regions x 14 subsets x 2 directions), against F: ACORN "
                         "with the BraTS weights against as-acquired and against common-subset, ACORN-R with the "
                         "system's own BraTS coefficients against common-subset; patient-cluster bootstrap of L5 "
                         "(2000 draws, seed 2026, paired); ACORN uses the six-system weights",
           "l7_runs_without_usable_readings_at_the_reading": list(missing)}
    c = V["cells"]
    for m in CR.EXTRA:
        v = rp.get(m)
        mfiles = [f["path"] for f in files if "path" in f and system_of_path(f["path"]) == m]
        g = c[c["method"] == m]
        if isinstance(v, dict) and len(g):
            out[m] = {"status": NOV, **v, "n_runs": int(g["n_runs"].max()), "runs": sorted(set(g["runs"])),
                      "n_readings_files": len(mfiles), "readings_files": mfiles}
        else:
            out[m] = {"status": "not read (no complete LUMIERE readings of these runs)",
                      "n_readings_files": len(mfiles), "readings_files": mfiles}
    return out


# ============================================================================================ estimates per pair (CL7, set N)
def lf_fold_betas(mats: dict, S: dict, transform: str = "cube") -> dict:
    """Pass 1 of CR.compute_variant (label-free pooled products over the six systems x 14 subsets, per run then
    averaged over runs) followed by CR.fold_betas: the C6 weights of every pair."""
    lf = {}
    for region in REGIONS:
        for dirn in DIRS:
            sab = np.zeros(len(S["pairs"]))
            saa = np.zeros(len(S["pairs"]))
            for method in MULTI:
                runs = [s for (m, r, s) in mats if m == method and r == region]
                for c in SUBSETS:
                    if not runs:
                        continue
                    qs = [CR.revision_arrays(mats[(method, region, s)], c, transform, S, dirn) for s in runs]
                    sab += np.mean([q["RA"] * q["RB"] for q in qs], 0)
                    saa += np.mean([q["RA"] ** 2 for q in qs], 0)
            lf[(region, dirn)] = (sab, saa)
    return CR.fold_betas(lf, S)


def vmats(d: pd.DataFrame, S: dict) -> dict:
    mats = {}
    for method in sorted(d["method"].unique()):
        for region in REGIONS:
            for s in sorted(d.loc[d["method"] == method, "seed"].unique()):
                V = CR.vmatrix(d, method, s, region, S["cases"])
                if V is not None:
                    mats[(method, region, int(s))] = V
    return mats


def pair_estimates(mats: dict, S: dict, P: dict, fb: dict, method: str, region: str, c: str, dirn: str,
                   transform: str = "cube") -> dict:
    """Per-run estimates of the change (date 2 - date 1) for every pair: the formulas of CR.compute_variant; C6 =
    the estimate with the cross-fitted weight, averaged over the 25 fold seeds (keys are the internal estimator names:
    naive = as-acquired, meet = common-subset, W = ACORN, G = ACORN-R)."""
    b = float(P["beta"][transform][region][dirn])
    a_, g_, h_ = P["G"][transform][method][region][c][dirn]["coef"]
    out = {}
    for (m, r, s), V in mats.items():
        if m != method or r != region:
            continue
        q = CR.revision_arrays(V, c, transform, S, dirn)
        i1, i2 = S["i1"], S["i2"]
        meet = q["mc"][i2] - q["mc"][i1]
        ff = q["mT"][i2] - q["mT"][i1]
        RA, mcB, sB = q["RA"], q["mcB"], q["sB"]
        est = {"ff": ff, "naive": meet - sB * RA, "meet": meet, "W": meet - sB * b * RA,
               "G": meet + sB * ((a_ + g_ * RA + h_ * mcB) - RA)}
        if fb is not None:
            est["C6"] = (meet - sB * fb[(region, dirn)]["per_pair"] * RA).mean(0)
        out[s] = est
    return out


# ============================================================================================ CL7 (block L6)
def find_rating_columns(t: pd.DataFrame) -> dict:
    """Detection of the patient, date and rating columns of the rating table: patient = the one column whose
    non-empty values match 'Patient-NNN' in >= 90 % of rows; date = the one column matching 'week-WWW[-K]' in
    >= 90 %; rating = the one column with the largest share (>= 50 %) of
    values equal to CR, PR, SD, PD, Pre-Op or Post-Op (stripped, case-insensitive). Raises ValueError otherwise."""
    def share(col, pat):
        v = t[col].dropna().astype(str).str.strip()
        v = v[v != ""]
        return float(v.str.fullmatch(pat).mean()) if len(v) else 0.0

    pat_c = [c for c in t.columns if share(c, r"Patient-\d{3}") >= 0.9]
    date_c = [c for c in t.columns if share(c, r"week-\d{3}(?:-\d)?") >= 0.9]
    codes = r"(?i)(CR|PR|SD|PD|Pre-Op|Post-Op)"
    rs = {c: share(c, codes) for c in t.columns}
    best = max(rs.values()) if rs else 0.0
    rat_c = [c for c, v in rs.items() if v == best and v >= 0.5]
    if len(pat_c) != 1 or len(date_c) != 1 or len(rat_c) != 1:
        raise ValueError(f"rating table layout not matched: patient columns {len(pat_c)}, date columns "
                         f"{len(date_c)}, rating columns {len(rat_c)} (columns: {list(t.columns)})")
    return {"patient": pat_c[0], "date": date_c[0], "rating": rat_c[0], "rating_share": best}


def parse_ratings(t: pd.DataFrame) -> tuple[dict, dict]:
    """(patient, date) -> code (upper case, stripped). A (patient, date) with conflicting codes is dropped."""
    cols = find_rating_columns(t)
    x = t[[cols["patient"], cols["date"], cols["rating"]]].copy()
    x.columns = ["patient", "date", "code"]
    x = x.dropna(subset=["patient", "date"])
    x["patient"] = x["patient"].astype(str).str.strip()
    x["date"] = x["date"].astype(str).str.strip()
    x["code"] = x["code"].fillna("").astype(str).str.strip().str.upper()
    g = x.groupby(["patient", "date"])["code"].agg(lambda s: sorted(set(s)))
    out, conflicts = {}, 0
    for k, v in g.items():
        if len(v) == 1:
            out[k] = v[0]
        else:
            conflicts += 1
    info = {"columns": cols, "n_rows": int(len(t)), "n_dates": len(out), "n_conflicting_dates_dropped": conflicts,
            "code_counts": {str(k): int(v) for k, v in pd.Series(list(out.values())).value_counts().sort_index().items()}}
    return out, info


def auroc_draws(y: np.ndarray, s: np.ndarray, W: np.ndarray) -> tuple[float, np.ndarray]:
    """Point AUROC (unit weights) and its bootstrap draws (rows of W), analysis_k.wauroc (ties count 1/2)."""
    pt = float(AK.wauroc(y.astype(float), s.astype(float), np.ones((1, len(y))))[0])
    return pt, AK.wauroc(y.astype(float), s.astype(float), W)


def cl7(mats: dict, S: dict, P: dict, fb: dict, ratings: dict, methods: list) -> dict:
    """CL7 and what block L6 reports without verdict."""
    pp = S["pairs"]
    cases = S["cases"]["case_id"].tolist()
    later = [cases[i] for i in pp["i2"]]
    code = []
    for c in later:
        m = re.match(r"^LUMIERE_(Patient-\d{3})_(week-\d{3}(?:-\d)?)$", c)
        code.append(ratings.get((m.group(1), m.group(2)), "") if m else "")
    code = np.array(code, dtype=object)
    elig = np.isin(code, INCLUDED)
    y = (code[elig] == "PD").astype(float)
    pats = sorted(pp.loc[elig, "subject"].unique())
    pidx = pp.loc[elig, "subject"].map({p: k for k, p in enumerate(pats)}).to_numpy()
    Wb = np.random.default_rng(CR.SEED).multinomial(len(pats), np.full(len(pats), 1.0 / len(pats)),
                                                    size=CR.NB).astype(float)[:, pidx]
    res = {"n_pairs_eligible": int(elig.sum()), "n_patients": len(pats), "n_PD": int(y.sum()),
           "n_not_PD": int(len(y) - y.sum()), "codes_at_later_date_all_set_S": dict(
               pd.Series(code).replace("", "(none)").value_counts().astype(int)), "systems": {}}
    if len(y) == 0 or y.sum() == 0 or y.sum() == len(y):
        res["CL7"] = {"verdict": "NOT READ (no eligible pair, or a single outcome class)"}
        return res
    for method in methods:
        per = {}
        for c in NO_T1C:
            est = pair_estimates(mats, S, P, fb, method, "ET", c, "full_first")
            for s, e in est.items():
                for k, v in e.items():
                    pt, dr = auroc_draws(y, v[elig], Wb)
                    per.setdefault(k, {}).setdefault(s, []).append((pt, dr))
        if not per:
            continue
        sysres = {}
        for k, runs in per.items():
            pts = np.mean([np.mean([a for a, _ in lst]) for lst in runs.values()])
            drs = np.mean([np.mean([b for _, b in lst], 0) for lst in runs.values()], 0)
            sysres[k] = {"auroc": float(pts), "lo95": CR.pct(drs, 2.5), "hi95": CR.pct(drs, 97.5), "_draws": drs,
                         "n_runs": len(runs)}
        if "W" in sysres and "naive" in sysres:
            dd = sysres["W"]["_draws"] - sysres["naive"]["_draws"]
            sysres["W_minus_naive"] = {"point": sysres["W"]["auroc"] - sysres["naive"]["auroc"],
                                       "lo95": CR.pct(dd, 2.5), "hi95": CR.pct(dd, 97.5)}
        res["systems"][method] = {k: {kk: vv for kk, vv in v.items() if kk != "_draws"} for k, v in sysres.items()}
    a = res["systems"].get("acorn_k", {}).get("W_minus_naive")
    res["CL7"] = {"rule": "ACORN-K: AUROC of ACORN (BraTS weights) minus AUROC of as-acquired, lower 95 % bound "
                          "above 0 (ET, later visit reduced, the seven subsets without t1c, averaged; runs averaged)",
                  **(a or {}), "verdict": ("MET" if a["lo95"] > 0 else "NOT MET") if a else "NOT READ (no ACORN-K)"}
    res["reported_without_verdict"] = "complete-source change ('ff', the ceiling), common-subset ('meet'), " \
                                      "ACORN-R ('G'), C6 (self-calibrated ACORN) and every other system: the " \
                                      "entries under 'systems'"
    return res


# ============================================================================================ external reference (block L7)
def zip_bytes(zf: zipfile.ZipFile, name: str) -> bytes | None:
    try:
        return zf.read(name)
    except KeyError:
        return None


def nib_module():
    try:
        import nibabel  # noqa: F401
    except ImportError:
        if os.environ.get("ACORN_PYLIBS"):           # optional extra library folder that holds nibabel
            sys.path.append(os.environ["ACORN_PYLIBS"])
    import nibabel
    return nibabel


def label_counts(raw_gz: bytes) -> tuple[dict, float]:
    nib = nib_module()
    img = nib.Nifti1Image.from_bytes(gzip.decompress(raw_gz))
    a = np.rint(np.asarray(img.dataobj)).astype(np.int64)
    vals, cnt = np.unique(a, return_counts=True)
    vox = float(np.prod(img.header.get_zooms()[:3]))
    return {int(v): int(n) for v, n in zip(vals, cnt)}, vox


def json_leaves(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from json_leaves(v, f"{path}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from json_leaves(v, f"{path}/{i}")
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield path.lower(), float(o)


def class_volumes(js: dict) -> dict:
    out = {}
    leaves = list(json_leaves(js))
    for cls, toks in CLASS_TOKENS.items():
        cand = [v for p, v in leaves if any(t in p for t in toks) and not (cls == "enhancing" and "non" in p)]
        if len(cand) == 1:
            out[cls] = cand[0]
    return out


def dbt_mapping_at(counts: dict, vox: float, cv: dict):
    """value -> class at one date, or None when it cannot be determined uniquely."""
    if set(cv) != set(CLASS_TOKENS):
        return None
    mp = {}
    for v, n in counts.items():
        if v == 0:
            continue
        vol = n * vox
        m = [c for c, x in cv.items() if abs(vol - x) <= max(0.005 * x, vox + 1e-9)]
        if len(m) != 1:
            return None
        mp[v] = m[0]
    if len(set(mp.values())) != len(mp) or len(mp) != 3:
        return None
    return tuple(sorted(mp.items()))


def external_reference(zf: zipfile.ZipFile, dates: list) -> dict:
    """Automated reference volumes (mL) per tool, (case_id, region); mapping identification and checks."""
    rec = {"deepbratumia": {}, "hdglio": {}}
    raw = {}
    for cid, patient, date in dates:
        base = f"Imaging/{patient}/{date}/"
        b = zip_bytes(zf, base + DBT_SEG)
        j = zip_bytes(zf, base + DBT_JSON)
        h = zip_bytes(zf, base + HDG_SEG)
        e = {}
        if b is not None:
            e["dbt"] = label_counts(b)
            try:
                e["dbt_json"] = class_volumes(json.loads(j.decode("utf-8"))) if j is not None else {}
            except Exception:  # noqa: BLE001
                e["dbt_json"] = {}
        if h is not None:
            e["hdg"] = label_counts(h)
        raw[cid] = e
    # ---- DeepBraTumIA mapping
    maps = [dbt_mapping_at(*e["dbt"], e["dbt_json"]) for e in raw.values() if "dbt" in e]
    det = [m for m in maps if m is not None]
    info = {"n_dates_with_mask": len(maps), "n_dates_mapping_determined": len(det)}
    mapping = None
    if len(det) >= 10:
        best, n = pd.Series([str(m) for m in det]).value_counts().index[0], \
            pd.Series([str(m) for m in det]).value_counts().iloc[0]
        info["modal_share"] = float(n / len(det))
        if n / len(det) >= 0.95:
            mapping = dict(next(m for m in det if str(m) == best))
    info["mapping_value_to_class"] = mapping
    vals = sorted({v for e in raw.values() if "dbt" in e for v in e["dbt"][0]})
    info["label_values_seen"] = vals
    if not maps or mapping is None or set(vals) - set(mapping) - {0}:
        info["read"] = False
        info["reason"] = "no mask" if not maps else ("label mapping not identified" if mapping is None
                                                     else f"label values {sorted(set(vals) - set(mapping) - {0})} "
                                                          "outside the identified mapping")
    else:
        info["read"] = True
        inv = {c: v for v, c in mapping.items()}
        for cid, e in raw.items():
            if "dbt" not in e:
                continue
            cnt, vox = e["dbt"]
            for reg, classes in L7_MAP["deepbratumia"].items():
                rec["deepbratumia"][(cid, reg)] = sum(cnt.get(inv[c], 0) for c in classes) * vox / 1000.0
    rec["deepbratumia_info"] = info
    # ---- HD-GLIO
    hv = sorted({v for e in raw.values() if "hdg" in e for v in e["hdg"][0]})
    hinfo = {"n_dates_with_mask": sum("hdg" in e for e in raw.values()), "label_values_seen": hv,
             "documented_labels": {"1": "non-enhancing T2/FLAIR abnormality", "2": "contrast-enhancing tumour"}}
    ok = set(hv) <= {0, 1, 2} and hinfo["n_dates_with_mask"] > 0
    if ok and mapping is not None:
        inv = {c: v for v, c in mapping.items()}
        common = [cid for cid, e in raw.items() if "hdg" in e and "dbt" in e]
        h1 = np.cbrt([raw[c]["hdg"][0].get(1, 0) * raw[c]["hdg"][1] for c in common])
        h2 = np.cbrt([raw[c]["hdg"][0].get(2, 0) * raw[c]["hdg"][1] for c in common])
        de = np.cbrt([raw[c]["dbt"][0].get(inv["enhancing"], 0) * raw[c]["dbt"][1] for c in common])
        do = np.cbrt([raw[c]["dbt"][0].get(inv["oedema"], 0) * raw[c]["dbt"][1] for c in common])
        rho = {"h2_enh": float(stats.spearmanr(h2, de)[0]), "h2_oed": float(stats.spearmanr(h2, do)[0]),
               "h1_oed": float(stats.spearmanr(h1, do)[0]), "h1_enh": float(stats.spearmanr(h1, de)[0])}
        hinfo["cross_check_spearman"] = rho
        ok = rho["h2_enh"] > rho["h2_oed"] and rho["h1_oed"] > rho["h1_enh"]
        hinfo["cross_check"] = "passed" if ok else "failed"
    else:
        hinfo["cross_check"] = "not possible (DeepBraTumIA mapping not identified)" if ok else \
            "not done (no mask or label values outside {0, 1, 2})"
    hinfo["read"] = bool(ok)
    if ok:
        for cid, e in raw.items():
            if "hdg" not in e:
                continue
            cnt, vox = e["hdg"]
            for reg, labs in L7_MAP["hdglio"].items():
                rec["hdglio"][(cid, reg)] = sum(cnt.get(v, 0) for v in labs) * vox / 1000.0
    else:
        hinfo["reason"] = "no mask, label values outside {0, 1, 2}, or failed cross-check"
    rec["hdglio_info"] = hinfo
    return rec


# ============================================================================================ block L7, other items
def full_set_mad(d_co: pd.DataFrame, d_as: pd.DataFrame, methods: list) -> dict:
    """Mean absolute difference of the full-set readings (cube root of mL) between 'as stored' and 'coreg', per
    system and region (per run, then averaged over runs), over the dates with all four sequences under both."""
    a = d_co[d_co["input_mode"] == FULL][["method", "seed", "case_id", "region", "V", "subject"]]
    b = d_as[d_as["input_mode"] == FULL][["method", "seed", "case_id", "region", "V"]]
    j = a.merge(b, on=["method", "seed", "case_id", "region"], suffixes=("_co", "_as"))
    j["ad"] = np.abs(np.cbrt(j["V_as"]) - np.cbrt(j["V_co"]))
    j["adml"] = np.abs(j["V_as"] - j["V_co"])
    out = {}
    for m in methods:
        for r in REGIONS:
            g = j[(j["method"] == m) & (j["region"] == r)]
            if g.empty:
                continue
            per_run = g.groupby("seed")["ad"].mean()
            out[f"{m}|{r}"] = {"mean_abs_diff_cuberoot_ml": float(per_run.mean()),
                               "median_abs_diff_ml": float(g.groupby("seed")["adml"].median().mean()),
                               "n_dates": int(g["case_id"].nunique()), "n_runs": int(len(per_run))}
    return out


def set_n_table(d_as: pd.DataFrame, pairs: list, P: dict, cells_S: pd.DataFrame | None, ratings: dict | None) -> pd.DataFrame:
    """Set N in full: per pair, system (run-averaged) and region: the missing sequences, as-acquired / common-subset /
    ACORN (columns naive / meet / W), the predicted cost E[R_B^2] (as-acquired) and E[(R_A - R_B)^2] (common-subset)
    of the setting from the set S moments, ratings."""
    rows = []
    for e in pairs:
        inc = e["incomplete_visit"]
        dirn = "full_first" if inc == 2 else "full_second"
        cA = case_id(e["patient"], e["date_1" if inc == 2 else "date_2"])
        cB = case_id(e["patient"], e["date_2" if inc == 2 else "date_1"])
        c = "+".join(f for f in FAMS if f in (e["visit_2"] if inc == 2 else e["visit_1"])["sequences"])
        sB = 1.0 if dirn == "full_first" else -1.0
        for (m, s), g in d_as[d_as["case_id"].isin([cA, cB])].groupby(["method", "seed"]):
            for r in REGIONS:
                gr = g[g["region"] == r].set_index(["case_id", "input_mode"])["V"]
                try:
                    mTA, mcA, mcB = (float(np.cbrt(gr.loc[(cA, FULL)])), float(np.cbrt(gr.loc[(cA, c)])),
                                     float(np.cbrt(gr.loc[(cB, c)])))
                except KeyError:
                    continue
                RA = mTA - mcA
                meet = (mcB - mcA) * sB
                b = float(P["beta"]["cube"][r][dirn])
                rows.append({"patient": e["patient"], "date_1": e["date_1"], "date_2": e["date_2"],
                             "incomplete_visit": inc, "direction": dirn, "subset_at_incomplete_visit": c,
                             "missing": "+".join(e["missing_at_incomplete"]), "method": m, "seed": s, "region": r,
                             "naive": meet - sB * RA, "meet": meet, "W": meet - sB * b * RA})
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t = t.groupby(["patient", "date_1", "date_2", "incomplete_visit", "direction", "subset_at_incomplete_visit",
                   "missing", "method", "region"], as_index=False)[["naive", "meet", "W"]].mean()
    if cells_S is not None and len(cells_S):
        k = cells_S.set_index(["method", "region", "subset", "direction"])
        t["pred_cost_naive_E_RB2_setS"] = [k["plf_naive"].get((m, r, c, dd), np.nan) for m, r, c, dd in
                                           zip(t["method"], t["region"], t["subset_at_incomplete_visit"], t["direction"])]
        t["pred_cost_meet_E_RA_minus_RB_2_setS"] = [k["plf_meet"].get((m, r, c, dd), np.nan) for m, r, c, dd in
                                                    zip(t["method"], t["region"], t["subset_at_incomplete_visit"],
                                                        t["direction"])]
    if ratings is not None:
        t["rating_date_1"] = [ratings.get((p, a), "") for p, a in zip(t["patient"], t["date_1"])]
        t["rating_date_2"] = [ratings.get((p, b), "") for p, b in zip(t["patient"], t["date_2"])]
    t.insert(0, "status", NOV + " (set N, protocol as stored)")
    return t


# ============================================================================================ expert reference
def rhuh_descriptive(d: pd.DataFrame, ref: dict, pairs: list, P: dict) -> dict:
    """The main statistics against an expert reference on the given pairs, with intervals; descriptive only."""
    V, log = compute(with_target_ref(d, ref), P, pairs, with_c6=True)
    out = main_rule_stats(V, RHUH_LABEL)
    out["log"] = log
    return out


# ============================================================================================ report
def jsonable(o):
    return CR.jsonable(o)


def fmt(r):
    return CR.fmt(r)


def write_report(out: Path, res: dict, meta: dict, label: str):
    H = res.get("L5", {})
    L = [f"# {label}", "", f"Written {meta['date_end']} by "
         "results/analysis/change_fusion/frozen/confirm_rule_c_lumiere.py "
         f"(sha256 {meta['script_sha256'][:16]}...). Pairs: {meta.get('n_pairs_S')} (set S, "
         f"{meta.get('n_patients_S')} patients). Target of L5: F (no reference).", "",
         "## L5 (protocol coreg, cube root, 504 settings, change in pooled MSE against F, 95 % CI)", "",
         "| item | rule | value | verdict |", "|---|---|---|---|"]
    for k in ("CL1", "CL2", "CL3"):
        r = H.get(k, {})
        L.append(f"| {k} | {CR.md(r.get('rule', ''))} | {fmt(r) if 'point' in r else 'n/a'} | {r.get('verdict')} |")
    c4 = H.get("CL4", {})
    L.append(f"| CL4 | {CR.md(c4.get('rule', ''))} | Spearman {c4.get('spearman', float('nan')):.3f}; ratio of sums "
             f"{c4.get('ratio_of_sums_lumiere_over_brats', float('nan')):.3f} (no verdict) | {c4.get('verdict')} |")
    c5 = H.get("CL5", {})
    if c5:
        L.append("| CL5 | ACORN vs as-acquired (-20 %) / ACORN vs common-subset (0), Holm | "
                 f"{fmt(c5['W_vs_naive'])} (Holm p "
                 f"{c5['W_vs_naive']['p_holm']:.4f}); {fmt(c5['W_vs_meet'])} (Holm p {c5['W_vs_meet']['p_holm']:.4f}) "
                 f"| {c5.get('verdict')} |")
    c6 = H.get("CL6", {})
    if c6:
        L.append(f"| CL6 | {CR.md(c6.get('rule', ''))} | {fmt(c6)}; difference from ACORN with the BraTS weights "
                 f"{CR.fmt_pp(c6['difference_from_frozen_W'])} (no verdict) | {c6.get('verdict')} |")
    c7 = (res.get("L6") or {}).get("CL7", {})
    L += ["", "## L6", "", f"CL7: {c7.get('rule', '')}: " + (
        f"{c7.get('point', float('nan')):+.3f} [{c7.get('lo95', float('nan')):+.3f}, {c7.get('hi95', float('nan')):+.3f}]"
        if "point" in c7 else "") + f" -- {c7.get('verdict')}", "",
          f"Eligible pairs {res.get('L6', {}).get('n_pairs_eligible')}, PD {res.get('L6', {}).get('n_PD')}; the AUROC "
          "of every estimator and system is in the JSON (reported without verdict).", "",
          "## L7 (reported without verdict) and the rest", "",
          "See results_rule_C_lumiere.json: 'L7' ('as stored', full-set differences, external automated reference, "
          "set N, first-date pairs, the dedicated networks and the full-set-only control) and "
          "'exploratory_beyond_addendum_1'.", ""]
    try:  # a summary of two L7 items; the JSON holds every value
        L7 = res.get("L7") or {}
        a = L7.get("as_stored_L5_statistics")
        if isinstance(a, dict) and "CL1" in a:
            L += ["L7, every statistic of L5 under protocol 'as stored' (no verdict):", "",
                  "| item | value |", "|---|---|"]
            L += [f"| {k} | {fmt(a[k])} |" for k in ("CL1", "CL2", "CL3")]
            L.append(f"| CL4 | Spearman {a['CL4'].get('spearman', float('nan')):.3f}; ratio of sums "
                     f"{a['CL4'].get('ratio_of_sums_lumiere_over_brats', float('nan')):.3f} |")
            L.append(f"| CL5 | {fmt(a['CL5']['W_vs_naive'])} (Holm p {a['CL5']['W_vs_naive']['p_holm']:.4f}); "
                     f"{fmt(a['CL5']['W_vs_meet'])} (Holm p {a['CL5']['W_vs_meet']['p_holm']:.4f}) |")
            L.append(f"| CL6 | {fmt(a['CL6'])}; difference from ACORN with the BraTS weights "
                     f"{CR.fmt_pp(a['CL6']['difference_from_frozen_W'])} |")
            L.append("")
        else:
            L += [f"L7 'as stored': {a if a is not None else L7.get('as_stored')}", ""]
        e = L7.get("dedicated_and_full_set_only_control")
        if isinstance(e, dict):
            L += ["L7, the dedicated networks and the full-set-only control (protocol coreg, 84 settings each, no "
                  "verdict):", "", "| system | ACORN vs as-acquired | ACORN vs common-subset | ACORN-R vs common-subset |",
                  "|---|---|---|---|"]
            for m in CR.EXTRA:
                v = e.get(m) or {}
                L.append(f"| {m} | " + " | ".join(fmt(v.get(f"{x}_vs_{y}")) for x, y in CR.RULE_CMP) + " |"
                         if "W_vs_naive" in v else f"| {m} | {CR.md(v.get('status', 'not read'))} | | |")
            L.append("")
        else:
            L += [f"L7 dedicated networks and full-set-only control: {e}", ""]
    except Exception as ex:  # noqa: BLE001 -- the report summary never stops the analysis
        L += [f"(L7 summary not rendered: {type(ex).__name__}; see the JSON)", ""]
    (out / "REPORT_rule_C_LUMIERE.md" if label == LABEL else out / f"REPORT_{meta.get('tag', 'dry')}.md").write_text(
        "\n".join(L))


# ============================================================================================ main
def reading(a) -> int:
    install_audit()
    fz = check_freeze_lumiere()
    P = json.loads(CR.PARAMS.read_text())
    disc = fz["discovery_E_RB2_cells"]["values"]
    if MARKER.exists():
        raise SystemExit(f"{CR.rel(MARKER)} exists: the LUMIERE analysis has already been run; refused")
    miss = precheck_names("coreg")
    if miss:
        raise SystemExit(f"refused before the analysis: no usable coreg LUMIERE readings for {miss} (names, mtimes and "
                         "column headers only; no readings opened; no marker written)")
    bad7 = {r: precheck_names("coreg", (r,)) for r in RUNS_L7}   # the same check, one further run at a time
    miss7 = [m for r in RUNS_L7 for m in bad7[r]]                # '<run>' (missing / stale) or '<run> (columns)'
    # a further run that failed the check for any reason is not loaded below (either protocol), so that with
    # --l7-runs-not-read the analysis runs with those runs reported as not read and cannot stop on such a file
    # after the marker
    skip7 = tuple(r for r in RUNS_L7 if bad7[r])
    runs_read = tuple(r for r in RUNS if r not in skip7)
    l7_flag = bool(getattr(a, "l7_runs_not_read", False))
    if miss7 and not l7_flag:
        raise SystemExit(f"refused before the analysis: no usable coreg LUMIERE readings for the further runs {miss7} "
                         "(the dedicated networks and the full-set-only control); to run the analysis with them "
                         "reported as not read, call with --l7-runs-not-read (recorded in the marker); names, "
                         "mtimes and column headers only; no readings opened; no marker written")
    t0 = time.time()
    date_start = CR.date_stamp()
    with open(MARKER, "x") as f:
        json.dump({"reading_taken": CR.date_stamp(), "argv": sys.argv, "host": socket.gethostname(),
                   "freeze_lumiere_sha256": sha256(FREEZE_L), "script_sha256": sha256(Path(__file__)),
                   "pairs_sha256": sha256(PAIRS), "params_sha256": sha256(CR.PARAMS),
                   "l7_runs_without_usable_readings": miss7, "l7_runs_not_read_flag": l7_flag,
                   "l7_runs_not_loaded": list(skip7)}, f, indent=1)
    _MODE["lumiere_open"] = True
    OUT.mkdir(parents=True, exist_ok=True)
    pj = json.loads(PAIRS.read_text())
    res = {"label": LABEL, "status": {"L5": "hypotheses CL1-CL6 with verdicts (CL6's difference without)",
                                      "L6": "CL7 with verdict; the rest reported without verdict",
                                      "L7": NOV, "exploratory_beyond_addendum_1": EXPL}}
    log: list = []
    # ---- readings
    d_co, f_co = load_readings("coreg", runs=runs_read)
    try:
        d_as, f_as = load_readings("as_stored", runs=runs_read)
    except Exception as e:  # noqa: BLE001 -- the 'as stored' items are then reported as 'not read'
        d_as, f_as = pd.DataFrame(), [{"error": f"{type(e).__name__}: {e}"}]
    methods = [m for m in CR.ALLSYS if m in set(d_co["method"])]
    # ---- L5
    dF = with_target_F(d_co)
    V, lg = compute(dF, P, pj["set_S"])
    log += lg
    res["L5"] = cl_hypotheses(V, disc)
    Rp, exR = CR.reported(V)
    rp_extra = {m: Rp["per_system"].get(m) for m in CR.EXTRA}       # reported in block L7, not in the exploratory part
    for m in CR.EXTRA:
        Rp["per_system"][m] = f"{NOV}: see L7 'dedicated_and_full_set_only_control'"
    res["exploratory_beyond_addendum_1"] = {"label": EXPL, "per_system_and_cells_coreg": Rp, "more": exR}
    cells = V["cells"].assign(label=LABEL)
    cells["status"] = [CELL_STATUS[m in MULTI] for m in cells["method"]]
    cells.to_csv(OUT / "cells_S_coreg_against_F.csv", index=False)
    # ---- ratings (opened here and nowhere else)
    ratings, rinfo = None, {}
    try:
        if sha256(RATING) != RATING_SHA256:
            raise ValueError("rating table sha256 differs from the expected value")
        try:
            t = pd.read_csv(RATING, dtype=str, encoding="utf-8")
        except UnicodeDecodeError:
            t = pd.read_csv(RATING, dtype=str, encoding="latin-1")
        ratings, rinfo = parse_ratings(t)
    except Exception as e:  # noqa: BLE001 -- anything that cannot be computed is reported as not read
        rinfo = {"read": False, "reason": f"{type(e).__name__}: {e}"}
    res["rating_table"] = rinfo
    # ---- L6 / CL7
    S = structure_from_pairs(pj["set_S"])
    mats = vmats(d_co, S)
    fb = lf_fold_betas({k: v for k, v in mats.items() if k[0] in MULTI}, S)
    if ratings is not None:
        r7 = cl7(mats, S, P, fb, ratings, methods)
        res["L6"] = jsonable(r7)
    else:
        res["L6"] = {"CL7": {"verdict": "NOT READ (rating table not read: " + rinfo.get("reason", "") + ")"}}
    # ---- L7
    L7 = {"status": NOV}

    def guarded(key, fn):
        try:
            fn()
        except Exception as e:  # noqa: BLE001 -- an item that cannot be computed is reported as not read
            L7[key] = f"not read: {type(e).__name__}: {e}"

    def as_stored_items():
        Va, lg = compute(with_target_F(d_as), P, pj["set_S"])
        log.extend(lg)
        L7["as_stored_L5_statistics"] = l5_statistics_without_verdict(Va, disc, NOV + ": protocol 'as stored', "
                                                                               "every statistic of L5, against F")
        Va["cells"].assign(label=LABEL, status=NOV + ": L7, protocol 'as stored'").to_csv(
            OUT / "cells_S_as_stored_against_F.csv", index=False)
        cellsA["cells"] = Va["cells"]

    def mad_item():
        L7["full_set_as_stored_vs_coreg"] = full_set_mad(d_co, d_as, methods)

    def set_n_item():
        tN = set_n_table(d_as, pj["set_N"], P, cellsA.get("cells"), ratings)
        tN.to_csv(OUT / "set_N_as_stored.csv", index=False)
        L7["set_N"] = {"n_pairs": len(pj["set_N"]), "missing_sets": pj["counts"]["set_N_missing_sets"],
                       "n_rows_table": int(len(tN)), "table": "set_N_as_stored.csv",
                       "note": "set N under coreg: not read (no co-registered images at the incomplete date)"}

    def first_date_items():
        fN = [e for e in pj["first_date_pairs"] if e["kind"] == "one_incomplete"]
        if len(d_as) and fN:
            set_n_table(d_as, fN, P, cellsA.get("cells"), ratings).to_csv(
                OUT / "first_date_pairs_one_incomplete_as_stored.csv", index=False)
            L7["first_date_pairs_one_incomplete"] = {"n_pairs": len(fN),
                                                     "table": "first_date_pairs_one_incomplete_as_stored.csv"}
        fS = [e for e in pj["first_date_pairs"] if e["kind"] == "both_full" and e["coreg_dbt_both"]]
        if fS:
            Vf, lg = compute(dF, P, fS)
            log.extend(lg)
            L7["first_date_pairs_both_full_coreg"] = main_rule_stats(Vf, NOV + ": pairs that include the "
                                                                               "pre-operative date")

    def external_items():
        if sha256(ZIP) != ZIP_SHA256:
            raise ValueError("archive sha256 differs from the expected value")
        dates = sorted({(c, c.split("_")[1], c.split("_", 2)[2]) for c in d_co["case_id"].unique()})
        with zipfile.ZipFile(ZIP) as zf:
            ext = external_reference(zf, dates)
        L7["external_reference_info"] = {"deepbratumia": ext["deepbratumia_info"], "hdglio": ext["hdglio_info"],
                                         "label_mapping_L7": {k: {r: list(v) for r, v in m.items()}
                                                              for k, m in L7_MAP.items()}}
        for tool in ("deepbratumia", "hdglio"):
            if not ext[f"{tool}_info"]["read"]:
                L7[f"external_reference_{tool}"] = "not read: " + ext[f"{tool}_info"].get("reason", "")
                continue

            def one(tool=tool):
                Ve, lg = compute(with_target_ref(d_co, ext[tool]), P, pj["set_S"])
                log.extend(lg)
                L7[f"external_reference_{tool}"] = main_rule_stats(Ve, EXT + f" ({tool})")
                Ve["cells"].assign(label=LABEL, status=EXT + f" ({tool})").to_csv(
                    OUT / f"cells_S_coreg_external_{tool}.csv", index=False)
            guarded(f"external_reference_{tool}", one)

    cellsA: dict = {}
    if len(d_as):
        guarded("as_stored_L5_statistics", as_stored_items)
        guarded("full_set_as_stored_vs_coreg", mad_item)
        guarded("set_N", set_n_item)
    else:
        L7["as_stored"] = "not read (no 'as stored' readings)"
    guarded("first_date_pairs", first_date_items)
    guarded("external_reference", external_items)

    def extra_item():
        L7["dedicated_and_full_set_only_control"] = extra_systems_item(rp_extra, V, f_co, miss7)
    guarded("dedicated_and_full_set_only_control", extra_item)
    res["L7"] = L7
    meta = {"label": LABEL, "date_start": date_start, "date_end": CR.date_stamp(), "seconds": round(time.time() - t0, 1),
            "host": socket.gethostname(), "script_sha256": sha256(Path(__file__)), "freeze_lumiere_sha256":
            sha256(FREEZE_L), "pairs_sha256": sha256(PAIRS), "params_sha256": sha256(CR.PARAMS),
            "n_pairs_S": V["n_pairs"], "n_patients_S": V["n_patients"], "files_coreg": f_co, "files_as_stored": f_as,
            "l7_runs_without_usable_readings": miss7, "l7_runs_not_read_flag": l7_flag,
            "l7_runs_not_loaded": list(skip7),
            "methods": methods, "log": log, "environment": {"numpy": np.__version__, "pandas": pd.__version__,
                                                            "python": sys.version.split()[0]}}
    res["meta"] = meta
    (OUT / "results_rule_C_lumiere.json").write_text(json.dumps(jsonable(res), indent=1, default=str))
    (OUT / "opened_files.json").write_text(json.dumps({"label": LABEL, "all_opens_logged": OPENED}, indent=1))
    write_report(OUT, res, meta, LABEL)
    print(f"[LUMIERE] {LABEL}: written to {CR.rel(OUT)} in {time.time() - t0:.0f} s", flush=True)
    return 0


def dry_run_discovery(role: str, out_root: Path = DRY_OUT) -> dict:
    """DRY RUN, DISCOVERY DATA, NOT LUMIERE: the label-free L5 statistics against F on the BraTS discovery pairs of
    one role (consecutive time points, CR.role_structure), loaded through the guarded loader (CR.load_role)."""
    install_audit()
    P = json.loads(CR.PARAMS.read_text())
    d, files, skipped = CR.load_role(role, ("coreg",))
    d = d.drop(columns=["vol_gt_ml", "gt_empty"])  # the reference is dropped: label-free
    full = d[d["input_mode"] == FULL][["method", "seed", "case_id", "region", "V"]].rename(columns={"V": "vol_gt_ml"})
    d = d.merge(full, on=["method", "seed", "case_id", "region"], how="left")
    log: list = []
    V = CR.compute_variant(d, "cube", P, with_c6=True, with_trim=False, log=log)
    H, _ = CR.hypotheses(V)
    res = {"label": DRY, "role": role, "target": "F (the system's own complete-source change)",
           "CL1_W_vs_naive": CR.strip(CR.pooled(V, CR.sel(V, method=MULTI), "W", "naive")),
           "CL2_W_vs_meet": CR.strip(CR.pooled(V, CR.sel(V, method=MULTI), "W", "meet")),
           "CL3_G_vs_meet": CR.strip(CR.pooled(V, CR.sel(V, method=MULTI), "G", "meet")),
           "CL5": {k: CR.strip(v) if isinstance(v, dict) else v for k, v in H["C5"].items()},
           "CL6_C6_vs_meet": CR.strip(CR.pooled(V, CR.sel(V, method=MULTI), "C6", "meet")),
           "n_cells": int(len(CR.sel(V, method=MULTI))), "n_pairs": V["n_pairs"], "n_patients": V["n_patients"],
           "files": [CR.rel(f) for f in files], "skipped": skipped, "log": log}
    od = out_root / role
    od.mkdir(parents=True, exist_ok=True)
    c = V["cells"].copy()
    c.insert(0, "label", DRY)
    c.to_csv(od / "cells_coreg_cube_against_F.csv", index=False)
    (od / f"results_L5_against_F_{role}.json").write_text(json.dumps(jsonable(res), indent=1, default=str))
    (od / "opened_files.json").write_text(json.dumps({"label": DRY, "all_opens_logged": OPENED}, indent=1))
    return {"res": res, "V": V}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ACORN change analysis on the LUMIERE cohort")
    ap.add_argument("--single-lumiere-reading", action="store_true", help="run the LUMIERE analysis (once)")
    ap.add_argument("--l7-runs-not-read", action="store_true",
                    help="run the analysis although some of the 16 further runs (dedicated networks, full-set-only "
                         "control) lack usable coreg readings (file missing, "
                         "older than its checkpoint, or its column header flagged); those runs are then not loaded "
                         "and are reported as not read (recorded in the marker and the outputs)")
    ap.add_argument("--dry-run-discovery", choices=("val", "calib"))
    ap.add_argument("--rhuh-gbm-reading", action="store_true", help="not available (no inputs configured)")
    a = ap.parse_args(argv)
    if a.rhuh_gbm_reading:
        raise SystemExit("--rhuh-gbm-reading: no inputs are configured for this option; nothing was opened")
    if a.dry_run_discovery:
        r = dry_run_discovery(a.dry_run_discovery)
        print(json.dumps(jsonable({k: v for k, v in r["res"].items() if k not in ("files", "log")}), indent=1))
        return 0
    if not a.single_lumiere_reading:
        raise SystemExit("the LUMIERE analysis runs once: call with --single-lumiere-reading; nothing was opened")
    return reading(a)


if __name__ == "__main__":
    sys.exit(main())
