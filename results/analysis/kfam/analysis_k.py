#!/usr/bin/env python
"""Analysis of the K-family evaluation files (public multi-source data): accuracy, consistency, calibration and
failure-detection claims C1-C9, computed from the per-case tables written by anvs.evaluate_kfam. The guarded loader
of this module (discover, load_eval_file, finish_dataset) is also used by the change-fusion analysis scripts.

    cd "$ACORN_REPO"
    python -I results/analysis/kfam/analysis_k.py                                 # stage 'val'
    python -I results/analysis/kfam/analysis_k.py --test --confirm-test-reading   # stage 'test'

STAGE 'val' (default) opens ONLY validation-role and calibration-role evaluation files
(runs/K_<dataset>_<method>[_s<k>]/eval_kfam/<dataset>_{val|calib}_<protocol>[_c<cond>]_cases.csv). Any attempt to open
a test-role path raises TestAccessError (file name split token 'test', 'test' in the file or folder name, a 'test'
value in the file's split column, or a case id whose manifest role is test). It fixes, before any test-role file
is read:
  * the best baseline per dataset and the best single source per method x region (C3), both on the fixed
    validation subset with the checkpoint-selection metric -> best_baseline_choice.json
    (timestamped; refused once a test stage has been opened);
  * the informativeness I(s, r) of the dedicated subset networks on the validation split and the information-poor
    subset x region settings;
  * the Mondrian split-conformal quantiles from the CALIBRATION fold (score |ln((V + c) / (V_ref + c))|, alpha 0.1
    primary / 0.2 secondary; per subset, full-set setting, per subset x C1 degradation level);
  * calibration-fitted logistic models (C6 observable-condition predictor, incremental AUROC over log volume, C9
    combined signal), the C9 alarm thresholds (calibration 95th percentile) and the volume-strata / tertile edges.
  --preview additionally runs every claim computation on the VALIDATION role (code-path check; labelled 'validation
  preview', not a test-role result). Every freeze records preview / --datasets subset / completeness; a
  preview or subset run is refused in the default freeze location (results/analysis/kfam/analysis/).
STAGE 'test' (--test) loads the frozen val-stage outputs (nothing is refitted or re-chosen) and only then opens the
test-role files; writes one tidy CSV per claim under results/analysis/kfam/analysis/ and REPORT_K.md. It runs only
from a complete, unmarked freeze that covers every dataset (freeze_problems).

Statistics: paired subject-level bootstrap (subject = group_id, e.g. the BraTS patient), 2000 draws, seed 2026,
one multinomial draw matrix per dataset x role shared by every method / protocol / setting (paired everywhere);
percentile 95 % intervals; shares with Wilson 95 % intervals; Holm over the primary equivalence family (D14) only;
everything else exploratory and unadjusted. Seeds: every statistic is computed per seed and averaged over the available seeds
inside each bootstrap draw (seed range reported). Only aggregates are written; no per-case value leaves this script.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import math
import os
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SEED = 2026
LN12 = math.log(1.2)
Z95 = 1.959963984540054
ALPHAS = (0.10, 0.20)          # 0.1 primary, 0.2 secondary
COV_OK, COV_UNDER = 0.87, 0.85  # C5 / C7 criteria
N_CAL_MIN = 20                 # C5 / C7 deferral
SWEEP = (0.10, 0.20, 0.30, 0.40)  # threshold sweep of the consistency rule
DICE_MARGIN, CONS_MARGIN = 0.02, 0.03  # equivalence margins (Dice; consistency share)
D11_DICE, D11_LN = 0.5, math.log(1.5)
BIG = 1e12
TOL = 1e-9                     # inclusive point-estimate thresholds on (differences of) shares
ROUND = 12                     # bootstrap hygiene: values rounded to 1e-12 before ranking
STATUS_TOL = 2e-3              # selection-metric recomputation vs status.json best.val_dice
FLOOR = {"lesion": 0.1, "ET": 0.1, "TC": 1.0, "WT": 1.0}  # volume floor c per region (mL)
DATASETS = {
    "brats2024_gli": {"families": ("t1n", "t1c", "t2w", "t2f"), "regions": ("WT", "TC", "ET"), "primary_region": "WT",
                      "manifest": "brats2024_gli_v2.json", "primary": "coreg", "shift": ("coreg", "unaligned"),
                      "cond_protocols": ("thick5", "unaligned", "c1"), "dedicated": True, "realistic": None},
    "msd_task01": {"families": ("t1n", "t1c", "t2w", "t2f"), "regions": ("WT", "TC", "ET"), "primary_region": "WT",
                   "manifest": "msd_task01_v3.json", "primary": "coreg", "shift": ("coreg", "unaligned"),
                   "cond_protocols": ("thick5", "unaligned", "c1"), "dedicated": False, "realistic": None},
    "isles2022": {"families": ("dwi", "adc", "flair"), "regions": ("lesion",), "primary_region": "lesion",
                  "manifest": "isles2022_v3.json", "primary": "native", "shift": ("native", "flair5"),
                  "cond_protocols": ("flair5",), "dedicated": True,
                  "realistic": ("dwi+adc", "flair", "dwi+adc+flair")},
}
VAL_SUBSETS = ROOT / "results/analysis/kfam/val_subsets_v3.json"
C1_GROUP = ["acorn_k", "hemis_k", "rfnet_k", "mmformer_k", "unet_k", "dynunet_k"]  # the any-subset systems of C1
EXPOSURE = "unet_k_full"                                                          # full-set-only training control
BASELINES = ["hemis_k", "rfnet_k", "mmformer_k", "unet_k", "dynunet_k"]           # candidates for the best baseline
ACORN = "acorn_k"                                                                 # ACORN-K (feature-fused output)
RESAMPLED = ["hemis_k", "rfnet_k", "mmformer_k", "unet_k", "dynunet_k"]           # resampled early-fusion baselines
DED = "dedicated"                                                                 # pseudo-method assembled from ded_*
EVID_BACKBONE = {"acorn_e_k": "acorn_k", "unet_e_k": "unet_k"}  # optional evidential arms -> backbone (parity, seed spread)
PARITY_KEY = ["role", "seed", "protocol", "level", "item", "input_mode", "region"]  # item = case_id # condition_k
PARITY_COLS = ["vol_pred_ml", "pred_empty", "dice"]                                       # must be bit-identical
OUTPUT = "fused"
FNAME = re.compile(r"^(?P<ds>.+?)_(?P<split>train|calib|val|test)_(?P<proto>coreg|thick5|unaligned|c1|native|flair5|"
                   r"default)(?:_c(?P<cond>.+?))?(?:_max(?P<max>\d+))?_cases\.csv$")
LEVEL = re.compile(r"^(?P<src>[a-z0-9+]+)_(?P<th>\d+(?:\.\d+)?)mm_tilt(?P<tilt>\d+(?:\.\d+)?)$")
REQUIRED = ["exp_id", "seed", "dataset", "split", "protocol", "condition", "condition_k", "case_id", "group_id",
            "subject_key", "input_mode", "n_sources", "output", "region", "dice", "gt_empty", "pred_empty",
            "vol_gt_ml", "vol_pred_ml"]
OPTIONAL = ["ref_degraded", "cond_key", "vol_ssn_lo90", "vol_ssn_hi90", "vol_ssn_logsd", "vol_ssn_relwidth",
            "vol_ssn_covered", "evid_u", "evid_conflict", "evid_conflict_pair_mean", "evid_conflict_pair_max",
            "evid_roi_src"]


class TestAccessError(RuntimeError):
    pass


class RoleError(RuntimeError):
    pass


STATE = {"stage": "val", "test_open": False, "warnings": [], "files": [], "checks": {}, "dev": False,
         "preview": False, "eval_role": "val", "amd8": [], "coreg_substituted": [], "empty_tables": {}}


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def warn(msg: str) -> None:
    print("  WARN", msg, flush=True)
    STATE["warnings"].append(msg)


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


# ============================================================================================ guard and discovery
def parse_name(path) -> dict | None:
    m = FNAME.match(os.path.basename(str(path)))
    return m.groupdict() if m else None


def is_test_path(path) -> bool:
    p = Path(str(path))
    info = parse_name(p)
    tok = re.compile(r"(^|[^a-z])test([^a-z]|$)")
    return bool((info and info["split"] == "test") or tok.search(p.name.lower()) or tok.search(p.parent.name.lower()))


def guard(path) -> None:
    if is_test_path(path) and not STATE["test_open"]:
        raise TestAccessError(f"stage '{STATE['stage']}' attempted to open a test-role path: {path}")


def discover(runs_root: Path, roles: tuple, allow_max: bool = False) -> list:
    """Evaluation files of the K runs whose split token is in ``roles``. Test-role names are never returned unless
    the test stage is open (they are not opened either way here)."""
    out = []
    for f in sorted(glob.glob(str(runs_root / "K_*" / "eval_kfam" / "*_cases.csv"))):
        info = parse_name(f)
        if info is None or info["split"] not in roles:
            continue
        if info["split"] == "test" and not STATE["test_open"]:
            continue
        if info["max"] and not allow_max:
            warn(f"skipped partial evaluation (max-cases) {f}")
            continue
        out.append(f)
    return out


_MANIFESTS: dict = {}


def manifest(ds: str) -> dict:
    """case_id -> (role, group_id) from the split manifest (only the manifest JSON is read)."""
    if ds not in _MANIFESTS:
        p = ROOT / "data/splits/public_multimodal" / DATASETS[ds]["manifest"]
        m = json.loads(p.read_text())
        _MANIFESTS[ds] = {c["case_id"]: (c["split"], c["group_id"]) for c in m["cases"]}
    return _MANIFESTS[ds]


def method_of(exp_id: str, ds: str) -> str:
    m = re.sub(rf"^K_{re.escape(ds)}_", "", str(exp_id))
    return re.sub(r"_s\d+$", "", m)


def load_eval_file(path: str, check_manifest: bool = True) -> pd.DataFrame:
    guard(path)
    info = parse_name(path)
    hdr = pd.read_csv(path, nrows=0).columns.tolist()
    miss = [c for c in REQUIRED if c not in hdr]
    if miss:
        raise ValueError(f"{path}: evaluator columns missing {miss}")
    extra = [c for c in hdr if c in OPTIONAL or c.startswith("evid_u_") or
             re.match(r"cond_.+_(present|spacing_z)$", c)]
    d = pd.read_csv(path, usecols=REQUIRED + extra, low_memory=False)
    for c in ("case_id", "group_id", "subject_key", "input_mode", "region", "split", "exp_id", "dataset"):
        d[c] = d[c].astype(str)
    # the split-column and manifest role checks run on the FULL file (every output), and only then is the frame
    # reduced to the fused rows
    roles = set(d["split"].unique())
    if "test" in roles and not STATE["test_open"]:
        raise TestAccessError(f"{path}: split column contains 'test' in stage '{STATE['stage']}'")
    if roles - {info["split"]}:
        raise RoleError(f"{path}: split column {roles} != file role {info['split']}")
    ds = info["ds"]
    if ds not in DATASETS:
        raise ValueError(f"{path}: unknown dataset {ds}")
    if check_manifest:
        mf = manifest(ds)
        bad = [c for c in d["case_id"].unique() if c not in mf or mf[c][0] != info["split"]]
        if bad:
            tst = [c for c in bad if c in mf and mf[c][0] == "test"]
            if tst and not STATE["test_open"]:
                raise TestAccessError(f"{path}: {len(tst)} case ids of the TEST role in a {info['split']} file")
            raise RoleError(f"{path}: {len(bad)} case ids not in manifest role {info['split']} (e.g. {bad[:3]})")
        grp = d["case_id"].map(lambda c: mf[c][1])
        if (grp != d["group_id"]).any():
            raise RoleError(f"{path}: group_id differs from the manifest grouping")
    d = d[d["output"] == OUTPUT].copy()
    d["role"] = info["split"]
    d["file"] = os.path.relpath(path, ROOT) if str(path).startswith(str(ROOT)) else str(path)
    STATE["files"].append({"path": d["file"].iloc[0] if len(d) else str(path), "sha256_16": sha(path),
                           "role": info["split"], "dataset": ds, "protocol": info["proto"],
                           "condition_file": info["cond"], "n_rows_fused": int(len(d)),
                           "exp_id": d["exp_id"].iloc[0] if len(d) else None})
    return d


# ============================================================================================ derived quantities
def incons(vs, vt, c, thr):
    """Inconsistency flag with the volume floor c: both empty -> consistent; both below c -> consistent; one
    empty (other >= c) -> inconsistent; else |ln((vs + c) / (vt + c))| > thr. NaN when a volume is missing."""
    vs, vt, c = (np.asarray(x, float) for x in (vs, vt, c))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (np.abs(np.log((vs + c) / (vt + c))) > thr).astype(float)
    out = np.where(((vs <= 0) & (vt <= 0)) | ((vs < c) & (vt < c)), 0.0, np.where((vs <= 0) ^ (vt <= 0), 1.0, r))
    return np.where(np.isnan(vs) | np.isnan(vt), np.nan, out)


def incons_d7(vs, vf, c):
    """Literal vs-full ratio rule: |V_s / V_full - 1| > 0.2 (same empty / floor conventions)."""
    vs, vf, c = (np.asarray(x, float) for x in (vs, vf, c))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (np.abs(vs / np.where(vf > 0, vf, np.nan) - 1) > 0.2).astype(float)
    out = np.where(((vs <= 0) & (vf <= 0)) | ((vs < c) & (vf < c)), 0.0, np.where((vs <= 0) ^ (vf <= 0), 1.0, r))
    return np.where(np.isnan(vs) | np.isnan(vf), np.nan, out)


def prepare(d: pd.DataFrame) -> pd.DataFrame:
    ds = d["dataset"].iloc[0]
    fams = DATASETS[ds]["families"]
    d["method"] = d["exp_id"].map(lambda e: method_of(e, ds))
    d["seed"] = pd.to_numeric(d["seed"], errors="coerce").fillna(-1).astype(int)
    ck = pd.to_numeric(d["condition_k"], errors="coerce")
    d["cond_k"] = ck
    d["item"] = d["case_id"] + "#" + ck.map(lambda v: "" if pd.isna(v) else str(int(v)))
    d["level"] = np.where(d["protocol"] == "c1", d["condition"].astype(str), d["protocol"])
    d["subject"] = d["group_id"]
    for c in ("dice", "gt_empty", "pred_empty", "vol_gt_ml", "vol_pred_ml", "n_sources"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    unk = set(d["region"]) - set(FLOOR)
    if unk:
        warn(f"{ds}: regions without a volume floor {sorted(unk)} (rows dropped)")
        d = d[d["region"].isin(FLOOR)].copy()
    d["c"] = d["region"].map(FLOOR).astype(float)
    V, Vg, c = d["vol_pred_ml"], d["vol_gt_ml"], d["c"]
    d["lnr_gt"] = np.log((V + c) / (Vg + c))
    d["score"] = d["lnr_gt"].abs()                               # conformal score
    gte = d["gt_empty"] == 1
    pe = (d["pred_empty"] == 1) | (V <= 0)
    fail = np.where(gte, (V > c).astype(float), np.where(d["dice"].isna() & ~pe, np.nan,
                                                          ((d["dice"] < 0.5) | pe).astype(float)))
    d["fail"] = fail                                             # failure label
    d["off"] = (d["score"] > LN12).astype(float)                  # 'off': |ln ratio| > ln 1.2
    # observable condition: max slice spacing over the USED families (log), and the subset
    sp = []
    for f in fams:
        col = f"cond_{f}_spacing_z"
        if col in d:
            used = d["input_mode"].str.split("+").map(lambda s, f=f: f in s)
            sp.append(pd.to_numeric(d[col], errors="coerce").where(used))
    d["log_spacing"] = np.log(pd.concat(sp, axis=1).max(axis=1)) if sp else np.nan
    ev_f = [f"evid_u_{f}" for f in fams if f"evid_u_{f}" in d]
    if "evid_u" in d and d["evid_u"].notna().any():
        # U_f = U of the single used family (single-source) or the max over the used families
        cols = []
        for col in ev_f:
            f = col[len("evid_u_"):]
            used = d["input_mode"].str.split("+").map(lambda m, f=f: f in m).to_numpy(bool)
            cols.append(np.where(used, pd.to_numeric(d[col], errors="coerce").to_numpy(float), np.nan))
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                uf = np.nanmax(np.vstack(cols), 0) if cols else np.full(len(d), np.nan)
        kb = d["evid_conflict_pair_mean"] if "evid_conflict_pair_mean" in d else d.get("evid_conflict")
        sig = {"U": pd.to_numeric(d["evid_u"], errors="coerce"), "U_f": pd.Series(uf, index=d.index),
               "K_bar": pd.to_numeric(kb, errors="coerce") if kb is not None else pd.Series(np.nan, index=d.index)}
        roi_empty = d["evid_roi_src"].notna() & (d["evid_roi_src"].astype(str) != "p50") if "evid_roi_src" in d \
            else pd.Series(False, index=d.index)
        first = pe | roi_empty  # an empty reported mask is never confident (+inf)
        has = pd.to_numeric(d["evid_u"], errors="coerce").notna()  # rows that carry evidential outputs
        for k, v in sig.items():
            d[k] = v.astype(float).where(~first, np.inf).where(has & (v.notna() | first))
    else:
        for k in ("U", "U_f", "K_bar"):
            d[k] = np.nan
    d["small_vol"] = -np.log(V + c)                               # comparator (a): predicted volume
    d["log_vol"] = np.log(V + c)
    for a, b in (("vol_ssn_logsd", "ssn_logsd"), ("vol_ssn_relwidth", "ssn_relwidth")):
        d[b] = pd.to_numeric(d[a], errors="coerce") if a in d else np.nan
    return d


def add_full(d: pd.DataFrame) -> pd.DataFrame:
    """Full set per (method, seed, protocol, item) = the evaluated subset with the most sources (evaluator: the full
    AVAILABLE set); V_full joined per region; consistency flags of every non-full row."""
    key = ["dataset", "method", "seed", "protocol", "item"]
    mx = d.groupby(key)["n_sources"].transform("max")
    d["is_full"] = d["n_sources"] == mx
    full = d[d["is_full"]][key + ["region", "vol_pred_ml", "fail", "input_mode"]].rename(
        columns={"vol_pred_ml": "Vf", "fail": "fail_full", "input_mode": "full_mode"})
    full = full.drop_duplicates(key + ["region"])
    d = d.drop(columns=[c for c in ("Vf", "fail_full", "full_mode") if c in d]).merge(full, on=key + ["region"],
                                                                                        how="left")
    V, Vf, c = d["vol_pred_ml"], d["Vf"], d["c"]
    d["d_full"] = np.log((V + c) / (Vf + c))
    d["inc"] = incons(V, Vf, c, LN12)
    d["inc_d7"] = incons_d7(V, Vf, c)
    for x in SWEEP:
        d[f"inc{int(round(100 * x))}"] = incons(V, Vf, c, math.log(1 + x))
    for col in ["inc", "inc_d7"] + [f"inc{int(round(100 * x))}" for x in SWEEP]:
        d.loc[d["is_full"], col] = np.nan
    return d


def assemble_dedicated(d: pd.DataFrame) -> pd.DataFrame:
    """Pseudo-method 'dedicated': for every subset s the row of the network trained on s only (ded_<s>) evaluated
    on s; V_full from ded_<all families> on the full set (C2)."""
    ded = d[d["method"].str.startswith("ded_")]
    if ded.empty:
        return d.iloc[0:0]
    own = ded["method"].str[4:].str.replace("-", "+", regex=False)
    x = ded[ded["input_mode"] == own].copy()
    x["ded_exp"] = x["exp_id"]
    x["method"] = DED
    x["seed"] = 0
    return x


def add_seed_spread(d: pd.DataFrame) -> pd.DataFrame:
    """Comparator (b): SD over seeds of ln(V + c) for the same method, item, subset and region (2 seeds:
    |difference| / sqrt 2). Methods with one seed take the spread of their backbone (EVID_BACKBONE)."""
    key = ["dataset", "method", "protocol", "item", "input_mode", "region"]
    g = d.groupby(key)["log_vol"]
    d["seed_spread"] = g.transform("std").where(g.transform("count") >= 2)
    for m, bb in EVID_BACKBONE.items():
        sel = d["method"] == m
        if sel.any() and d.loc[sel, "seed_spread"].isna().all():
            src = d[d["method"] == bb].groupby(key[2:])["seed_spread"].first()
            if len(src):
                idx = pd.MultiIndex.from_frame(d.loc[sel, key[2:]])
                d.loc[sel, "seed_spread"] = src.reindex(idx).to_numpy()
    # a method with evidential outputs must have a seed-spread comparator (own seeds or backbone)
    for m, g in d[d["U"].notna()].groupby("method"):
        if d.loc[d["method"] == m, "seed_spread"].isna().all():
            raise RuntimeError(f"{d['dataset'].iloc[0]}: method '{m}' carries evidential columns but has no seed-spread "
                               f"source (one seed and no backbone in EVID_BACKBONE {EVID_BACKBONE} with >= 2 seeds); "
                               f"C6 comparator (b) would be missing")
    return d


def amd8_parity(d: pd.DataFrame) -> pd.DataFrame:
    """Parity check of the optional evidential arms: every arm (EVID_BACKBONE) is joined to its backbone on seed, protocol, level, case (item), subset and region (and role); any difference in predicted
    volume, empty flag or Dice -- or an arm row without a backbone row -- voids the arm, whose rows are dropped."""
    ds = d["dataset"].iloc[0]
    for arm, bb in EVID_BACKBONE.items():
        a = d[d["method"] == arm]
        if a.empty:
            continue
        b = d[d["method"] == bb]
        j = a[PARITY_KEY + PARITY_COLS].merge(b[PARITY_KEY + PARITY_COLS], on=PARITY_KEY, how="left",
                                              suffixes=("", "_bb"), indicator=True)
        unmatched = int((j["_merge"] != "both").sum())
        diffs = {}
        for c in PARITY_COLS:
            x, y = j[c].to_numpy(float), j[f"{c}_bb"].to_numpy(float)
            same = (x == y) | (np.isnan(x) & np.isnan(y))
            diffs[c] = int((~same & (j["_merge"] == "both").to_numpy()).sum())
        ok = unmatched == 0 and not any(diffs.values()) and len(j) > 0
        e = {"dataset": ds, "arm": arm, "backbone": bb, "n_arm_rows": int(len(a)), "n_joined": int(len(j) - unmatched),
             "n_unmatched": unmatched, **{f"n_diff_{c}": v for c, v in diffs.items()},
             "result": "pass" if ok else "void",
             "roles": " ".join(sorted(a["role"].unique()))}
        STATE["amd8"].append(e)
        if not ok:
            warn(f"{ds}: evidential arm {arm} fails the parity check against {bb} ({e}); arm dropped")
            d = d[d["method"] != arm].copy()
    return d


def coreg_substitute(d: pd.DataFrame) -> pd.DataFrame:
    """At a C1 level, a subset without a degraded family takes
    its coreg row of the same method (run), seed, role, case and region; the copy carries protocol 'c1', the level and
    the item's condition_k, and from_coreg = True. V_full is then joined by add_full from the degraded full set of
    that level."""
    d["from_coreg"] = False
    c1 = d[d["protocol"] == "c1"]
    if c1.empty:
        return d
    ds = d["dataset"].iloc[0]
    co = d[d["protocol"] == "coreg"]
    add = []
    for (e, s, r, L), g in c1.groupby(["exp_id", "seed", "role", "level"]):
        lv = parse_level(L)
        if not lv:
            warn(f"{ds} {e} {r}: c1 level '{L}' not parseable; no coreg substitution")
            continue
        degr = set(lv[0].split("+"))
        src = co[(co["exp_id"] == e) & (co["seed"] == s) & (co["role"] == r)]
        src = src[[not (set(m.split("+")) & degr) for m in src["input_mode"]]]
        src = src[~src["input_mode"].isin(set(g["input_mode"]))]  # never replaces an evaluated c1 row
        items = g.drop_duplicates("item")[["case_id", "condition_k", "cond_k", "item"]]
        if src.empty:
            continue
        x = src.drop(columns=["condition_k", "cond_k", "item"]).merge(items, on="case_id", how="inner")
        if x.empty:
            continue
        x["protocol"], x["condition"], x["level"], x["from_coreg"] = "c1", L, L, True
        add.append(x)
        STATE["coreg_substituted"].append({"dataset": ds, "exp_id": e, "seed": int(s), "role": r, "level": L,
                                           "n_items": int(x["item"].nunique()),
                                           "subsets": " ".join(sorted(x["input_mode"].unique())), "n_rows": len(x)})
    return pd.concat([d] + add, ignore_index=True) if add else d


def finish_dataset(d: pd.DataFrame) -> pd.DataFrame:
    """Prepared rows of one dataset -> analysis frame: duplicates, region check, evidential-arm parity, coreg
    substitution at C1 levels, dedicated pseudo-method, full-set join, seed spread (used by load_roles and the tests)."""
    d = prepare(d)
    ds = d["dataset"].iloc[0]
    key = ["exp_id", "role", "protocol", "item", "input_mode", "region"]
    dup = d.duplicated(key, keep="last")
    if dup.any():
        warn(f"{ds}: {int(dup.sum())} duplicate rows over {key} (several files cover the same items); last kept")
        d = d[~dup].copy()
    exp_regions = set(DATASETS[ds]["regions"])
    for (m, s, r, p), g in d.groupby(["method", "seed", "role", "protocol"]):
        miss = exp_regions - set(g["region"])
        if miss:
            warn(f"{ds} {m} seed {s} {r} {p}: regions missing {sorted(miss)} (settings left empty)")
    d = amd8_parity(d)
    d = coreg_substitute(d)
    ded = assemble_dedicated(d)
    d = pd.concat([d, ded], ignore_index=True) if len(ded) else d
    d = add_full(d)
    return add_seed_spread(d)


# ============================================================================================ statistics
def wilson(k, n, z=Z95):
    if n is None or n <= 0 or (isinstance(n, float) and math.isnan(n)):
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    cc = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(max(p * (1 - p) / n + z * z / (4 * n * n), 0)) / den
    return max(0.0, cc - h), min(1.0, cc + h)


def holm(p: list) -> list:
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj.tolist()


def ci(a):
    a = np.asarray(a, float)
    b = a[1:][~np.isnan(a[1:])]
    if len(b) < 10 or np.isnan(a[0]):
        return float(a[0]), float("nan"), float("nan")
    return float(a[0]), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def le_tol(a, b) -> bool:
    """a <= b with the tolerance TOL (a value exactly on an inclusive boundary passes)."""
    return bool(a <= b + TOL)


def ge_tol(a, b) -> bool:
    return bool(a >= b - TOL)


def lt_tol(a, b) -> bool:
    """a < b strictly, beyond the tolerance (a value exactly on the boundary does not count as below it)."""
    return bool(a < b - TOL)


def spear_usable(x: np.ndarray, y: np.ndarray):
    """Bootstrap hygiene: Spearman of (x, y) after rounding to 1e-12; None for a constant (after
    rounding) or non-finite input, or a non-finite statistic."""
    x, y = np.round(np.asarray(x, float), ROUND), np.round(np.asarray(y, float), ROUND)
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))) or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    r = spearmanr(x, y).statistic
    return float(r) if np.isfinite(r) else None


def boot_summary(bs: list, n_requested: int) -> dict:
    """Percentile 95 % CI over the usable draws (constant resamples and non-finite statistics already dropped)."""
    bs = [b for b in bs if b is not None and np.isfinite(b)]
    lo, hi = (np.percentile(bs, [2.5, 97.5]) if len(bs) >= 10 else (np.nan, np.nan))
    return {"rho_lo": float(lo), "rho_hi": float(hi), "n_draws_usable": len(bs), "n_draws_requested": n_requested}


def ci90(a):
    b = np.asarray(a, float)[1:]
    b = b[~np.isnan(b)]
    return (float(np.percentile(b, 5)), float(np.percentile(b, 95))) if len(b) >= 10 else (np.nan, np.nan)


class Boot:
    """One multinomial draw matrix per dataset x role over the subjects present (row 0 = point estimate)."""

    def __init__(self, subjects, n_boot: int, tag: str):
        self.subj = sorted(set(subjects))
        self.pos = {s: i for i, s in enumerate(self.subj)}
        h = int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng([SEED, h])
        n = len(self.subj)
        C = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(np.float64) if n else np.zeros((n_boot, 0))
        self.C = np.vstack([np.ones((1, n)), C])

    def W(self, subjects) -> np.ndarray:
        return self.C[:, [self.pos[s] for s in subjects]]


def seed_points(g: pd.DataFrame, col: str) -> list:
    return [float(s[col].mean()) for _, s in g.groupby("seed") if s[col].notna().any()]


def item_mean(g: pd.DataFrame, col: str) -> pd.Series:
    """Seed-mean value per item (missing seeds skipped)."""
    return g.groupby("item")[col].mean()


def share_row(g: pd.DataFrame, col: str) -> dict:
    v = item_mean(g, col).dropna()
    n, k = int(len(v)), float(v.sum())
    lo, hi = wilson(k, n)
    sp = seed_points(g, col)
    return {"n": n, "k": k, "share": k / n if n else np.nan, "wilson_lo": lo, "wilson_hi": hi,
            "n_seeds": len(sp), "seed_min": min(sp) if sp else np.nan, "seed_max": max(sp) if sp else np.nan}


def nanmean0(a: np.ndarray) -> np.ndarray:
    """nanmean over axis 0 without the all-NaN RuntimeWarning."""
    ok = ~np.isnan(a)
    cnt = ok.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, np.where(ok, a, 0).sum(0) / np.maximum(cnt, 1), np.nan)


def wauroc(y: np.ndarray, s: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Weighted AUROC for every row of W (ties shared, +inf ranked last)."""
    m = ~np.isnan(s) & ~np.isnan(y)
    y, s, W = y[m].astype(bool), np.where(np.isinf(s[m]), BIG, s[m]), W[:, m]
    if y.sum() == 0 or y.sum() == len(y):
        return np.full(W.shape[0], np.nan)
    o = np.argsort(s, kind="mergesort")
    s, y, W = s[o], y[o], W[:, o]
    st = np.r_[0, np.nonzero(np.diff(s))[0] + 1]
    gp = np.add.reduceat(W * y, st, axis=1)
    gn = np.add.reduceat(W * (~y), st, axis=1)
    P, N = gp.sum(1), gn.sum(1)
    cn = np.cumsum(gn, 1) - gn
    with np.errstate(invalid="ignore", divide="ignore"):
        return (gp * (cn + 0.5 * gn)).sum(1) / (P * N)


def wauroc_subjects(y: np.ndarray, s: np.ndarray, sidx: np.ndarray, C: np.ndarray) -> np.ndarray:
    """The same weighted AUROC as :func:`wauroc` with row weights = subject multiplicities, computed exactly through
    the subject x subject matrix M[a, b] = sum over positives of a and negatives of b of 1[s_i > s_j] + 0.5 1[tie]:
    AUROC_draw = w' M w / ((w' pos)(w' neg)). ``C`` = draw matrix over all subjects, ``sidx`` = subject index per row."""
    m = ~np.isnan(s) & ~np.isnan(y)
    y, s, sidx = y[m].astype(bool), np.where(np.isinf(s[m]), BIG, s[m]), sidx[m]
    if y.sum() == 0 or y.sum() == len(y):
        return np.full(C.shape[0], np.nan)
    u, loc = np.unique(sidx, return_inverse=True)
    S = len(u)
    ps, pl = s[y], loc[y]
    M = np.zeros((S, S))
    neg_s, neg_l = s[~y], loc[~y]
    for bj in range(S):
        nb = np.sort(neg_s[neg_l == bj])
        if nb.size == 0:
            continue
        lt = np.searchsorted(nb, ps, "left")
        le = np.searchsorted(nb, ps, "right")
        M[:, bj] = np.bincount(pl, weights=lt + 0.5 * (le - lt), minlength=S)
    W = C[:, u]
    npos = np.bincount(pl, minlength=S).astype(float)
    nneg = np.bincount(neg_l, minlength=S).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.einsum("ka,ab,kb->k", W, M, W) / ((W @ npos) * (W @ nneg))


def conformal_q(s: np.ndarray, alpha: float) -> float:
    """ceil((n + 1)(1 - alpha))-th smallest calibration score; +inf when that rank exceeds n."""
    s = np.sort(np.asarray(s, float)[~np.isnan(np.asarray(s, float))])
    n = len(s)
    k = math.ceil((n + 1) * (1 - alpha))
    return float(s[k - 1]) if 0 < k <= n else float("inf")


def tost(draws: np.ndarray, margin: float) -> dict:
    """Equivalence by two one-sided bootstrap tests: p = max(P*(d <= -m), P*(d >= m)) with (1 + #) / (B + 1)."""
    b = draws[1:][~np.isnan(draws[1:])]
    if len(b) < 10:
        return {"p_tost": np.nan}
    pl = (1 + np.sum(b <= -margin)) / (len(b) + 1)
    pu = (1 + np.sum(b >= margin)) / (len(b) + 1)
    return {"p_lower": float(pl), "p_upper": float(pu), "p_tost": float(max(pl, pu))}


def fmt(x, nd=3):
    return "-" if x is None or (isinstance(x, float) and (math.isnan(x))) else f"{x:.{nd}f}"


# ============================================================================================ loading a role
def load_roles(runs_root: Path, roles: tuple, args) -> dict:
    """{dataset: prepared DataFrame} of every evaluation file of ``roles`` (fused rows)."""
    parts: dict = {}
    for f in discover(runs_root, roles, args.allow_max):
        info = parse_name(f)
        if info["ds"] not in DATASETS or (args.datasets and info["ds"] not in args.datasets):
            continue
        parts.setdefault(info["ds"], []).append(load_eval_file(f, check_manifest=not args.dev))
    return {ds: finish_dataset(pd.concat(ps, ignore_index=True)) for ds, ps in parts.items()}


def discovered_datasets(runs_root: Path, role: str) -> set:
    """Datasets for which evaluation-file NAMES of ``role`` exist (names only; nothing is opened)."""
    out = set()
    for f in glob.glob(str(runs_root / "K_*" / "eval_kfam" / "*_cases.csv")):
        info = parse_name(f)
        if info and info["split"] == role and info["ds"] in DATASETS:
            out.add(info["ds"])
    return out


def inventory(data: dict, tag: str, out: Path) -> pd.DataFrame:
    rows = []
    for ds, d in data.items():
        for (r, p, m), g in d.groupby(["role", "protocol", "method"]):
            seeds = sorted(g["seed"].unique().tolist())
            per_seed = {s: g[g["seed"] == s]["item"].nunique() for s in seeds}
            rows.append({"dataset": ds, "role": r, "protocol": p, "method": m, "seeds": " ".join(map(str, seeds)),
                         "n_seeds": len(seeds), "items_per_seed": " ".join(str(per_seed[s]) for s in seeds),
                         "n_items_union": g["item"].nunique(), "n_subjects": g["subject"].nunique(),
                         "regions": " ".join(sorted(g["region"].unique())),
                         "n_subsets": g["input_mode"].nunique(), "n_gt_empty_rows": int((g["gt_empty"] == 1).sum()),
                         "has_ssn": bool(g["ssn_logsd"].notna().any()), "has_evid": bool(g["U"].notna().any())})
            if len(set(per_seed.values())) > 1:
                warn(f"{ds} {r} {p} {m}: seeds cover different numbers of items {per_seed} (per-seed statistics "
                     f"over the items each seed has; seed means over available seeds)")
    t = pd.DataFrame(rows)
    t.to_csv(out / f"files_inventory_{tag}.csv", index=False)
    pd.DataFrame(STATE["files"]).to_csv(out / f"files_opened_{tag}.csv", index=False)
    return t


def boots(data: dict, n_boot: int) -> dict:
    return {(ds, r): Boot(g["subject"].unique(), n_boot, f"{ds}|{r}") for ds, d in data.items()
            for r, g in d.groupby("role")}


# ============================================================================================ stage 'val': choices
def fixed_val_ids(ds: str) -> list:
    return list(json.loads(VAL_SUBSETS.read_text())["datasets"][ds]["case_ids"])


def d1_metric(g: pd.DataFrame) -> float:
    """Checkpoint-selection metric = evaluate_kfam.validate 'dice': mean over subsets of the mean over regions
    of the case-mean Dice (empty reference regions excluded)."""
    x = g[(g["gt_empty"] != 1) & g["dice"].notna()]
    if x.empty:
        return float("nan")
    per = x.groupby(["input_mode", "region"])["dice"].mean().groupby(level=0).mean()
    return float(per.mean())


def status_best(runs_root: Path, exp: str):
    p = runs_root / exp / "status.json"
    try:
        return float(json.loads(p.read_text())["best"]["val_dice"])
    except Exception:
        return None


def choose(val: dict, runs_root: Path, out: Path) -> tuple[dict, pd.DataFrame]:
    """Best baseline per dataset and best single source per method x region (C3), on the fixed validation subset
    with the checkpoint-selection metric; primary protocol."""
    res, rows = {}, []
    for ds, d in val.items():
        cfg = DATASETS[ds]
        ids = set(fixed_val_ids(ds))
        if STATE["dev"] and not ids & set(d["case_id"]):
            warn(f"{ds}: --dev and no fixed validation case in the files: every validation case used for the choice")
            ids = set(d[d["role"] == "val"]["case_id"])
        v = d[(d["role"] == "val") & (d["protocol"] == cfg["primary"]) & d["case_id"].isin(ids) &
              ~d["method"].str.startswith("ded_") & (d["method"] != DED)]
        mets = {}
        for (m, s, e), g in v.groupby(["method", "seed", "exp_id"]):
            n_found = g["case_id"].nunique()
            if n_found < len(ids):
                warn(f"{ds} {e}: {n_found} of the {len(ids)} fixed validation cases evaluated")
            val_d = d1_metric(g)
            sb = status_best(runs_root, e)
            mets.setdefault(m, []).append({"seed": int(s), "exp_id": e, "d1_metric": val_d, "n_cases": n_found,
                                           "status_best_val_dice": sb})
            adiff = abs(val_d - sb) if sb is not None and not math.isnan(val_d) else None
            if sb is None:   # status.json cross-check
                warn(f"{ds} {e}: status.json best.val_dice missing; selection metric {val_d:.6f} not cross-checked")
            elif adiff is None or adiff > STATUS_TOL:
                warn(f"{ds} {e}: selection metric {val_d:.6f} differs from status.json best.val_dice {sb:.6f} by "
                     f"{adiff if adiff is not None else 'nan'} (> {STATUS_TOL})")
            rows.append({"dataset": ds, "kind": "d1_metric", "method": m, "seed": int(s), "exp_id": e,
                         "region": "", "input_mode": "", "value": val_d, "n_cases": n_found,
                         "status_best_val_dice": sb, "abs_diff_vs_status": adiff,
                         "status_check": "missing" if sb is None else ("ok" if adiff is not None and
                                                                       adiff <= STATUS_TOL else "above 2e-3")})
        seedmean = {m: float(np.nanmean([x["d1_metric"] for x in L])) for m, L in mets.items()}
        cands = {m: seedmean[m] for m in BASELINES if m in seedmean and not math.isnan(seedmean[m])}
        best = max(cands, key=cands.get) if cands else None
        singles = {}
        for (m, r), g in v[v["n_sources"] == 1].groupby(["method", "region"]):
            x = g[(g["gt_empty"] != 1) & g["dice"].notna()]
            per = x.groupby(["input_mode", "seed"])["dice"].mean().groupby(level=0).mean()
            for mode, val_ in per.items():
                rows.append({"dataset": ds, "kind": "single_source_dice", "method": m, "seed": None, "exp_id": "",
                             "region": r, "input_mode": mode, "value": float(val_), "n_cases": x["case_id"].nunique()})
            if len(per):
                singles.setdefault(m, {})[r] = {"best_single": str(per.idxmax()),
                                                "dice_by_source": {k: float(w) for k, w in per.items()}}
        res[ds] = {"protocol": cfg["primary"], "fixed_validation_ids": len(ids),
                   "metric": "mean over subsets of the mean over regions of the case-mean Dice",
                   "methods": mets, "seed_mean": seedmean, "baseline_candidates": BASELINES,
                   "baselines_present": sorted(cands), "baselines_missing": [m for m in BASELINES if m not in cands],
                   "complete": len(cands) == len(BASELINES), "best_baseline": best,
                   "best_single_source": singles}
    return res, pd.DataFrame(rows)


def informativeness(val: dict) -> pd.DataFrame:
    """I(s, r) = validation Dice and median |ln((V_hat + c) / (V + c))| of the dedicated network
    trained on s (validation split, primary protocol); information-poor if Dice < 0.5 or median > ln 1.5."""
    rows = []
    for ds, d in val.items():
        x = d[(d["method"] == DED) & (d["role"] == "val") & (d["protocol"] == DATASETS[ds]["primary"])]
        for (s, r), g in x.groupby(["input_mode", "region"]):
            ne = g[(g["gt_empty"] != 1) & g["dice"].notna()]
            both = g[(g["vol_pred_ml"] > 0) & (g["vol_gt_ml"] > 0)]
            dice = float(ne["dice"].mean()) if len(ne) else np.nan
            med = float(g["score"].median()) if len(g) else np.nan
            rows.append({"dataset": ds, "input_mode": s, "n_sources": int(g["n_sources"].iloc[0]), "region": r,
                         "ded_exp": g["ded_exp"].iloc[0], "n_cases": g["item"].nunique(), "n_dice": len(ne),
                         "I_dice": dice, "I_median_abs_ln_floor": med,
                         "I_median_abs_ln_exact_both_nonempty": float(np.abs(np.log(both["vol_pred_ml"] /
                                                                                    both["vol_gt_ml"])).median())
                         if len(both) else np.nan,
                         "info_poor": bool((dice < D11_DICE) or (med > D11_LN)) if not (math.isnan(dice) and
                                                                                      math.isnan(med)) else None,
                         "wording": "dedicated reference (one seed, reduced budget): a lower bound on what the "
                                    "subset supports"})
    return pd.DataFrame(rows)


# ============================================================================================ stage 'val': calibration
def parse_level(level: str):
    m = LEVEL.match(str(level))
    return (m["src"], float(m["th"]), float(m["tilt"])) if m else None


def calib_quantiles(cal: dict) -> pd.DataFrame:
    """Mondrian split-conformal quantiles from the calibration fold (score |ln((V + c) / (V_ref + c))|):
    scheme 'subset' (configuration-only, primary protocol), 'full_cell' (the full-set quantile applied to every
    subset, C5), 'subset_x_level' (condition-aware, C7: per C1 level or per protocol), 'subset_pooled_cond'
    (configuration-only pooled over the calibration conditions, C7 secondary), 'loco_*' (held-out level)."""
    rows = []

    def add(ds, m, s, mode, r, scheme, level, sc, target=None, held=None):
        sc = np.asarray(sc, float)
        sc = sc[~np.isnan(sc)]
        e = {"dataset": ds, "method": m, "seed": int(s), "input_mode": mode, "region": r, "scheme": scheme,
             "level": level, "target_level": target, "held_in": held, "n_cal": int(len(sc))}
        for a in ALPHAS:
            e[f"q_{int(a * 100)}"] = conformal_q(sc, a) if len(sc) else np.nan
        rows.append(e)

    for ds, d in cal.items():
        x = d[(d["role"] == "calib") & (d["method"] != "") & ~d["method"].str.startswith("ded_")]
        prim = DATASETS[ds]["primary"]
        p = x[x["level"] == prim]
        for (m, s, mode, r), g in p.groupby(["method", "seed", "input_mode", "region"]):
            add(ds, m, s, mode, r, "subset", prim, g["score"])
        for (m, s, r), g in p[p["is_full"]].groupby(["method", "seed", "region"]):
            add(ds, m, s, "FULL", r, "full_cell", prim, g["score"])
        c = x[x["level"] != prim]
        for (m, s, mode, r, lv), g in c.groupby(["method", "seed", "input_mode", "region", "level"]):
            add(ds, m, s, mode, r, "subset_x_level", lv, g["score"])
        c1 = c[c["protocol"] == "c1"]
        for (m, s, mode, r), g in c1.groupby(["method", "seed", "input_mode", "region"]):
            add(ds, m, s, mode, r, "subset_pooled_cond", "c1_all", g["score"])
            lv = {L: parse_level(L) for L in g["level"].unique()}
            # LOCO excludes the two-source degradation levels (source containing '+')
            lv = {L: v for L, v in lv.items() if v and "+" not in v[0]}
            for L, (src, th, tilt) in lv.items():
                held = {"loco_thickness": [K for K, (s2, t2, l2) in lv.items() if s2 == src and l2 == tilt and
                                           th == 5.0 and t2 in (3.0, 7.0)],
                        "loco_tilt": [K for K, (s2, t2, l2) in lv.items() if s2 == src and t2 == th and tilt == 10.0
                                      and l2 == 0.0],
                        "loco_source": [K for K, (s2, t2, l2) in lv.items() if src == "t1c" and s2 == "t2f" and
                                        t2 == th and l2 == tilt]}
                for scheme, H in held.items():
                    if H:
                        add(ds, m, s, mode, r, scheme, "+".join(sorted(H)), g[g["level"].isin(H)]["score"],
                            target=L, held="+".join(sorted(H)))
    return pd.DataFrame(rows)


def weighted_conformal_q(v: np.ndarray, W: np.ndarray, alpha: float) -> np.ndarray:
    """conformal_q for every row of the multiplicity matrix W ([B, n], columns aligned with the SORTED scores v):
    the ceil((n_w + 1)(1 - alpha))-th smallest score of the resampled set (n_w = sum of weights); +inf beyond n_w."""
    cw = np.cumsum(W, 1)
    nw = cw[:, -1]
    k = np.ceil((nw + 1) * (1 - alpha))  # same arithmetic as conformal_q (row of ones = point estimate)
    idx = (cw < k[:, None]).sum(1)
    out = np.full(W.shape[0], np.inf)
    ok = (k <= nw) & (idx < len(v))
    out[ok] = v[idx[ok]]
    return out


def mondrian_q_boot(cal: dict, info: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    """CI of the Spearman between the dedicated-network informativeness I(s) (fixed,
    validation) and the Mondrian quantile q(s) (alpha 0.1, configuration-only, primary protocol), by bootstrap over
    CALIBRATION subjects: in every draw q is recomputed per subset and seed from the resampled calibration scores and
    averaged over seeds (+inf treated as missing, as for the point estimate); constant resamples (after rounding to
    1e-12) and non-finite statistics are dropped and the number of usable draws is reported."""
    rows = []
    if info is None or info.empty:
        return pd.DataFrame()
    for ds, d in cal.items():
        I = info[info["dataset"] == ds]
        x = d[(d["role"] == "calib") & (d["level"] == DATASETS[ds]["primary"]) & ~d["method"].str.startswith("ded_")
              & (d["method"] != DED)]
        if I.empty or x.empty:
            continue
        bt = Boot(x["subject"].unique(), n_boot, f"{ds}|calib")
        for (m, r), g in x.groupby(["method", "region"]):
            Ir = I[I["region"] == r].set_index("input_mode")
            Q = {}
            for mode, h in g.groupby("input_mode"):
                per = []
                for _, hs in h.groupby("seed"):
                    hs = hs[hs["score"].notna()]
                    if hs.empty:
                        continue
                    o = np.argsort(hs["score"].to_numpy(float), kind="mergesort")
                    v = hs["score"].to_numpy(float)[o]
                    W = bt.W(hs["subject"].to_numpy()[o])
                    per.append(weighted_conformal_q(v, W, ALPHAS[0]))
                if per:
                    P = np.vstack(per)
                    Q[mode] = nanmean0(np.where(np.isinf(P), np.nan, P))
            common = [s for s in Ir.index if s in Q and not np.isnan(Q[s][0])]
            if len(common) < 4:
                continue
            M = np.vstack([Q[s] for s in common]).T  # [B + 1, n_subsets]; row 0 = point
            for ix in ("I_dice", "I_median_abs_ln_floor"):
                xv = Ir.loc[common, ix].to_numpy(float)
                pt = spear_usable(xv, M[0])
                bs = [spear_usable(xv, row) for row in M[1:]]
                rows.append({"dataset": ds, "method": m, "region": r, "width_or_u": "mondrian_q (calibration)",
                             "informativeness": ix, "n_subsets": len(common), "rho_boot_point": pt,
                             "n_calib_subjects": len(bt.subj), **boot_summary(bs, n_boot),
                             "ci_source": "bootstrap over calibration subjects (q recomputed per subset per draw)"})
    return pd.DataFrame(rows)


def standardise_fit(X: pd.DataFrame):
    mu = X.mean()
    sd = X.std(ddof=0).replace(0, 1).fillna(1)
    return mu, sd


def lr_prepare(d: pd.DataFrame, feats: list, spec: dict | None = None):
    X = pd.DataFrame(index=d.index)
    for f in feats:
        if f.startswith("mode="):
            X[f] = (d["input_mode"] == f[5:]).astype(float)
        elif f.startswith("region="):
            X[f] = (d["region"] == f[7:]).astype(float)
        else:
            X[f] = d[f].astype(float)
    if spec is None:
        fin = X.replace([np.inf, -np.inf], np.nan)
        spec = {"inf_fill": {f: float(np.nanmax(fin[f])) if fin[f].notna().any() else 0.0 for f in feats},
                "fill": {f: float(np.nanmedian(fin[f])) if fin[f].notna().any() else 0.0 for f in feats}}
    for f in feats:
        X[f] = X[f].replace([np.inf], spec["inf_fill"][f]).replace([-np.inf], np.nan).fillna(spec["fill"][f])
    return X, spec


def fit_lr(d: pd.DataFrame, feats: list, endpoint: str) -> dict | None:
    """Logistic regression (standardised features, L2, C = 1, lbfgs), calibration-fold fitted."""
    from sklearn.linear_model import LogisticRegression

    d = d[d[endpoint].notna()]
    if len(d) < 20 or d[endpoint].nunique() < 2:
        return None
    X, spec = lr_prepare(d, feats)
    mu, sd = standardise_fit(X)
    Z = ((X - mu) / sd).to_numpy(float)
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(Z, d[endpoint].to_numpy(int))
    return {"features": feats, "endpoint": endpoint, "mu": mu.to_dict(), "sd": sd.to_dict(), **spec,
            "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]), "n": int(len(d)),
            "events": int(d[endpoint].sum())}


def lr_score(d: pd.DataFrame, p: dict) -> np.ndarray:
    X, _ = lr_prepare(d, p["features"], p)
    Z = (X - pd.Series(p["mu"])) / pd.Series(p["sd"])
    return Z.to_numpy(float) @ np.asarray(p["coef"]) + p["intercept"]  # logit (monotone in the probability)


def available_feats(d: pd.DataFrame, cands: list) -> list:
    return [f for f in cands if f in d and d[f].replace([np.inf, -np.inf], np.nan).notna().mean() >= 0.5]


def fit_models(cal: dict) -> dict:
    """Per dataset x method (seeds pooled), calibration fold, all calibration conditions:
    obs_<ep>: observable-condition predictor (log predicted volume, log max slice spacing of the used families,
    subset and region indicators); vol_<ep>: log volume only; inc_<sig>_<ep>: log volume + one signal (incremental
    AUROC); combined: C9 combined signal (failure endpoint)."""
    out: dict = {}
    for ds, d in cal.items():
        x = d[(d["role"] == "calib") & ~d["method"].str.startswith("ded_") & (d["method"] != DED)]
        for m, g in x.groupby("method"):
            modes = sorted(g["input_mode"].unique())
            regs = sorted(g["region"].unique())
            dummies = [f"mode={k}" for k in modes[1:]] + [f"region={r}" for r in regs[1:]]
            fits = {}
            for ep in ("fail", "off"):
                obs = ["log_vol"] + (["log_spacing"] if g["log_spacing"].notna().any() else []) + dummies
                fits[f"obs_{ep}"] = fit_lr(g, obs, ep)
                fits[f"vol_{ep}"] = fit_lr(g, ["log_vol"], ep)
                for sig in available_feats(g, ["U", "U_f", "K_bar", "seed_spread", "ssn_logsd"]):
                    fits[f"inc_{sig}_{ep}"] = fit_lr(g, ["log_vol", sig], ep)
            ev = available_feats(g, ["U", "U_f", "K_bar"])
            comb = ["log_vol"] + (ev if ev else available_feats(g, ["ssn_logsd", "seed_spread"]))
            fits["combined"] = fit_lr(g, comb, "fail")
            out.setdefault(ds, {})[m] = {k: v for k, v in fits.items() if v is not None}
    return out


def alarm_thresholds(cal: dict, models: dict) -> pd.DataFrame:
    """C9: calibration 95th percentile of the combined signal per method x subset x region (primary protocol)."""
    rows = []
    for ds, d in cal.items():
        prim = DATASETS[ds]["primary"]
        for m, fits in models.get(ds, {}).items():
            if "combined" not in fits:
                continue
            g = d[(d["method"] == m) & (d["level"] == prim)].copy()
            if g.empty:
                continue
            g["comb"] = lr_score(g, fits["combined"])
            for (mode, r), h in g.groupby(["input_mode", "region"]):
                rows.append({"dataset": ds, "method": m, "input_mode": mode, "region": r, "n_cal": len(h),
                             "p95": float(np.percentile(h["comb"], 95))})
    return pd.DataFrame(rows)


def strata_edges(cal: dict, cache_root: Path, use_cache: bool) -> dict:
    """Volume strata: ET / lesion fixed 1 / 5 / 20 mL; WT / TC tertiles of the training-role reference volumes
    (cache meta targets_ml; fallback: calibration-role reference volumes). C6 size tertiles: tertiles of the
    non-empty calibration-role reference volumes."""
    out = {}
    for ds, d in cal.items():
        e = {"strata": {}, "c6_tertiles": {}, "strata_source": {}}
        trainv: dict = {}
        if use_cache:
            try:
                for cid, (role, _) in manifest(ds).items():
                    if role != "train":
                        continue
                    p = cache_root / ds / cid / "meta.json"
                    if p.exists():
                        for r, v in (json.loads(p.read_text()).get("targets_ml") or {}).items():
                            trainv.setdefault(r, []).append(float(v))
            except Exception as exc:  # noqa: BLE001
                warn(f"{ds}: training volumes unavailable ({exc}); strata from calibration volumes")
        for r in DATASETS[ds]["regions"]:
            cv = d[(d["region"] == r) & (d["role"] == "calib") & d["is_full"]].drop_duplicates("item")["vol_gt_ml"]
            if r in ("ET", "lesion"):
                e["strata"][r] = [1.0, 5.0, 20.0]
                e["strata_source"][r] = "fixed"
            else:
                tv = [v for v in trainv.get(r, []) if v > 0]
                src = tv if len(tv) >= 30 else cv[cv > 0].tolist()
                e["strata"][r] = np.percentile(src, [100 / 3, 200 / 3]).tolist() if len(src) else []
                e["strata_source"][r] = "training-role tertiles (cache meta)" if len(tv) >= 30 else \
                    "calibration-role tertiles (fallback)"
            nz = cv[cv > 0]
            e["c6_tertiles"][r] = np.percentile(nz, [100 / 3, 200 / 3]).tolist() if len(nz) >= 3 else []
        out[ds] = e
    return out


def stratum(v: pd.Series, edges: list) -> pd.Series:
    if not edges:
        return pd.Series("all", index=v.index)
    lab = []
    bins = [-np.inf] + list(edges) + [np.inf]
    for i in range(len(bins) - 1):
        lab.append(f"({fmt(bins[i], 1)},{fmt(bins[i + 1], 1)}]")
    return pd.cut(v, bins, labels=lab).astype(str)


# ============================================================================================ claim helpers
def item_vals(g: pd.DataFrame, col: str) -> pd.DataFrame:
    """Seed-mean value per item (seeds that lack the item are skipped) with the item's subject."""
    if g.empty:
        return pd.DataFrame(columns=["v", "subject"])
    x = g.groupby("item").agg(v=(col, "mean"), subject=("subject", "first"))
    return x[x["v"].notna()]


def jn(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    return a.merge(b, left_index=True, right_index=True, how="inner", suffixes=("_a", "_b"))


def wmean(x: pd.DataFrame, bt: Boot) -> np.ndarray:
    if len(x) == 0:
        return np.full(bt.C.shape[0], np.nan)
    W = bt.W(x["subject"].to_numpy())
    return W @ x["v"].to_numpy(float) / W.sum(1)


def diff_draws(a: pd.DataFrame, b: pd.DataFrame, bt: Boot):
    j = jn(a, b)
    if j.empty:
        return np.full(bt.C.shape[0], np.nan), 0
    x = pd.DataFrame({"v": j["v_a"] - j["v_b"], "subject": j["subject_a"]})
    return wmean(x, bt), len(j)


def ci_cols(prefix: str, draws, extra90: bool = False) -> dict:
    pt, lo, hi = ci(draws)
    e = {prefix: pt, f"{prefix}_lo": lo, f"{prefix}_hi": hi}
    if extra90:
        e[f"{prefix}_lo90"], e[f"{prefix}_hi90"] = ci90(draws)
    return e


def claim_methods(d: pd.DataFrame) -> pd.DataFrame:
    return d[~d["method"].str.startswith("ded_")]


def eval_rows(data: dict, role: str) -> dict:
    return {ds: claim_methods(d[d["role"] == role]) for ds, d in data.items()}


VERDICTS: list = []


def verdict(claim: str, dataset: str, outcome: str, detail: str, label: str = "claim") -> None:
    # every verdict entry carries the role it was computed on and the preview flag
    VERDICTS.append({"claim": claim, "dataset": dataset, "outcome": outcome, "detail": detail, "label": label,
                     "role": STATE.get("eval_role"), "preview": bool(STATE.get("preview"))})


# ============================================================================================ accuracy and consistency
CELL = ["method", "protocol", "level", "input_mode", "region"]


def wilson_vec(k: pd.Series, n: pd.Series) -> tuple:
    lo, hi = zip(*[wilson(float(a), float(b)) for a, b in zip(k, n)]) if len(k) else ((), ())
    return list(lo), list(hi)


def cell_shares(x: pd.DataFrame, cols: list, keys: list) -> pd.DataFrame:
    """Per setting: n items, k = sum of the item-level seed-mean flags, share, Wilson; per-seed range of col[0]."""
    im = x.groupby(keys + ["item"])[cols].mean()
    g = im.groupby(level=keys)
    t = g[cols].mean().add_prefix("share_")
    t["n"] = g[cols[0]].count()
    t["k"] = g[cols[0]].sum()
    t["wilson_lo"], t["wilson_hi"] = wilson_vec(t["k"], t["n"])
    sp = x.groupby(keys + ["seed"])[cols[0]].mean().groupby(level=keys)
    t["n_seeds"], t["seed_min"], t["seed_max"] = sp.count(), sp.min(), sp.max()
    return t


def accuracy_table(ev: dict, bt: dict, role: str) -> pd.DataFrame:
    rows = []
    for ds, d in ev.items():
        b = bt[(ds, role)]
        ne = d[d["gt_empty"] != 1]
        im_d = ne.groupby(CELL + ["item"]).agg(v=("dice", "mean"), subject=("subject", "first"))
        im_l = d.groupby(CELL + ["item"]).agg(v=("lnr_gt", "mean"), subject=("subject", "first"),
                                              score=("score", "mean"), fp=("vol_pred_ml", "mean"),
                                              ge=("gt_empty", "max"))
        base = d.groupby(CELL).agg(n_sources=("n_sources", "first"), is_full=("is_full", "all"),
                                   n_items=("item", "nunique"), n_seeds=("seed", "nunique"))
        sh = cell_shares(d, ["fail", "off"], CELL)
        dsp = ne.groupby(CELL + ["seed"])["dice"].mean().groupby(level=CELL)
        dmin, dmax = dsp.min(), dsp.max()
        gd = dict(iter(im_d.groupby(level=CELL)))
        for key, gl in im_l.groupby(level=CELL):
            e = dict(zip(["dataset", "role"] + CELL, (ds, role) + key))
            e.update(base.loc[key].to_dict())
            e["n_gt_empty"] = int((gl["ge"] == 1).sum())
            x = gd.get(key)
            x = x[x["v"].notna()] if x is not None else pd.DataFrame(columns=["v", "subject"])
            e.update(ci_cols("dice_mean", wmean(x, b)))
            e["dice_median"] = float(x["v"].median()) if len(x) else np.nan
            e["dice_seed_min"], e["dice_seed_max"] = dmin.get(key, np.nan), dmax.get(key, np.nan)
            e["abs_ln_median"] = float(gl["score"].median())
            e.update(ci_cols("ln_bias", wmean(gl[["v", "subject"]].dropna(), b)))
            for col in ("fail", "off"):
                e[f"{col}_share"] = sh.loc[key, f"share_{col}"]
            e["fail_wilson_lo"], e["fail_wilson_hi"] = sh.loc[key, "wilson_lo"], sh.loc[key, "wilson_hi"]
            fp = gl[gl["ge"] == 1]["fp"]
            e["fp_volume_ml_mean_on_empty_ref"] = float(fp.mean()) if len(fp) else np.nan
            rows.append(e)
    return pd.DataFrame(rows)


def consistency_table(ev: dict, frozen: dict, role: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Vs-full consistency share per subset x region (primary rule = ln with floor; literal ratio rule; sweep 10-40 %;
    joint 2 x 2 with the failure label; limits of agreement of ln(V_s / V_full)), and per stratum of V_full."""
    out, sout = [], []
    sweep = [f"inc{int(round(100 * x))}" for x in SWEEP]
    for ds, d in ev.items():
        nf = d[~d["is_full"]].copy()
        if nf.empty:
            continue
        ok = nf["inc"].notna() & nf["fail"].notna()
        for nm, a_, f_ in (("cn", 0, 0), ("cf", 0, 1), ("in_", 1, 0), ("if_", 1, 1)):
            nf[nm] = ((nf["inc"] == a_) & (nf["fail"] == f_)).astype(float).where(ok)
        both = (nf["vol_pred_ml"] > 0) & (nf["Vf"] > 0)
        nf["lnexact"] = np.log(nf["vol_pred_ml"].where(both) / nf["Vf"].where(both))
        t = cell_shares(nf, ["inc", "inc_d7"] + sweep + ["cn", "cf", "in_", "if_"], CELL)
        t = t.rename(columns={"share_inc": "share", "share_inc_d7": "share_d7_literal",
                              **{f"share_{c}": f"share_gt{c[3:]}" for c in sweep},
                              "share_cn": "joint_consistent_nofail", "share_cf": "joint_consistent_failed",
                              "share_in_": "joint_inconsistent_nofail", "share_if_": "joint_inconsistent_failed"})
        im = nf.groupby(CELL + ["item"])[["d_full", "lnexact"]].mean().groupby(level=CELL)
        t["loa_bias"], t["loa_sd"] = im["d_full"].mean(), im["d_full"].std()
        t["loa_lo"], t["loa_hi"] = t["loa_bias"] - 1.96 * t["loa_sd"], t["loa_bias"] + 1.96 * t["loa_sd"]
        t["loa_exact_n"], t["loa_exact_bias"], t["loa_exact_sd"] = im["lnexact"].count(), im["lnexact"].mean(), \
            im["lnexact"].std()
        t["n_sources"] = nf.groupby(CELL)["n_sources"].first()
        t = t.reset_index()
        t.insert(0, "role", role)
        t.insert(0, "dataset", ds)
        out.append(t)
        edges = frozen["edges"].get(ds, {}).get("strata", {})
        # ONE stratum per item, from the item's seed-mean predicted full-set volume V_full
        vfm = nf.groupby(CELL + ["item"])["Vf"].transform("mean")
        st = pd.Series("all", index=nf.index)
        for r, e in edges.items():
            sel = nf["region"] == r
            if sel.any():
                st[sel] = stratum(vfm[sel], e)
        nf["stratum_mL"] = st
        s2 = cell_shares(nf, ["inc"], CELL + ["stratum_mL"]).rename(columns={"share_inc": "share"}).reset_index()
        tot = s2.groupby(CELL)[["n", "k"]].sum()
        ref = t.set_index(CELL)[["n", "k"]].reindex(tot.index)
        assert (tot["n"].to_numpy() == ref["n"].to_numpy()).all() and np.allclose(
            tot["k"].to_numpy(float), ref["k"].to_numpy(float), atol=1e-9), \
            f"{ds}: stratum counts do not sum to the setting counts"
        s2.insert(0, "stratum_by", "V_full (model's full-set volume)")
        s2.insert(0, "role", role)
        s2.insert(0, "dataset", ds)
        sout.append(s2)
    return (pd.concat(out, ignore_index=True) if out else pd.DataFrame(),
            pd.concat(sout, ignore_index=True) if sout else pd.DataFrame())


def pairwise_table(ev: dict, role: str) -> pd.DataFrame:
    """Pairwise rule over all unordered subset pairs (incl. the full set): max/min > 1.2 with the volume floor
    (symmetric |ln((V_s + c) / (V_t + c))| > ln 1.2), same empty / floor conventions; non-C1 protocols."""
    rows = []
    for ds, d in ev.items():
        x = d[d["protocol"] != "c1"]
        for (m, p, r), g in x.groupby(["method", "protocol", "region"]):
            piv = g.pivot_table(index=["seed", "item", "subject"], columns="input_mode", values="vol_pred_ml",
                                aggfunc="first")
            c = FLOOR[r]
            modes = list(piv.columns)
            for a, b_ in combinations(modes, 2):
                f = incons(piv[a].to_numpy(), piv[b_].to_numpy(), np.full(len(piv), c), LN12)
                t = pd.DataFrame({"v": f}, index=piv.index).reset_index()
                t = t[~np.isnan(t["v"])]
                iv = t.groupby("item")["v"].mean()
                n, k = len(iv), float(iv.sum())
                lo, hi = wilson(k, n)
                rows.append({"dataset": ds, "role": role, "method": m, "protocol": p, "region": r, "subset_a": a,
                             "subset_b": b_, "n_sources_a": a.count("+") + 1, "n_sources_b": b_.count("+") + 1,
                             "n": n, "share": k / n if n else np.nan, "wilson_lo": lo, "wilson_hi": hi})
    return pd.DataFrame(rows)


# ============================================================================================ C1, C2, C3, D14
def single_cells(d: pd.DataFrame) -> list:
    x = d[(d["n_sources"] == 1) & ~d["is_full"]]
    return sorted(set(zip(x["input_mode"], x["region"])))


def c1_exposure(ev: dict, bt: dict, role: str) -> pd.DataFrame:
    rows = []
    for ds, d in ev.items():
        b = bt[(ds, role)]
        for p, dp in d[d["protocol"] != "c1"].groupby("protocol"):
            cells = single_cells(dp)
            meds, per = {}, {}
            for m in C1_GROUP + [EXPOSURE]:
                g = dp[dp["method"] == m]
                if g.empty:
                    continue
                cell = {}
                for mode, r in cells:
                    h = g[(g["input_mode"] == mode) & (g["region"] == r)]
                    if len(h):
                        cell[(mode, r)] = item_vals(h, "inc")
                if not cell:
                    continue
                dr = np.vstack([wmean(v, b) for v in cell.values()])
                meds[m] = np.nanmedian(dr, 0)
                per[m] = cell
                rows.append({"dataset": ds, "role": role, "protocol": p, "kind": "method_median", "method": m,
                             "vs": "", "n_cells": len(cell), "n_cells_expected": len(cells),
                             "n_seeds": g["seed"].nunique(), **ci_cols("value", meds[m])})
            ms = list(meds)
            for i, a in enumerate(ms):
                for b_ in ms[i + 1:]:
                    # paired: medians over the settings both methods have, on the items both have
                    common = sorted(set(per[a]) & set(per[b_]))
                    da, db = [], []
                    for k in common:
                        j = jn(per[a][k], per[b_][k])
                        da.append(wmean(pd.DataFrame({"v": j["v_a"], "subject": j["subject_a"]}), b))
                        db.append(wmean(pd.DataFrame({"v": j["v_b"], "subject": j["subject_a"]}), b))
                    if not common:
                        continue
                    diff = np.nanmedian(np.vstack(da), 0) - np.nanmedian(np.vstack(db), 0)
                    rows.append({"dataset": ds, "role": role, "protocol": p, "kind": "difference", "method": a,
                                 "vs": b_, "n_cells": len(common), **ci_cols("value", diff)})
            if p == DATASETS[ds]["primary"] and role == STATE["eval_role"]:
                grp = {m: float(meds[m][0]) for m in C1_GROUP if m in meds}
                if len(grp) < 2 or EXPOSURE not in meds:
                    verdict("C1", ds, "not testable", f"group methods present {sorted(grp)}, exposure control "
                            f"{'present' if EXPOSURE in meds else 'missing'}")
                    continue
                spread = max(grp.values()) - min(grp.values())
                gap = float(meds[EXPOSURE][0]) - max(grp.values())
                ok = le_tol(spread, 0.05) and ge_tol(gap, 0.15)  # inclusive, tolerance 1e-9
                miss = [m for m in C1_GROUP if m not in grp]
                nse = {m: int(dp[dp["method"] == m]["seed"].nunique()) for m in list(grp) + [EXPOSURE]}
                verdict("C1", ds, "supported" if ok else "not supported",
                        f"protocol {p}; group medians (single-source vs-full inconsistency, median over subsets x "
                        f"regions) {', '.join(f'{k} {100 * v:.1f} %' for k, v in grp.items())}; spread "
                        f"{100 * spread:.1f} pp (criterion <= 5, inclusive); {EXPOSURE} "
                        f"{100 * float(meds[EXPOSURE][0]):.1f} %, gap to the worst group method {100 * gap:.1f} pp "
                        f"(criterion >= 15, inclusive); seeds per method "
                        f"{', '.join(f'{k} {v}' for k, v in nse.items())}"
                        + (f"; group methods missing {miss}" if miss else "")
                        + "; every method-to-method difference with its paired CI in C1_exposure.csv")
    return pd.DataFrame(rows)


def c2_dedicated(ev: dict, bt: dict, role: str) -> pd.DataFrame:
    rows = []
    for ds, d in ev.items():
        b = bt[(ds, role)]
        p = DATASETS[ds]["primary"]
        dp = d[d["protocol"] == p]
        dd = dp[dp["method"] == DED]
        if dd.empty:
            if role == STATE["eval_role"]:
                verdict("C2", ds, "not testable", "no dedicated subset networks" if not DATASETS[ds]["dedicated"]
                        else "dedicated networks' evaluation files missing")
            continue
        oks = []
        for mode, r in single_cells(dd):
            a = item_vals(dd[(dd["input_mode"] == mode) & (dd["region"] == r)], "inc")
            for m in C1_GROUP:
                g = dp[(dp["method"] == m) & (dp["input_mode"] == mode) & (dp["region"] == r)]
                if g.empty:
                    continue
                dr, n = diff_draws(a, item_vals(g, "inc"), b)
                e = {"dataset": ds, "role": role, "protocol": p, "input_mode": mode, "region": r, "method": m,
                     "n_common": n, "share_dedicated": float(a["v"].mean()),
                     "share_method": float(item_vals(g, "inc")["v"].mean()), **ci_cols("diff_ded_minus_method", dr)}
                e["not_worse"] = bool(e["diff_ded_minus_method_lo"] <= 0) if not math.isnan(
                    e["diff_ded_minus_method_lo"]) else None
                e["primary_region"] = r == DATASETS[ds]["primary_region"]
                rows.append(e)
                if e["primary_region"] and e["not_worse"] is not None:
                    oks.append(e["not_worse"])
        if role == STATE["eval_role"]:
            verdict("C2", ds, ("supported" if all(oks) else "not supported") if oks else "not testable",
                    f"protocol {p}, region {DATASETS[ds]['primary_region']}: {sum(oks)} of {len(oks)} subset x method "
                    f"contrasts with the CI of (dedicated - method) including 0 or below 0. Dedicated subset networks "
                    f"are a reference trained with one seed and a reduced budget (a lower bound on what a subset "
                    f"supports), not a ceiling")
    return pd.DataFrame(rows)


def c3_fusion_gain(ev: dict, bt: dict, role: str, choice: dict) -> pd.DataFrame:
    rows = []
    for ds, d in ev.items():
        b = bt[(ds, role)]
        p = DATASETS[ds]["primary"]
        bs = (choice.get(ds) or {}).get("best_single_source") or {}
        dp = d[(d["protocol"] == p) & (d["method"] != DED)]
        for m, g in dp.groupby("method"):
            for r in DATASETS[ds]["regions"]:
                sel = (bs.get(m) or {}).get(r)
                if not sel:
                    continue
                s = sel["best_single"]
                full = g[g["is_full"] & (g["region"] == r)]
                sing = g[(g["input_mode"] == s) & (g["region"] == r)]
                if full.empty or sing.empty:
                    continue
                ne = lambda x: x[x["gt_empty"] != 1]  # noqa: E731
                dd, n1 = diff_draws(item_vals(ne(full), "dice"), item_vals(ne(sing), "dice"), b)
                dl, n2 = diff_draws(item_vals(full, "score"), item_vals(sing, "score"), b)
                e = {"dataset": ds, "role": role, "protocol": p, "method": m, "region": r,
                     "best_single_on_validation": s, "n_dice": n1, "n_vol": n2,
                     **ci_cols("dice_full_minus_single", dd), **ci_cols("absln_full_minus_single", dl)}
                lo, hi = e["dice_full_minus_single_lo"], e["dice_full_minus_single_hi"]
                e["gain_reading"] = ("small (CI within +-0.02)" if lo >= -DICE_MARGIN and hi <= DICE_MARGIN else
                                     "gain > 0.02 (CI above +0.02)" if lo > DICE_MARGIN else
                                     "loss (CI below 0)" if hi < 0 else "undetermined (CI crosses the margin)") \
                    if not math.isnan(lo) else "not computable"
                rows.append(e)
    t = pd.DataFrame(rows)
    if role == STATE["eval_role"]:
        for ds in ev:
            x = t[(t["dataset"] == ds) & (t["method"] == ACORN)] if len(t) else t
            verdict("C3", ds, "reported" if len(x) else "not testable",
                    "; ".join(f"{r.region}: full - best single ({r.best_single_on_validation}) Dice "
                              f"{fmt(r.dice_full_minus_single)} [{fmt(r.dice_full_minus_single_lo)}, "
                              f"{fmt(r.dice_full_minus_single_hi)}] -> {r.gain_reading}; |ln V ratio| full - best "
                              f"single {fmt(r.absln_full_minus_single)} [{fmt(r.absln_full_minus_single_lo)}, "
                              f"{fmt(r.absln_full_minus_single_hi)}]" for r in x.itertuples())
                    or f"{ACORN} rows or validation choice missing", label="claim (paired differences)")
    return t


def d14_primary(ev: dict, bt: dict, role: str, choice: dict) -> pd.DataFrame:
    """Primary equivalence family per dataset (claim D14): (i) Dice equivalence (margin 0.02) of ACORN-K vs the best
    baseline (chosen on validation) on the full set and each single-source subset for the primary region; (ii) vs-full
    consistency share (margin 3 pp) on the single-source subsets; paired bootstrap by patient; TOST p-values; Holm
    over the family."""
    rows = []
    for ds, d in ev.items():
        b = bt[(ds, role)]
        cfg = DATASETS[ds]
        p, r = cfg["primary"], cfg["primary_region"]
        best = (choice.get(ds) or {}).get("best_baseline")
        dp = d[(d["protocol"] == p) & (d["region"] == r)]
        A, Bm = dp[dp["method"] == ACORN], dp[dp["method"] == best]
        if best is None or A.empty or Bm.empty:
            if role == STATE["eval_role"]:
                verdict("D14", ds, "not testable", f"best baseline {best}; {ACORN} rows {len(A)}; baseline rows {len(Bm)}")
            continue
        fam = []
        modes = [("FULL", A[A["is_full"]], Bm[Bm["is_full"]])] + [
            (s, A[A["input_mode"] == s], Bm[Bm["input_mode"] == s]) for s in sorted(A[A["n_sources"] == 1]
                                                                                     ["input_mode"].unique())]
        for s, a, bb in modes:
            ne = lambda x: x[x["gt_empty"] != 1]  # noqa: E731
            dr, n = diff_draws(item_vals(ne(a), "dice"), item_vals(ne(bb), "dice"), b)
            fam.append(("dice_equivalence", s, DICE_MARGIN, dr, n, float(item_vals(ne(a), "dice")["v"].mean()),
                        float(item_vals(ne(bb), "dice")["v"].mean())))
        for s, a, bb in modes[1:]:
            dr, n = diff_draws(item_vals(a, "inc"), item_vals(bb, "inc"), b)
            fam.append(("consistency_equivalence", s, CONS_MARGIN, dr, n, float(item_vals(a, "inc")["v"].mean()),
                        float(item_vals(bb, "inc")["v"].mean())))
        out = []
        for kind, s, mg, dr, n, va, vb in fam:
            e = {"dataset": ds, "role": role, "protocol": p, "region": r, "test": kind, "input_mode": s,
                 "acorn": ACORN, "best_baseline": best, "margin": mg, "n_common": n, "value_acorn": va,
                 "value_baseline": vb, **ci_cols("diff", dr, extra90=True), **tost(dr, mg)}
            out.append(e)
        adj = holm([e["p_tost"] if not math.isnan(e["p_tost"]) else 1.0 for e in out])
        for e, a in zip(out, adj):
            e["p_holm"] = a
            e["equivalent_holm"] = bool(a < 0.05)
            e["ci_includes_0"] = bool(e["diff_lo"] <= 0 <= e["diff_hi"]) if not math.isnan(e["diff_lo"]) else None
            e["ci95_exceeds_margin"] = bool(e["diff_lo"] < -e["margin"] or e["diff_hi"] > e["margin"]) \
                if not math.isnan(e["diff_lo"]) else None
            cons_ = e["test"] == "consistency_equivalence"
            # the margin note applies to the 3 pp consistency items only; such an item whose 95 % interval exceeds
            # the margin is descriptive and not counted as equivalent
            e["descriptive_ci95_beyond_margin"] = bool(cons_ and e["ci95_exceeds_margin"])
            e["counted_equivalent"] = bool(e["equivalent_holm"] and not e["descriptive_ci95_beyond_margin"]
                                           and ds != "isles2022")
            notes = []
            if ds == "isles2022":
                notes.append("descriptive dataset: an interval including 0 is not read as equivalence")
            if e["descriptive_ci95_beyond_margin"]:
                notes.append("95 % interval exceeds the 3 pp margin: descriptive, not equivalence")
            e["reading_note"] = "; ".join(notes)
            e["family_size"] = len(out)
            rows.append(e)
        if role == STATE["eval_role"]:
            nse = {m: int(dp[dp["method"] == m]["seed"].nunique()) for m in (ACORN, best)}
            items = "; ".join(
                f"{e['test'].split('_')[0]} {e['input_mode']}: diff {fmt(e['diff'])} [{fmt(e['diff_lo'])}, "
                f"{fmt(e['diff_hi'])}], p_Holm {fmt(e['p_holm'])}"
                + (" (descriptive: 95 % CI beyond 3 pp, not counted)" if e["descriptive_ci95_beyond_margin"] else "")
                for e in out)
            seeds_txt = f"; seeds per method {', '.join(f'{k} {v}' for k, v in nse.items())}"
            if ds == "isles2022":
                k_ = sum(e["equivalent_holm"] for e in out)
                verdict("D14", ds, f"descriptive: {k_} of {len(out)} TOST-equivalent",
                        f"best baseline on validation: {best}; {items}; descriptive for this dataset{seeds_txt}",
                        label="primary (D14)")
            else:
                eq = sum(e["counted_equivalent"] for e in out)
                dsc = [e["input_mode"] for e in out if e["descriptive_ci95_beyond_margin"]]
                verdict("D14", ds, f"{eq} of {len(out)} equivalent after Holm"
                        + (f"; consistency items descriptive (95 % CI beyond 3 pp, not counted): {dsc}" if dsc else ""),
                        f"best baseline on validation: {best}; {items}{seeds_txt}", label="primary (D14)")
    return pd.DataFrame(rows)


# ============================================================================================ C5 / C7 / LOCO
def q_lookup(q: pd.DataFrame, scheme: str, alpha: float) -> pd.DataFrame:
    col = f"q_{int(alpha * 100)}"
    x = q[q["scheme"] == scheme][["dataset", "method", "seed", "input_mode", "region", "level", "target_level",
                                  "n_cal", col]]
    return x.rename(columns={col: "q"})


def coverage_rows(g: pd.DataFrame, extra: dict) -> dict:
    g = g.assign(cov=(g["score"] <= g["q"]).astype(float).where(g["q"].notna() & g["score"].notna()))
    sr = share_row(g, "cov")
    qq = g.groupby("seed")["q"].first()
    e = dict(extra, n=sr["n"], coverage=sr["share"], wilson_lo=sr["wilson_lo"], wilson_hi=sr["wilson_hi"],
             n_seeds=sr["n_seeds"], seed_min=sr["seed_min"], seed_max=sr["seed_max"],
             n_cal=int(g.groupby("seed")["n_cal"].first().min()) if g["n_cal"].notna().any() else 0,
             q_seed_mean=float(qq.replace(np.inf, np.nan).mean()) if len(qq) else np.nan,
             q_infinite=bool(np.isinf(qq).any()),
             median_rel_halfwidth=float(np.expm1(qq).median()) if len(qq) else np.nan)
    e["q_lt_ln1.2"] = bool(e["q_seed_mean"] < LN12) if not math.isnan(e["q_seed_mean"]) else None
    e["deferred_ncal_lt_20"] = bool(e["n_cal"] < N_CAL_MIN)
    return e


def c5_calibration(ev: dict, q: pd.DataFrame, role: str, frozen: dict) -> pd.DataFrame:
    rows = []
    for ds, d in ev.items():
        p = DATASETS[ds]["primary"]
        dp = d[(d["protocol"] == p) & (d["method"] != DED)]
        edges = frozen["edges"].get(ds, {}).get("strata", {})
        for a in ALPHAS:
            qs = q_lookup(q[q["dataset"] == ds], "subset", a).drop(columns=["level", "target_level", "dataset"])
            qf = q_lookup(q[q["dataset"] == ds], "full_cell", a).drop(columns=["input_mode", "level", "target_level",
                                                                                "dataset"])
            for scheme, j in (("mondrian_subset", dp.merge(qs, on=["method", "seed", "input_mode", "region"],
                                                           how="left")),
                              ("full_cell", dp.merge(qf, on=["method", "seed", "region"], how="left"))):
                for (m, mode, r), g in j.groupby(["method", "input_mode", "region"]):
                    base = {"dataset": ds, "role": role, "protocol": p, "alpha": a, "scheme": scheme, "method": m,
                            "input_mode": mode, "n_sources": int(g["n_sources"].iloc[0]), "region": r,
                            "stratum_mL": "all"}
                    rows.append(coverage_rows(g, base))
                    if a == ALPHAS[0] and scheme == "mondrian_subset" and r in edges:
                        for st, h in g.assign(st=stratum(g["vol_gt_ml"], edges[r])).groupby("st"):
                            rows.append(coverage_rows(h, dict(base, stratum_mL=st)))
    t = pd.DataFrame(rows)
    if role == STATE["eval_role"] and len(t):
        for ds in ev:
            x = t[(t["dataset"] == ds) & (t["alpha"] == ALPHAS[0]) & (t["stratum_mL"] == "all")]
            res = []
            under = lambda c: np.array([lt_tol(v, COV_UNDER) for v in c], bool)  # noqa: E731
            okc = lambda c: np.array([ge_tol(v, COV_OK) for v in c], bool)  # noqa: E731
            for m in sorted(x["method"].unique()):
                y = x[x["method"] == m]
                fc = y[(y["scheme"] == "full_cell") & (y["n_sources"] == 1)]
                a_ok = len(fc) > 0 and under(fc["coverage"]).mean() >= 0.5
                mo = y[(y["scheme"] == "mondrian_subset") & ~y["deferred_ncal_lt_20"]]
                b_ok = len(mo) > 0 and bool(okc(mo["coverage"]).all())
                dfr = int(y[(y["scheme"] == "mondrian_subset") & y["deferred_ncal_lt_20"]].shape[0])
                res.append((m, a_ok, b_ok, int(under(fc["coverage"]).sum()), len(fc),
                            int(okc(mo["coverage"]).sum()), len(mo), dfr))
            ok = bool(res) and all(a_ and b_ for _, a_, b_, *_ in res)
            all_def = bool(res) and all(n2 == 0 for _, _, _, _, _, _, n2, _ in res)
            # method set: every method with calibration outputs; the verdict text lists the outcome per method
            verdict("C5", ds, "deferred (every Mondrian setting has n_cal < 20)" if all_def else
                    ("supported" if ok else ("not supported" if res else "not testable")),
                    "; ".join(f"{m}: {'deferred' if n2 == 0 else ('meets' if a_ and b_ else 'does not meet')} -- "
                              f"full-set quantile under-covers {k1}/{n1} single-source settings (<0.85; needs >= "
                              f"half) -> {'yes' if a_ else 'no'}; Mondrian >= 0.87 on {k2}/{n2} settings with n_cal >= "
                              f"20 -> {'yes' if b_ else 'no'}; {dfr} settings deferred (n_cal < 20)"
                              for m, a_, b_, k1, n1, k2, n2, dfr in res))
    return t


def degraded_families(ds: str, level: str) -> set:
    lv = parse_level(level)
    if lv:
        return set(lv[0].split("+"))
    fams = DATASETS[ds]["families"]
    if level in ("thick5", "unaligned"):
        return set(fams) - {"t1c"}
    if level == "flair5":
        return {"flair"}
    return set()


def c7_condition(ev: dict, q: pd.DataFrame, role: str) -> pd.DataFrame:
    rows = []
    for ds, d in ev.items():
        prim = DATASETS[ds]["primary"]
        dc = d[(d["level"] != prim) & (d["method"] != DED)]
        if dc.empty:
            continue
        qs = q_lookup(q[q["dataset"] == ds], "subset", ALPHAS[0]).drop(columns=["level", "target_level", "dataset"])
        qp = q_lookup(q[q["dataset"] == ds], "subset_pooled_cond", ALPHAS[0]).drop(
            columns=["level", "target_level", "dataset"])
        ql = q_lookup(q[q["dataset"] == ds], "subset_x_level", ALPHAS[0]).drop(columns=["target_level", "dataset"])
        # C7 is decided over the C5 method set restricted to the runs (method, seed) that have c1 calibration outputs
        # (primary seed only); c1 evaluation rows of other runs are not used
        c1runs = set(zip(*[ql.loc[ql["level"].map(lambda L: parse_level(L) is not None), k] for k in ("method", "seed")]))
        is_c1 = dc["protocol"] == "c1"
        keep = ~is_c1 | pd.Series([(m, s) in c1runs for m, s in zip(dc["method"], dc["seed"])], index=dc.index)
        dropped = sorted({f"{m} seed {s}" for m, s in zip(dc.loc[~keep, "method"], dc.loc[~keep, "seed"])})
        if dropped:
            STATE.setdefault("c7_runs_without_c1_calib", {})[ds] = dropped
        dc = dc[keep]
        for scheme, j in (("configuration_only", dc.merge(qs, on=["method", "seed", "input_mode", "region"],
                                                           how="left")),
                          ("configuration_only_pooled_c1", dc[dc["protocol"] == "c1"].merge(
                              qp, on=["method", "seed", "input_mode", "region"], how="left")),
                          ("condition_aware", dc.merge(ql, on=["method", "seed", "input_mode", "region", "level"],
                                                       how="left"))):
            for (m, lv, mode, r), g in j.groupby(["method", "level", "input_mode", "region"]):
                aff = bool(set(mode.split("+")) & degraded_families(ds, lv))
                rows.append(coverage_rows(g, {"dataset": ds, "role": role, "alpha": ALPHAS[0], "scheme": scheme,
                                              "method": m, "level": lv, "protocol": g["protocol"].iloc[0],
                                              "input_mode": mode, "region": r, "affected": aff}))
    t = pd.DataFrame(rows)
    if role == STATE["eval_role"]:
        for ds in ev:
            x = t[(t["dataset"] == ds) & (t["protocol"] == "c1") & t["affected"]] if len(t) else t
            if x.empty:
                verdict("C7", ds, "not testable", "no C1 evaluation rows (C1 levels exist for the calibration and "
                        "test roles only)")
                continue
            res = []
            under = lambda c: np.array([lt_tol(v, COV_UNDER) for v in c], bool)  # noqa: E731
            okc = lambda c: np.array([ge_tol(v, COV_OK) for v in c], bool)  # noqa: E731
            for m in sorted(x["method"].unique()):
                y = x[x["method"] == m]
                co = y[y["scheme"] == "configuration_only"]
                ca = y[(y["scheme"] == "condition_aware") & ~y["deferred_ncal_lt_20"]]
                dfr = y[(y["scheme"] == "condition_aware") & y["deferred_ncal_lt_20"]]
                a_ok = len(co) > 0 and under(co["coverage"]).mean() >= 0.5
                b_ok = len(ca) > 0 and bool(okc(ca["coverage"]).all())
                res.append((m, a_ok, b_ok, int(under(co["coverage"]).sum()), len(co),
                            int(okc(ca["coverage"]).sum()), len(ca), sorted(dfr["level"].unique())))
            ok = all(a_ and b_ for _, a_, b_, *_ in res)
            all_def = all(n2 == 0 for _, _, _, _, _, _, n2, _ in res)
            drop = (STATE.get("c7_runs_without_c1_calib") or {}).get(ds)
            # method set: the C5 set, restricted to runs with c1 calibration outputs; the verdict text lists the
            # outcome per method
            verdict("C7", ds, "deferred (every condition-aware setting has n_cal < 20)" if all_def else
                    ("supported" if ok else "not supported"),
                    "; ".join(f"{m}: {'deferred' if n2 == 0 else ('meets' if a_ and b_ else 'does not meet')} -- "
                              f"configuration-only under-covers {k1}/{n1} affected subset x level settings (<0.85; "
                              f"needs >= half) -> {'yes' if a_ else 'no'}; condition-aware >= 0.87 on {k2}/{n2} settings -> "
                              f"{'yes' if b_ else 'no'}" + (f"; deferred levels (n_cal < 20) {dl}" if dl else "")
                              for m, a_, b_, k1, n1, k2, n2, dl in res)
                    + (f"; c1 rows of runs without c1 calibration outputs not used: {drop}"
                       if drop else ""))
    return t


def loco_table(ev: dict, q: pd.DataFrame, role: str) -> pd.DataFrame:
    """Exploratory: calibrate on held-in C1 levels, evaluate on the held-out level."""
    rows = []
    for ds, d in ev.items():
        dc = d[(d["protocol"] == "c1") & (d["method"] != DED)]
        if dc.empty:
            continue
        ql = q_lookup(q[q["dataset"] == ds], "subset_x_level", ALPHAS[0]).drop(columns=["target_level", "dataset"])
        for scheme in ("loco_thickness", "loco_tilt", "loco_source"):
            qq = q[(q["dataset"] == ds) & (q["scheme"] == scheme)][["method", "seed", "input_mode", "region",
                                                                     "target_level", "held_in", "n_cal", "q_10"]]
            if qq.empty:
                continue
            j = dc.merge(qq.rename(columns={"target_level": "level", "q_10": "q"}),
                         on=["method", "seed", "input_mode", "region", "level"], how="inner")
            ref = dc.merge(ql, on=["method", "seed", "input_mode", "region", "level"], how="left")
            for (m, lv, mode, r), g in j.groupby(["method", "level", "input_mode", "region"]):
                e = coverage_rows(g, {"dataset": ds, "role": role, "scheme": scheme, "method": m, "test_level": lv,
                                      "held_in": g["held_in"].iloc[0], "input_mode": mode, "region": r,
                                      "affected": bool(set(mode.split("+")) & degraded_families(ds, lv)),
                                      "label": "exploratory, unadjusted"})
                h = ref[(ref["method"] == m) & (ref["level"] == lv) & (ref["input_mode"] == mode) &
                        (ref["region"] == r)]
                if len(h):
                    rr = coverage_rows(h, {})
                    e["in_condition_coverage"], e["in_condition_rel_halfwidth"] = rr["coverage"], \
                        rr["median_rel_halfwidth"]
                rows.append(e)
    return pd.DataFrame(rows)


# ============================================================================================ C9 drift
def binom_upper(w: int, p: float = 0.05) -> float:
    from scipy.stats import binom
    return float(binom.ppf(0.95, w, p) / w)


def c9_drift(ev: dict, q: pd.DataFrame, frozen: dict, role: str) -> pd.DataFrame:
    """Share of cases above the calibration 95th percentile of the combined signal, per (subset, condition, region)
    setting, in consecutive windows of 20 and 30 items (case-id order); coverage shortfall = (1 - alpha) - coverage of
    the configuration-only Mondrian interval in the same window. Spearman over settings (setting = mean over its
    complete windows), CI by resampling settings (2000, seed 2026); no-drift control = primary-protocol settings."""
    rows = []
    thr = pd.DataFrame(frozen["alarm_thresholds"])
    for ds, d in ev.items():
        prim = DATASETS[ds]["primary"]
        qs = q_lookup(q[q["dataset"] == ds], "subset", ALPHAS[0]).drop(columns=["level", "target_level", "dataset"])
        for m, fits in (frozen["models"].get(ds) or {}).items():
            if "combined" not in fits or thr.empty:
                continue
            g = d[d["method"] == m].copy()
            t = thr[(thr["dataset"] == ds) & (thr["method"] == m)][["input_mode", "region", "p95"]]
            if g.empty or t.empty:
                continue
            g["comb"] = lr_score(g, fits["combined"])
            g = g.merge(t, on=["input_mode", "region"], how="inner").merge(
                qs, on=["method", "seed", "input_mode", "region"], how="left")
            g["alarm"] = (g["comb"] > g["p95"]).astype(float)
            g["cov"] = (g["score"] <= g["q"]).astype(float).where(g["q"].notna())
            for w in (20, 30):
                cells = []
                for (lv, mode, r), h in g.groupby(["level", "input_mode", "region"]):
                    al, sf, nwin = [], [], []
                    for s, hs in h.groupby("seed"):
                        hs = hs.sort_values(["case_id", "cond_k"])
                        k = len(hs) // w
                        if k == 0:
                            continue
                        a = hs["alarm"].to_numpy()[:k * w].reshape(k, w).mean(1)
                        cv = hs["cov"].to_numpy()[:k * w].reshape(k, w)
                        cvm = nanmean0(cv.T)
                        al.append(a)
                        sf.append((1 - ALPHAS[0]) - cvm)
                        nwin.append(k)
                    if not al:
                        continue
                    A, S = np.concatenate(al), np.concatenate(sf)
                    ws = spear_usable(A, S) if len(A) >= 5 else None
                    # shares and shortfalls rounded to 1e-12 before ranking
                    e = {"dataset": ds, "role": role, "method": m, "window": w, "kind": "cell", "level": lv,
                         "input_mode": mode, "region": r, "no_drift_control": lv == prim, "n_windows": int(sum(nwin)),
                         "alarm_share": round(float(np.mean(A)), ROUND),
                         "coverage_shortfall": round(float(np.nanmean(S)), ROUND) if np.isfinite(S).any() else np.nan,
                         "false_alarm_windows": float(np.mean(A > binom_upper(w))) if lv == prim else np.nan,
                         "window_spearman": ws if ws is not None else np.nan}
                    cells.append(e)
                rows.extend(cells)
                cc = pd.DataFrame(cells)
                rho = spear_usable(cc["alarm_share"], cc["coverage_shortfall"]) if len(cc) >= 5 else None
                if rho is not None:
                    x, y = cc["alarm_share"].to_numpy(float), cc["coverage_shortfall"].to_numpy(float)
                    rng = np.random.default_rng(SEED)
                    bs = []
                    for _ in range(2000):  # constant (after rounding) / non-finite draws dropped
                        i = rng.integers(0, len(x), len(x))
                        bs.append(spear_usable(x[i], y[i]))
                    bsum = boot_summary(bs, 2000)
                    ctl = cc[cc["no_drift_control"]]
                    rows.append({"dataset": ds, "role": role, "method": m, "window": w, "kind": "spearman_over_cells",
                                 "n_cells": len(cc), "rho": float(rho), **bsum,
                                 "control_alarm_share": float(ctl["alarm_share"].mean()) if len(ctl) else np.nan,
                                 "control_false_alarm_windows": float(ctl["false_alarm_windows"].mean())
                                 if len(ctl) else np.nan,
                                 "signal_features": "+".join(fits["combined"]["features"])})
    t = pd.DataFrame(rows)
    if role == STATE["eval_role"]:
        for ds in ev:
            x = t[(t["dataset"] == ds) & (t["kind"] == "spearman_over_cells")] if len(t) else t
            verdict("C9", ds, "reported" if len(x) else "not testable",
                    "; ".join(f"{r.method} w={r.window}: rho {fmt(r.rho, 2)} [{fmt(r.rho_lo, 2)}, {fmt(r.rho_hi, 2)}] "
                              f"over {int(r.n_cells)} settings ({int(r.n_draws_usable)} of {int(r.n_draws_requested)} "
                              f"bootstrap draws usable); no-drift control alarm share {fmt(r.control_alarm_share, 3)}"
                              f" ({r.signal_features})" for r in x.itertuples()) or "no combined signal / settings",
                    label="claim (Spearman over settings, CI)")
    return t


# ============================================================================================ C6 failure detection
EVID = ["U", "U_f", "K_bar"]


def c6_sets(ds: str, d: pd.DataFrame, info: pd.DataFrame) -> dict:
    prim = DATASETS[ds]["primary"]
    sets = {}
    ip = info[(info["dataset"] == ds) & (info["info_poor"] == True)] if len(info) else info  # noqa: E712
    if len(ip):
        key = set(zip(ip["input_mode"], ip["region"]))
        x = d[(d["level"] == prim)]
        sets["information_poor"] = x[[k in key for k in zip(x["input_mode"], x["region"])]]
    sets["conditions"] = d[d["level"] != prim]
    return {k: v for k, v in sets.items() if len(v)}


def auroc_seedmean(g: pd.DataFrame, sig: str, ep: str, b: Boot, mask_cols=()) -> tuple:
    per, n, ev_ = [], 0, 0
    for _, h in g.groupby("seed"):
        ok = h[ep].notna() & h[sig].notna()
        for c in mask_cols:
            ok &= h[c].notna()
        h = h[ok]
        if len(h) < 10 or h[ep].nunique() < 2:
            continue
        idx = np.array([b.pos[z] for z in h["subject"]])
        per.append(wauroc_subjects(h[ep].to_numpy(float), h[sig].to_numpy(float), idx, b.C))
        n += len(h)
        ev_ += int(h[ep].sum())
    if not per:
        return None, 0, 0
    return nanmean0(np.vstack(per)), n, ev_


def c6_failure(ev: dict, bt: dict, frozen: dict, role: str, info: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, trows = [], []
    for ds, d in ev.items():
        b = bt[(ds, role)]
        tert = frozen["edges"].get(ds, {}).get("c6_tertiles", {})
        for m, gm in d[d["method"] != DED].groupby("method"):
            fits = (frozen["models"].get(ds) or {}).get(m, {})
            gm = gm.copy()
            for ep in ("fail", "off"):
                if f"obs_{ep}" in fits:
                    gm[f"obs_{ep}"] = lr_score(gm, fits[f"obs_{ep}"])
                if f"vol_{ep}" in fits:
                    gm[f"lrvol_{ep}"] = lr_score(gm, fits[f"vol_{ep}"])
                for s in EVID + ["seed_spread", "ssn_logsd"]:
                    if f"inc_{s}_{ep}" in fits:
                        gm[f"lrinc_{s}_{ep}"] = lr_score(gm, fits[f"inc_{s}_{ep}"])
            has_ev = [s for s in EVID if gm[s].notna().any()]
            for setname, g in c6_sets(ds, gm, info).items():
                for ep in ("fail", "off"):
                    sigs = has_ev + ["small_vol", "seed_spread", "ssn_logsd"] + \
                        ([f"obs_{ep}"] if f"obs_{ep}" in g else [])
                    draws = {}
                    memo: dict = {}

                    def auc(sig, mask_cols=(), g=g, ep=ep, memo=memo):
                        ok = g[ep].notna() & g[sig].notna()
                        for c in mask_cols:
                            ok &= g[c].notna()
                        key = (sig, hashlib.sha1(ok.to_numpy().tobytes()).hexdigest())
                        if key not in memo:
                            memo[key] = auroc_seedmean(g[ok], sig, ep, b)
                        return memo[key]
                    for s in sigs:
                        if s not in g or g[s].isna().all():
                            continue
                        dr, n, k = auc(s)
                        if dr is None:
                            continue
                        draws[s] = dr
                        rows.append({"dataset": ds, "role": role, "method": m, "set": setname, "endpoint": ep,
                                     "kind": "auroc", "signal": s, "vs": "", "n_rows": n, "events": k,
                                     **ci_cols("value", dr)})
                    for s in has_ev:
                        for cmp_ in ("small_vol", "seed_spread", f"obs_{ep}"):
                            if cmp_ not in g or g[cmp_].isna().all() or s not in draws:
                                continue
                            a, n, _ = auc(s, (cmp_,))
                            c, _, _ = auc(cmp_, (s,))
                            if a is None or c is None:
                                continue
                            rows.append({"dataset": ds, "role": role, "method": m, "set": setname, "endpoint": ep,
                                         "kind": "paired_difference", "signal": s, "vs": cmp_, "n_rows": n,
                                         **ci_cols("value", a - c)})
                    # incremental AUROC over log predicted volume (calibration-fitted logistic)
                    if f"lrvol_{ep}" in g:
                        for s in has_ev + ["seed_spread", "ssn_logsd"]:
                            col = f"lrinc_{s}_{ep}"
                            if col not in g:
                                continue
                            a, n, _ = auc(col, (s,))
                            c, _, _ = auc(f"lrvol_{ep}", (s,))
                            if a is not None and c is not None:
                                trows.append({"dataset": ds, "role": role, "method": m, "set": setname,
                                              "endpoint": ep, "kind": "incremental_over_log_volume", "signal": s,
                                              "tertile": "all", "n_rows": n, **ci_cols("value", a - c),
                                              "label": "exploratory"})
                    # AUROC within reference-volume tertiles (empty references on their own)
                    for r, h in g.groupby("region"):
                        e3 = tert.get(r) or []
                        if not e3:
                            continue
                        st = np.where(h["vol_gt_ml"] <= 0, "empty_reference",
                                      np.where(h["vol_gt_ml"] <= e3[0], "T1", np.where(h["vol_gt_ml"] <= e3[1],
                                                                                       "T2", "T3")))
                        for tt, hh in h.assign(tert=st).groupby("tert"):
                            for s in has_ev + ["small_vol", "seed_spread"]:
                                if s not in hh or hh[s].isna().all():
                                    continue
                                dr, n, k = auroc_seedmean(hh, s, ep, b)
                                if dr is not None:
                                    trows.append({"dataset": ds, "role": role, "method": m, "set": setname,
                                                  "endpoint": ep, "kind": "auroc_within_tertile", "signal": s,
                                                  "region": r, "tertile": tt, "n_rows": n, "events": k,
                                                  **ci_cols("value", dr), "label": "exploratory"})
    t, tt = pd.DataFrame(rows), pd.DataFrame(trows)
    if role == STATE["eval_role"]:
        any_evid = any(d["U"].notna().any() for d in ev.values())
        if t.empty or not (t["kind"] == "paired_difference").any():
            # the reason depends on whether evidential columns exist
            verdict("C6", "all", "not testable",
                    "evidential outputs present, but too few rows or events in the evaluated sets for a paired AUROC "
                    "difference" if any_evid else
                    "no frozen evidence-head outputs (evid_u / evid_u_<f> / evid_conflict*) in the evaluation files; "
                    "comparator AUROCs are in C6_failure_detection.csv")
        else:
            for m, s, per_ds in c6_aggregate(t):
                n_ok = sum(bv for _, bv, _ in per_ds)
                verdict("C6", m, "beats trivial signals" if n_ok >= 2 else "does not beat trivial signals",
                        f"signal {s}: paired AUROC difference excludes 0 against both predicted volume and seed spread "
                        f"(in every evaluated set) on {n_ok} dataset(s) {[ds for ds, bv, _ in per_ds if bv]} of "
                        f"{len(per_ds)} (criterion >= 2); per dataset and set: "
                        + "; ".join(f"{ds} " + ", ".join(f"{st} {'yes' if v else 'no'}" for st, v in ps.items())
                                    for ds, _, ps in per_ds))
    return t, tt


def c6_aggregate(t: pd.DataFrame) -> list:
    """Per (method, signal) and dataset, the paired AUROC difference (failure endpoint) must exclude 0
    against BOTH comparators (predicted volume, seed spread) in EVERY evaluated set of that dataset (the sets in which
    the signal has an AUROC; a set without a paired row fails). Returns [(method, signal, [(dataset, beats,
    {set: beats_in_set})])]."""
    out = []
    x = t[(t["kind"] == "paired_difference") & (t["endpoint"] == "fail")]
    au = t[(t["kind"] == "auroc") & (t["endpoint"] == "fail")]
    for (m, s), g in x.groupby(["method", "signal"]):
        per_ds = []
        for ds, h in g.groupby("dataset"):
            sets = sorted(set(au[(au["dataset"] == ds) & (au["method"] == m) & (au["signal"] == s)]["set"])
                          | set(h["set"]))
            per_set = {st: all(((h["set"] == st) & (h["vs"] == c) & (h["value_lo"] > 0)).any()
                               for c in ("small_vol", "seed_spread")) for st in sets}
            per_ds.append((ds, bool(per_set) and all(per_set.values()), per_set))
        out.append((m, s, per_ds))
    return out


# ============================================================================================ informativeness
def d12_spearman(ev: dict, bt: dict, q: pd.DataFrame, info: pd.DataFrame, role: str,
                 qboot: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = []
    qboot = qboot if qboot is not None else pd.DataFrame()
    if info.empty:
        return pd.DataFrame()
    for ds, d in ev.items():
        b = bt[(ds, role)]
        I = info[info["dataset"] == ds]
        if I.empty:
            continue
        p = DATASETS[ds]["primary"]
        qs = q[(q["dataset"] == ds) & (q["scheme"] == "subset")]
        for m, g in d[(d["protocol"] == p) & (d["method"] != DED)].groupby("method"):
            for r in DATASETS[ds]["regions"]:
                Ir = I[I["region"] == r].set_index("input_mode")
                gr = g[g["region"] == r]
                ys = {}
                qq = qs[(qs["method"] == m) & (qs["region"] == r)].replace(np.inf, np.nan).groupby(
                    "input_mode")["q_10"].mean()
                if len(qq):
                    ys["mondrian_q (calibration)"] = (qq, None)
                for col, nm in (("ssn_relwidth", "SSN relative width (median)"), ("U", "U (mean, finite)")):
                    if gr[col].notna().any():
                        f = gr[np.isfinite(gr[col].astype(float))]
                        ys[nm] = (f.groupby("input_mode")[col].median() if col == "ssn_relwidth"
                                  else f.groupby("input_mode")[col].mean(), (f, col))
                for nm, (y, src) in ys.items():
                    common = [s for s in Ir.index if s in y.index and not np.isnan(y[s])]
                    if len(common) < 4:
                        continue
                    for ix in ("I_dice", "I_median_abs_ln_floor"):
                        x = Ir.loc[common, ix].to_numpy(float)
                        yy = y[common].to_numpy(float)
                        rho = spearmanr(x, yy).statistic
                        lo = hi = np.nan
                        if src is not None:  # subject bootstrap of the evaluation-role width / uncertainty
                            f, col = src
                            pre = []
                            for s in common:
                                h = f[f["input_mode"] == s]
                                v = h[col].to_numpy(float)
                                o = np.argsort(v)
                                pre.append((v[o], np.array([b.pos[z] for z in h["subject"]])[o]))
                            Ms = []
                            for v, sidx in pre:  # weighted median (SSN) or weighted mean (U) per draw
                                W = b.C[1:, sidx]
                                if col == "ssn_relwidth":
                                    cw = np.cumsum(W, 1)
                                    k = (cw < cw[:, -1:] / 2).sum(1)
                                    Ms.append(v[np.minimum(k, len(v) - 1)])
                                else:
                                    with np.errstate(invalid="ignore", divide="ignore"):
                                        Ms.append(W @ v / W.sum(1))
                            Ms = np.vstack(Ms).T  # [B, n_subsets]
                            # constant (after rounding) / non-finite draws dropped, count reported
                            bsum = boot_summary([spear_usable(x, row) for row in Ms], len(Ms))
                            ci_src = "bootstrap over evaluation-role subjects"
                        else:  # Mondrian q -> bootstrap over calibration subjects (frozen at 'val')
                            hit = qboot[(qboot["dataset"] == ds) & (qboot["method"] == m) & (qboot["region"] == r) &
                                        (qboot["informativeness"] == ix)] if len(qboot) else qboot
                            bsum = ({k: hit.iloc[0][k] for k in ("rho_lo", "rho_hi", "n_draws_usable",
                                                                  "n_draws_requested")} if len(hit) else
                                    {"rho_lo": np.nan, "rho_hi": np.nan, "n_draws_usable": 0, "n_draws_requested": 0})
                            ci_src = hit.iloc[0]["ci_source"] if len(hit) else "no calibration bootstrap available"
                        lo, hi = float(bsum["rho_lo"]), float(bsum["rho_hi"])
                        rng = np.random.default_rng(SEED)
                        perm = np.array([spearmanr(x, rng.permutation(yy)).statistic for _ in range(2000)])
                        p_one = float((1 + np.sum(perm <= rho)) / 2001) if ix == "I_dice" else \
                            float((1 + np.sum(perm >= rho)) / 2001)
                        rows.append({"dataset": ds, "role": role, "method": m, "region": r, "width_or_u": nm,
                                     "informativeness": ix, "n_subsets": len(common), "rho": float(rho),
                                     "rho_lo": lo, "rho_hi": hi, "n_draws_usable": int(bsum["n_draws_usable"]),
                                     "n_draws_requested": int(bsum["n_draws_requested"]), "ci_source": ci_src,
                                     "p_perm_one_sided_predicted": p_one,
                                     "predicted_sign": "negative" if ix == "I_dice" else "positive",
                                     "reading": informativeness_reading(ix, lo, hi)})
    t = pd.DataFrame(rows)
    if role == STATE["eval_role"]:
        for ds in ev:
            x = t[(t["dataset"] == ds) & (t["informativeness"] == "I_dice")] if len(t) else t
            xq = x[x["width_or_u"] == "mondrian_q (calibration)"] if len(x) else x
            n_inv = int((xq["reading"] == "ranks inversely").sum()) if len(xq) else 0
            # 'ranks inversely' = Spearman CI excluding 0 with the predicted negative sign, stated per method;
            # Mondrian q (primary width) CI from the calibration-subject bootstrap
            verdict("Informativeness", ds,
                    f"reported per method: Mondrian q ranks inversely for {n_inv} of {len(xq)} method x region rows"
                    if len(x) else "not testable",
                    "; ".join(f"{r.method} {r.region} {r.width_or_u}: rho {fmt(r.rho, 2)} [{fmt(r.rho_lo, 2)}, "
                              f"{fmt(r.rho_hi, 2)}] ({int(r.n_draws_usable)} of {int(r.n_draws_requested)} draws "
                              f"usable; perm p {fmt(r.p_perm_one_sided_predicted, 3)}) -> {r.reading}"
                              for r in x.itertuples())
                    or "no dedicated-network informativeness",
                    label="claim (Spearman, predicted negative; CI excluding 0)")
    return t


def informativeness_reading(ix: str, lo: float, hi: float) -> str:
    """'ranks inversely' when the 95 % CI excludes 0 with the predicted sign (negative for the
    Dice informativeness; for the |ln V| informativeness the predicted sign of the correlation is positive)."""
    if lo is None or hi is None or math.isnan(lo) or math.isnan(hi):
        return "CI not computable"
    ok = hi < 0 if ix == "I_dice" else lo > 0
    return "ranks inversely" if ok else "does not rank inversely (CI includes 0 or has the other sign)"


# ============================================================================================ subset size, nested sources, configurations
def size_and_req0(acc: pd.DataFrame, cons: pd.DataFrame, cov: pd.DataFrame, q: pd.DataFrame, info: pd.DataFrame,
                  role: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, rrows = [], []
    if acc.empty:
        return pd.DataFrame(), pd.DataFrame()
    for ds in acc["dataset"].unique():
        p = DATASETS[ds]["primary"]
        K = len(DATASETS[ds]["families"])
        a = acc[(acc["dataset"] == ds) & (acc["protocol"] == p)]
        c = cons[(cons["dataset"] == ds) & (cons["protocol"] == p)] if len(cons) else cons
        v = cov[(cov["dataset"] == ds) & (cov["scheme"] == "mondrian_subset") & (cov["alpha"] == ALPHAS[0]) &
                (cov["stratum_mL"] == "all")] if len(cov) else cov
        for (m, r, k), g in a.groupby(["method", "region", "n_sources"]):
            e = {"dataset": ds, "role": role, "method": m, "region": r, "n_sources": int(k),
                 "size_label": "full" if k == K else f"{k} source(s)", "n_subsets": len(g),
                 "dice_mean_over_subsets": float(g["dice_mean"].mean()),
                 "abs_ln_median_over_subsets": float(g["abs_ln_median"].mean()),
                 "fail_share_mean": float(g["fail_share"].mean()),
                 "fusion_specific": bool(1 < k < K) and K == 4}
            if len(c):
                cc = c[(c["method"] == m) & (c["region"] == r) & (c["n_sources"] == k)]
                e["inconsistency_share_mean"] = float(cc["share"].mean()) if len(cc) else np.nan
            if len(v):
                vv = v[(v["method"] == m) & (v["region"] == r) & (v["n_sources"] == k)]
                e["mondrian_coverage_mean"] = float(vv["coverage"].mean()) if len(vv) else np.nan
            e["label"] = "exploratory"
            rows.append(e)
        # nested source addition (Requirement 0): s c t = s + {f}, f informative for r (dedicated single-source
        # network not information-poor; every source when no dedicated networks exist)
        qs = q[(q["dataset"] == ds) & (q["scheme"] == "subset")].replace(np.inf, np.nan)
        qm = qs.groupby(["method", "input_mode", "region"])["q_10"].mean()
        I = info[info["dataset"] == ds] if len(info) else info
        for (m, r), g in a.groupby(["method", "region"]):
            dice = g.set_index("input_mode")["dice_mean"]
            pairs = []
            for s in dice.index:
                for f in DATASETS[ds]["families"]:
                    fs = s.split("+")
                    if f in fs:
                        continue
                    t = "+".join(x for x in DATASETS[ds]["families"] if x in fs or x == f)
                    if t not in dice.index:
                        continue
                    inf_row = I[(I["input_mode"] == f) & (I["region"] == r)] if len(I) else I
                    informative = (not bool(inf_row["info_poor"].iloc[0])) if len(inf_row) else True
                    if not informative:
                        continue
                    acc_fall = dice[t] < dice[s]
                    acc_fall_m = dice[t] < dice[s] - DICE_MARGIN
                    w_s, w_t = qm.get((m, s, r), np.nan), qm.get((m, t, r), np.nan)
                    widen = (w_t > w_s) if not (math.isnan(w_s) or math.isnan(w_t)) else None
                    pairs.append((acc_fall, acc_fall_m, widen))
            if pairs:
                wv = [x[2] for x in pairs if x[2] is not None]
                rrows.append({"dataset": ds, "role": role, "method": m, "region": r, "n_nested_pairs": len(pairs),
                              "informative_rule": "dedicated single-source network not information-poor"
                              if len(I) else "all sources (no dedicated networks)",
                              "share_accuracy_falls": float(np.mean([x[0] for x in pairs])),
                              "share_accuracy_falls_by_gt_0.02": float(np.mean([x[1] for x in pairs])),
                              "n_pairs_with_width": len(wv),
                              "share_interval_widens": float(np.mean(wv)) if wv else np.nan,
                              "share_any_violation": float(np.mean([x[0] or bool(x[2]) for x in pairs])),
                              "label": "exploratory, Requirement 0 (nested source addition)"})
    return pd.DataFrame(rows), pd.DataFrame(rrows)


def isles_realistic(acc: pd.DataFrame, cons: pd.DataFrame, cov: pd.DataFrame) -> pd.DataFrame:
    """Realistic source configurations (DATASETS[...]['realistic']) against the other subsets (stress test)."""
    rows = []
    real = DATASETS["isles2022"]["realistic"]
    a = acc[acc["dataset"] == "isles2022"] if len(acc) else acc
    for r in a.itertuples():
        e = {"method": r.method, "role": r.role, "protocol": r.protocol, "input_mode": r.input_mode,
             "reading": "realistic configuration" if r.input_mode in real else "stress test",
             "dice_mean": r.dice_mean, "dice_mean_lo": r.dice_mean_lo, "dice_mean_hi": r.dice_mean_hi,
             "abs_ln_median": r.abs_ln_median, "fail_share": r.fail_share}
        if len(cons):
            c = cons[(cons["dataset"] == "isles2022") & (cons["method"] == r.method) &
                     (cons["protocol"] == r.protocol) & (cons["input_mode"] == r.input_mode)]
            if len(c):
                e.update(inconsistency_share=float(c["share"].iloc[0]), wilson_lo=float(c["wilson_lo"].iloc[0]),
                         wilson_hi=float(c["wilson_hi"].iloc[0]))
        if len(cov):
            v = cov[(cov["dataset"] == "isles2022") & (cov["method"] == r.method) & (cov["scheme"] ==
                    "mondrian_subset") & (cov["alpha"] == ALPHAS[0]) & (cov["stratum_mL"] == "all") &
                    (cov["input_mode"] == r.input_mode) & (cov["protocol"] == r.protocol)]
            if len(v):
                e["mondrian_coverage"] = float(v["coverage"].iloc[0])
        rows.append(e)
    return pd.DataFrame(rows)


# ============================================================================================ protocol shift
def protocol_shift(ev: dict, bt: dict, role: str) -> pd.DataFrame:
    """Protocol-shift test (exploratory): reference -> shifted protocol (DATASETS[ds]['shift'], e.g. coreg ->
    unaligned); per method x subset x region: Dice, inconsistency and volume bias (mean ln((V + c) / (V_ref + c))), shifted minus
    reference protocol, paired by item; and each resampled baseline's shift effect minus ACORN-K's."""
    rows = []
    for ds, d in ev.items():
        b = bt[(ds, role)]
        p0, p1 = DATASETS[ds]["shift"]
        x = d[d["protocol"].isin([p0, p1]) & (d["method"] != DED)]
        eff: dict = {}
        for (m, mode, r), g in x.groupby(["method", "input_mode", "region"]):
            g0, g1 = g[g["protocol"] == p0], g[g["protocol"] == p1]
            if g0.empty or g1.empty:
                continue
            for col, nm in (("dice", "dice"), ("inc", "inconsistency"), ("lnr_gt", "volume_bias")):
                f0 = g0[g0["gt_empty"] != 1] if col == "dice" else g0
                f1 = g1[g1["gt_empty"] != 1] if col == "dice" else g1
                i0 = item_vals(f0.assign(item=f0["case_id"]), col)
                i1 = item_vals(f1.assign(item=f1["case_id"]), col)
                if i0.empty or i1.empty:
                    continue
                dr, n = diff_draws(i1, i0, b)
                j = jn(i1, i0)
                eff[(m, mode, r, nm)] = pd.DataFrame({"v": j["v_a"] - j["v_b"], "subject": j["subject_a"]})
                rows.append({"dataset": ds, "role": role, "kind": "shift_effect", "method": m, "vs": "",
                             "reference_protocol": p0, "shifted_protocol": p1, "input_mode": mode, "region": r,
                             "metric": nm, "n_common": n, "ref_value": float(i0["v"].mean()),
                             "shifted_value": float(i1["v"].mean()), **ci_cols("diff", dr),
                             "label": "exploratory (protocol-shift test)"})
        for (m, mode, r, nm), e in list(eff.items()):
            if m not in RESAMPLED or (ACORN, mode, r, nm) not in eff:
                continue
            dr, n = diff_draws(e, eff[(ACORN, mode, r, nm)], b)
            rows.append({"dataset": ds, "role": role, "kind": "baseline_minus_acorn_shift", "method": m, "vs": ACORN,
                         "reference_protocol": p0, "shifted_protocol": p1, "input_mode": mode, "region": r,
                         "metric": nm, "n_common": n, **ci_cols("diff", dr),
                         "label": "exploratory (protocol-shift test)"})
    return pd.DataFrame(rows)


# ============================================================================================ claims driver
def run_claims(data: dict, role: str, frozen: dict, choice: dict, q: pd.DataFrame, info: pd.DataFrame, n_boot: int,
               out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    ev = eval_rows(data, role)
    ev = {ds: d for ds, d in ev.items() if len(d)}
    if not ev:
        print(f"[analysis_k] no {role}-role rows; claims skipped")
        return
    bt = boots(ev, n_boot)
    print(f"[analysis_k] claims on role '{role}' ({', '.join(f'{k}: {len(v)} rows' for k, v in ev.items())})",
          flush=True)
    import time
    t0 = [time.time()]

    def tick(name):
        print(f"    {name}: {time.time() - t0[0]:.1f} s", flush=True)
        t0[0] = time.time()

    tabs = {}
    tabs["accuracy_per_subset"] = acc = accuracy_table(ev, bt, role)
    tick('tabs["accuracy_per_subset"]')
    cons, strata = consistency_table(ev, frozen, role)
    tick('cons, strata')
    tabs["consistency_vs_full"], tabs["consistency_vs_full_strata"] = cons, strata
    tabs["consistency_pairwise"] = pairwise_table(ev, role)
    tick('tabs["consistency_pairwise"]')
    tabs["C1_exposure"] = c1_exposure(ev, bt, role)
    tick('tabs["C1_exposure"]')
    tabs["C2_dedicated"] = c2_dedicated(ev, bt, role)
    tick('tabs["C2_dedicated"]')
    tabs["C3_fusion_gain"] = c3_fusion_gain(ev, bt, role, choice)
    tick('tabs["C3_fusion_gain"]')
    tabs["D14_primary"] = d14_primary(ev, bt, role, choice)
    tick('tabs["D14_primary"]')
    tabs["C5_calibration"] = cov = c5_calibration(ev, q, role, frozen)
    tick('tabs["C5_calibration"]')
    tabs["C7_condition_calibration"] = c7_condition(ev, q, role)
    tick('tabs["C7_condition_calibration"]')
    tabs["explo_a_loco_calibration"] = loco_table(ev, q, role)
    tick('tabs["explo_a_loco_calibration"]')
    tabs["C9_drift"] = c9_drift(ev, q, frozen, role)
    tick('tabs["C9_drift"]')
    c6, c6b = c6_failure(ev, bt, frozen, role, info)
    tick('c6, c6b')
    tabs["C6_failure_detection"], tabs["explo_b_size_adjusted_auroc"] = c6, c6b
    tick('tabs["C6_failure_detection"], tabs["explo_b_size_adjusted_auroc"]')
    tabs["informativeness_D12"] = d12_spearman(ev, bt, q, info, role, pd.DataFrame(frozen.get("d12_mondrian_q_ci") or []))
    tick('tabs["informativeness_D12"]')
    size, req0 = size_and_req0(acc, cons, cov, q, info, role)
    tick('size, req0')
    tabs["explo_e_subset_size"], tabs["explo_e_requirement0"] = size, req0
    tick('tabs["explo_e_subset_size"], tabs["explo_e_requirement0"]')
    tabs["explo_d_isles_realistic"] = isles_realistic(acc, cons, cov)
    tick('tabs["explo_d_isles_realistic"]')
    tabs["protocol_shift"] = protocol_shift(ev, bt, role)
    tick('tabs["protocol_shift"]')
    # evidential-arm parity check and coreg substitution at C1 levels, as enforced at load time
    tabs["amd8_parity_check"] = pd.DataFrame(STATE["amd8"], columns=AMD8_COLS)
    tabs["amd6_coreg_substitution"] = pd.DataFrame(STATE["coreg_substituted"], columns=COREG_COLS)
    for e in STATE["amd8"]:
        verdict("Evidential-arm parity", f"{e['dataset']} {e['arm']}", e["result"],
                f"arm {e['arm']} vs backbone {e['backbone']} on {PARITY_KEY}: {e['n_joined']} rows joined, "
                f"{e['n_unmatched']} without a backbone row, differences vol_pred_ml {e['n_diff_vol_pred_ml']}, "
                f"pred_empty {e['n_diff_pred_empty']}, dice {e['n_diff_dice']} (roles {e['roles']})"
                + ("; the arm is void and not used" if e["result"] != "pass" else ""), label="validity")
    for k, t in tabs.items():
        if t.empty:  # header and a stated reason, never a 1-byte file
            cols = list(t.columns) or EMPTY_SCHEMA.get(k, ["dataset", "role"])
            pd.DataFrame(columns=cols).to_csv(out / f"{k}.csv", index=False)
            STATE["empty_tables"][k] = empty_reason(k, role, ev)
            print(f"  wrote {k}.csv (0 rows: {STATE['empty_tables'][k]})", flush=True)
            continue
        t.to_csv(out / f"{k}.csv", index=False)
        print(f"  wrote {k}.csv ({len(t)} rows)", flush=True)
    (out / "verdicts.json").write_text(json.dumps(VERDICTS, indent=1, default=str))


AMD8_COLS = ["dataset", "arm", "backbone", "n_arm_rows", "n_joined", "n_unmatched", "n_diff_vol_pred_ml",
             "n_diff_pred_empty", "n_diff_dice", "result", "roles"]
COREG_COLS = ["dataset", "exp_id", "seed", "role", "level", "n_items", "subsets", "n_rows"]
_COV = ["n", "coverage", "wilson_lo", "wilson_hi", "n_seeds", "seed_min", "seed_max", "n_cal", "q_seed_mean",
        "q_infinite", "median_rel_halfwidth", "q_lt_ln1.2", "deferred_ncal_lt_20"]
EMPTY_SCHEMA = {
    "C7_condition_calibration": ["dataset", "role", "alpha", "scheme", "method", "level", "protocol", "input_mode",
                                 "region", "affected"] + _COV,
    "explo_a_loco_calibration": ["dataset", "role", "scheme", "method", "test_level", "held_in", "input_mode", "region",
                                 "affected", "label"] + _COV + ["in_condition_coverage", "in_condition_rel_halfwidth"],
    "protocol_shift": ["dataset", "role", "kind", "method", "vs", "reference_protocol", "shifted_protocol", "input_mode",
                       "region", "metric", "n_common", "ref_value", "shifted_value", "diff", "diff_lo", "diff_hi",
                       "label"],
    "C6_failure_detection": ["dataset", "role", "method", "set", "endpoint", "kind", "signal", "vs", "n_rows", "events",
                             "value", "value_lo", "value_hi"],
    "explo_b_size_adjusted_auroc": ["dataset", "role", "method", "set", "endpoint", "kind", "signal", "region",
                                    "tertile", "n_rows", "events", "value", "value_lo", "value_hi", "label"],
    "C9_drift": ["dataset", "role", "method", "window", "kind", "level", "input_mode", "region", "no_drift_control",
                 "n_windows", "alarm_share", "coverage_shortfall", "false_alarm_windows", "window_spearman", "n_cells",
                 "rho", "rho_lo", "rho_hi", "n_draws_usable", "n_draws_requested", "control_alarm_share",
                 "control_false_alarm_windows", "signal_features"],
    "informativeness_D12": ["dataset", "role", "method", "region", "width_or_u", "informativeness", "n_subsets", "rho",
                            "rho_lo", "rho_hi", "n_draws_usable", "n_draws_requested", "ci_source",
                            "p_perm_one_sided_predicted", "predicted_sign", "reading"],
    "C2_dedicated": ["dataset", "role", "protocol", "input_mode", "region", "method", "n_common", "share_dedicated",
                     "share_method", "diff_ded_minus_method", "diff_ded_minus_method_lo", "diff_ded_minus_method_hi",
                     "not_worse", "primary_region"],
}


def empty_reason(name: str, role: str, ev: dict) -> str:
    """Why a claim table has no rows (stated in REPORT_K.md)."""
    lv = {ds: sorted(set(d["level"])) for ds, d in ev.items()}
    r = {"C7_condition_calibration": f"no non-primary protocol or C1 level in role '{role}' (levels {lv})",
         "explo_a_loco_calibration": f"no C1 rows in role '{role}' or no loco_* calibration quantiles",
         "protocol_shift": f"no method has both protocols of the shift pair in role '{role}' (levels {lv})",
         "C2_dedicated": "no dedicated subset networks in the evaluated datasets",
         "amd8_parity_check": "no evidential arm (acorn_e_k / unet_e_k) in the evaluation files",
         "amd6_coreg_substitution": "no C1 evaluation rows (nothing to substitute)",
         "informativeness_D12": "no dedicated-network informativeness or fewer than 4 common subsets",
         "C6_failure_detection": "no signal reached 10 rows with both outcome classes",
         "C9_drift": "no calibration-fitted combined signal or no complete window",
         "explo_d_isles_realistic": "table for dataset isles2022 only; not in this run",
         "explo_e_requirement0": "no nested one-step source addition with an informative added source"}
    return r.get(name, f"no rows in role '{role}'")


# ============================================================================================ report
def registered_text() -> dict:
    """Optional quoted wording per claim id for the report (none: the report lists the claims by id)."""
    return {}


def write_report(out: Path, stage: str, choice: dict | None, frozen_meta: dict, claims_dir: Path | None) -> None:
    reg = registered_text()
    prev = bool(STATE.get("preview"))
    title = f"# K-family analysis report (stage '{stage}')" + (
        " -- VALIDATION PREVIEW (code-path check), not the freeze" if prev else "")
    L = [title, "", f"Written {now()} by results/analysis/kfam/analysis_k.py.", ""]
    if stage == "val":
        L += ["**Stage 'val': no test-role file was opened.** The verdicts below are 'pending test stage' unless a "
              "validation preview was requested, in which case they are computed on the VALIDATION role and are a "
              "code-path check, not a test-role result for C1-C9.", ""]
    fm = frozen_meta or {}
    L += ["## Files", "", f"- evaluation files opened: {len(STATE['files'])} "
          f"(roles {sorted(set(f['role'] for f in STATE['files']))})",
          f"- frozen val-stage outputs: {fm.get('written', '-')}; preview {fm.get('preview')}, --datasets subset "
          f"{fm.get('partial')}, datasets frozen {fm.get('datasets_frozen')}, complete freeze "
          f"{fm.get('complete_freeze')}" + (f" (reasons: {'; '.join(fm.get('incomplete_reasons') or [])})"
                                            if fm.get("incomplete_reasons") else ""), ""]
    L += ["## Validity and substitution checks", ""]
    L += [f"- evidential-arm parity {e['dataset']} {e['arm']} vs {e['backbone']}: **{e['result']}** "
          f"({e['n_joined']} joined, {e['n_unmatched']} unmatched, differences vol {e['n_diff_vol_pred_ml']} / empty "
          f"{e['n_diff_pred_empty']} / dice {e['n_diff_dice']})" for e in STATE["amd8"]] or \
         ["- evidential-arm parity: no evidential arm in the evaluation files"]
    L += [f"- coreg substitution at C1 levels: {len(STATE['coreg_substituted'])} run x level units, "
          f"{sum(e['n_rows'] for e in STATE['coreg_substituted'])} rows copied from coreg"
          + (f" (datasets {sorted(set(e['dataset'] for e in STATE['coreg_substituted']))})"
             if STATE["coreg_substituted"] else " (no C1 rows)"), ""]
    if STATE["empty_tables"] and claims_dir is not None:
        L += ["## Tables without rows", ""] + [f"- {k}.csv: {v}" for k, v in STATE["empty_tables"].items()] + [""]
    if choice:
        L += ["## Validation-stage choices (best_baseline_choice.json)", "",
              "| dataset | best baseline | complete | baselines missing | ACORN-K best single source per region |",
              "|---|---|---|---|---|"]
        for ds, c in choice.get("datasets", {}).items():
            bs = (c.get("best_single_source") or {}).get(ACORN, {})
            L.append(f"| {ds} | {c.get('best_baseline')} | {c.get('complete')} | "
                     f"{', '.join(c.get('baselines_missing') or []) or '-'} | "
                     f"{', '.join(r + ': ' + v['best_single'] for r, v in bs.items()) or '-'} |")
        L.append("")
    vs = VERDICTS
    order = ["D14", "C1", "C2", "C3", "C5", "C6", "C7", "C9", "Informativeness"]
    L += ["## Claims", ""]
    for cl in order:
        key = cl if cl in reg else None
        L.append(f"### {cl}")
        L.append("")
        if key:
            L.append(f"> {reg[key]}")
        elif cl == "D14":
            L.append("> D14 primary family per dataset: (i) Dice equivalence (margin 0.02) of ACORN-K against the best "
                     "baseline on the full set and on each single-source subset for the primary region; "
                     "(ii) vs-full consistency share (margin 3 pp) for the single-source subsets; paired bootstrap by "
                     "patient, Holm over the primary family (best baseline chosen on validation).")
        L.append("")
        hits = [v for v in vs if v["claim"] == cl]
        if not hits:
            L.append("- verdict: pending test stage" if stage == "val" else "- verdict: not computed")
        for v in hits:
            L.append(f"- **{v['dataset']}: {v['outcome']}** ({v['label']}). {v['detail']}")
        L.append("")
    L += ["### Protocol-shift test", "", f"> {reg.get('Protocol-shift test', '')}", "",
          "- exploratory; per method x subset x region in protocol_shift.csv (shift effects and baseline-minus-ACORN-K "
          "differences with paired CIs).", "",
          "### C4 / C8", "", "- not computed.", "",
          "## Exploratory analyses (unadjusted, labelled exploratory)", "",
          "- (a) leave-one-condition-out calibration: explo_a_loco_calibration.csv",
          "- (b) failure-detection AUROC within reference-volume tertiles and incremental AUROC over log predicted "
          "volume: explo_b_size_adjusted_auroc.csv",
          "- (c) consistency x failure 2 x 2, 'consistent and failed' share, limits of agreement of ln(V_s / V_full), "
          "threshold sweep 10/20/30/40 %: consistency_vs_full.csv (joint_*, loa_*, share_gt*)",
          "- (d) realistic source configurations vs the stress-test subsets: explo_d_isles_realistic.csv",
          "- (e) summary by number of sources and nested-source-addition violations: explo_e_subset_size.csv, "
          "explo_e_requirement0.csv", ""]
    if STATE["warnings"]:
        L += ["## Warnings", ""] + [f"- {w}" for w in STATE["warnings"][:200]] + [""]
    if claims_dir is not None:
        L += [f"Claim tables: {os.path.relpath(claims_dir, ROOT) if str(claims_dir).startswith(str(ROOT)) else claims_dir}", ""]
    (out / "REPORT_K.md").write_text("\n".join(L))
    print(f"[analysis_k] wrote {out / 'REPORT_K.md'}")


# ============================================================================================ main
def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if math.isnan(float(o)) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


DEFAULT_OUT = HERE / "analysis"                       # default freeze location
DEFAULT_CHOICE = HERE / "best_baseline_choice.json"
INFO_COLS = ["dataset", "input_mode", "n_sources", "region", "ded_exp", "n_cases", "n_dice", "I_dice",
             "I_median_abs_ln_floor", "I_median_abs_ln_exact_both_nonempty", "info_poor", "wording"]
QBOOT_COLS = ["dataset", "method", "region", "width_or_u", "informativeness", "n_subsets", "rho_boot_point",
              "n_calib_subjects", "rho_lo", "rho_hi", "n_draws_usable", "n_draws_requested", "ci_source"]


def freeze_problems(frozen: dict, doc: dict, q: pd.DataFrame, test_named: set) -> list:
    """Reasons why a val-stage freeze may NOT open the test stage (empty list = it may).
    ``test_named`` = datasets whose test-role evaluation-file NAMES exist (nothing opened)."""
    bad = []
    for nm, x in (("frozen_val_stage.json", frozen), ("best_baseline_choice.json", doc)):
        if not x.get("amendment9_marked"):
            bad.append(f"{nm} has no freeze markers (no 'amendment9_marked' key); rerun stage 'val'")
            continue
        if x.get("preview"):
            bad.append(f"{nm} was written with --preview")
        if x.get("partial"):
            bad.append(f"{nm} was written with a --datasets subset {x.get('datasets_requested')}")
        if not x.get("complete_freeze"):
            bad.append(f"{nm} is not a complete freeze: {x.get('incomplete_reasons')}")
    fz = set(frozen.get("datasets_frozen") or [])
    miss = sorted(set(DATASETS) - fz)
    if miss:
        bad.append(f"datasets not frozen {miss} (every dataset must be frozen before the test stage)")
    if test_named - fz:
        bad.append(f"test-role files exist for datasets outside the freeze {sorted(test_named - fz)}")
    qd = set(q["dataset"]) if len(q) and "dataset" in q else set()
    for ds in sorted(fz):
        c = (doc.get("datasets") or {}).get(ds) or {}
        if not c.get("complete"):
            bad.append(f"{ds}: best-baseline choice missing or incomplete")
        if ds not in qd:
            bad.append(f"{ds}: no calibration quantiles")
        if not (frozen.get("models") or {}).get(ds):
            bad.append(f"{ds}: no calibration-fitted models")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--test", action="store_true", help="stage 'test' (opens test-role files)")
    ap.add_argument("--confirm-test-reading", action="store_true",
                    help="required with --test when the runs root is the project's runs/ folder")
    ap.add_argument("--preview", action="store_true", help="stage 'val': run every claim on the VALIDATION role "
                    "(code-path check, not a test-role result)")
    ap.add_argument("--runs-root", default=str(ROOT / "runs"))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--choice-path", default=str(DEFAULT_CHOICE))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--allow-max", action="store_true", help="also read partial (--max-cases) evaluation files")
    ap.add_argument("--allow-incomplete-choice", action="store_true",
                    help="no effect at stage 'val' (an incomplete choice is recorded and marks the freeze incomplete); "
                         "refused at stage 'test'")
    ap.add_argument("--cache-root",
                    default=os.path.join(os.environ.get("ACORN_WORK", "/tmp/acorn_work"), "public_data/cache_kfam"))
    ap.add_argument("--no-cache-volumes", action="store_true", help="WT / TC strata from calibration volumes")
    ap.add_argument("--dev", action="store_true", help="synthetic data: skip the manifest role / grouping checks "
                    "(refused for the project's runs/ folder)")
    a = ap.parse_args(argv)
    runs_root, out = Path(a.runs_root).resolve(), Path(a.out_dir).resolve()
    in_project = str(runs_root).startswith(str(ROOT.resolve()))
    if a.dev and in_project:
        raise SystemExit("--dev is for synthetic runs roots only")
    out.mkdir(parents=True, exist_ok=True)
    frozen_dir = out / "frozen"
    marker = frozen_dir / "TEST_STAGE_OPENED.json"
    choice_path = Path(a.choice_path)
    if not a.test:
        STATE.update(stage="val", eval_role="val", dev=a.dev, preview=bool(a.preview))
        if marker.exists():
            raise TestAccessError(f"{marker} exists: the test stage was opened; the val-stage choices are frozen")
        partial = bool(a.datasets)
        # a preview or a --datasets subset never writes into the default freeze location
        if (a.preview or partial) and (out == DEFAULT_OUT.resolve() or choice_path.resolve() == DEFAULT_CHOICE.resolve()):
            raise SystemExit("--preview / --datasets artefacts are marked and never written into the real freeze "
                             f"location ({DEFAULT_OUT} / {DEFAULT_CHOICE}); pass --out-dir and --choice-path elsewhere")
        import time
        t_0 = time.time()
        data = load_roles(runs_root, ("val", "calib"), a)
        print(f"[analysis_k] loaded {len(STATE['files'])} files in {time.time() - t_0:.0f} s", flush=True)
        inventory(data, "val", out)
        val = {ds: d[d["role"] == "val"] for ds, d in data.items()}
        cal = {ds: d[d["role"] == "calib"] for ds, d in data.items() if (d["role"] == "calib").any()}
        choice, crow = choose(val, runs_root, out)
        info = informativeness(val)
        q = calib_quantiles(cal)
        # the freeze records whether it is a preview, a subset and complete
        why = ([] if not a.preview else ["--preview"]) + ([f"--datasets {a.datasets}"] if partial else []) + \
            [f"{ds}: no validation / calibration files" for ds in DATASETS if ds not in data] + \
            [f"{ds}: best-baseline choice incomplete (missing {c['baselines_missing']})" for ds, c in choice.items()
             if not c["complete"]] + \
            [f"{ds}: no calibration quantiles" for ds in data if q.empty or ds not in set(q["dataset"])] + \
            [f"{ds}: evidential arm {arm} lacks validation or calibration rows (the freeze needs both roles for "
             f"every arm present)" for ds, d in data.items() for arm in EVID_BACKBONE
             if not {"val", "calib"} <= set(d.loc[d["method"] == arm, "role"])]
        mark = {"amendment9_marked": True, "preview": bool(a.preview), "partial": partial,
                "datasets_requested": a.datasets, "datasets_frozen": sorted(data),
                "complete_freeze": not why, "incomplete_reasons": why}
        doc = {"written": now(), "rule": "best baseline per dataset and best single source (C3) per method x region, "
               "chosen on the validation-role evaluation (fixed validation subset, checkpoint-selection metric) before "
               "any test output is read",
               "script": "results/analysis/kfam/analysis_k.py", "script_sha256_16": sha(__file__),
               "val_subsets": str(VAL_SUBSETS.relative_to(ROOT)), "val_subsets_sha256_16": sha(VAL_SUBSETS),
               **mark, "files": [f for f in STATE["files"] if f["role"] == "val"], "datasets": choice}
        if a.preview:
            doc["title"] = "VALIDATION PREVIEW (code-path check), not the freeze"
        choice_path.write_text(json.dumps(jsonable(doc), indent=1))
        crow.to_csv(out / "val_choice_metrics.csv", index=False)
        (info if len(info) else pd.DataFrame(columns=INFO_COLS)).to_csv(out / "informativeness.csv", index=False)
        q.to_csv(out / "calib_quantiles.csv", index=False)
        # Mondrian-q Spearman CI, bootstrap over calibration subjects, frozen here
        qboot = mondrian_q_boot(cal, info, a.n_boot)
        (qboot if len(qboot) else pd.DataFrame(columns=QBOOT_COLS)).to_csv(out / "informativeness_q_boot.csv",
                                                                            index=False)
        models = fit_models(cal)
        thr = alarm_thresholds(cal, models)
        edges = strata_edges(cal, Path(a.cache_root), not a.no_cache_volumes and not a.dev)
        frozen_dir.mkdir(exist_ok=True)
        frozen = {"written": now(), "stage": "val", **mark, "models": models,
                  "alarm_thresholds": thr.to_dict("records"), "edges": edges, "files": STATE["files"],
                  "calib_quantiles_sha256_16": sha(out / "calib_quantiles.csv"),
                  "informativeness_sha256_16": sha(out / "informativeness.csv"),
                  "d12_mondrian_q_ci": qboot.to_dict("records"),
                  "informativeness_q_boot_sha256_16": sha(out / "informativeness_q_boot.csv"),
                  "amd8_parity": STATE["amd8"], "amd6_coreg_substitution": STATE["coreg_substituted"],
                  "choice_path": str(choice_path), "choice_sha256_16": sha(choice_path)}
        (frozen_dir / "frozen_val_stage.json").write_text(json.dumps(jsonable(frozen), indent=1))
        for ds in DATASETS:
            if ds not in data:
                warn(f"{ds}: skipped by --datasets" if partial and ds not in a.datasets else
                     f"{ds}: no validation / calibration evaluation files yet")
        if why:
            warn(f"this val-stage freeze is NOT complete and stage 'test' will refuse it: {why}")
        verdict_dir = None
        if a.preview:
            prev = out / "preview_val"
            run_claims(data, "val", frozen, choice, q, info, a.n_boot, prev)
            verdict_dir = prev
        write_report(out if not a.preview else out / "preview_val", "val", doc, frozen, verdict_dir)
        if a.preview:
            VERDICTS.clear()
            write_report(out, "val", doc, frozen, None)
        (out / "warnings_val.json").write_text(json.dumps(STATE["warnings"], indent=1))
        return 0
    # ---------------------------------------------------------------------------------------- stage 'test'
    STATE.update(stage="test", eval_role="test", dev=a.dev)
    if in_project and not a.confirm_test_reading:
        raise SystemExit("stage 'test' on the project's runs/ needs --confirm-test-reading")
    if a.allow_incomplete_choice or a.datasets:
        raise SystemExit("stage 'test' accepts neither --allow-incomplete-choice nor --datasets (only a complete, "
                         "unmarked freeze of every dataset opens the test stage)")
    fz = frozen_dir / "frozen_val_stage.json"
    if not fz.exists() or not choice_path.exists():
        raise SystemExit("run stage 'val' first (frozen_val_stage.json / best_baseline_choice.json missing)")
    frozen = json.loads(fz.read_text())
    doc = json.loads(choice_path.read_text())
    if sha(choice_path) != frozen.get("choice_sha256_16"):
        raise SystemExit("best_baseline_choice.json changed after the val stage froze it")
    q = pd.read_csv(out / "calib_quantiles.csv")
    if sha(out / "calib_quantiles.csv") != frozen.get("calib_quantiles_sha256_16"):
        raise SystemExit("calib_quantiles.csv changed after the val stage")
    bad = freeze_problems(frozen, doc, q, discovered_datasets(runs_root, "test"))
    if bad:
        raise SystemExit("stage 'test' refused (freeze integrity): " + "; ".join(bad))
    info = pd.read_csv(out / "informativeness.csv") if (out / "informativeness.csv").stat().st_size > 1 else \
        pd.DataFrame()
    if sha(out / "informativeness.csv") != frozen.get("informativeness_sha256_16"):
        raise SystemExit("informativeness.csv changed after the val stage")
    frozen_dir.mkdir(exist_ok=True)
    marker.write_text(json.dumps({"opened": now(), "frozen_written": frozen.get("written"),
                                  "choice_written": doc.get("written")}, indent=1))
    STATE["test_open"] = True
    a.datasets = list(frozen["datasets_frozen"])  # no test file of a dataset outside the freeze is opened
    data = load_roles(runs_root, ("test",), a)
    inventory(data, "test", out)
    run_claims(data, "test", frozen, doc["datasets"], q, info, a.n_boot, out)
    write_report(out, "test", doc, frozen, out)
    (out / "warnings_test.json").write_text(json.dumps(STATE["warnings"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
