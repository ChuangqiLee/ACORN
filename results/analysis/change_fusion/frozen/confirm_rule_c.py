#!/usr/bin/env python
"""Change-fusion analysis on BraTS 2024 GLI (ACORN and ACORN-R against the as-acquired and common-subset changes).

    cd "$ACORN_REPO"
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
    python -I results/analysis/change_fusion/frozen/confirm_rule_c.py --role calib     # dry run on calibration data
    python -I results/analysis/change_fusion/frozen/confirm_rule_c.py --role val       # dry run on validation data
    python -I results/analysis/change_fusion/frozen/confirm_rule_c.py --role test --single-test-reading
                                                    # the test-set analysis (runs once)

What it does, in this order:
 1. checks the sha256 of rule_C_parameters.json and of this file against FREEZE.json (written by write_freeze.py;
    refuses on any mismatch);
 2. role 'test' without --single-test-reading: refuses before anything is opened; --single-test-reading with a role
    other than 'test': refuses; with the flag: refuses if READING_TAKEN_rule_C.json exists (second run), checks from
    file NAMES only that every one of the six multimodal systems has a coreg test-role file newer than its
    ckpt_best.pt, then writes READING_TAKEN_rule_C.json (exclusive create, `date` stamp) and only then switches the
    guarded loader to its test stage (analysis_k.STATE stage 'test', test_open True);
 3. installs a Python audit hook that logs every file opened under the project and, unless the test stage is open,
    refuses any test-role path (analysis_k.is_test_path) before the operating system opens it;
 4. loads the BraTS 2024 GLI K-family per-case files of the role through analysis_k.discover and
    analysis_k.load_eval_file (guard, split-column and manifest-role checks), then analysis_k.finish_dataset;
 5. computes the analyses C1-C6 (C1 -> C2 -> C3 tested in sequence; C4; C5 with Holm over two; C6: the label-free
    ACORN weight cross-fitted by patient on the evaluated pairs, 5 folds x 25 fold seeds), the quantities reported
    without a test, and three sensitivity analyses (ln(V + 0.5 mL) scale, unaligned protocol, trimming at the
    95th percentile of |R| in the validation and calibration pairs);
 6. labels every output by its status: the tested comparisons (C1-C5 with verdicts; C6 without), the quantities
    reported without a test, the sensitivity analyses, and, in a section of its own ('exploratory_beyond_rule_C' in
    the JSON, section 4 of the report, column 'status' of the setting tables), additional exploratory quantities.

Estimators (names used in the code, the JSON keys and the CSV columns): ff = complete-source change, naive =
as-acquired change, meet = common-subset change, W = ACORN, G = ACORN-R, C6 = ACORN with the weight fitted on the
evaluated pairs. A setting is one system x region x subset x direction.
Parameters are read ONLY from rule_C_parameters.json (built by build_parameters.py from the validation and calibration
pairs, no reference used). Statistics: per run, then averaged over runs; patient-cluster bootstrap, 2000 multinomial
draws over the patients that have a pair, seed 2026, one draw matrix per role and protocol shared by every estimator
and setting (paired); 95 % percentile intervals (2.5th / 97.5th percentiles); 'upper 95 % bound' = 97.5th percentile.
Only aggregates over pairs are written; no per-case value leaves this script.
Outputs: role 'test' -> results/analysis/change_fusion/confirmatory/, run label 'RULE C TEST READING' with the status
of each section; other roles -> frozen/dryrun/<role>/, every file marked 'DRY RUN, DISCOVERY DATA'.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import itertools
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "results/analysis/kfam"))
import analysis_k as AK  # noqa: E402

PARAMS = HERE / "rule_C_parameters.json"
FREEZE = HERE / "FREEZE.json"
MARKER = HERE / "READING_TAKEN_rule_C.json"
K_MARKER = ROOT / "results/analysis/kfam/analysis/frozen/TEST_STAGE_OPENED.json"  # recorded, not required
CONFIRM_OUT = ROOT / "results/analysis/change_fusion/confirmatory"
WORK = Path(os.environ.get("ACORN_WORK", "/tmp/acorn_work"))                       # work root (caches, data)
DS = "brats2024_gli"
FAMS = ("t1n", "t1c", "t2w", "t2f")
FULL = "+".join(FAMS)
SUBSETS = ["+".join(c) for k in (1, 2, 3) for c in itertools.combinations(FAMS, k)]  # the 14 proper subsets
MULTI = ["acorn_k", "rfnet_k", "mmformer_k", "hemis_k", "unet_k", "dynunet_k"]       # the six any-subset systems
EXTRA = ["dedicated", "unet_k_full"]                                                 # reported without a test
ALLSYS = MULTI + EXTRA
REGIONS = ("WT", "TC", "ET")
DIRS = ("full_first", "full_second")
KEY = {"WT": "t2f", "TC": "t1c", "ET": "t1c"}                                        # the region's defining source
NB, SEED, K = 2000, 2026, 5
FOLD_SEEDS = [SEED + j for j in range(25)]                                           # C6: 25 fold seeds
DRY = "DRY RUN, DISCOVERY DATA"
TEST_LABEL = "RULE C TEST READING"                                                   # run label of the test-set run
EXPL = "exploratory (additional quantity)"                                           # label of the exploratory section
RULE_CMP = (("W", "naive"), ("W", "meet"), ("G", "meet"))                            # the comparisons of C1, C2, C3
C4_INTERVAL_KEYS = ("ratio_lo95", "ratio_hi95", "spearman_lo95", "spearman_hi95")    # not part of the C4 criterion
STATUS = {
    "primary.hypotheses: C1, C2, C3, C4, C5": "the tested comparisons with their verdicts (C1 -> C2 -> C3 tested in "
                                               "sequence; C4 on the points; C5 Holm over two)",
    "primary.hypotheses.C6": "no verdict (ACORN weight fitted at the deployment site)",
    "primary.hypotheses.not_read_gate_closed_values_exploratory": "comparisons after an unmet step of the sequence: "
                                                                  "computed, not tested; exploratory",
    "primary.reported": "reported without a test",
    "sensitivities": "reported without a test (the three sensitivity analyses)",
    "exploratory_beyond_rule_C": EXPL + ": additional quantities; no verdict",
    "cells_*.csv": "per-setting components, status in column 'status'; a setting value has the status of the pooled "
                   "quantity it enters; a comparison between single settings, and any comparison of the common-subset "
                   "change with the as-acquired change, is " + EXPL,
    "meta": "provenance (dates, sha256, files opened)",
}
STATUS_NOTE = {"test": "test-set analysis; each section has the status given here",
               "dry": DRY + ": the statuses name the role each quantity has in the test-set analysis; a dry run checks "
                      "the mechanics of the script only"}
EXPL_NOTE = "Additional quantities computed alongside the tested comparisons. They carry no verdict."
CELL_STATUS = {  # (table kind, system among the six any-subset systems) -> status of the row's values
    ("coreg_cube", True): "components of C1-C6 and of the trimmed sensitivity analysis; no per-setting verdict",
    ("coreg_cube", False): "reported without a test (system outside the six): mse_naive / mse_meet / mse_W / "
                           "mse_G; the other mse_ and plf_ columns " + EXPL,
    ("sensitivity", True): "sensitivity analysis without verdict: mse_naive / mse_meet / mse_W / mse_G; the other mse_ "
                           "and plf_ columns " + EXPL,
    ("sensitivity", False): EXPL + ": system outside the six in a sensitivity table; enters no tested quantity",
}
SHARE_TEXT = {"share_W_le_better_of_naive_meet": "ACORN at least as good as the better of as-acquired and common-subset",
              "share_G_le_better_of_naive_meet": "ACORN-R at least as good as the better of as-acquired and "
                                                 "common-subset",
              "share_W_le_naive": "ACORN at least as good as as-acquired",
              "share_W_le_meet": "ACORN at least as good as common-subset"}
COLS =["ff", "naive", "meet", "W", "G", "C6", "predN", "predM"]                      # per-pair columns
TCOLS = ["t_ff", "t_naive", "t_meet", "t_W", "t_G"]                                   # trimmed columns
OPENED: list = []
_MODE = {"test_open": False}


# ============================================================================================ utilities
def date_stamp() -> str:
    """Time stamps come from the `date` command only."""
    return subprocess.run(["date"], capture_output=True, text=True, check=True).stdout.strip()


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(p) -> str:
    p = str(p)
    return os.path.relpath(p, ROOT) if p.startswith(str(ROOT)) else p


def _audit(event, args):
    """Logs every file opened under the project (and the work root $ACORN_WORK) and refuses test-role paths while the
    test stage is closed. Runs before the operating system opens the file."""
    if event != "open" or not args:
        return
    p = args[0]
    if isinstance(p, int):
        return
    try:
        p = os.path.abspath(os.fsdecode(p))
    except Exception:
        return
    if not (p.startswith(str(ROOT)) or p.startswith(str(WORK))):
        return
    mode = args[1] if len(args) > 1 else None
    if not p.endswith((".py", ".pyc")):
        OPENED.append({"path": rel(p), "mode": str(mode)})
    if not _MODE["test_open"] and AK.is_test_path(p):
        raise AK.TestAccessError(f"audit hook: test-role path refused while the test stage is closed: {rel(p)}")


def install_audit():
    sys.addaudithook(_audit)


def check_freeze() -> dict:
    if not FREEZE.exists():
        raise SystemExit(f"{FREEZE} missing: run build_parameters.py and write_freeze.py first")
    fz = json.loads(FREEZE.read_text())
    bad = []
    for name in ("rule_C_parameters.json", "confirm_rule_c.py"):
        want = fz["frozen_files"][name]["sha256"]
        got = sha256(HERE / name)
        if got != want:
            bad.append(f"{name}: sha256 {got} != frozen {want}")
    if bad:
        raise SystemExit("FREEZE.json check failed: " + "; ".join(bad))
    ak = fz.get("guard", {}).get("analysis_k.py_sha256")
    if ak and sha256(ROOT / "results/analysis/kfam/analysis_k.py") != ak:
        print("  NOTE analysis_k.py changed since FREEZE.json was written (guarded loader); recorded in the outputs",
              flush=True)
        fz["_analysis_k_changed"] = True
    return fz


# ============================================================================================ loading
def run_method(f) -> str:
    return AK.method_of(Path(f).parents[1].name, DS)


def wanted(method: str) -> bool:
    return method in ALLSYS or method.startswith("ded_")


def usable(f) -> bool:
    """The file must be newer than its run's ckpt_best.pt; STALE folders refused by name."""
    ck = Path(f).parents[1] / "ckpt_best.pt"
    if "STALE" in Path(f).parent.name:
        return False
    return ck.exists() and os.path.getmtime(f) > os.path.getmtime(ck)


def precheck_test_names() -> list:
    """File NAMES only (glob + analysis_k.parse_name, no file opened): every system of the verdicts must have a
    usable coreg test-role file before the test-set analysis starts."""
    have = set()
    for f in sorted(glob.glob(str(ROOT / "runs" / "K_*" / "eval_kfam" / "*_cases.csv"))):
        info = AK.parse_name(f)
        if info is None or info["ds"] != DS or info["split"] != "test" or info["proto"] != "coreg" or info["cond"] \
                or info["max"]:
            continue
        if usable(f):
            have.add(run_method(f))
    return [m for m in MULTI if m not in have]


def load_role(role: str, protos: tuple) -> tuple[pd.DataFrame, list, list]:
    files, skipped = [], []
    for f in AK.discover(ROOT / "runs", (role,)):
        info = AK.parse_name(f)
        if info["ds"] != DS or info["proto"] not in protos or info["split"] != role or info["cond"]:
            continue
        if not wanted(run_method(f)):
            continue
        if role != "test" and "test" in Path(f).name.lower():
            continue
        if not usable(f):
            skipped.append(rel(f))
            continue
        files.append(f)
    if not files:
        raise SystemExit(f"no usable {DS} {role} files for protocols {protos}")
    parts = [AK.load_eval_file(f, check_manifest=True) for f in files]
    d = AK.finish_dataset(pd.concat(parts, ignore_index=True))
    d = d[d["method"].isin(ALLSYS)].copy()
    v = d["vol_pred_ml"].astype(float)
    d["V"] = np.where((v <= 0) | (d["pred_empty"] == 1), 0.0, v)
    d["tp"] = d["case_id"].str.rsplit("-", n=1).str[1].astype(int)
    keep = ["role", "protocol", "method", "seed", "exp_id", "case_id", "subject", "tp", "region", "input_mode",
            "n_sources", "V", "pred_empty", "vol_gt_ml", "gt_empty", "file"]
    d = d[keep].reset_index(drop=True)
    if set(d["role"]) != {role}:
        raise AK.RoleError(f"loaded roles {set(d['role'])} != {role}")
    return d, files, skipped


# ============================================================================================ structure, volumes
def tf(v, kind):
    v = np.asarray(v, float)
    return np.cbrt(v) if kind == "cube" else np.log(v + 0.5)


def role_structure(d: pd.DataFrame) -> dict:
    """Consecutive time-point pairs of a patient; bootstrap weights over patients with a pair."""
    x = d.drop_duplicates("case_id")[["case_id", "subject", "tp"]]
    x = x.sort_values(["subject", "tp"]).reset_index(drop=True)
    idx = {c: i for i, c in enumerate(x["case_id"])}
    pairs = []
    for s, g in x.groupby("subject", sort=True):
        g = g.sort_values("tp")
        ids = g["case_id"].tolist()
        for a, b in zip(ids[:-1], ids[1:]):
            pairs.append((idx[a], idx[b], s, int(g.loc[g["case_id"] == a, "tp"].iloc[0])))
    pp = pd.DataFrame(pairs, columns=["i1", "i2", "subject", "tp1"])
    pats = sorted(pp["subject"].unique())
    pidx = pp["subject"].map({p: k for k, p in enumerate(pats)}).to_numpy()
    rng_b = np.random.default_rng(SEED)
    W = rng_b.multinomial(len(pats), np.full(len(pats), 1.0 / len(pats)), size=NB).astype(float)
    return {"cases": x, "pairs": pp, "pats": pats, "pidx": pidx, "Wp": W[:, pidx],
            "i1": pp["i1"].to_numpy(), "i2": pp["i2"].to_numpy()}


def vmatrix(d, method, seed, region, cases):
    """Predicted volumes (cases x 15 subsets) of one run and region; None if any case or subset is missing."""
    g = d[(d["method"] == method) & (d["seed"] == seed) & (d["region"] == region)]
    V = g.pivot_table(index="case_id", columns="input_mode", values="V", aggfunc="first").reindex(cases["case_id"])
    if FULL not in V or any(c not in V for c in SUBSETS) or V[[FULL] + SUBSETS].isna().any().any():
        return None
    return V


def ymatrix(d, method, seed, region, cases):
    g = d[(d["method"] == method) & (d["seed"] == seed) & (d["region"] == region) & (d["input_mode"] == FULL)]
    Y = g.set_index("case_id")["vol_gt_ml"].reindex(cases["case_id"]).to_numpy(float)
    return None if np.isnan(Y).any() else Y


def revision_arrays(V, c, kind, S, dirn):
    """Label-free quantities of one setting and run."""
    mT = tf(V[FULL].to_numpy(), kind)
    mc = tf(V[c].to_numpy(), kind)
    R = mT - mc
    i1, i2 = S["i1"], S["i2"]
    A, B = (i1, i2) if dirn == "full_first" else (i2, i1)
    return {"mT": mT, "mc": mc, "R": R, "RA": R[A], "RB": R[B], "mcB": mc[B], "R1": R[i1], "R2": R[i2],
            "sB": 1.0 if dirn == "full_first" else -1.0}


# ============================================================================================ C6 fold betas
def fold_betas(lf: dict, S: dict) -> dict:
    """C6: label-free uncentred beta (ACORN weight) per region x direction, pooled over the six systems x 14 subsets
    (run-averaged per-pair products, the same form as in build_parameters.py), cross-fitted by patient: 5 folds,
    25 fold seeds. Returns, per region x direction, an array (25, n_pairs) of the beta applied to each pair, plus the
    fold betas themselves."""
    pats, pp = S["pats"], S["pairs"]
    out = {}
    for (region, dirn), (sab, saa) in lf.items():
        B = np.full((len(FOLD_SEEDS), len(pp)), np.nan)
        vals = []
        for j, fs in enumerate(FOLD_SEEDS):
            perm = np.random.default_rng(fs).permutation(len(pats))
            fold = {pats[k]: r % K for r, k in enumerate(perm)}
            fp = pp["subject"].map(fold).to_numpy()
            for k in range(K):
                te = fp == k
                if not te.any():
                    continue
                tr = ~te
                den = saa[tr].sum()
                b = float(np.clip(1 - (sab[tr].sum() / den if den > 1e-12 else 0.0), 0, 1))
                B[j, te] = b
                vals.append(b)
        out[(region, dirn)] = {"per_pair": B, "fold_values": vals}
    return out


# ============================================================================================ setting computation
def compute_variant(d: pd.DataFrame, transform: str, P: dict, with_c6: bool, with_trim: bool, log) -> dict:
    """All settings (8 systems x 3 regions x 14 subsets x 2 directions) of one protocol x transform."""
    S = role_structure(d)
    cases, Wp = S["cases"], S["Wp"]
    sw = Wp.sum(1)
    beta = P["beta"][transform]
    G = P["G"][transform]
    thr = P["trim_p95_abs_R"]["cube"] if with_trim else None
    mats = {}
    for method in ALLSYS:
        seeds = sorted(d.loc[d["method"] == method, "seed"].unique())
        for region in REGIONS:
            for s in seeds:
                V = vmatrix(d, method, s, region, cases)
                Y = ymatrix(d, method, s, region, cases)
                if V is None or Y is None:
                    log.append(f"{transform}: {method} run {s} {region}: incomplete readings, run left out of the setting")
                    continue
                mats[(method, region, int(s))] = (V, Y)
    # C6 pass 1: pooled label-free products over the six systems x 14 subsets
    fb = None
    if with_c6:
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
                        qs = [revision_arrays(mats[(method, region, s)][0], c, transform, S, dirn) for s in runs]
                        sab += np.mean([q["RA"] * q["RB"] for q in qs], 0)   # per run, then averaged over runs
                        saa += np.mean([q["RA"] ** 2 for q in qs], 0)
                lf[(region, dirn)] = (sab, saa)
        fb = fold_betas(lf, S)
    rows, pts, drs = [], [], []
    i1, i2 = S["i1"], S["i2"]
    for method in ALLSYS:
        for region in REGIONS:
            runs = sorted(s for (m, r, s) in mats if m == method and r == region)
            if not runs:
                continue
            for c in SUBSETS:
                for dirn in DIRS:
                    b = float(beta[region][dirn])
                    a_, g_, h_ = G[method][region][c][dirn]["coef"]
                    pr, dr, nk = [], [], []
                    for s in runs:
                        V, Y = mats[(method, region, s)]
                        q = revision_arrays(V, c, transform, S, dirn)
                        Yt = tf(Y, transform)
                        D = Yt[i2] - Yt[i1]
                        meet = q["mc"][i2] - q["mc"][i1]
                        ff = q["mT"][i2] - q["mT"][i1]
                        RA, RB, mcB, sB = q["RA"], q["RB"], q["mcB"], q["sB"]
                        est = {"ff": ff, "naive": meet - sB * RA, "meet": meet, "W": meet - sB * b * RA,
                               "G": meet + sB * ((a_ + g_ * RA + h_ * mcB) - RA)}
                        X = {k: (v - D) ** 2 for k, v in est.items()}
                        if fb is not None:
                            Bj = fb[(region, dirn)]["per_pair"]                      # (25, n)
                            X["C6"] = (((meet - sB * Bj * RA) - D) ** 2).mean(0)    # averaged over fold seeds
                        else:
                            X["C6"] = np.full(len(D), np.nan)
                        X["predN"] = RB ** 2
                        X["predM"] = (RA - RB) ** 2
                        M = np.c_[[X[k] for k in COLS]].T                            # (n, len(COLS))
                        p = M.mean(0)
                        dw = (Wp @ np.nan_to_num(M)) / sw[:, None]
                        dw[:, np.isnan(p)] = np.nan
                        if thr is not None:
                            t = float(thr[method][region][c])
                            keep = (np.maximum(np.abs(q["R1"]), np.abs(q["R2"])) <= t).astype(float)
                            Mt = np.c_[[X[k] for k in ("ff", "naive", "meet", "W", "G")]].T
                            with np.errstate(invalid="ignore", divide="ignore"):
                                pt = (Mt * keep[:, None]).sum(0) / keep.sum()
                                dt = (Wp @ (Mt * keep[:, None])) / (Wp @ keep)[:, None]
                            p = np.r_[p, pt]
                            dw = np.c_[dw, dt]
                            nk.append(int(keep.sum()))
                        pr.append(p)
                        dr.append(dw)
                    rows.append({"method": method, "region": region, "subset": c, "direction": dirn,
                                 "missing": "+".join(f for f in FAMS if f not in c.split("+")),
                                 "n_src": len(c.split("+")),
                                 "family": "KEY" if KEY[region] not in c.split("+") else "OTHER",
                                 "n_pairs": len(S["pairs"]), "n_patients": len(S["pats"]), "n_runs": len(runs),
                                 "runs": " ".join(map(str, runs)), "beta_W": b, "G_a": a_, "G_g": g_, "G_h": h_,
                                 "n_kept_trim_mean": float(np.mean(nk)) if nk else np.nan})
                    pts.append(np.mean(pr, 0))
                    drs.append(np.mean(dr, 0).astype(np.float32))
    names = COLS + (TCOLS if with_trim else [])
    cells = pd.DataFrame(rows)
    Pm = np.vstack(pts)
    for j, nm in enumerate(names):
        cells[f"mse_{nm}" if nm not in ("predN", "predM") else {"predN": "plf_naive", "predM": "plf_meet"}[nm]] = Pm[:, j]
    out = {"cells": cells, "P": Pm, "D": np.stack(drs), "names": names, "S": S,
           "n_pairs": len(S["pairs"]), "n_patients": len(S["pats"]), "n_exams": len(cases)}
    if fb is not None:
        out["c6_betas"] = {f"{r}|{dd}": {"mean": float(np.mean(v["fold_values"])), "min": float(np.min(v["fold_values"])),
                                          "max": float(np.max(v["fold_values"])), "n_fold_fits": len(v["fold_values"])}
                           for (r, dd), v in fb.items()}
    return out


# ============================================================================================ summaries
def pct(x, q):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, q)) if len(x) else np.nan


def pooled(V: dict, idx, a: str, b: str) -> dict:
    """Change in pooled MSE of estimator a against b over the settings idx: sum MSE_a / sum MSE_b - 1 (point and
    paired bootstrap draws)."""
    j = {n: k for k, n in enumerate(V["names"])}
    A, B = V["P"][idx, j[a]].sum(), V["P"][idx, j[b]].sum()
    dA = V["D"][idx][:, :, j[a]].astype(float).sum(0)
    dB = V["D"][idx][:, :, j[b]].astype(float).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        dd = dA / dB - 1
    r = {"point": float(A / B - 1), "lo95": pct(dd, 2.5), "hi95": pct(dd, 97.5), "n_cells": int(len(idx)),
         "_draws": dd}
    nf = int(np.count_nonzero(~np.isfinite(dd)))
    if nf:  # pct() drops non-finite draws; the count is written
        r["n_draws_nonfinite_dropped"] = nf
    return r


def strip(r: dict) -> dict:
    return {k: v for k, v in r.items() if not k.startswith("_")}


def sel(V, **kw):
    c = V["cells"]
    m = np.ones(len(c), bool)
    for k, v in kw.items():
        m &= c[k].isin(v if isinstance(v, (list, tuple, set)) else [v]).to_numpy()
    return np.where(m)[0]


def spearman_rows(Pr: np.ndarray, Rl: np.ndarray) -> np.ndarray:
    """Spearman correlation for each row (draw) of two (n_draws, n_cells) arrays."""
    rp = stats.rankdata(Pr, axis=1)
    rr = stats.rankdata(Rl, axis=1)
    rp -= rp.mean(1, keepdims=True)
    rr -= rr.mean(1, keepdims=True)
    return (rp * rr).sum(1) / np.sqrt((rp ** 2).sum(1) * (rr ** 2).sum(1))


def c4(V, idx) -> dict:
    j = {n: k for k, n in enumerate(V["names"])}
    out = {}
    for strat, pred in (("naive", "predN"), ("meet", "predM")):
        real = V["P"][idx, j[strat]] - V["P"][idx, j["ff"]]
        pr = V["P"][idx, j[pred]]
        dreal = (V["D"][idx][:, :, j[strat]].astype(float) - V["D"][idx][:, :, j["ff"]].astype(float)).T
        dpr = V["D"][idx][:, :, j[pred]].astype(float).T
        ratio_d = dreal.sum(1) / dpr.sum(1)
        sp_d = spearman_rows(dpr, dreal)
        out[strat] = {"prediction": "E[R_B^2]" if strat == "naive" else "E[(R_A - R_B)^2]",
                      "ratio_of_sums": float(real.sum() / pr.sum()), "ratio_lo95": pct(ratio_d, 2.5),
                      "ratio_hi95": pct(ratio_d, 97.5),
                      "spearman": float(stats.spearmanr(pr, real)[0]), "spearman_lo95": pct(sp_d, 2.5),
                      "spearman_hi95": pct(sp_d, 97.5), "n_cells": int(len(idx))}
    ok = all(0.80 <= out[s]["ratio_of_sums"] <= 1.25 and out[s]["spearman"] >= 0.85 for s in ("naive", "meet"))
    out["verdict"] = "MET" if ok else "NOT MET"
    out["criterion"] = "point ratio of summed realised excess to summed prediction in [0.80, 1.25] and Spearman >= " \
                       "0.85, for the as-acquired and for the common-subset change"
    return out


def c4_split(c: dict) -> tuple[dict, dict]:
    """Splits c4() into the C4 criterion (points and verdict) and its bootstrap intervals (exploratory)."""
    rule = {s: {k: v for k, v in c[s].items() if k not in C4_INTERVAL_KEYS} for s in ("naive", "meet")}
    rule.update(verdict=c["verdict"], criterion=c["criterion"])
    return rule, {s: {k: c[s][k] for k in C4_INTERVAL_KEYS} for s in ("naive", "meet")}


def hypotheses(V) -> tuple[dict, dict]:
    """C1 -> C2 -> C3 (sequential), C4, C5 (Holm), C6, over the six multimodal systems (504 settings). Returns the
    tested quantities and, apart, additional quantities computed alongside them (exploratory)."""
    idx = sel(V, method=MULTI)
    res = {"n_cells": int(len(idx)), "n_cells_expected": 504,
           "complete": bool(len(idx) == 504)}
    seq = [("C1", "W", "naive", -0.10, "ACORN against as-acquired: upper 95 % bound below -10 %"),
           ("C2", "W", "meet", 0.0, "(primary) ACORN against common-subset: upper 95 % bound below 0"),
           ("C3", "G", "meet", 0.0, "ACORN-R against common-subset: upper 95 % bound below 0")]
    gate_open, gated = True, {}
    for name, a, b, thr, text in seq:
        r = pooled(V, idx, a, b)
        if gate_open:
            met = r["hi95"] < thr
            res[name] = {**strip(r), "threshold": thr, "rule": text, "verdict": "MET" if met else "NOT MET"}
            gate_open = met
        else:
            res[name] = {"rule": text, "verdict": "NOT READ (the previous hypothesis was not met)"}
            gated[name] = strip(r)
    res["not_read_gate_closed_values_exploratory"] = gated
    res["C4"], c4_intervals = c4_split(c4(V, idx))
    kidx = sel(V, method=MULTI, family="KEY")
    r1, r2 = pooled(V, kidx, "W", "naive"), pooled(V, kidx, "W", "meet")
    p1 = float(np.mean(r1["_draws"] >= -0.20))
    p2 = float(np.mean(r2["_draws"] >= 0.0))
    adj = AK.holm([p1, p2])
    first = 0 if p1 <= p2 else 1
    hi_holm = [pct(r1["_draws"], 100 - 2.5 / (2 if first == 0 else 1)),
               pct(r2["_draws"], 100 - 2.5 / (2 if first == 1 else 1))]
    res["C5"] = {"n_cells": int(len(kidx)), "n_cells_expected": 252,
                 "W_vs_naive": {**strip(r1), "threshold": -0.20, "p_boot_one_sided": p1, "p_holm": adj[0],
                                "upper_bound_holm": hi_holm[0], "verdict": "MET" if adj[0] < 0.025 else "NOT MET"},
                 "W_vs_meet": {**strip(r2), "threshold": 0.0, "p_boot_one_sided": p2, "p_holm": adj[1],
                               "upper_bound_holm": hi_holm[1], "verdict": "MET" if adj[1] < 0.025 else "NOT MET"},
                 "holm": "one-sided bootstrap p = share of draws at or above the threshold; Holm step-down over the "
                         "two at family level 0.025 one-sided (the level of a 95 % two-sided percentile bound)"}
    res["C5"]["verdict"] = "MET" if all(res["C5"][k]["verdict"] == "MET" for k in ("W_vs_naive", "W_vs_meet")) \
        else ("PARTLY MET" if any(res["C5"][k]["verdict"] == "MET" for k in ("W_vs_naive", "W_vs_meet")) else "NOT MET")
    r6 = pooled(V, idx, "C6", "meet")
    res["C6"] = {**strip(r6), "verdict": "no verdict (self-calibration at the deployment site)",
                 "fold_betas": V.get("c6_betas")}
    expl = {"C4_bootstrap_intervals": {**c4_intervals, "note": "the C4 criterion is on the points; these "
                                                               "bootstrap intervals are not part of it"},
            "C6_vs_naive": strip(pooled(V, idx, "C6", "naive"))}
    return res, expl


def reported(V) -> tuple[dict, dict]:
    """Quantities reported without a test (every system; the settings WT without t2f, TC and ET without t1c; the share
    of settings with ACORN at least as good as the better of the as-acquired and common-subset changes; the direction
    asymmetry), each with the comparisons of C1-C3. Returns, apart, additional exploratory quantities."""
    out = {"per_system": {}, "key_source_cells": {}, "shares": {}, "direction": {}}
    ex = {"per_system": {}, "key_source_cells_meet_vs_naive": {}, "key_family_by_region": {}, "shares": {},
          "direction_meet_vs_naive": {}}
    j = {n: k for k, n in enumerate(V["names"])}
    for m in ALLSYS:
        idx = sel(V, method=m)
        if not len(idx):
            out["per_system"][m] = "no cells"
            continue
        out["per_system"][m] = {"n_cells": int(len(idx)),
                                **{f"{a}_vs_{b}": strip(pooled(V, idx, a, b)) for a, b in RULE_CMP}}
        ex["per_system"][m] = {
            "n_cells": int(len(idx)), "meet_vs_naive": strip(pooled(V, idx, "meet", "naive")),
            "C6_vs_meet": strip(pooled(V, idx, "C6", "meet")),
            "excess_naive_over_ff": float((V["P"][idx, j["naive"]] - V["P"][idx, j["ff"]]).sum() / V["P"][idx, j["ff"]].sum()),
            "excess_meet_over_ff": float((V["P"][idx, j["meet"]] - V["P"][idx, j["ff"]]).sum() / V["P"][idx, j["ff"]].sum())}
    one = {"WT": "t1n+t1c+t2w", "TC": "t1n+t2w+t2f", "ET": "t1n+t2w+t2f"}
    for region, sub in one.items():
        idx = sel(V, method=MULTI, region=region, subset=sub)
        name = f"{region} without {KEY[region]} (subset {sub})"
        out["key_source_cells"][name] = {"n_cells": int(len(idx)),
                                         **{f"{a}_vs_{b}": strip(pooled(V, idx, a, b)) for a, b in RULE_CMP}}
        ex["key_source_cells_meet_vs_naive"][name] = {"n_cells": int(len(idx)),
                                                      "meet_vs_naive": strip(pooled(V, idx, "meet", "naive"))}
        idx = sel(V, method=MULTI, region=region, family="KEY")
        ex["key_family_by_region"][f"{region}: the 7 subsets without {KEY[region]}"] = {
            "n_cells": int(len(idx)), **{f"{a}_vs_{b}": strip(pooled(V, idx, a, b))
                                         for a, b in RULE_CMP + (("meet", "naive"),)}}
    c = V["cells"]
    for sysname, ms in (("six systems", MULTI), ("all eight", ALLSYS)):
        g = c[c["method"].isin(ms)]
        best = np.minimum(g["mse_naive"], g["mse_meet"])
        sh = {"n_cells": int(len(g)),
              "share_W_le_better_of_naive_meet": float((g["mse_W"] <= best + 1e-12).mean()),
              "share_G_le_better_of_naive_meet": float((g["mse_G"] <= best + 1e-12).mean()),
              "share_W_le_naive": float((g["mse_W"] <= g["mse_naive"] + 1e-12).mean()),
              "share_W_le_meet": float((g["mse_W"] <= g["mse_meet"] + 1e-12).mean())}
        if sysname == "six systems":  # the reported share is that of ACORN over the 504 settings of the six systems
            out["shares"][sysname] = {k: sh[k] for k in ("n_cells", "share_W_le_better_of_naive_meet")}
            ex["shares"][sysname] = {k: sh[k] for k in ("n_cells", "share_G_le_better_of_naive_meet",
                                                         "share_W_le_naive", "share_W_le_meet")}
        else:
            ex["shares"][sysname] = sh
    for a, b in RULE_CMP + (("meet", "naive"),):
        r1 = pooled(V, sel(V, method=MULTI, direction="full_first"), a, b)
        r2 = pooled(V, sel(V, method=MULTI, direction="full_second"), a, b)
        dd = r1["_draws"] - r2["_draws"]
        diff = {"point": r1["point"] - r2["point"], "lo95": pct(dd, 2.5), "hi95": pct(dd, 97.5)}
        nf = int(np.count_nonzero(~np.isfinite(dd)))
        if nf:
            diff["n_draws_nonfinite_dropped"] = nf
        entry = {"full_first": strip(r1), "full_second": strip(r2), "difference_first_minus_second": diff}
        if (a, b) in RULE_CMP:
            out["direction"][f"{a}_vs_{b}"] = entry
        else:
            ex["direction_meet_vs_naive"] = entry
    return out, ex


def sensitivity(V, trimmed: bool = False) -> tuple[dict, dict]:
    """C1-C3 and C5 quantities under a sensitivity variant (no verdict). Returns, apart, common-subset vs as-acquired
    and the C4 ratios under the same variant (exploratory)."""
    t = "t_" if trimmed else ""
    idx = sel(V, method=MULTI)
    kidx = sel(V, method=MULTI, family="KEY")
    out = {"n_cells": int(len(idx)), "n_pairs": V["n_pairs"],
           "C1_W_vs_naive": strip(pooled(V, idx, t + "W", t + "naive")),
           "C2_W_vs_meet": strip(pooled(V, idx, t + "W", t + "meet")),
           "C3_G_vs_meet": strip(pooled(V, idx, t + "G", t + "meet")),
           "C5_key_W_vs_naive": strip(pooled(V, kidx, t + "W", t + "naive")),
           "C5_key_W_vs_meet": strip(pooled(V, kidx, t + "W", t + "meet"))}
    ex = {"meet_vs_naive": strip(pooled(V, idx, t + "meet", t + "naive"))}
    if trimmed:
        out["mean_pairs_kept_per_cell"] = float(V["cells"].iloc[idx]["n_kept_trim_mean"].mean())
    else:
        c = c4(V, idx)
        ex["C4_ratios"] = {s: {k: c[s][k] for k in ("ratio_of_sums", "spearman")} for s in ("naive", "meet")}
    return out, ex


# ============================================================================================ report
def fmt(r) -> str:
    if not isinstance(r, dict) or "point" not in r:
        return "n/a"
    s = f"{100 * r['point']:+.1f} % [{100 * r['lo95']:+.1f}, {100 * r['hi95']:+.1f}]"
    if r.get("n_draws_nonfinite_dropped"):
        s += f" ({r['n_draws_nonfinite_dropped']} of {NB} draws non-finite, dropped)"
    return s


def fmt_pp(r) -> str:
    """A difference of two relative changes, in percentage points."""
    if not isinstance(r, dict) or "point" not in r:
        return "n/a"
    s = f"{100 * r['point']:+.1f} [{100 * r['lo95']:+.1f}, {100 * r['hi95']:+.1f}] points"
    if r.get("n_draws_nonfinite_dropped"):
        s += f" ({r['n_draws_nonfinite_dropped']} of {NB} draws non-finite, dropped)"
    return s


def md(s) -> str:
    """Text for a Markdown table entry (a '|' would split it)."""
    return str(s).replace("|", "\\|")


def write_report(out: Path, role: str, res: dict, meta: dict):
    dry = role != "test"
    L = []
    title = f"# Change-fusion analysis, role '{role}'" + (f": {DRY} (mechanics check)" if dry else ": test set")
    L += [title, "", f"Written {meta['date_end']} by results/analysis/change_fusion/frozen/confirm_rule_c.py "
          f"(sha256 {meta['script_sha256'][:16]}...; parameters sha256 {meta['params_sha256'][:16]}...).", ""]
    if dry:
        L += [f"**{DRY}.** The parameters were computed from the validation and calibration pairs, so this run "
              "evaluates them partly in sample. It checks the mechanics of the script. The section headings name the "
              "status each quantity has in the test-set analysis.", ""]
    L += ["Names: naive = as-acquired change, meet = common-subset change, W = ACORN, G = ACORN-R, ff = complete-source "
          "change, C6 = ACORN with the weight fitted on the evaluated pairs; a setting is one system x region x subset "
          "x direction.", "",
          "Status of the sections: section 1 holds the tested comparisons with their verdicts and C6 without verdict; "
          "sections 2 and 3 hold quantities reported without a test; section 4 holds additional quantities, labelled "
          + EXPL + ".", ""]
    H = res["primary"]["hypotheses"]
    L += ["## 1. Tested comparisons (C6 without verdict)", "",
          f"Pairs {meta['n_pairs']['coreg_cube']}, patients with a pair {meta['n_patients']['coreg_cube']}, settings "
          f"(six systems) {H['n_cells']} of 504.", "", "| Comparison | Change in pooled MSE [95 % CI] | Verdict |",
          "|---|---|---|"]
    for k in ("C1", "C2", "C3"):
        L.append(f"| {k}: {H[k]['rule']} | {fmt(H[k]) if 'point' in H[k] else '(not tested)'} | {H[k]['verdict']} |")
    c4r = H["C4"]
    L.append(f"| C4: as-acquired ratio {c4r['naive']['ratio_of_sums']:.3f}, Spearman {c4r['naive']['spearman']:.3f}; "
             f"common-subset ratio {c4r['meet']['ratio_of_sums']:.3f}, Spearman {c4r['meet']['spearman']:.3f} (ratio "
             f"in [0.80, 1.25] and Spearman >= 0.85, both) | | {c4r['verdict']} |")
    for k, lab in (("W_vs_naive", "C5 settings without the defining source, ACORN vs as-acquired (< -20 %)"),
                   ("W_vs_meet", "C5 settings without the defining source, ACORN vs common-subset (< 0)")):
        r = H["C5"][k]
        L.append(f"| {lab}; Holm p {r['p_holm']:.4f}, Holm-adjusted upper bound {100 * r['upper_bound_holm']:+.1f} % | "
                 f"{fmt(r)} | {r['verdict']} |")
    L.append(f"| C6: cross-fitted label-free ACORN weight vs common-subset | {fmt(H['C6'])} | no verdict |")
    L += ["", "C2 and C3 are tested only if the previous comparison is met; values computed after an unmet step are kept "
          "in the JSON under 'not_read_gate_closed_values_exploratory' and are not tested.", ""]
    closed = [k for k in ("C1", "C2", "C3") if "point" not in H[k]]
    if closed:
        L += [f"Not tested (an earlier step was not met): {', '.join(closed)}. Comparisons of the same estimators in "
              f"sections 2-4 carry no verdict and are not tests of {', '.join(closed)}.", ""]
    R = res["primary"]["reported"]
    L += ["## 2. Reported without a test", "",
          "Every system, including the dedicated networks and the full-set-only control:", "",
          "| System | ACORN vs as-acquired | ACORN vs common-subset | ACORN-R vs common-subset |", "|---|---|---|---|"]
    for m, r in R["per_system"].items():
        if isinstance(r, dict):
            L.append(f"| {m} | {fmt(r['W_vs_naive'])} | {fmt(r['W_vs_meet'])} | {fmt(r['G_vs_meet'])} |")
        else:
            L.append(f"| {m} | {r} | | |")
    L += ["", "The settings WT without t2f, TC without t1c, ET without t1c (six systems):", "",
          "| Settings | ACORN vs as-acquired | ACORN vs common-subset | ACORN-R vs common-subset |", "|---|---|---|---|"]
    for k, r in R["key_source_cells"].items():
        L.append(f"| {k} ({r['n_cells']} settings) | {fmt(r['W_vs_naive'])} | {fmt(r['W_vs_meet'])} | "
                 f"{fmt(r['G_vs_meet'])} |")
    s = R["shares"]["six systems"]
    L += ["", f"Share of the {s['n_cells']} settings of the six systems in which ACORN is at least as good as the better "
          f"of the as-acquired and common-subset changes: {100 * s['share_W_le_better_of_naive_meet']:.1f} %.", "",
          "Direction asymmetry (six systems):", "",
          "| Direction | ACORN vs as-acquired | ACORN vs common-subset | ACORN-R vs common-subset |", "|---|---|---|---|"]
    for dd in DIRS:
        L.append(f"| {dd} | {fmt(R['direction']['W_vs_naive'][dd])} | {fmt(R['direction']['W_vs_meet'][dd])} | "
                 f"{fmt(R['direction']['G_vs_meet'][dd])} |")
    df = "difference_first_minus_second"
    L.append(f"| full_first minus full_second | {fmt_pp(R['direction']['W_vs_naive'][df])} | "
             f"{fmt_pp(R['direction']['W_vs_meet'][df])} | {fmt_pp(R['direction']['G_vs_meet'][df])} |")
    L += ["", "## 3. Sensitivity analyses (no verdict)", "",
          "Six systems; the estimators and settings of C1, C2, C3 and C5.", "",
          "| Variant | ACORN vs as-acquired (as C1) | ACORN vs common-subset (as C2) | ACORN-R vs common-subset (as C3) "
          "| no defining source, ACORN vs as-acquired (as C5) | no defining source, ACORN vs common-subset (as C5) |",
          "|---|---|---|---|---|---|"]
    for k, r in res["sensitivities"].items():
        if isinstance(r, dict) and "C1_W_vs_naive" in r:
            L.append(f"| {md(k)} | {fmt(r['C1_W_vs_naive'])} | {fmt(r['C2_W_vs_meet'])} | {fmt(r['C3_G_vs_meet'])} | "
                     f"{fmt(r['C5_key_W_vs_naive'])} | {fmt(r['C5_key_W_vs_meet'])} |")
        else:
            L.append(f"| {md(k)} | {r} | | | | |")
    for k, r in res["sensitivities"].items():
        if isinstance(r, dict) and "mean_pairs_kept_per_cell" in r:
            L += ["", f"{k}: on average {r['mean_pairs_kept_per_cell']:.1f} of {r['n_pairs']} pairs kept per setting."]
    E = res["exploratory_beyond_rule_C"]
    X = E["primary"]
    L += ["", "## 4. Exploratory (additional quantities)", "", EXPL_NOTE, "", "| Quantity (exploratory) | Value |",
          "|---|---|", f"| C6 vs as-acquired (six systems) | {fmt(X['C6_vs_naive'])} |"]
    ci = X["C4_bootstrap_intervals"]
    for st, nm in (("naive", "as-acquired"), ("meet", "common-subset")):
        L.append(f"| C4 {nm}: bootstrap 95 % interval of the ratio; of the Spearman correlation | "
                 f"[{ci[st]['ratio_lo95']:.3f}, {ci[st]['ratio_hi95']:.3f}]; "
                 f"[{ci[st]['spearman_lo95']:.3f}, {ci[st]['spearman_hi95']:.3f}] |")
    for sysname, sh in X["shares"].items():
        for k, v in sh.items():
            if k != "n_cells":
                L.append(f"| Share of the {sh['n_cells']} settings ({sysname}): {SHARE_TEXT[k]} | {100 * v:.1f} % |")
    dm = X["direction_meet_vs_naive"]
    L.append(f"| common-subset vs as-acquired by direction (six systems): full_first; full_second; first minus second | "
             f"{fmt(dm['full_first'])}; {fmt(dm['full_second'])}; {fmt_pp(dm[df])} |")
    L += ["", "| System (exploratory) | common-subset vs as-acquired | C6 vs common-subset | (as-acquired - ff) / ff, "
          "summed MSE | (common-subset - ff) / ff, summed MSE |", "|---|---|---|---|---|"]
    for m, r in X["per_system"].items():
        L.append(f"| {m} | {fmt(r['meet_vs_naive'])} | {fmt(r['C6_vs_meet'])} | {r['excess_naive_over_ff']:.2f} | "
                 f"{r['excess_meet_over_ff']:.2f} |")
    L += ["", "| Settings (exploratory) | ACORN vs as-acquired | ACORN vs common-subset | ACORN-R vs common-subset | "
          "common-subset vs as-acquired |", "|---|---|---|---|---|"]
    for k, r in X["key_source_cells_meet_vs_naive"].items():
        L.append(f"| {k} ({r['n_cells']} settings) | (section 2) | (section 2) | (section 2) | "
                 f"{fmt(r['meet_vs_naive'])} |")
    for k, r in X["key_family_by_region"].items():
        L.append(f"| {k} ({r['n_cells']} settings) | {fmt(r['W_vs_naive'])} | {fmt(r['W_vs_meet'])} | "
                 f"{fmt(r['G_vs_meet'])} | {fmt(r['meet_vs_naive'])} |")
    L += ["", "| Sensitivity variant (exploratory) | common-subset vs as-acquired | C4 as-acquired: ratio / Spearman | "
          "C4 common-subset: ratio / Spearman |", "|---|---|---|---|"]
    for k, r in E["sensitivities"].items():
        c4s = r.get("C4_ratios")
        cn, cm = ((f"{c4s[st]['ratio_of_sums']:.3f} / {c4s[st]['spearman']:.3f}" for st in ("naive", "meet")) if c4s
                  else ("n/a", "n/a"))
        L.append(f"| {md(k)} | {fmt(r['meet_vs_naive'])} | {cn} | {cm} |")
    L += ["", "## Files", "", f"Data files opened: {len(meta['data_files_opened'])}; roles of the per-case files: "
          f"{', '.join(r for r in meta['roles_of_data_files_opened'] if r != 'manifest/other')}; other data file: the "
          f"split manifest (list in opened_files.json).", "",
          "Setting tables (cells_*.csv): column 'label' is the run label and column 'status' the status of the row's "
          "values. A comparison between single settings, and any comparison of the common-subset with the as-acquired "
          "change, is " + EXPL + ".", ""]
    (out / f"REPORT_rule_C_{role}.md").write_text("\n".join(L) + "\n")


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items() if not str(k).startswith("_draws")}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ============================================================================================ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Change-fusion analysis on BraTS 2024 GLI (ACORN, ACORN-R)")
    ap.add_argument("--role", required=True, choices=("val", "calib", "test"))
    ap.add_argument("--single-test-reading", action="store_true",
                    help="required for role 'test'; writes READING_TAKEN_rule_C.json first and refuses a second run")
    a = ap.parse_args(argv)
    if a.role == "test" and not a.single_test_reading:
        raise SystemExit("role 'test' runs once: call with --single-test-reading; nothing was opened")
    if a.single_test_reading and a.role != "test":
        raise SystemExit("--single-test-reading is only for role 'test'")
    install_audit()
    fz = check_freeze()
    P = json.loads(PARAMS.read_text())
    t0 = time.time()
    date_start = date_stamp()
    log: list = []
    test = a.role == "test"
    if test:
        if MARKER.exists():
            raise SystemExit(f"{rel(MARKER)} exists: the test-set analysis has already been run; refused")
        miss = precheck_test_names()
        if miss:
            raise SystemExit(f"refused before the analysis: no usable coreg test-role file for {miss} (file names "
                             "checked only; nothing opened; no marker written)")
        with open(MARKER, "x") as f:
            json.dump({"reading_taken": date_stamp(), "argv": sys.argv, "host": socket.gethostname(),
                       "freeze_json_sha256": sha256(FREEZE), "params_sha256": sha256(PARAMS),
                       "script_sha256": sha256(Path(__file__)),
                       "k_family_test_stage_marker_exists": K_MARKER.exists()}, f, indent=1)
        AK.STATE.update(stage="test", eval_role="test")
        AK.STATE["test_open"] = True
        _MODE["test_open"] = True
        out = CONFIRM_OUT
    else:
        out = HERE / "dryrun" / a.role
    out.mkdir(parents=True, exist_ok=True)
    d, files, skipped = load_role(a.role, ("coreg", "unaligned"))
    print(f"[change fusion] role {a.role}: {len(files)} files loaded ({len(skipped)} skipped as not newer than ckpt_best)",
          flush=True)
    dco = d[d["protocol"] == "coreg"]
    dun = d[d["protocol"] == "unaligned"]
    tag = DRY if not test else TEST_LABEL          # run label; the status of each section is stated beside it
    V = compute_variant(dco, "cube", P, with_c6=True, with_trim=True, log=log)
    H, exH = hypotheses(V)
    Rp, exR = reported(V)
    res = {"label": tag, "role": a.role,
           "status_of_sections": {"note": STATUS_NOTE["test" if test else "dry"], **STATUS},
           "primary": {"protocol": "coreg", "transform": "cube root", "hypotheses": H, "reported": Rp},
           "sensitivities": {},
           "exploratory_beyond_rule_C": {"label": EXPL, "note": EXPL_NOTE, "primary": {**exH, **exR},
                                         "sensitivities": {}}}

    def add_sensitivity(name: str, VV, trimmed: bool = False) -> dict:
        s, e = sensitivity(VV, trimmed)
        res["sensitivities"][name] = s
        res["exploratory_beyond_rule_C"]["sensitivities"][name] = e
        return s

    VL = compute_variant(dco, "log", P, with_c6=False, with_trim=False, log=log)
    add_sensitivity("ln(V + 0.5 mL) scale (coreg; log-scale parameters)", VL)
    if len(dun):
        VU = compute_variant(dun, "cube", P, with_c6=False, with_trim=False, log=log)
        add_sensitivity("unaligned protocol (cube root; primary parameters)", VU)["systems_present"] = \
            sorted(set(VU["cells"]["method"]))
    else:
        VU = None
        res["sensitivities"]["unaligned protocol (cube root; primary parameters)"] = "no unaligned files"
    add_sensitivity("trimmed at the discovery 95th percentile of |R| (coreg, cube root)", V, True)
    # outputs
    for nm, VV in (("coreg_cube", V), ("coreg_log", VL), ("unaligned_cube", VU)):
        if VV is not None:
            c = VV["cells"].copy()
            kind = "coreg_cube" if nm == "coreg_cube" else "sensitivity"
            c.insert(0, "label", tag)
            c.insert(1, "role", a.role)
            c.insert(2, "status", [CELL_STATUS[(kind, m in MULTI)] for m in c["method"]])
            c.to_csv(out / f"cells_{nm}.csv", index=False)
    data_open = [o for o in OPENED if o["path"].startswith("runs/") or o["path"].startswith("data/")]
    meta = {"label": tag, "role": a.role, "date_start": date_start, "date_end": date_stamp(),
            "seconds": round(time.time() - t0, 1), "host": socket.gethostname(),
            "script_sha256": sha256(Path(__file__)), "params_sha256": sha256(PARAMS), "freeze_json_sha256": sha256(FREEZE),
            "analysis_k_changed_since_freeze": bool(fz.get("_analysis_k_changed", False)),
            "k_family_test_stage_marker_exists": K_MARKER.exists(),
            "n_pairs": {"coreg_cube": V["n_pairs"], "unaligned_cube": VU["n_pairs"] if VU else None},
            "n_patients": {"coreg_cube": V["n_patients"]}, "n_exams": {"coreg_cube": V["n_exams"]},
            "files_loaded": [{"path": rel(f), "sha256": sha256(f)} for f in files], "files_skipped": skipped,
            "data_files_opened": sorted({o["path"] for o in data_open}),
            "analysis_k_warnings": AK.STATE["warnings"], "log": log}
    roles_opened = sorted({(AK.parse_name(p) or {}).get("split", "manifest/other") for p in meta["data_files_opened"]})
    meta["roles_of_data_files_opened"] = roles_opened
    if not test and any(AK.is_test_path(p) for p in meta["data_files_opened"]):
        raise AK.TestAccessError("a test-role path appears in the open log")
    res["meta"] = meta
    (out / f"results_rule_C_{a.role}.json").write_text(json.dumps(jsonable(res), indent=1))
    (out / "opened_files.json").write_text(json.dumps({"label": tag, "role": a.role, "all_opens_logged": OPENED,
                                                       "data_files_opened": meta["data_files_opened"],
                                                       "roles_of_data_files_opened": roles_opened}, indent=1))
    write_report(out, a.role, res, meta)
    print(f"[change fusion] {tag}: written to {rel(out)} in {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
