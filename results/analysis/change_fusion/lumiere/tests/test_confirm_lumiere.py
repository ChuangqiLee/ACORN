"""Unit tests of frozen/confirm_rule_c_lumiere.py on SYNTHETIC readings, tables and masks (no LUMIERE file).

  python -I -B tests/test_confirm_lumiere.py

Needs frozen/rule_C_parameters.json (written by frozen/build_parameters.py) and writes its scratch files under
$ACORN_WORK/lumiere_build_tests/confirm (ACORN_WORK defaults to /tmp/acorn_work). Estimator names as in the code:
naive = as-acquired, meet = common-subset, W = ACORN, G = ACORN-R; a 'cell' is a setting (system, region, subset,
direction).

T1  pair structure: pairs, order, patients, the draw matrix = CR.role_structure's construction (default_rng(2026)).
T2  known answers against F: cell MSEs of naive / meet / W / G and the pooled CL1-CL3 / CL5 points equal a closed-form
    computation from the synthetic revisions (independent code), for random readings of six systems and 11 runs.
T3  CL6 known answer: with R_B = k R_A exactly (persistent revision), the cross-fitted label-free weight is 1 - k
    (full visit first) and clipped to 0 (full visit second, ratio 1/k > 1); the C6 errors follow in closed form.
T4  CL4: Spearman = scipy's; a monotone transform gives 1 (MET), a reversed one -1 (NOT MET); ratio of sums.
T5  sequence: when CL1 is not met, CL2 and CL3 are 'NOT READ'.
T6  Holm (analysis_k.holm) on known p-values; the CL5 verdict logic.
T7  AUROC: analysis_k.wauroc on known cases (1, 0, 0.5 with ties); CL7 end to end on synthetic ratings equals an
    independent Mann-Whitney computation averaged over the seven subsets and the runs; the CL7 verdict rule.
T8  rating table: column detection on LUMIERE-like and other layouts; inclusion codes (CR / PR / SD / PD only,
    case-insensitive, stripped); conflicting duplicates dropped; an unmatched layout raises (-> 'NOT READ').
T9  external automated reference on a synthetic archive with the LUMIERE member names: DeepBraTumIA label values
    identified from the json volumes, WT / TC / ET volumes; HD-GLIO {1, 2} read with the cross-check passing; swapped
    HD-GLIO labels fail the cross-check (not read); no json -> DeepBraTumIA not read, HD-GLIO read uncross-checked.
T10 the analysis itself (subprocess, fake roots, synthetic readings / table / archive): refused without the flag
    (nothing opened), refused on a FREEZE_LUMIERE.json mismatch and on missing readings (no marker), the protected
    paths refused before the marker, a full synthetic run (marker created before the first table / archive open), a
    second run refused (T10 passes --l7-runs-not-read: its fake root has no L7 runs).
T11 expert reference: rhuh_descriptive on synthetic readings with an expert reference returns the labelled statistics.
T12 L7 'as stored' = every statistic of L5: l5_statistics_without_verdict on a cell set equals the coreg L5 block
    (cl_hypotheses) value for value (CL1-CL3, CL4, CL5 with bootstrap and Holm p and Holm bounds, CL6 with its
    difference from W and that interval), every verdict 'no verdict (L7)', the CL1 -> CL3 sequence not applied
    (cohort where CL1 is not met: CL2 / CL3 still reported); CL6 difference point = closed form from the cell table; main_rule_stats carries
    the C5 Holm values of CR.hypotheses.
T13 the dedicated networks and the full-set-only control: synthetic readings of the 15 ded_<subset> runs (rows for
    every superset, as the wrapper writes them) and of unet_k_full; the loader assembles 'dedicated' from the own
    subsets; their 84 cell MSEs each = closed form; the reading on a fake root with them: refused without the L7 runs
    unless --l7-runs-not-read (marker records the missing runs and the flag); with them: L7
    'dedicated_and_full_set_only_control' holds per system W vs naive / W vs meet / G vs meet labelled 'reported
    without verdict', points = closed form, not in the exploratory part (pointer only), cell rows labelled by status;
    'as stored' block = every statistic of L5; when tests/test_infer_l7.py has run, the wrapper's real CPU readings of
    the 16 L7 runs (BraTS export case) load into a complete 'dedicated' and 'unet_k_full' (15 subsets x 3 regions).
T14 --l7-runs-not-read when an L7 run fails the precheck on its column HEADER (fake root with the 16 L7 runs):
    a needed column missing, or a reference column present -> refused without the flag (no marker); with the flag the
    analysis runs, the run's file is opened once (its header, before the marker) and never loaded, the marker
    records the run ('<run> (columns)', l7_runs_not_loaded), 'dedicated' is reported as not read and unet_k_full is
    read, and every output equals the run in which that run's file is missing (L5, L6, L7, the exploratory part,
    the coreg cell table byte for byte); several flagged / missing L7 runs at once; a flagged L7 run with a flagged
    'as stored' file too (not opened; the 'as stored' items are read); a header-flagged run among the eleven is still
    refused with the flag (no marker).
Writes logs/test_confirm_lumiere.json.
"""
from __future__ import annotations

import gzip
import io
import json
import os
import shutil
import subprocess
import sys
import traceback
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parents[1]
FROZEN = HERE.parent / "frozen"
sys.path.insert(0, str(FROZEN))
import confirm_rule_c_lumiere as CL  # noqa: E402

CR, AK = CL.CR, CL.AK
WORK = Path(os.environ.get("ACORN_WORK", "/tmp/acorn_work"))
TMP = WORK / "lumiere_build_tests/confirm"
P = json.loads(CR.PARAMS.read_text())
RESULTS = {}
RUNS = {"acorn_k": 2026, "acorn_k_s2": 2027, "rfnet_k": 2026, "rfnet_k_s2": 2027, "mmformer_k": 2026,
        "mmformer_k_s2": 2027, "hemis_k": 2026, "hemis_k_s2": 2027, "unet_k": 2026, "unet_k_s2": 2027,
        "dynunet_k": 2026}
ALLSUB = CR.SUBSETS + [CR.FULL]


def check(name, cond, detail=""):
    RESULTS[name] = {"pass": bool(cond), "detail": str(detail)[:500]}
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)
    return bool(cond)


# ---------------------------------------------------------------------------------------------- synthetic data
def synth_pairs(n_pat=24, n_dates=3, seed=1):
    rng = np.random.default_rng(seed)
    pairs, dates = [], []
    for p in range(n_pat):
        pt = f"Patient-{900 + p:03d}"
        k = n_dates + int(rng.integers(0, 2))
        ds = [f"week-{3 * (i + 1):03d}" for i in range(k)]
        dates += [(pt, d, i) for i, d in enumerate(ds)]
        for i in range(k - 1):
            pairs.append({"patient": pt, "date_1": ds[i], "date_2": ds[i + 1], "visit_1": {"order": i},
                          "visit_2": {"order": i + 1}, "kind": "both_full", "coreg_dbt_both": True})
    return pairs, dates


def synth_readings(dates, mtop_fn, rev_fn, protocol="coreg"):
    """Rows in the wrapper's CSV layout: volume = m^3 with m = m_top - R (R = 0 for the full set)."""
    rows = []
    for run, seed in RUNS.items():
        for pt, d, i in dates:
            cid = CL.case_id(pt, d)
            for reg in CR.REGIONS:
                mt = mtop_fn(run, pt, i, reg)
                for c in ALLSUB:
                    m = mt - (0.0 if c == CR.FULL else rev_fn(run, pt, i, reg, c))
                    v = max(m, 0.0) ** 3
                    rows.append({"exp_id": f"K_brats2024_gli_{run}", "seed": seed, "cache_case_id": cid,
                                 "lumiere_patient": pt, "lumiere_date": d, "order": i, "input_mode": c,
                                 "n_sources": len(c.split("+")), "output": "fused", "region": reg,
                                 "pred_empty": float(v == 0), "vol_pred_ml": v, "protocol_lumiere": protocol,
                                 "real_available": CR.FULL, "label_placeholder": 1})
    return pd.DataFrame(rows)


def write_readings(df, root: Path, protocol="coreg"):
    for exp, g in df.groupby("exp_id"):
        f = root / exp / "eval_lumiere" / protocol / f"lumiere_{protocol}_cases.csv"
        f.parent.mkdir(parents=True, exist_ok=True)
        g.to_csv(f, index=False)

    def fn(run, proto):
        return root / f"K_brats2024_gli_{run}" / "eval_lumiere" / proto / f"lumiere_{proto}_cases.csv"
    return fn


def load(df, protocol="coreg", root=None):
    root = root or (TMP / f"readings_{np.random.default_rng().integers(1e9)}")
    fn = write_readings(df, root, protocol)
    d, files = CL.load_readings(protocol, runs=tuple(RUNS), root_fn=fn, require_usable=False)
    return d, files, fn


# ---------------------------------------------------------------------------------------------- tests
def t1():
    pairs, _ = synth_pairs(6)
    S = CL.structure_from_pairs(pairs)
    pats = sorted({e["patient"] for e in pairs})
    W = np.random.default_rng(2026).multinomial(len(pats), np.full(len(pats), 1 / len(pats)), size=2000).astype(float)
    ok = check("T1 patients sorted and draw matrix = CR.role_structure construction",
               S["pats"] == pats and np.array_equal(S["Wp"], W[:, S["pidx"]]))
    cases = S["cases"]["case_id"].tolist()
    got = [(cases[a], cases[b]) for a, b in zip(S["i1"], S["i2"])]
    want = sorted([(CL.case_id(e["patient"], e["date_1"]), CL.case_id(e["patient"], e["date_2"])) for e in pairs])
    ok &= check("T1 pairs = the listed pairs (date_1 -> date_2)", sorted(got) == want and len(got) == len(pairs))
    return ok


def closed_form(dates, pairs, mtop_fn, rev_fn):
    """Independent cell MSEs against F (per run, then averaged over runs)."""
    out = {}
    order = {(pt, d): i for pt, d, i in dates}
    for m in CR.MULTI:
        runs = [r for r in RUNS if CL.AK.method_of(f"K_brats2024_gli_{r}", "brats2024_gli") == m]
        for reg in CR.REGIONS:
            for c in CR.SUBSETS:
                for dirn in CR.DIRS:
                    b = P["beta"]["cube"][reg][dirn]
                    a_, g_, h_ = P["G"]["cube"][m][reg][c][dirn]["coef"]
                    per = []
                    for r in runs:
                        e = {"naive": [], "meet": [], "W": [], "G": []}
                        for pr in pairs:
                            i1, i2 = order[(pr["patient"], pr["date_1"])], order[(pr["patient"], pr["date_2"])]
                            R1, R2 = rev_fn(r, pr["patient"], i1, reg, c), rev_fn(r, pr["patient"], i2, reg, c)
                            mc = {i1: mtop_fn(r, pr["patient"], i1, reg) - R1, i2: mtop_fn(r, pr["patient"], i2, reg) - R2}
                            RA, RB = (R1, R2) if dirn == "full_first" else (R2, R1)
                            mcB = mc[i2] if dirn == "full_first" else mc[i1]
                            e["naive"].append(RB ** 2)
                            e["meet"].append((RA - RB) ** 2)
                            e["W"].append(((1 - b) * RA - RB) ** 2)
                            e["G"].append((a_ + g_ * RA + h_ * mcB - RB) ** 2)
                        per.append({k: np.mean(v) for k, v in e.items()})
                    out[(m, reg, c, dirn)] = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
    return out


def t2_t5_t6():
    pairs, dates = synth_pairs(24)
    rng = np.random.default_rng(5)
    MT = {(r, pt, i, reg): rng.uniform(2.5, 4.0) for r in RUNS for pt, _, i in dates for reg in CR.REGIONS}
    RV = {(r, pt, i, reg, c): rng.normal(0.0, 0.3) for r in RUNS for pt, _, i in dates for reg in CR.REGIONS
          for c in CR.SUBSETS}
    mtop = lambda r, pt, i, reg: MT[(r, pt, i, reg)]  # noqa: E731
    rev = lambda r, pt, i, reg, c: RV[(r, pt, i, reg, c)]  # noqa: E731
    df = synth_readings(dates, mtop, rev)
    d, files, _ = load(df)
    ok = check("T2 loader: fused rows of 11 runs, six systems, no reference column",
               len(files) == 11 and sorted(d["method"].unique()) == sorted(CR.MULTI) and d["vol_gt_ml"].isna().all())
    V, log = CL.compute(CL.with_target_F(d), P, pairs)
    cf = closed_form(dates, pairs, mtop, rev)
    c = V["cells"]
    worst = 0.0
    for r in c[c["method"].isin(CR.MULTI)].itertuples():
        e = cf[(r.method, r.region, r.subset, r.direction)]
        for k in ("naive", "meet", "W", "G"):
            worst = max(worst, abs(getattr(r, f"mse_{k}") / e[k] - 1))
    ok &= check("T2 cell MSEs against F = closed form (504 cells x naive / meet / W / G)",
                len(c[c["method"].isin(CR.MULTI)]) == 504 and worst < 1e-9 and (c["mse_ff"] == 0).all(),
                f"max rel diff {worst:.2e}")
    H = CL.cl_hypotheses(V, {})
    six = [k for k in cf]
    sums = {k: sum(cf[x][k] for x in six) for k in ("naive", "meet", "W", "G")}
    exp1 = sums["W"] / sums["naive"] - 1
    ok &= check("T2 CL1 point = closed form", abs(H["CL1"]["point"] - exp1) < 1e-9 and H["CL1"]["lo95"] <= H["CL1"]["point"]
                <= H["CL1"]["hi95"], f"{H['CL1']['point']:.6f} vs {exp1:.6f}")
    if H["CL1"]["verdict"] == "MET":
        ok &= check("T2 CL2 point = closed form", abs(H["CL2"]["point"] - (sums["W"] / sums["meet"] - 1)) < 1e-9)
    key = [k for k in six if CR.KEY[k[1]] not in k[2].split("+")]
    kw, kn, km = (sum(cf[x][s] for x in key) for s in ("W", "naive", "meet"))
    ok &= check("T2 CL5 points = closed form (252 cells without the defining source)",
                len(key) == 252 and abs(H["CL5"]["W_vs_naive"]["point"] - (kw / kn - 1)) < 1e-9 and
                abs(H["CL5"]["W_vs_meet"]["point"] - (kw / km - 1)) < 1e-9)
    # T5 sequence: R_B = -R_A makes ACORN (W) worse than as-acquired (naive)
    RV2 = {}
    for (r, pt, i, reg, c), v in RV.items():
        RV2[(r, pt, i, reg, c)] = abs(v) * (1 if i % 2 == 0 else -1)
    rev2 = lambda r, pt, i, reg, c: RV2[(r, pt, i, reg, c)]  # noqa: E731
    d2, _, _ = load(synth_readings(dates, mtop, rev2))
    V2, _ = CL.compute(CL.with_target_F(d2), P, pairs)
    H2 = CL.cl_hypotheses(V2, {})
    ok &= check("T5 sequence: CL1 not met -> CL2 and CL3 NOT READ",
                H2["CL1"]["verdict"] == "NOT MET" and H2["CL2"]["verdict"].startswith("NOT READ") and
                H2["CL3"]["verdict"].startswith("NOT READ"), f"CL1 {H2['CL1']['point']:+.3f}")
    # T6 Holm
    ok &= check("T6 analysis_k.holm on known p-values", np.allclose(AK.holm([0.01, 0.04]), [0.02, 0.04]) and
                np.allclose(AK.holm([0.03, 0.01]), [0.03, 0.02]))
    c5 = H["CL5"]
    want = "MET" if (c5["W_vs_naive"]["p_holm"] < 0.025 and c5["W_vs_meet"]["p_holm"] < 0.025) else None
    ok &= check("T6 CL5 verdict = Holm-adjusted one-sided bootstrap p below 0.025 for both",
                (c5["verdict"] == "MET") == (want == "MET") and
                np.allclose(AK.holm([c5["W_vs_naive"]["p_boot_one_sided"], c5["W_vs_meet"]["p_boot_one_sided"]]),
                            [c5["W_vs_naive"]["p_holm"], c5["W_vs_meet"]["p_holm"]]))
    # T4 CL4
    lum, _, keys = CL.disc_vector(V, {})
    disc_mono = {k: float(np.exp(v)) for k, v in zip(keys, lum)}
    disc_rev = {k: float(-v) for k, v in zip(keys, lum)}
    disc_rand = {k: float(x) for k, x in zip(keys, np.random.default_rng(9).normal(size=len(keys)))}
    a, b, r3 = CL.cl4(V, disc_mono), CL.cl4(V, disc_rev), CL.cl4(V, disc_rand)
    ok &= check("T4 CL4 monotone -> 1 MET; reversed -> -1 NOT MET; random = scipy",
                abs(a["spearman"] - 1) < 1e-12 and a["verdict"] == "MET" and abs(b["spearman"] + 1) < 1e-12 and
                b["verdict"] == "NOT MET" and abs(r3["spearman"] - stats.spearmanr(
                    [disc_rand[k] for k in keys], lum)[0]) < 1e-12 and a["n_cells"] == 504 and
                abs(a["ratio_of_sums_lumiere_over_brats"] - lum.sum() / sum(disc_mono.values())) < 1e-9)
    return ok, (dates, pairs, mtop, rev, d, V)


def t3():
    pairs, dates = synth_pairs(20)
    rng = np.random.default_rng(11)
    k = 0.6
    MT = {(r, pt, i, reg): rng.uniform(2.5, 4.0) for r in RUNS for pt, _, i in dates for reg in CR.REGIONS}
    R0 = {(r, pt, reg, c): rng.choice([-1, 1]) * rng.uniform(0.1, 0.4) for r in RUNS for pt, _, _ in dates
          for reg in CR.REGIONS for c in CR.SUBSETS}
    rev = lambda r, pt, i, reg, c: R0[(r, pt, reg, c)] * k ** i  # noqa: E731   R(date i+1) = k R(date i)
    mtop = lambda r, pt, i, reg: MT[(r, pt, i, reg)]  # noqa: E731
    d, _, _ = load(synth_readings(dates, mtop, rev))
    V, _ = CL.compute(CL.with_target_F(d), P, pairs)
    fbv = V["c6_betas"]
    ok = check("T3 label-free weight = 1 - k (full first) and 0 (full second, clipped)",
               all(abs(fbv[f"{r}|full_first"]["mean"] - (1 - k)) < 1e-9 and fbv[f"{r}|full_first"]["max"] -
                   fbv[f"{r}|full_first"]["min"] < 1e-9 and abs(fbv[f"{r}|full_second"]["mean"]) < 1e-12
                   for r in CR.REGIONS), json.dumps({kk: round(v["mean"], 6) for kk, v in fbv.items()}))
    c = V["cells"]
    six = c[c["method"].isin(CR.MULTI)]
    ff_ = six[six["direction"] == "full_first"]
    fs_ = six[six["direction"] == "full_second"]
    ok &= check("T3 C6 error 0 (full first) and = meet (full second)",
                ff_["mse_C6"].abs().max() < 1e-20 and np.allclose(fs_["mse_C6"], fs_["mse_meet"], rtol=1e-12))
    H = CL.cl_hypotheses(V, {})
    want = fs_["mse_meet"].sum() / six["mse_meet"].sum() - 1
    ok &= check("T3 CL6 point = closed form; difference from W reported",
                abs(H["CL6"]["point"] - want) < 1e-9 and "difference_from_frozen_W" in H["CL6"],
                f"{H['CL6']['point']:.6f} vs {want:.6f}")
    return ok


def mw_auroc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return gt / (len(pos) * len(neg))


def t7(state):
    dates, pairs, mtop, rev, d, V = state
    ok = check("T7 wauroc known cases",
               abs(CL.auroc_draws(np.array([0, 0, 1, 1.]), np.array([1, 2, 3, 4.]), np.ones((2, 4)))[0] - 1) < 1e-12
               and abs(CL.auroc_draws(np.array([0, 0, 1, 1.]), np.array([4, 3, 2, 1.]), np.ones((1, 4)))[0]) < 1e-12
               and abs(CL.auroc_draws(np.array([0, 1, 0, 1.]), np.array([1, 1, 1, 1.]), np.ones((1, 4)))[0] - .5) < 1e-12)
    rng = np.random.default_rng(3)
    codes = ["CR", "PR", "SD", "PD", "Post-Op", ""]
    ratings = {(pt, dd): codes[int(rng.integers(0, len(codes)))] for pt, dd, _ in dates}
    S = CL.structure_from_pairs(pairs)
    mats = CL.vmats(d, S)
    fb = CL.lf_fold_betas({k: v for k, v in mats.items() if k[0] in CR.MULTI}, S)
    r = CL.cl7(mats, S, P, fb, ratings, list(CR.MULTI))
    # independent: per pair later rating, ET, full first, seven subsets without t1c
    order = {(pt, dd): i for pt, dd, i in dates}
    lab = [ratings[(e["patient"], e["date_2"])] for e in pairs]
    el = np.array([x in ("CR", "PR", "SD", "PD") for x in lab])
    y = np.array([x == "PD" for x in lab], float)[el]
    b = P["beta"]["cube"]["ET"]["full_first"]
    worst = 0.0
    for m in CR.MULTI:
        runs = [x for x in RUNS if AK.method_of(f"K_brats2024_gli_{x}", "brats2024_gli") == m]
        for est in ("naive", "W", "meet", "ff"):
            per_run = []
            for run in runs:
                vals = []
                for c in CL.NO_T1C:
                    sc = []
                    for e in pairs:
                        i1, i2 = order[(e["patient"], e["date_1"])], order[(e["patient"], e["date_2"])]
                        mt1, mt2 = mtop(run, e["patient"], i1, "ET"), mtop(run, e["patient"], i2, "ET")
                        R1, R2 = rev(run, e["patient"], i1, "ET", c), rev(run, e["patient"], i2, "ET", c)
                        meet = (mt2 - R2) - (mt1 - R1)
                        sc.append({"naive": meet - R1, "W": meet - b * R1, "meet": meet, "ff": mt2 - mt1}[est])
                    vals.append(mw_auroc(y, np.array(sc)[el]))
                per_run.append(np.mean(vals))
            worst = max(worst, abs(r["systems"][m][est]["auroc"] - np.mean(per_run)))
    ok &= check("T7 CL7 AUROC per system and estimator = independent Mann-Whitney (7 subsets, runs averaged)",
                worst < 1e-12 and r["n_pairs_eligible"] == int(el.sum()), f"max abs diff {worst:.1e}")
    c7 = r["CL7"]
    ok &= check("T7 CL7 verdict rule (lower bound > 0) and interval order",
                c7["verdict"] == ("MET" if c7["lo95"] > 0 else "NOT MET") and c7["lo95"] <= c7["point"] <= c7["hi95"])
    return ok


def t8():
    t = pd.DataFrame({"Patient": ["Patient-001", "Patient-001", "Patient-002", "Patient-002", "Patient-003",
                                  "Patient-003"],
                      "Date": ["week-000-1", "week-012", "week-000", "week-010-2", "week-005", "week-005"],
                      "LessThan3Months": ["", "False", "", "True", "x", "x"],
                      "Rating (according to RANO, PD: Progressive disease, SD: Stable disease)":
                          ["Pre-Op", " pd ", "Post-Op", "SD", "CR", "PR"],
                      "Rating rationale": ["", "new lesion; PD", "", "", "", ""]})
    rat, info = CL.parse_ratings(t)
    ok = check("T8 LUMIERE-like layout: columns detected, codes normalised, conflicting date dropped",
               info["columns"]["patient"] == "Patient" and info["columns"]["date"] == "Date" and
               info["columns"]["rating"].startswith("Rating (according") and rat[("Patient-001", "week-012")] == "PD"
               and ("Patient-003", "week-005") not in rat and info["n_conflicting_dates_dropped"] == 1, info)
    inc = [k for k, v in rat.items() if v in CL.INCLUDED]
    ok &= check("T8 inclusion: only CR / PR / SD / PD", sorted(inc) == [("Patient-001", "week-012"),
                                                                       ("Patient-002", "week-010-2")])
    bad = t.assign(Date2=t["Date"])
    try:
        CL.parse_ratings(bad)
        r = False
    except ValueError:
        r = True
    ok &= check("T8 ambiguous layout (two date columns) raises -> NOT READ", r)
    return ok


def nii_gz(arr, zoom=(1.0, 1.0, 1.0)):
    nib = CL.nib_module()
    img = nib.Nifti1Image(arr.astype(np.uint8), np.diag(list(zoom) + [1.0]))
    return gzip.compress(img.to_bytes())


def make_zip(path, n=14, dbt_map=None, hdg_swap=False, with_json=True, seed=4, dates_list=None):
    """DeepBraTumIA labels: value -> class by dbt_map; HD-GLIO 1 = non-enhancing abnormality, 2 = enhancing."""
    rng = np.random.default_rng(seed)
    dbt_map = dbt_map or {1: "oedema", 2: "enhancing", 3: "necrosis"}
    inv = {c: v for v, c in dbt_map.items()}
    truth, dates = {}, []
    with zipfile.ZipFile(path, "w") as zf:
        for k in range(n if dates_list is None else len(dates_list)):
            pt, dd = ("Patient-950", f"week-{k:03d}") if dates_list is None else dates_list[k]
            dates.append((CL.case_id(pt, dd), pt, dd))
            a = np.zeros((30, 30, 30), np.uint8)
            ne, nn, no = (int(rng.integers(20, 400)) for _ in range(3))
            flat = a.reshape(-1)
            idx = rng.permutation(flat.size)
            flat[idx[:ne]] = inv["enhancing"]
            flat[idx[ne:ne + nn]] = inv["necrosis"]
            flat[idx[ne + nn:ne + nn + no]] = inv["oedema"]
            base = f"Imaging/{pt}/{dd}/"
            zf.writestr(base + CL.DBT_SEG, nii_gz(a))
            if with_json:
                zf.writestr(base + CL.DBT_JSON, json.dumps({"volumes": {"Necrosis": nn * 1.0, "Enhancing tumor": ne * 1.0,
                                                                        "Edema": no * 1.0, "total": ne + nn + no}}))
            h = np.zeros((20, 20, 20), np.uint8)
            hf = h.reshape(-1)
            ih = rng.permutation(hf.size)
            e2 = int(ne * 0.5 + rng.integers(0, 10))
            e1 = int((no + nn) * 0.5 + rng.integers(0, 10))
            hf[ih[:e2]] = 1 if hdg_swap else 2
            hf[ih[e2:e2 + e1]] = 2 if hdg_swap else 1
            zf.writestr(base + CL.HDG_SEG, nii_gz(h, (2.0, 2.0, 2.0)))
            truth[(dates[-1][0], "WT")] = (ne + nn + no) / 1000.0
            truth[(dates[-1][0], "TC")] = (ne + nn) / 1000.0
            truth[(dates[-1][0], "ET")] = ne / 1000.0
            truth[("hdg", dates[-1][0], "WT")] = (e1 + e2) * 8 / 1000.0
            truth[("hdg", dates[-1][0], "ET")] = e2 * 8 / 1000.0
    return dates, truth


def t9():
    TMP.mkdir(parents=True, exist_ok=True)
    z = TMP / "ext_ok.zip"
    dates, truth = make_zip(z)
    with zipfile.ZipFile(z) as zf:
        e = CL.external_reference(zf, dates)
    ok = check("T9 DeepBraTumIA mapping identified from the json volumes",
               e["deepbratumia_info"]["read"] and e["deepbratumia_info"]["mapping_value_to_class"] ==
               {1: "oedema", 2: "enhancing", 3: "necrosis"}, e["deepbratumia_info"])
    ok &= check("T9 DeepBraTumIA WT / TC / ET volumes",
                all(abs(e["deepbratumia"][(c, r)] - truth[(c, r)]) < 1e-12 for c, _, _ in dates for r in ("WT", "TC", "ET")))
    ok &= check("T9 HD-GLIO read, cross-check passed, WT / ET volumes, no TC",
                e["hdglio_info"]["read"] and e["hdglio_info"]["cross_check"] == "passed" and
                all(abs(e["hdglio"][(c, r)] - truth[("hdg", c, r)]) < 1e-12 for c, _, _ in dates for r in ("WT", "ET"))
                and not any(k[1] == "TC" for k in e["hdglio"]), e["hdglio_info"].get("cross_check_spearman"))
    z2 = TMP / "ext_swap.zip"
    dates2, _ = make_zip(z2, hdg_swap=True)
    with zipfile.ZipFile(z2) as zf:
        e2 = CL.external_reference(zf, dates2)
    ok &= check("T9 swapped HD-GLIO labels fail the cross-check (not read)",
                not e2["hdglio_info"]["read"] and e2["hdglio_info"]["cross_check"] == "failed")
    z3 = TMP / "ext_nojson.zip"
    dates3, _ = make_zip(z3, with_json=False)
    with zipfile.ZipFile(z3) as zf:
        e3 = CL.external_reference(zf, dates3)
    ok &= check("T9 no json: DeepBraTumIA not read; HD-GLIO read, not cross-checked",
                not e3["deepbratumia_info"]["read"] and e3["hdglio_info"]["read"] and
                e3["hdglio_info"]["cross_check"].startswith("not possible"))
    return ok


DRIVER = r'''
import json, sys, os
from pathlib import Path
sys.path.insert(0, {frozen!r})
import confirm_rule_c_lumiere as CL
cfg = json.loads({cfg!r})
CL.MARKER = Path(cfg["marker"]); CL.OUT = Path(cfg["out"]); CL.FREEZE_L = Path(cfg["freeze"])
CL.PAIRS = Path(cfg["pairs"]); CL.RATING = Path(cfg["rating"]); CL.ZIP = Path(cfg["zip"])
CL.RATING_SHA256 = cfg["rating_sha"]; CL.ZIP_SHA256 = cfg["zip_sha"]
root = Path(cfg["readings"])
CL.readings_path = lambda run, proto: root / f"K_brats2024_gli_{{run}}" / "eval_lumiere" / proto / f"lumiere_{{proto}}_cases.csv"
CL.usable = lambda f: Path(f).exists()
_orig = CL.freeze_targets
def ft():
    t = _orig(); t["lumiere_pairs.json"] = CL.PAIRS; return t
CL.freeze_targets = ft
if cfg.get("probe_protected"):
    CL.install_audit()
    try:
        open(str(CL.LDL / "NONEXISTENT_LUMIERE-ExpertRating-v202211.csv"))
        print("PROBE not refused")
    except PermissionError:
        print("PROBE refused")
    except FileNotFoundError:
        print("PROBE not refused")
    sys.exit(0)
rc = CL.main(cfg["argv"])
print("OPENED", json.dumps(CL.OPENED))
sys.exit(rc)
'''


def run_driver(cfg):
    code = DRIVER.format(frozen=str(FROZEN), cfg=json.dumps(cfg))
    p = subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def t10(state):
    dates, pairs, mtop, rev, d, V = state
    base = TMP / "lock"
    shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True)
    rdir = base / "runs"
    df = synth_readings(dates, mtop, rev)
    write_readings(df, rdir, "coreg")
    extra = [("Patient-990", "week-001", 0), ("Patient-990", "week-002", 1)]
    ras = synth_readings(dates + extra, lambda r, pt, i, reg: 3.0 + 0.1 * i, lambda r, pt, i, reg, c: 0.05 * len(c),
                         "as_stored")
    keep_inc = ras["cache_case_id"].eq(CL.case_id("Patient-990", "week-002"))
    sub_ok = ras["input_mode"].map(lambda c: "t2f" not in c.split("+"))
    ras = ras[~keep_inc | sub_ok].copy()
    ras.loc[keep_inc, "real_available"] = "t1n+t1c+t2w"
    ras = pd.concat([ras[~ras["cache_case_id"].str.startswith("LUMIERE_Patient-990")],
                     ras[ras["cache_case_id"].str.startswith("LUMIERE_Patient-990")]])
    write_readings(pd.concat([synth_readings(dates, mtop, rev, "as_stored"),
                              ras[ras["cache_case_id"].str.startswith("LUMIERE_Patient-990")]]), rdir, "as_stored")
    setn = [{"patient": "Patient-990", "date_1": "week-001", "date_2": "week-002", "visit_1": {"order": 0,
             "sequences": list(CR.FAMS)}, "visit_2": {"order": 1, "sequences": ["t1n", "t1c", "t2w"]},
             "kind": "one_incomplete", "incomplete_visit": 2, "missing_at_incomplete": ["t2f"]}]
    pj = {"set_S": pairs, "set_N": setn, "first_date_pairs": [dict(e, kind="both_full") for e in pairs[:6]] + setn,
          "counts": {"set_N_missing_sets": {"t2f": 1}}}
    (base / "pairs.json").write_text(json.dumps(pj))
    rng = np.random.default_rng(8)
    pd.DataFrame({"Patient": [pt for pt, _, _ in dates], "Date": [dd for _, dd, _ in dates],
                  "Rating": [["CR", "PR", "SD", "PD", "Pre-Op"][int(rng.integers(0, 5))] for _ in dates]}
                 ).to_csv(base / "rating.csv", index=False)
    zdates, _ = make_zip(base / "imaging.zip", dates_list=[(pt, dd) for pt, dd, _ in dates])
    disc = {f"{r.method}|{r.region}|{r.subset}|{r.direction}": float(r.plf_naive) * 1.1
            for r in V["cells"][V["cells"]["method"].isin(CR.MULTI)].itertuples()}

    def freeze(good=True):
        files = {}
        for name, p in CL.freeze_targets().items():
            p = base / "pairs.json" if name == "lumiere_pairs.json" else p
            files[name] = {"sha256": CL.sha256(p) if good or name != "confirm_rule_c_lumiere.py" else "0" * 64}
        (base / "freeze.json").write_text(json.dumps({"files": files, "discovery_E_RB2_cells": {"values": disc}}))

    cfg = {"marker": str(base / "MARKER.json"), "out": str(base / "out"), "freeze": str(base / "freeze.json"),
           "pairs": str(base / "pairs.json"), "rating": str(base / "rating.csv"), "zip": str(base / "imaging.zip"),
           "rating_sha": CL.sha256(base / "rating.csv"), "zip_sha": CL.sha256(base / "imaging.zip"),
           "readings": str(rdir)}
    freeze(True)
    rc, out, err = run_driver(dict(cfg, argv=[]))
    ok = check("T10 refused without --single-lumiere-reading; nothing opened; no marker",
               rc != 0 and "nothing was opened" in err and not (base / "MARKER.json").exists())
    rc, out, err = run_driver(dict(cfg, argv=[], probe_protected=True))
    ok &= check("T10 protected LUMIERE paths (rating table) refused before the marker", "PROBE refused" in out, out)
    freeze(False)
    rc, out, err = run_driver(dict(cfg, argv=["--single-lumiere-reading"]))
    ok &= check("T10 FREEZE_LUMIERE.json mismatch refused; no marker", rc != 0 and "FREEZE_LUMIERE.json check failed" in err and
                not (base / "MARKER.json").exists(), err[-300:])
    freeze(True)
    moved = rdir / "K_brats2024_gli_dynunet_k"
    os.rename(moved, rdir / "_hidden")
    rc, out, err = run_driver(dict(cfg, argv=["--single-lumiere-reading"]))
    ok &= check("T10 missing readings of a run refused; no marker", rc != 0 and "dynunet_k" in err and
                not (base / "MARKER.json").exists(), err[-300:])
    os.rename(rdir / "_hidden", moved)
    rc, out, err = run_driver(dict(cfg, argv=["--single-lumiere-reading"]))
    ok &= check("T10 L7 runs (dedicated, unet_k_full) without readings refused without --l7-runs-not-read; no marker",
                rc != 0 and "--l7-runs-not-read" in err and "unet_k_full" in err and not (base / "MARKER.json").exists(),
                err[-300:])
    T10_STATE.update(base=base, cfg=cfg)
    rc, out, err = run_driver(dict(cfg, argv=["--single-lumiere-reading", "--l7-runs-not-read"]))
    opened = json.loads(out.split("OPENED ", 1)[1].splitlines()[0]) if "OPENED " in out else []
    paths = [o["path"] for o in opened]
    im = next((i for i, p in enumerate(paths) if p.endswith("MARKER.json")), None)
    ir = next((i for i, p in enumerate(paths) if p.endswith("rating.csv")), None)
    iz = next((i for i, p in enumerate(paths) if p.endswith("imaging.zip")), None)
    res = json.loads((base / "out" / "results_rule_C_lumiere.json").read_text()) if rc == 0 else {}
    ok &= check("T10 full synthetic reading: marker first, then the table and the archive; outputs written",
                rc == 0 and im is not None and ir is not None and iz is not None and im < ir and im < iz and
                res.get("L5", {}).get("CL1", {}).get("verdict") in ("MET", "NOT MET") and
                "CL7" in res.get("L6", {}) and (base / "out" / "REPORT_rule_C_LUMIERE.md").exists() and
                isinstance(res["L7"].get("external_reference_deepbratumia"), dict) and
                isinstance(res["L7"].get("external_reference_hdglio"), dict) and
                isinstance(res["L7"].get("as_stored_L5_statistics"), dict) and
                isinstance(res["L7"].get("first_date_pairs_both_full_coreg"), dict) and
                res["L7"].get("set_N", {}).get("n_rows_table") == 6 * 3 and
                not any(isinstance(v, str) and v.startswith("not read") for v in res["L7"].values()),
                (err[-600:] if rc else f"marker {im}, rating {ir}, zip {iz}"))
    m1 = (base / "MARKER.json").read_text() if (base / "MARKER.json").exists() else ""
    mk = json.loads(m1) if m1 else {}
    ok &= check("T10 marker records the L7 runs without readings and the flag",
                mk.get("l7_runs_not_read_flag") is True and sorted(mk.get("l7_runs_without_usable_readings", [])) ==
                sorted(CL.RUNS_L7) and isinstance(res.get("L7", {}).get("dedicated_and_full_set_only_control"), dict)
                and all(res["L7"]["dedicated_and_full_set_only_control"][m]["status"].startswith("not read")
                        for m in CR.EXTRA), str(mk)[:300])
    rc, out, err = run_driver(dict(cfg, argv=["--single-lumiere-reading", "--l7-runs-not-read"]))
    ok &= check("T10 second run refused; marker unchanged",
                rc != 0 and "has already been run" in err and (base / "MARKER.json").read_text() == m1)
    if res:
        RESULTS["T10 synthetic reading summary (no meaning)"] = {"pass": True, "detail": json.dumps(
            {k: res["L5"][k].get("verdict") for k in ("CL1", "CL2", "CL3", "CL4", "CL5", "CL6")} |
            {"CL7": res["L6"]["CL7"].get("verdict"), "ext_dbt": str(res["L7"].get("external_reference_deepbratumia"))[:60]})}
    return ok

# ---------------------------------------------------------------------------------------------- block L7 items
def _leaves(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _leaves(v, f"{path}/{k}")
    else:
        yield path, o


def t12(state):
    dates, pairs, mtop, rev, d, V = state
    disc = {f"{r.method}|{r.region}|{r.subset}|{r.direction}": float(r.plf_naive) * 1.3
            for r in V["cells"][V["cells"]["method"].isin(CR.MULTI)].itertuples()}
    H = CL.cl_hypotheses(V, disc)
    A = CL.l5_statistics_without_verdict(V, disc, "test")
    need = {"CL1": ("point", "lo95", "hi95"), "CL2": ("point", "lo95", "hi95"), "CL3": ("point", "lo95", "hi95"),
            "CL4": ("spearman", "ratio_of_sums_lumiere_over_brats", "n_cells"),
            "CL6": ("point", "lo95", "hi95")}
    present = all(k in A[c] for c, ks in need.items() for k in ks)
    present &= all(k in A["CL5"][x] for x in ("W_vs_naive", "W_vs_meet")
                   for k in ("point", "lo95", "hi95", "p_boot_one_sided", "p_holm", "upper_bound_holm", "threshold"))
    present &= all(k in A["CL6"]["difference_from_frozen_W"] for k in ("point", "lo95", "hi95"))
    ok = check("T12 'as stored' block holds every statistic of L5 (CL1-CL3, CL4, CL5 with bootstrap / Holm p and Holm "
               "bounds, CL6 with its difference from W and interval)", present)
    gH = H["not_read_gate_closed_values_exploratory"]
    exp = {k: (H[k] if "point" in H[k] else {**gH[ck], "threshold": thr, "rule": H[k]["rule"], "verdict": "x"})
           for k, ck, thr in (("CL1", "C1", -0.10), ("CL2", "C2", 0.0), ("CL3", "C3", 0.0))}
    exp.update({k: H[k] for k in ("CL4", "CL5", "CL6")})
    hn = CL.no_verdict(exp)
    la = dict(_leaves({k: A[k] for k in ("CL1", "CL2", "CL3", "CL4", "CL5", "CL6")}))
    lh = dict(_leaves(hn))
    same = set(la) == set(lh) and all((la[k] == lh[k]) or (isinstance(la[k], float) and np.isnan(la[k]) and
                                                         np.isnan(lh[k])) for k in la)
    verd = [v for k, v in la.items() if k.endswith("/verdict")]
    ok &= check("T12 values = the coreg L5 block (cl_hypotheses) leaf for leaf; every verdict 'no verdict (L7)'",
                same and len(verd) == 8 and all(v == CL.NOVV for v in verd), f"{len(la)} leaves; {len(verd)} verdicts; "
                f"CL1 in the coreg block {H['CL1']['verdict']}")
    c = V["cells"]
    six = c[c["method"].isin(CR.MULTI)]
    want = (six["mse_C6"].sum() / six["mse_meet"].sum() - 1) - (six["mse_W"].sum() / six["mse_meet"].sum() - 1)
    ok &= check("T12 CL6 difference from W (point) = closed form from the cell table",
                abs(A["CL6"]["difference_from_frozen_W"]["point"] - want) < 1e-12 and
                A["CL6"]["difference_from_frozen_W"]["lo95"] <= A["CL6"]["difference_from_frozen_W"]["hi95"])
    # CL1 not met (T5 cohort): CL2 and CL3 still reported, values = the values computed behind CL1
    RV2 = {}
    rng = np.random.default_rng(5)
    for r in RUNS:
        for pt, _, i in dates:
            for reg in CR.REGIONS:
                for cc in CR.SUBSETS:
                    RV2[(r, pt, i, reg, cc)] = abs(rng.normal(0, 0.3)) * (1 if i % 2 == 0 else -1)
    d2, _, _ = load(synth_readings(dates, mtop, lambda r, pt, i, reg, cc: RV2[(r, pt, i, reg, cc)]))
    V2, _ = CL.compute(CL.with_target_F(d2), P, pairs)
    H2 = CL.cl_hypotheses(V2, disc)
    A2 = CL.l5_statistics_without_verdict(V2, disc, "test")
    g = H2["not_read_gate_closed_values_exploratory"]
    ok &= check("T12 sequence not applied: with CL1 not met, CL2 and CL3 are reported with the computed values",
                H2["CL1"]["verdict"] == "NOT MET" and A2["CL2"]["point"] == g["C2"]["point"] and
                A2["CL3"]["hi95"] == g["C3"]["hi95"] and A2["CL2"]["verdict"] == CL.NOVV, f"CL1 {H2['CL1']['point']:+.3f}")
    # CL1 met (persistent revisions): CL1 / CL2 taken from the coreg block itself, leaf for leaf
    rng3 = np.random.default_rng(31)
    R0 = {(r, pt, reg, cc): rng3.normal(0.2, 0.3) for r in RUNS for pt, _, _ in dates for reg in CR.REGIONS
          for cc in CR.SUBSETS}
    d3, _, _ = load(synth_readings(dates, mtop, lambda r, pt, i, reg, cc: R0[(r, pt, reg, cc)] * 0.9 ** i +
                                   0.02 * np.sin(7 * i + len(cc))))
    V3, _ = CL.compute(CL.with_target_F(d3), P, pairs)
    H3 = CL.cl_hypotheses(V3, disc)
    A3 = CL.l5_statistics_without_verdict(V3, disc, "test")
    l3 = dict(_leaves({k: A3[k] for k in ("CL1", "CL2", "CL3", "CL4", "CL5", "CL6")}))
    g3 = H3["not_read_gate_closed_values_exploratory"]
    e3 = {k: (H3[k] if "point" in H3[k] else {**g3[ck], "threshold": thr, "rule": H3[k]["rule"], "verdict": "x"})
          for k, ck, thr in (("CL1", "C1", -0.10), ("CL2", "C2", 0.0), ("CL3", "C3", 0.0))}
    e3.update({k: H3[k] for k in ("CL4", "CL5", "CL6")})
    h3 = dict(_leaves(CL.no_verdict(e3)))
    ok &= check("T12 CL1 met in the coreg block: 'as stored' block = coreg block leaf for leaf",
                H3["CL1"]["verdict"] == "MET" and set(l3) == set(h3) and all(l3[k] == h3[k] for k in l3) and
                A3["CL1"]["verdict"] == CL.NOVV, f"CL1 {H3['CL1']['point']:+.3f} {H3['CL1']['verdict']}, CL2 "
                                                 f"{H3['CL2'].get('verdict')}")
    M = CL.main_rule_stats(V, "x")
    c5 = CR.hypotheses(V)[0]["C5"]
    ok &= check("T12 main_rule_stats (external reference, first-date pairs, expert reference) carries the C5 Holm values",
                M["key_W_vs_naive"]["p_holm"] == c5["W_vs_naive"]["p_holm"] and
                M["key_W_vs_meet"]["upper_bound_holm"] == c5["W_vs_meet"]["upper_bound_holm"] and
                M["key_W_vs_naive"]["point"] == CR.pooled(V, CR.sel(V, method=CR.MULTI, family="KEY"), "W", "naive")[
                    "point"] and M["key_W_vs_meet"]["verdict"] == CL.NOVV)
    return ok


DED_RUNS = {r: "+".join(r[4:].split("-")) for r in CL.DED_RUNS}


def synth_extra(dates, mt_d, rv_d, mt_f, rv_f, protocol="coreg"):
    """Rows of the 15 dedicated networks (each run once on its own input, rows for every superset, as the wrapper and
    the evaluator write them) and of unet_k_full (15 subsets)."""
    rows = []
    for run, own in DED_RUNS.items():
        for pt, dd, i in dates:
            cid = CL.case_id(pt, dd)
            for reg in CR.REGIONS:
                m = mt_d(pt, i, reg) - (0.0 if own == CR.FULL else rv_d(pt, i, reg, own))
                v = max(m, 0.0) ** 3
                for c in ALLSUB:
                    if set(own.split("+")) <= set(c.split("+")):
                        rows.append({"exp_id": f"K_brats2024_gli_{run}", "seed": 2026, "cache_case_id": cid,
                                     "lumiere_patient": pt, "lumiere_date": dd, "order": i, "input_mode": c,
                                     "n_sources": len(c.split("+")), "output": "fused", "region": reg,
                                     "pred_empty": float(v == 0), "vol_pred_ml": v, "protocol_lumiere": protocol,
                                     "real_available": CR.FULL, "label_placeholder": 1})
    for pt, dd, i in dates:
        cid = CL.case_id(pt, dd)
        for reg in CR.REGIONS:
            for c in ALLSUB:
                m = mt_f(pt, i, reg) - (0.0 if c == CR.FULL else rv_f(pt, i, reg, c))
                v = max(m, 0.0) ** 3
                rows.append({"exp_id": "K_brats2024_gli_unet_k_full", "seed": 2026, "cache_case_id": cid,
                             "lumiere_patient": pt, "lumiere_date": dd, "order": i, "input_mode": c,
                             "n_sources": len(c.split("+")), "output": "fused", "region": reg,
                             "pred_empty": float(v == 0), "vol_pred_ml": v, "protocol_lumiere": protocol,
                             "real_available": CR.FULL, "label_placeholder": 1})
    return pd.DataFrame(rows)


def closed_form_one(method, dates, pairs, mt, rv):
    """Independent cell MSEs against F of one single-run system with m_top = mt and revision rv."""
    order = {(pt, dd): i for pt, dd, i in dates}
    out = {}
    for reg in CR.REGIONS:
        for c in CR.SUBSETS:
            for dirn in CR.DIRS:
                b = P["beta"]["cube"][reg][dirn]
                a_, g_, h_ = P["G"]["cube"][method][reg][c][dirn]["coef"]
                e = {"naive": [], "meet": [], "W": [], "G": []}
                for pr in pairs:
                    i1, i2 = order[(pr["patient"], pr["date_1"])], order[(pr["patient"], pr["date_2"])]
                    R1, R2 = rv(pr["patient"], i1, reg, c), rv(pr["patient"], i2, reg, c)
                    mc = {i1: mt(pr["patient"], i1, reg) - R1, i2: mt(pr["patient"], i2, reg) - R2}
                    RA, RB = (R1, R2) if dirn == "full_first" else (R2, R1)
                    mcB = mc[i2] if dirn == "full_first" else mc[i1]
                    e["naive"].append(RB ** 2)
                    e["meet"].append((RA - RB) ** 2)
                    e["W"].append(((1 - b) * RA - RB) ** 2)
                    e["G"].append((a_ + g_ * RA + h_ * mcB - RB) ** 2)
                out[(reg, c, dirn)] = {k: float(np.mean(v)) for k, v in e.items()}
    return out


def t13(state):
    dates, pairs, mtop, rev, d, V = state
    rng = np.random.default_rng(13)
    MD = {(pt, i, reg): rng.uniform(2.5, 4.0) for pt, _, i in dates for reg in CR.REGIONS}
    RD = {(pt, i, reg, c): rng.normal(0.1, 0.3) for pt, _, i in dates for reg in CR.REGIONS for c in CR.SUBSETS}
    MF = {(pt, i, reg): rng.uniform(2.5, 4.0) for pt, _, i in dates for reg in CR.REGIONS}
    RF = {(pt, i, reg, c): rng.normal(0.3, 0.4) for pt, _, i in dates for reg in CR.REGIONS for c in CR.SUBSETS}
    mt_d = lambda pt, i, reg: MD[(pt, i, reg)]  # noqa: E731
    rv_d = lambda pt, i, reg, c: RD[(pt, i, reg, c)]  # noqa: E731
    mt_f = lambda pt, i, reg: MF[(pt, i, reg)]  # noqa: E731
    rv_f = lambda pt, i, reg, c: RF[(pt, i, reg, c)]  # noqa: E731
    root = TMP / "readings_l7"
    fn = write_readings(pd.concat([synth_readings(dates, mtop, rev), synth_extra(dates, mt_d, rv_d, mt_f, rv_f)]),
                        root, "coreg")
    dx, files = CL.load_readings("coreg", runs=CL.RUNS, root_fn=fn, require_usable=False)
    dd_ = dx[dx["method"] == "dedicated"]
    ok = check("T13 loader: 27 runs; 'dedicated' assembled from the 15 own subsets (seed 0); unet_k_full 15 subsets",
               len(files) == 27 and set(dd_["input_mode"]) == set(ALLSUB) and set(dd_["seed"]) == {0} and
               len(dd_) == len(dates) * 3 * 15 and
               set(dx.loc[dx["method"] == "unet_k_full", "input_mode"]) == set(ALLSUB),
               f"{len(files)} files; dedicated rows {len(dd_)}")
    Vx, _ = CL.compute(CL.with_target_F(dx), P, pairs)
    cx = Vx["cells"]
    worst = 0.0
    for m, (mt, rv) in {"dedicated": (mt_d, rv_d), "unet_k_full": (mt_f, rv_f)}.items():
        cf = closed_form_one(m, dates, pairs, mt, rv)
        g = cx[cx["method"] == m]
        if len(g) != 84:
            worst = np.inf
            continue
        for r in g.itertuples():
            e = cf[(r.region, r.subset, r.direction)]
            for k in ("naive", "meet", "W", "G"):
                worst = max(worst, abs(getattr(r, f"mse_{k}") / e[k] - 1))
    ok &= check("T13 dedicated and unet_k_full: 84 cells each, cell MSEs against F = closed form", worst < 1e-9,
                f"max rel diff {worst:.2e}")
    six_same = np.allclose(cx[cx["method"].isin(CR.MULTI)][["mse_naive", "mse_meet", "mse_W", "mse_G", "mse_C6"]]
                           .to_numpy(), V["cells"][V["cells"]["method"].isin(CR.MULTI)][
                               ["mse_naive", "mse_meet", "mse_W", "mse_G", "mse_C6"]].to_numpy(), rtol=0, atol=0)
    ok &= check("T13 the six systems' cells are unchanged by the extra runs (C6 weights from the six systems only)",
                six_same)
    # ---- the analysis on a fake root with the 16 L7 runs
    base0, cfg0 = T10_STATE["base"], T10_STATE["cfg"]
    base = TMP / "lock_l7"
    shutil.rmtree(base, ignore_errors=True)
    shutil.copytree(base0, base, ignore=shutil.ignore_patterns("MARKER.json", "out"))
    cfg = {k: (v.replace(str(base0), str(base)) if isinstance(v, str) else v) for k, v in cfg0.items()}
    rdir = base / "runs"
    write_readings(synth_extra(dates, mt_d, rv_d, mt_f, rv_f), rdir, "coreg")
    hid = rdir / "K_brats2024_gli_ded_t2w"
    os.rename(hid, rdir / "_hidden_ded")
    rc, out, err = run_driver(dict(cfg, argv=["--single-lumiere-reading"]))
    ok &= check("T13 one dedicated network without readings: refused without the flag; no marker",
                rc != 0 and "ded_t2w" in err and not (base / "MARKER.json").exists(), err[-200:])
    os.rename(rdir / "_hidden_ded", hid)
    rc, out, err = run_driver(dict(cfg, argv=["--single-lumiere-reading"]))
    res = json.loads((base / "out" / "results_rule_C_lumiere.json").read_text()) if rc == 0 else {}
    mk = json.loads((base / "MARKER.json").read_text()) if (base / "MARKER.json").exists() else {}
    e = (res.get("L7") or {}).get("dedicated_and_full_set_only_control") or {}
    S = CL.structure_from_pairs(pairs)
    pts_ok = True
    for m, (mt, rv) in {"dedicated": (mt_d, rv_d), "unet_k_full": (mt_f, rv_f)}.items():
        cf = closed_form_one(m, dates, pairs, mt, rv)
        sums = {k: sum(v[k] for v in cf.values()) for k in ("naive", "meet", "W", "G")}
        want = {"W_vs_naive": sums["W"] / sums["naive"] - 1, "W_vs_meet": sums["W"] / sums["meet"] - 1,
                "G_vs_meet": sums["G"] / sums["meet"] - 1}
        v = e.get(m) or {}
        pts_ok &= v.get("status") == CL.NOV and v.get("n_cells") == 84 and all(
            abs(v[k]["point"] - w) < 1e-9 and v[k]["lo95"] <= v[k]["hi95"] for k, w in want.items())
    ok &= check("T13 analysis with the L7 runs: L7 item per system labelled 'reported without verdict', W vs naive / W "
                "vs meet / G vs meet points = closed form, intervals", rc == 0 and pts_ok and
                e.get("dedicated", {}).get("n_readings_files") == 15 and
                e.get("unet_k_full", {}).get("n_readings_files") == 1 and
                mk.get("l7_runs_without_usable_readings") == [] and mk.get("l7_runs_not_read_flag") is False,
                (err[-500:] if rc else json.dumps({m: e.get(m, {}).get("status") for m in CR.EXTRA})))
    ex = (res.get("exploratory_beyond_addendum_1") or {}).get("per_system_and_cells_coreg", {}).get("per_system", {})
    expl_txt = json.dumps(res.get("exploratory_beyond_addendum_1", {}).get("per_system_and_cells_coreg", {}))
    ok &= check("T13 the two systems are not reported under the exploratory part (a pointer to L7 only)",
                all(isinstance(ex.get(m), str) and "L7" in ex[m] for m in CR.EXTRA) and
                all(isinstance(ex.get(m), dict) for m in CR.MULTI), str({m: ex.get(m) for m in CR.EXTRA})[:200])
    cells = pd.read_csv(base / "out" / "cells_S_coreg_against_F.csv") if rc == 0 else pd.DataFrame()
    ok &= check("T13 coreg cell table: status column, extra systems labelled L7 reported without verdict",
                len(cells) == 8 * 84 and set(cells.loc[cells["method"].isin(CR.EXTRA), "status"]) ==
                {CL.CELL_STATUS[False]} and set(cells.loc[cells["method"].isin(CR.MULTI), "status"]) ==
                {CL.CELL_STATUS[True]})
    a = (res.get("L7") or {}).get("as_stored_L5_statistics") or {}
    ok &= check("T13 analysis: 'as stored' block = every statistic of L5 (CL6 difference and CL5 Holm present)",
                all(k in a for k in ("CL1", "CL2", "CL3", "CL4", "CL5", "CL6")) and
                "p_holm" in a.get("CL5", {}).get("W_vs_meet", {}) and
                "lo95" in a.get("CL6", {}).get("difference_from_frozen_W", {}) and a.get("status") == CL.NOV)
    sysl6 = (res.get("L6") or {}).get("systems", {})
    rep = (base / "out" / "REPORT_rule_C_LUMIERE.md").read_text() if rc == 0 else ""
    ok &= check("T13 CL7 'every other system' includes them (no verdict); report shows both L7 summaries",
                all(m in sysl6 for m in CR.EXTRA) and "| dedicated |" in rep and "| unet_k_full |" in rep and
                "every statistic of L5 under protocol 'as stored'" in rep and "not rendered" not in rep)
    # ---- the wrapper's real CPU readings of the 16 L7 runs (tests/test_infer_l7.py), when present
    w = WORK / "lumiere_build_tests/infer_test"
    have = [r for r in CL.RUNS_L7 if (w / f"K_brats2024_gli_{r}" / "lumiere_coreg_cases.csv").exists()]
    if len(have) == len(CL.RUNS_L7):
        fnw = lambda run, proto: w / f"K_brats2024_gli_{run}" / f"lumiere_{proto}_cases.csv"  # noqa: E731
        dw, fw = CL.load_readings("coreg", runs=CL.RUNS_L7, root_fn=fnw, require_usable=False)
        own_ok = True
        for r in CL.DED_RUNS:
            raw = pd.read_csv(fnw(r, "coreg"))
            raw = raw[(raw["output"] == "fused") & (raw["input_mode"] == DED_RUNS[r])]
            got = dw[(dw["method"] == "dedicated") & (dw["input_mode"] == DED_RUNS[r])]
            own_ok &= len(raw) == 3 and len(got) == 3 and np.allclose(
                np.sort(np.where(raw["pred_empty"] == 1, 0.0, raw["vol_pred_ml"])), np.sort(got["V"]), rtol=0, atol=0)
        ok &= check("T13 wrapper readings of the 16 L7 runs (CPU, BraTS export case) load into a complete 'dedicated' "
                    "(15 own subsets) and 'unet_k_full' (15 subsets) x 3 regions",
                    len(fw) == 16 and own_ok and len(dw[dw["method"] == "dedicated"]) == 45 and
                    len(dw[dw["method"] == "unet_k_full"]) == 45 and dw["vol_gt_ml"].isna().all())
    else:
        RESULTS["T13 wrapper readings of the 16 L7 runs (not yet written by tests/test_infer_l7.py)"] = {
            "pass": True, "detail": f"{len(have)} of 16 present; check skipped"}
    return ok


T10_STATE: dict = {}


# ---------------------------------------------------------------------------------------------- flagged L7 headers
def _canon(o):
    return json.dumps(o, sort_keys=True, default=str)


def t14(state):
    """--l7-runs-not-read with an L7 run whose column HEADER fails the precheck: the analysis runs with that run
    reported as not read (never loaded), exactly as when its file is missing."""
    base0, cfg0 = T10_STATE["base"], T10_STATE["cfg"]
    base = TMP / "lock_d3"
    shutil.rmtree(base, ignore_errors=True)
    shutil.copytree(TMP / "lock_l7", base, ignore=shutil.ignore_patterns("MARKER.json", "out"))
    cfg = {k: (v.replace(str(base0), str(base)) if isinstance(v, str) else v) for k, v in cfg0.items()}
    rdir = base / "runs"
    F, F7 = "--single-lumiere-reading", "--l7-runs-not-read"
    FULL_DED = "ded_" + CR.FULL.replace("+", "-")

    def rcsv(run, proto="coreg"):
        return rdir / f"K_brats2024_gli_{run}" / "eval_lumiere" / proto / f"lumiere_{proto}_cases.csv"

    def clean():
        (base / "MARKER.json").unlink(missing_ok=True)
        shutil.rmtree(base / "out", ignore_errors=True)

    def take(argv):
        rc, out, err = run_driver(dict(cfg, argv=argv))
        opened = json.loads(out.split("OPENED ", 1)[1].splitlines()[0]) if "OPENED " in out else []
        return {"rc": rc, "err": err, "opened": [o["path"] for o in opened],
                "res": json.loads((base / "out" / "results_rule_C_lumiere.json").read_text()) if rc == 0 else {},
                "marker": json.loads((base / "MARKER.json").read_text()) if (base / "MARKER.json").exists() else None,
                "cells": (base / "out" / "cells_S_coreg_against_F.csv").read_bytes() if rc == 0 else b""}

    def body(r):
        """Every output of a run except the provenance block and the recorded reason of the L7 runs not read."""
        x = json.loads(_canon(r["res"]))
        x.pop("meta", None)
        ((x.get("L7") or {}).get("dedicated_and_full_set_only_control") or {}).pop(
            "l7_runs_without_usable_readings_at_the_reading", None)
        return _canon(x)

    def item(r):
        return (r["res"].get("L7") or {}).get("dedicated_and_full_set_only_control") or {}

    def n_opens(r, run, proto="coreg"):
        tag = f"K_brats2024_gli_{run}/eval_lumiere/{proto}/"
        im = next((i for i, p in enumerate(r["opened"]) if p.endswith("MARKER.json")), None)
        idx = [i for i, p in enumerate(r["opened"]) if tag in p]
        return len(idx), (im is not None and all(i < im for i in idx))

    f = rcsv("ded_t2w")
    orig = f.read_bytes()
    raw = pd.read_csv(io.BytesIO(orig), dtype=str, keep_default_na=False)
    # ---- reference: the same L7 run MISSING, with the flag
    f.rename(f.with_suffix(".hidden"))
    ref = take([F, F7])
    clean()
    f.with_suffix(".hidden").rename(f)
    ok = check("T14 reference run: one L7 run (ded_t2w) missing, with --l7-runs-not-read",
               ref["rc"] == 0 and ref["marker"] is not None and
               ref["marker"].get("l7_runs_without_usable_readings") == ["ded_t2w"] and
               ref["marker"].get("l7_runs_not_loaded") == ["ded_t2w"] and
               item(ref).get("dedicated", {}).get("status", "").startswith("not read") and
               item(ref).get("unet_k_full", {}).get("status") == CL.NOV, ref["err"][-400:])
    # ---- (a) the header lacks a needed column; (b) the header carries a reference column
    variants = {"a needed column missing (real_available)": raw.drop(columns=["real_available"]),
                "a reference column present (vol_gt_ml)": raw.assign(vol_gt_ml="0")}
    for what, bad in variants.items():
        bad.to_csv(f, index=False)
        r0 = take([F])
        ok &= check(f"T14 {what}: refused without the flag, run named '(columns)'; no marker",
                    r0["rc"] != 0 and "ded_t2w (columns)" in r0["err"] and "--l7-runs-not-read" in r0["err"] and
                    r0["marker"] is None, r0["err"][-300:])
        r = take([F, F7])
        mk = r["marker"] or {}
        n, before = n_opens(r, "ded_t2w")
        it = item(r)
        ok &= check(f"T14 {what}: with the flag the analysis runs; marker records the run; its file is opened "
                    "once (header, before the marker) and not loaded",
                    r["rc"] == 0 and mk.get("l7_runs_without_usable_readings") == ["ded_t2w (columns)"] and
                    mk.get("l7_runs_not_read_flag") is True and mk.get("l7_runs_not_loaded") == ["ded_t2w"] and
                    n == 1 and before and r["res"].get("meta", {}).get("l7_runs_not_loaded") == ["ded_t2w"] and
                    len(r["res"]["meta"]["files_coreg"]) == 26 and
                    not any("ded_t2w/" in x.get("path", "") for x in r["res"]["meta"]["files_coreg"]),
                    (r["err"][-600:] if r["rc"] else f"opens of the flagged file {n}, all before the marker {before}"))
        ok &= check(f"T14 {what}: 'dedicated' reported as not read (14 files, none of the flagged run); unet_k_full "
                    "read",
                    it.get("dedicated", {}).get("status", "").startswith("not read") and
                    it.get("dedicated", {}).get("n_readings_files") == 14 and
                    not any("ded_t2w/" in p for p in it.get("dedicated", {}).get("readings_files", ["ded_t2w/"])) and
                    it.get("unet_k_full", {}).get("status") == CL.NOV and "W_vs_naive" in it.get("unet_k_full", {}) and
                    it.get("l7_runs_without_usable_readings_at_the_reading") == ["ded_t2w (columns)"],
                    str({m: it.get(m, {}).get("status") for m in CR.EXTRA})[:300])
        ok &= check(f"T14 {what}: every output equals the run with that run's file missing (L5, L6, L7, "
                    "exploratory part; coreg cell table byte for byte)",
                    r["rc"] == 0 and body(r) == body(ref) and r["cells"] == ref["cells"] and len(ref["cells"]) > 0)
        clean()
    # ---- (c) several L7 runs at once: one missing, two flagged (also the full-set dedicated network, unet_k_full)
    f.rename(f.with_suffix(".hidden"))
    keep = {}
    for run, col in ((FULL_DED, "dice"), ("unet_k_full", None)):
        g = rcsv(run)
        keep[run] = g.read_bytes()
        t = pd.read_csv(io.BytesIO(keep[run]), dtype=str, keep_default_na=False)
        (t.assign(**{col: "0"}) if col else t.drop(columns=["pred_empty"])).to_csv(g, index=False)
    r = take([F, F7])
    mk = r["marker"] or {}
    it = item(r)
    ok &= check("T14 three L7 runs at once (one missing, one with a 'dice' column, unet_k_full lacking a column), "
                "with the flag: analysis run, both systems not read, CL1-CL7 as in the reference run",
                r["rc"] == 0 and mk.get("l7_runs_without_usable_readings") ==
                ["unet_k_full (columns)", "ded_t2w", FULL_DED + " (columns)"] and
                mk.get("l7_runs_not_loaded") == ["unet_k_full", "ded_t2w", FULL_DED] and
                all(it.get(m, {}).get("status", "").startswith("not read") for m in CR.EXTRA) and
                it.get("dedicated", {}).get("n_readings_files") == 13 and
                it.get("unet_k_full", {}).get("n_readings_files") == 0 and
                n_opens(r, "unet_k_full") == (1, True) and n_opens(r, FULL_DED) == (1, True) and
                _canon(r["res"].get("L5")) == _canon(ref["res"].get("L5")) and
                _canon(r["res"].get("L6", {}).get("CL7")) == _canon(ref["res"].get("L6", {}).get("CL7")),
                (r["err"][-600:] if r["rc"] else str(mk.get("l7_runs_without_usable_readings"))))
    clean()
    for run, b in keep.items():
        rcsv(run).write_bytes(b)
    f.with_suffix(".hidden").rename(f)
    # ---- (d) the flagged L7 run also has a flagged 'as stored' file: not opened; the 'as stored' items are read
    variants["a needed column missing (real_available)"].to_csv(f, index=False)
    fa = rcsv("ded_t2w", "as_stored")
    fa.parent.mkdir(parents=True, exist_ok=True)
    raw.assign(vol_gt_ml="0").to_csv(fa, index=False)
    r = take([F, F7])
    a = (r["res"].get("L7") or {}).get("as_stored_L5_statistics")
    ok &= check("T14 flagged L7 run with a flagged 'as stored' file too: that file is not opened; the 'as stored' "
                "items are read and equal the reference run",
                r["rc"] == 0 and n_opens(r, "ded_t2w", "as_stored")[0] == 0 and isinstance(a, dict) and "CL1" in a and
                body(r) == body(ref), (r["err"][-600:] if r["rc"] else str(a)[:200]))
    clean()
    fa.unlink()
    fa.parent.rmdir()
    f.write_bytes(orig)
    # ---- (e) the flag does not relax the eleven runs of L4
    g = rcsv("rfnet_k")
    gb = g.read_bytes()
    pd.read_csv(io.BytesIO(gb), dtype=str, keep_default_na=False).drop(columns=["real_available"]).to_csv(g, index=False)
    r = take([F, F7])
    ok &= check("T14 a header-flagged run among the eleven: refused also with --l7-runs-not-read; no marker",
                r["rc"] != 0 and "rfnet_k (columns)" in r["err"] and r["marker"] is None and
                not (base / "out").exists(), r["err"][-300:])
    g.write_bytes(gb)
    # ---- all files restored: the plain run on this root needs no flag and records nothing as not loaded
    r = take([F])
    mk = r["marker"] or {}
    ok &= check("T14 files restored: the run without the flag; marker records no L7 run as missing or not loaded",
                r["rc"] == 0 and mk.get("l7_runs_without_usable_readings") == [] and
                mk.get("l7_runs_not_loaded") == [] and mk.get("l7_runs_not_read_flag") is False and
                len(r["res"]["meta"]["files_coreg"]) == 27 and
                all(item(r).get(m, {}).get("status") == CL.NOV for m in CR.EXTRA) and
                _canon(r["res"].get("L5")) == _canon(ref["res"].get("L5")), r["err"][-400:])
    return ok


def t11(state):
    dates, pairs, mtop, rev, d, V = state
    ref = {(CL.case_id(pt, dd), r): (mtop("acorn_k", pt, i, r) + 0.1) ** 3 for pt, dd, i in dates for r in CR.REGIONS}
    out = CL.rhuh_descriptive(d, ref, pairs, P)
    return check("T11 expert reference: labelled descriptive statistics",
                 out["label"] == CL.RHUH_LABEL and "W_vs_meet" in out and out["n_cells"] == 504)


def main():
    stamp = subprocess.run(["date"], capture_output=True, text=True).stdout.strip()
    shutil.rmtree(TMP, ignore_errors=True)
    TMP.mkdir(parents=True)
    res = {}
    state = None
    for name, fn in (("T1", t1), ("T2-T6", None), ("T3", t3), ("T7", None), ("T8", t8), ("T9", t9), ("T10", None),
                     ("T11", None), ("T12", None), ("T13", None), ("T14", None)):
        try:
            if name == "T2-T6":
                res[name], state = t2_t5_t6()
            elif name == "T7":
                res[name] = t7(state)
            elif name == "T10":
                res[name] = t10(state)
            elif name == "T11":
                res[name] = t11(state)
            elif name == "T12":
                res[name] = t12(state)
            elif name == "T13":
                res[name] = t13(state)
            elif name == "T14":
                res[name] = t14(state)
            else:
                res[name] = fn()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            res[name] = False
            RESULTS[f"{name} crashed"] = {"pass": False, "detail": traceback.format_exc()[-1500:]}
    out = {"date_stamp": stamp, "all_pass": all(res.values()) and all(v["pass"] for v in RESULTS.values()),
           "n_checks": len(RESULTS), "checks": RESULTS,
           "script_sha256": CL.sha256(FROZEN / "confirm_rule_c_lumiere.py")}
    (HERE / "logs" / "test_confirm_lumiere.json").write_text(json.dumps(out, indent=1, default=str))
    print("ALL PASS" if out["all_pass"] else "FAILURES")
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
