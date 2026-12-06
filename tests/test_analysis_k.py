"""Tests of results/analysis/kfam/analysis_k.py (strata, verdict boundaries, bootstrap, freeze and stage handling,
role guard).

Synthetic data only: every evaluation table is generated here; no file under runs/ is opened. The freeze / stage tests
write a synthetic runs root under $ACORN_WORK/analysis_k_dev/ (default /tmp/acorn_work) and run the script with --dev.
Runs with pytest (``pytest tests/test_analysis_k.py``) or with ``python -I tests/test_analysis_k.py``.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import unittest
import uuid
import zlib
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "results/analysis/kfam"))
import analysis_k as K  # noqa: E402

DEV_ROOT = Path(os.environ.get("ACORN_WORK", "/tmp/acorn_work")) / "analysis_k_dev"
ISLES, BRATS = "isles2022", "brats2024_gli"


# ------------------------------------------------------------------------------------------------ helpers
def reset(role: str = "val") -> None:
    K.STATE.clear()
    K.STATE.update({"stage": "val", "test_open": False, "warnings": [], "files": [], "checks": {}, "dev": True,
                    "preview": False, "eval_role": role, "amd8": [], "coreg_substituted": [], "empty_tables": {}})
    K.VERDICTS.clear()


def subsets(ds: str) -> list:
    f = K.DATASETS[ds]["families"]
    return ["+".join(c) for k in range(1, len(f) + 1) for c in combinations(f, k)]


def rows(ds, exp, seed, split, proto, n_cases, vol, modes=None, regions=None, cond=None, condk=None, dice=None,
         extra=None, case0=0):
    """Evaluator-shaped fused rows; ``vol(i, mode, region)`` gives the predicted volume (reference 10 mL)."""
    out = []
    for i in range(case0, case0 + n_cases):
        cid = f"case{i:04d}"
        for mode in modes or subsets(ds):
            for r in regions or K.DATASETS[ds]["regions"]:
                e = {"exp_id": exp, "seed": seed, "dataset": ds, "split": split, "protocol": proto,
                     "condition": cond if cond else proto, "condition_k": condk if condk is not None else np.nan,
                     "case_id": cid, "group_id": cid, "subject_key": cid, "input_mode": mode,
                     "n_sources": mode.count("+") + 1, "output": "fused", "region": r,
                     "dice": dice(i, mode, r) if dice else 0.8, "gt_empty": 0, "pred_empty": 0, "vol_gt_ml": 10.0,
                     "vol_pred_ml": float(vol(i, mode, r))}
                if extra:
                    e.update(extra(i, mode, r))
                out.append(e)
    return out


def frame(rs) -> pd.DataFrame:
    d = pd.DataFrame(rs)
    for c in ("case_id", "group_id", "subject_key", "input_mode", "region", "split", "exp_id", "dataset"):
        d[c] = d[c].astype(str)
    d["role"] = d["split"]
    d["file"] = "synthetic"
    return d


def is_full(ds, mode):
    return mode.count("+") + 1 == len(K.DATASETS[ds]["families"])


# ------------------------------------------------------------------------------------------------ (a) strata
def test_strata_one_stratum_per_item_and_sums():
    reset()
    ds = ISLES

    def vol(seed):
        def v(i, mode, r):
            if is_full(ds, mode):
                return (4.9 if seed == 2026 else 5.1) if i < 10 else 25.0
            return 7.0 if (i + len(mode)) % 3 else 4.0
        return v
    d = frame(rows(ds, "K_isles2022_acorn_k", 2026, "val", "native", 20, vol(2026)) +
              rows(ds, "K_isles2022_acorn_k_s2", 2027, "val", "native", 20, vol(2027)))
    d = K.finish_dataset(d)
    ev = {ds: K.claim_methods(d[d["role"] == "val"])}
    cons, strata = K.consistency_table(ev, {"edges": {ds: {"strata": {"lesion": [1.0, 5.0, 20.0]}}}}, "val")
    tot = strata.groupby(K.CELL)[["n", "k"]].sum()
    ref = cons.set_index(K.CELL)[["n", "k"]].reindex(tot.index)
    assert (tot["n"].to_numpy() == ref["n"].to_numpy()).all()
    assert np.allclose(tot["k"].to_numpy(float), ref["k"].to_numpy(float))
    # seeds 4.9 / 5.1 -> seed mean 5.0 -> ONE stratum (1, 5], not two
    x = strata[strata["input_mode"] == "dwi"].set_index("stratum_mL")["n"]
    assert int(x["(1.0,5.0]"]) == 10 and int(x["(20.0,inf]"]) == 10 and "(5.0,20.0]" not in x.index


# ------------------------------------------------------------------------------------------------ (c) C1 boundaries
def c1_verdict(shares: dict) -> dict:
    reset()
    ds = ISLES
    rs = []
    for m, k in shares.items():
        rs += rows(ds, f"K_isles2022_{m}", 2026, "val", "native", 100,
                   lambda i, mode, r, k=k: 20.0 if (mode.count("+") == 0 and i < k) else 10.0)
    d = K.finish_dataset(frame(rs))
    ev = {ds: K.claim_methods(d)}
    K.c1_exposure(ev, K.boots(ev, 20), "val")
    return [v for v in K.VERDICTS if v["claim"] == "C1"][0]


def test_c1_spread_exactly_5pp_is_within():
    assert not (0.76 - 0.71 <= 0.05)  # the floating-point trap at the boundary
    v = c1_verdict({"acorn_k": 71, "hemis_k": 76, "unet_k_full": 95})
    assert v["outcome"] == "supported", v
    assert "spread 5.0 pp" in v["detail"] and "seeds per method acorn_k 1, hemis_k 1, unet_k_full 1" in v["detail"]
    assert v["role"] == "val" and v["preview"] is False


def test_c1_gap_exactly_15pp_is_at_least():
    assert not (0.83 - 0.68 >= 0.15)
    v = c1_verdict({"acorn_k": 66, "hemis_k": 68, "unet_k_full": 83})
    assert v["outcome"] == "supported", v
    assert "gap to the worst group method 15.0 pp" in v["detail"]
    v = c1_verdict({"acorn_k": 66, "hemis_k": 68, "unet_k_full": 82})   # 14 pp: not supported
    assert v["outcome"] == "not supported"
    v = c1_verdict({"acorn_k": 70, "hemis_k": 76, "unet_k_full": 95})   # 6 pp spread: not supported
    assert v["outcome"] == "not supported"


def test_tolerance_helpers():
    assert K.le_tol(0.76 - 0.71, 0.05) and K.ge_tol(0.83 - 0.68, 0.15)
    assert not K.lt_tol(0.85, 0.85) and K.lt_tol(0.84, 0.85) and K.ge_tol(0.87 - 1e-12, 0.87)
    assert not K.le_tol(0.0500001, 0.05)


# ------------------------------------------------------------------------------------------------ (b) C6 every set
def c6_rows(spec):
    """spec: {(dataset, set): {'small_vol': lo, 'seed_spread': lo}} -> paired-difference + auroc rows."""
    out = []
    for (ds, st), cmp_ in spec.items():
        out.append({"dataset": ds, "method": "acorn_e_k", "set": st, "endpoint": "fail", "kind": "auroc",
                    "signal": "U", "vs": "", "value_lo": 0.5})
        for c, lo in cmp_.items():
            out.append({"dataset": ds, "method": "acorn_e_k", "set": st, "endpoint": "fail",
                        "kind": "paired_difference", "signal": "U", "vs": c, "value_lo": lo})
    return pd.DataFrame(out)


def test_c6_requires_every_set():
    split = {"information_poor": {"small_vol": 0.05, "seed_spread": -0.01},
             "conditions": {"small_vol": -0.02, "seed_spread": 0.03}}
    both = {"information_poor": {"small_vol": 0.05, "seed_spread": 0.01},
            "conditions": {"small_vol": 0.02, "seed_spread": 0.03}}
    # comparators beaten in different sets must not count as 'beats' on both datasets
    t = c6_rows({(ds, st): v for ds in (BRATS, ISLES) for st, v in split.items()})
    (m, s, per_ds), = K.c6_aggregate(t)
    assert [b for _, b, _ in per_ds] == [False, False]
    t = c6_rows({(ds, st): v for ds in (BRATS, ISLES) for st, v in both.items()})
    (_, _, per_ds), = K.c6_aggregate(t)
    assert [b for _, b, _ in per_ds] == [True, True]
    # a set with an AUROC but no paired row fails the dataset
    t = pd.concat([t, pd.DataFrame([{"dataset": ISLES, "method": "acorn_e_k", "set": "extra", "endpoint": "fail",
                                     "kind": "auroc", "signal": "U", "vs": "", "value_lo": 0.5}])])
    (_, _, per_ds), = K.c6_aggregate(t)
    assert dict((ds, b) for ds, b, _ in per_ds) == {BRATS: True, ISLES: False}


# ------------------------------------------------------------------------------------------------ (d) descriptive labels
def test_descriptive_label_first_dataset():
    reset()
    ds = ISLES
    rng = np.random.default_rng(1)
    rs = []
    for m in ("acorn_k", "hemis_k"):
        rs += rows(ds, f"K_isles2022_{m}", 2026, "val", "native", 40, lambda i, mode, r: 10 * math.exp(
            rng.normal(0, 0.3)), dice=lambda i, mode, r: float(np.clip(rng.normal(0.7, 0.1), 0, 1)))
    d = K.finish_dataset(frame(rs))
    ev = {ds: K.claim_methods(d)}
    t = K.d14_primary(ev, K.boots(ev, 200), "val", {ds: {"best_baseline": "hemis_k"}})
    v = [v for v in K.VERDICTS if v["claim"] == "D14"][0]
    assert v["outcome"].startswith("descriptive: ") and v["outcome"].endswith(" of 7 TOST-equivalent"), v
    assert "seeds per method acorn_k 1, hemis_k 1" in v["detail"]
    assert len(t) == 7 and not t["counted_equivalent"].any()


def test_descriptive_brats_ci_beyond_margin_not_counted():
    reset()
    ds = BRATS
    rng = np.random.default_rng(2)

    def vol(m):
        def v(i, mode, r):
            if m == "acorn_k" and mode.count("+") == 0 and rng.random() < 0.5:
                return 25.0
            return 10.0
        return v
    rs = []
    for m in ("acorn_k", "hemis_k"):
        rs += rows(ds, f"K_brats2024_gli_{m}", 2026, "val", "coreg", 40, vol(m),
                   dice=lambda i, mode, r: 0.8 + 0.001 * (i % 3))
    d = K.finish_dataset(frame(rs))
    ev = {ds: K.claim_methods(d)}
    t = K.d14_primary(ev, K.boots(ev, 200), "val", {ds: {"best_baseline": "hemis_k"}})
    assert len(t) == 9
    dice_rows, cons_rows = t[t["test"] == "dice_equivalence"], t[t["test"] == "consistency_equivalence"]
    assert not dice_rows["descriptive_ci95_beyond_margin"].any()            # margin note: 3 pp items only
    assert cons_rows["descriptive_ci95_beyond_margin"].all()                 # ~50 pp differences
    assert not cons_rows["counted_equivalent"].any()
    assert (t["counted_equivalent"] == (t["equivalent_holm"] & ~t["descriptive_ci95_beyond_margin"])).all()
    v = [v for v in K.VERDICTS if v["claim"] == "D14"][0]
    assert "consistency items descriptive (95 % CI beyond 3 pp, not counted)" in v["outcome"]
    n_eq = int(v["outcome"].split(" of ")[0])
    assert n_eq == int(t["counted_equivalent"].sum())


# ------------------------------------------------------------------------------------------------ (f) bootstrap hygiene
def test_spearman_constant_after_rounding_dropped():
    x = np.array([0.3, 0.1 + 0.2, 0.3, 0.3, 0.1 + 0.2])
    assert np.std(x) > 0                     # passes the old np.std filter ...
    assert K.spear_usable(x, np.arange(5.0)) is None   # ... but is constant after rounding to 1e-12
    assert K.spear_usable(np.array([1.0, np.nan, 2, 3]), np.arange(4.0)) is None
    r = K.spear_usable(np.arange(6.0), -np.arange(6.0))
    assert r == -1.0
    s = K.boot_summary([None, float("nan"), float("inf")] + list(np.linspace(-0.9, -0.1, 40)), 43)
    assert s["n_draws_usable"] == 40 and s["n_draws_requested"] == 43
    assert np.isfinite(s["rho_lo"]) and np.isfinite(s["rho_hi"]) and s["rho_lo"] < s["rho_hi"]
    assert np.isnan(K.boot_summary([None] * 5 + [0.1] * 5, 10)["rho_lo"])


def test_c9_bootstrap_ci_finite_with_tied_cells():
    """The C9 loop on cells with many ties: some resamples are constant; the CI must stay finite."""
    x = np.array([0.0, 0.0, 0.0, 0.0, 0.05, 0.0, 0.1])
    y = np.array([0.0, 0.0, 0.0, 0.0, 0.1, 0.02, 0.3]) + np.array([0, 5.55e-17, 0, 0, 0, 0, 0])
    y = np.round(y, K.ROUND)
    rng = np.random.default_rng(K.SEED)
    bs = [K.spear_usable(x[i], y[i]) for i in (rng.integers(0, len(x), len(x)) for _ in range(2000))]
    s = K.boot_summary(bs, 2000)
    assert s["n_draws_usable"] < 2000 and np.isfinite(s["rho_lo"]) and np.isfinite(s["rho_hi"])


def test_weighted_conformal_q_matches_expanded_sample():
    rng = np.random.default_rng(3)
    v = np.sort(rng.gamma(2.0, 0.3, 30))
    ones = np.ones((1, 30))
    assert K.weighted_conformal_q(v, ones, 0.1)[0] == K.conformal_q(v, 0.1)
    W = rng.multinomial(30, np.full(30, 1 / 30), size=50).astype(float)
    q = K.weighted_conformal_q(v, W, 0.1)
    for w, qq in zip(W, q):
        assert qq == K.conformal_q(np.repeat(v, w.astype(int)), 0.1)


def isles_with_dedicated(split, n, proto="native", seeds=(2026,), case0=0):
    """ACORN-K (given seeds), hemis_k, unet_k_full and the seven dedicated networks; subset s has a log-volume
    error scale growing with its informativeness rank (so q and I rank inversely)."""
    ds = ISLES
    S = subsets(ds)
    scale = {s: 0.05 + 0.1 * k for k, s in enumerate(sorted(S, key=lambda s: -s.count("+")))}
    rng = np.random.default_rng(zlib.crc32(f"{split}|{proto}|{case0}".encode()))
    rs = []

    def vol(i, mode, r):
        return 10 * math.exp(rng.normal(0, scale[mode]))

    def dice(i, mode, r):
        return float(np.clip(0.9 - scale[mode] + rng.normal(0, 0.02), 0, 1))
    for k, sd in enumerate(seeds):
        rs += rows(ds, "K_isles2022_acorn_k" + ("" if k == 0 else f"_s{k + 1}"), sd, split, proto, n, vol,
                   dice=dice, case0=case0)
    for m in ("hemis_k", "unet_k_full"):
        rs += rows(ds, f"K_isles2022_{m}", 2026, split, proto, n, vol, dice=dice, case0=case0)
    for s in S:
        rs += rows(ds, f"K_isles2022_ded_{s.replace('+', '-')}", 2026, split, proto, n, vol, modes=[s], dice=dice,
                   case0=case0)
    return rs


def test_mondrian_q_bootstrap_ci():
    reset()
    val = K.finish_dataset(frame(isles_with_dedicated("val", 25)))
    cal = K.finish_dataset(frame(isles_with_dedicated("calib", 40, case0=100)))
    info = K.informativeness({ISLES: val})
    qb = K.mondrian_q_boot({ISLES: cal}, info, 300)
    r = qb[(qb["method"] == "acorn_k") & (qb["informativeness"] == "I_dice")].iloc[0]
    assert r["n_subsets"] == 7 and 0 < r["n_draws_usable"] <= 300 and r["n_draws_requested"] == 300
    assert np.isfinite(r["rho_lo"]) and np.isfinite(r["rho_hi"]) and r["rho_lo"] <= r["rho_boot_point"] <= r["rho_hi"]
    # the point estimate equals the Spearman over the stored calib_quantiles (seed-mean q_10) used by d12_spearman
    q = K.calib_quantiles({ISLES: cal})
    qq = q[(q["scheme"] == "subset") & (q["method"] == "acorn_k")].groupby("input_mode")["q_10"].mean()
    I = info.set_index("input_mode")
    from scipy.stats import spearmanr
    assert abs(spearmanr(I.loc[qq.index, "I_dice"], qq).statistic - r["rho_boot_point"]) < 1e-12
    assert K.informativeness_reading("I_dice", -0.9, -0.2) == "ranks inversely"
    assert K.informativeness_reading("I_dice", -0.9, 0.1).startswith("does not")
    assert K.informativeness_reading("I_dice", float("nan"), -0.1) == "CI not computable"


# ------------------------------------------------------------------------------------------------ (g) coreg substitution
def test_coreg_substitution_at_c1_level():
    reset("calib")
    ds = BRATS
    L = "t2f_5mm_tilt0"
    with_t2f = [s for s in subsets(ds) if "t2f" in s.split("+")]
    rs = rows(ds, "K_brats2024_gli_acorn_k", 2026, "calib", "coreg", 5, lambda i, m, r: 10.0)
    rs += rows(ds, "K_brats2024_gli_acorn_k", 2026, "calib", "c1", 5,
               lambda i, m, r: 30.0 if is_full(ds, m) else 12.0, modes=with_t2f, cond=L, condk=2)
    d = K.finish_dataset(frame(rs))
    c1 = d[d["protocol"] == "c1"]
    assert c1["input_mode"].nunique() == 15 and len(with_t2f) == 8
    sub = c1[c1["from_coreg"]]
    assert set(sub["input_mode"]) == set(subsets(ds)) - set(with_t2f)          # the 7 subsets without t2f
    assert (sub["vol_pred_ml"] == 10.0).all()                                   # their coreg row
    assert (sub["Vf"] == 30.0).all() and (c1["Vf"] == 30.0).all()               # V_full from the DEGRADED full set
    assert (sub["level"] == L).all() and sub["item"].str.endswith("#2").all()
    assert not c1[~c1["from_coreg"]]["input_mode"].isin(sub["input_mode"]).any()
    assert (d[d["protocol"] == "coreg"]["Vf"] == 10.0).all()                    # coreg rows untouched
    e, = K.STATE["coreg_substituted"]
    assert e["n_items"] == 5 and e["level"] == L and e["n_rows"] == 7 * 3 * 5
    # the substituted subsets are inconsistent vs the degraded full set (10 vs 30 mL), as at the real c1 level
    assert (sub["inc"] == 1).all()


# ------------------------------------------------------------------------------------------------ (h) evidential arm parity
def evid_arm_frame(perturb=None):
    ds = ISLES
    v = lambda i, m, r: 5.0 + i + 0.1 * len(m)  # noqa: E731
    rs = rows(ds, "K_isles2022_unet_k", 2026, "val", "native", 12, v)
    rs += rows(ds, "K_isles2022_unet_k_s2", 2027, "val", "native", 12, lambda i, m, r: 1.1 * v(i, m, r))
    arm = rows(ds, "K_isles2022_unet_e_k", 2026, "val", "native", 12, v,
               extra=lambda i, m, r: {"evid_u": 0.1 * (i % 5)})
    if perturb:
        perturb(arm)
    return frame(rs + arm)


def test_evidential_arm_parity_pass_and_void():
    reset()
    d = K.finish_dataset(evid_arm_frame())
    e, = K.STATE["amd8"]
    assert e["result"] == "pass" and e["n_unmatched"] == 0 and e["n_joined"] == 12 * 7
    assert (d["method"] == "unet_e_k").any()
    arm = d[d["method"] == "unet_e_k"]
    assert arm["U"].notna().all() and arm["seed_spread"].notna().all()       # backbone seed spread
    for key, val in (("vol_pred_ml", 1e-9), ("dice", 1e-6), ("pred_empty", 1)):
        reset()

        def pert(a, key=key, val=val):
            a[3][key] = a[3][key] + val
        d = K.finish_dataset(evid_arm_frame(pert))
        e, = K.STATE["amd8"]
        assert str(e["result"]).startswith("void") and e[f"n_diff_{key}"] == 1, (key, e)
        assert not (d["method"] == "unet_e_k").any()                        # the void arm is not read
    reset()
    d = K.finish_dataset(evid_arm_frame(lambda a: a.pop()))                 # fewer arm rows: still a pass
    assert K.STATE["amd8"][0]["result"] == "pass"
    reset()
    d = K.finish_dataset(evid_arm_frame(lambda a: a.append(dict(a[0], case_id="fake0999", group_id="fake0999",
                                                                subject_key="fake0999"))))
    assert str(K.STATE["amd8"][0]["result"]).startswith("void") and K.STATE["amd8"][0]["n_unmatched"] == 1


def test_evidential_method_without_seed_spread_fails_loudly():
    reset()
    ds = ISLES
    rs = rows(ds, "K_isles2022_acorn_x_k", 2026, "val", "native", 12, lambda i, m, r: 5.0 + i,
              extra=lambda i, m, r: {"evid_u": 0.2})
    try:
        K.finish_dataset(frame(rs))
    except RuntimeError as exc:
        assert "seed-spread" in str(exc)
    else:
        raise AssertionError("an evidential method without a seed-spread source must fail loudly")


# ------------------------------------------------------------------------------------------------ files / stage tests
def write_eval(root: Path, rs: list) -> None:
    d = pd.DataFrame(rs)
    for (exp, split, proto, cond), g in d.groupby(["exp_id", "split", "protocol", "condition"]):
        ds = g["dataset"].iloc[0]
        p = root / exp / "eval_kfam"
        p.mkdir(parents=True, exist_ok=True)
        name = f"{ds}_{split}_{proto}" + (f"_c{cond}" if proto == "c1" else "") + "_cases.csv"
        g.to_csv(p / name, index=False)


def dev_dir(tag: str) -> Path:
    p = DEV_ROOT / f"{tag}_{uuid.uuid4().hex[:8]}"
    p.mkdir(parents=True)
    return p


def synthetic_root(tag: str) -> Path:
    base = dev_dir(tag)
    runs = base / "runs"
    write_eval(runs, isles_with_dedicated("val", 25, seeds=(2026, 2027)))
    write_eval(runs, isles_with_dedicated("calib", 30, seeds=(2026, 2027), case0=100))
    return base


def run_main(args) -> int:
    reset()
    return K.main([str(a) for a in args])


def refused(args) -> str:
    try:
        run_main(args)
    except SystemExit as exc:
        return str(exc)
    raise AssertionError(f"stage call must be refused: {args}")


VAL_SUBSETS = ROOT / "results/analysis/kfam/val_subsets_v3.json"   # data file of the validation subsets (not in the repo)


def test_preview_and_partial_freeze_refused_by_stage_test():
    if not VAL_SUBSETS.is_file():
        raise unittest.SkipTest(f"{VAL_SUBSETS.name} not found (written by results/analysis/kfam/jobs/make_val_subsets.py)")
    base = synthetic_root("freeze")
    runs = base / "runs"
    try:
        out = base / "out_preview"
        common = ["--runs-root", runs, "--out-dir", out, "--choice-path", out / "best_baseline_choice.json", "--dev",
                  "--n-boot", 40]
        assert run_main(common + ["--preview"]) == 0
        fz = json.loads((out / "frozen" / "frozen_val_stage.json").read_text())
        ch = json.loads((out / "best_baseline_choice.json").read_text())
        for x in (fz, ch):
            assert x["amendment9_marked"] and x["preview"] and not x["complete_freeze"]
            assert x["datasets_frozen"] == [ISLES]
        assert "d12_mondrian_q_ci" in fz and len(fz["d12_mondrian_q_ci"]) > 0
        prev = out / "preview_val"
        csvs = sorted(prev.glob("*.csv"))
        assert len(csvs) > 15 and all(f.stat().st_size > 1 for f in csvs)    # empty tables carry a header
        for f in csvs:
            pd.read_csv(f)                                                   # readable, no EmptyDataError
        vs = json.loads((prev / "verdicts.json").read_text())
        assert vs and all(v["role"] == "val" and v["preview"] is True for v in vs)
        rep = (prev / "REPORT_K.md").read_text()
        top = (out / "REPORT_K.md").read_text()
        assert "VALIDATION PREVIEW" in top.splitlines()[0] and "VALIDATION PREVIEW" in rep.splitlines()[0]
        assert "## Tables without rows" in rep
        msg = refused(["--test"] + common)
        assert "--preview" in msg, msg
        assert not (out / "frozen" / "TEST_STAGE_OPENED.json").exists()
        # --datasets subset (no preview): marked partial, refused as well
        out2 = base / "out_subset"
        c2 = ["--runs-root", runs, "--out-dir", out2, "--choice-path", out2 / "best_baseline_choice.json", "--dev",
              "--n-boot", 40]
        assert run_main(c2 + ["--datasets", ISLES]) == 0
        assert json.loads((out2 / "frozen" / "frozen_val_stage.json").read_text())["partial"] is True
        msg = refused(["--test"] + c2)
        assert "--datasets subset" in msg, msg
        assert not (out2 / "frozen" / "TEST_STAGE_OPENED.json").exists()
        # the stage-'test' overrides are gone
        assert "accepts neither" in refused(["--test", "--allow-incomplete-choice"] + c2)
        assert "accepts neither" in refused(["--test", "--datasets", ISLES] + c2)
        # a freeze written without the completeness markers (simulated) is refused
        fz2 = json.loads((out2 / "frozen" / "frozen_val_stage.json").read_text())
        old = {k: v for k, v in fz2.items() if k not in ("amendment9_marked", "preview", "partial", "complete_freeze")}
        assert K.freeze_problems(old, {}, pd.DataFrame(), set())
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_preview_never_writes_into_the_real_freeze_location():
    base = synthetic_root("default")
    real_out, real_choice = K.DEFAULT_OUT, K.DEFAULT_CHOICE
    try:   # the 'real' location is redirected into the dev folder, so a failure cannot touch the project's freeze
        K.DEFAULT_OUT, K.DEFAULT_CHOICE = base / "fake_real", base / "fake_real_choice.json"
        msg = refused(["--runs-root", base / "runs", "--out-dir", K.DEFAULT_OUT, "--choice-path",
                       base / "c.json", "--dev", "--preview"])
        assert "never written into the real freeze location" in msg
        msg = refused(["--runs-root", base / "runs", "--out-dir", base / "o", "--choice-path", K.DEFAULT_CHOICE,
                       "--dev", "--datasets", ISLES])
        assert "never written into the real freeze location" in msg
        assert not K.DEFAULT_CHOICE.exists() and not (base / "o" / "frozen").exists()
    finally:
        K.DEFAULT_OUT, K.DEFAULT_CHOICE = real_out, real_choice
        shutil.rmtree(base, ignore_errors=True)


def test_freeze_problems_complete_freeze_passes():
    mark = {"amendment9_marked": True, "preview": False, "partial": False, "complete_freeze": True,
            "incomplete_reasons": [], "datasets_frozen": sorted(K.DATASETS)}
    frozen = dict(mark, models={ds: {"acorn_k": {}} for ds in K.DATASETS})
    doc = dict(mark, datasets={ds: {"complete": True} for ds in K.DATASETS})
    q = pd.DataFrame({"dataset": sorted(K.DATASETS)})
    assert K.freeze_problems(frozen, doc, q, set(K.DATASETS)) == []
    f2 = dict(frozen, datasets_frozen=[ISLES, BRATS])
    bad = K.freeze_problems(f2, doc, q, {ISLES, BRATS, "msd_task01"})
    assert any("outside the freeze" in b for b in bad)
    d2 = dict(doc, datasets={ds: {"complete": ds != BRATS} for ds in K.DATASETS})
    assert any(b.startswith(f"{BRATS}: best-baseline") for b in K.freeze_problems(frozen, d2, q, set()))


# ------------------------------------------------------------------------------------------------ role guard
def test_role_guard():
    reset()
    assert K.is_test_path("r/K_x/eval_kfam/isles2022_test_native_cases.csv")
    assert K.is_test_path("r/K_x/test/isles2022_val_native_cases.csv")
    assert not K.is_test_path("r/K_x/eval_kfam/isles2022_val_native_cases.csv")
    try:
        K.guard("r/K_x/eval_kfam/isles2022_test_native_cases.csv")
    except K.TestAccessError:
        pass
    else:
        raise AssertionError("guard must refuse a test-role path in stage 'val'")
    base = dev_dir("guard")
    try:
        runs = base / "runs"
        rs = rows(ISLES, "K_isles2022_acorn_k", 2026, "val", "native", 3, lambda i, m, r: 5.0)
        rs[0] = dict(rs[0], split="test", output="ssn")   # a test value on a NON-fused row only
        write_eval(runs, [r for r in rs if r["split"] == "val"])
        f = runs / "K_isles2022_acorn_k" / "eval_kfam" / "isles2022_val_native_cases.csv"
        pd.DataFrame(rs).to_csv(f, index=False)
        try:
            K.load_eval_file(str(f), check_manifest=False)
        except K.TestAccessError:
            pass
        else:
            raise AssertionError("the split check must run on the full file, before the fused-row filter")
        # a test-role file next to val files is never discovered or opened in stage 'val'
        write_eval(runs, rows(ISLES, "K_isles2022_hemis_k", 2026, "test", "native", 3, lambda i, m, r: 5.0))
        found = K.discover(runs, ("val", "calib", "test"))
        assert found and not any("_test_" in os.path.basename(x) for x in found)
        assert K.discovered_datasets(runs, "test") == {ISLES}           # names only
        assert not K.STATE["files"]                                       # nothing recorded as opened
    finally:
        shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted((k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)):
        try:
            fn()
            print(f"PASS {name}", flush=True)
        except unittest.SkipTest as e:
            print(f"SKIP {name}: {e}", flush=True)
        except Exception as e:  # noqa: BLE001
            fails += 1
            import traceback
            traceback.print_exc()
            print(f"FAIL {name}: {e!r}", flush=True)
    print(f"{'ALL PASSED' if not fails else f'{fails} FAILED'}")
    sys.exit(1 if fails else 0)
