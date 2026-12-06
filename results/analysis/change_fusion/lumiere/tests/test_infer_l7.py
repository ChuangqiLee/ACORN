"""Tests of infer_lumiere.py on the 15 dedicated networks (runs/K_brats2024_gli_ded_<subset>) and the full-set-only
control (runs/K_brats2024_gli_unet_k_full) (infer_lumiere.RUNS_L7), CPU, in the project container:

    bash results/analysis/kfam/jobs/ctr.sh 'python -B results/analysis/change_fusion/lumiere/tests/test_infer_l7.py [runs]'

No LUMIERE file is opened: the cases are the BraTS-GLI-00060-100 export (validation role) of tests/test_build_cache.py.
Per run:
  I1-I4  tests/test_infer.py test_run (unchanged): the wrapper's sample equals the evaluator's sample; the wrapper's
         readings equal the evaluator's readings on CPU for every subset the run writes (15 for unet_k_full; for a
         dedicated network the subsets containing its input); no reference column; stored readings (informational);
         t1c never read in the subsets without it;
  P1     the parity subsets of the run (infer_lumiere.parity_subsets) = the subsets of the stored K-family validation
         readings of the two parity cases (read through analysis_k.load_eval_file), 15 or 2^(4 - k);
  P2     infer_lumiere.parity_criterion: the stored readings against themselves pass; one changed volume, one changed
         empty flag, one missing key, one extra key each fail; for one of the eleven runs (unet_k) the expected count
         is 15 subsets (criterion unchanged for them);
  W1     the wrapper's own rows: exactly the parity subsets, each with 3 regions; a dedicated network's rows are
         identical across the subsets (one prediction on its own input), and its own subset is present.
Writes logs/test_infer_l7_<tag>.json (the per-run CSVs stay in the test folder for tests/test_confirm_lumiere.py T13).
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "tests"))
import test_infer as TI  # noqa: E402  (installs the LUMIERE guard; imports infer_lumiere, torch, the evaluator)

TI.lumiere_guard.LOG = str(HERE / "logs" / "opened_files_test_infer_l7.txt")
IL, E, T, AK, torch = TI.IL, TI.E, TI.T, TI.AK, TI.torch
RESULTS = TI.RESULTS
check = TI.check


def stored_parity(run: Path) -> dict:
    d = AK.load_eval_file(str(run / "eval_kfam" / "brats2024_gli_val_coreg_cases.csv"))
    d = d[d["case_id"].isin(list(IL.PARITY_MAP.values()))]
    return {(r.case_id, r.input_mode, r.region): (float(r.vol_pred_ml), float(r.pred_empty)) for r in d.itertuples()}


def parity_checks(exp: str, cfg: dict) -> bool:
    run = IL.PROJ / "runs" / exp
    subs = IL.parity_subsets(cfg)
    st = stored_parity(run)
    modes = {k[1] for k in st}
    ded = E.input_families_of(cfg)
    n_want = 15 if ded is None else 2 ** (4 - len(ded))
    ok = check(f"P1 {exp}: parity subsets = the stored subsets of the parity cases ({len(subs)})",
               {"+".join(S) for S in subs} == modes and len(subs) == n_want and len(st) == 2 * n_want * 3,
               f"input_families {ded}; stored keys {len(st)}")
    good = IL.parity_criterion(dict(st), st, len(subs))
    k0 = sorted(st)[0]
    bad_v = dict(st)
    bad_v[k0] = (st[k0][0] + 0.001, st[k0][1])
    bad_e = dict(st)
    bad_e[k0] = (st[k0][0], 1.0 - st[k0][1])
    miss = dict(st)
    miss.pop(k0)
    extra = dict(st)
    extra[("BraTS-GLI-00060-100", "not-a-subset", "WT")] = (0.0, 1.0)
    fails = [not IL.parity_criterion(x, st, len(subs))["pass"] for x in (bad_v, bad_e, miss, extra)]
    ok &= check(f"P2 {exp}: parity criterion passes on equal readings and fails on a changed volume / empty flag, a "
                "missing key, an extra key", good["pass"] and all(fails), f"{good}; fails {fails}")
    return ok


def wrapper_rows(exp: str, cfg: dict) -> bool:
    p = TI.TMP / "infer_test" / exp / "lumiere_coreg_cases.csv"
    with open(p, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["output"] == "fused"]
    subs = {"+".join(S) for S in IL.parity_subsets(cfg)}
    by = {}
    for r in rows:
        by.setdefault(r["input_mode"], {})[r["region"]] = r["vol_pred_ml"]
    ded = E.input_families_of(cfg)
    ok = check(f"W1 {exp}: wrapper rows = the parity subsets x 3 regions",
               set(by) == subs and all(len(v) == 3 for v in by.values()), f"{len(by)} subsets")
    nt = [S for S in IL.parity_subsets(cfg) if "t1c" not in S]
    RESULTS[f"I4 {exp}: subsets without t1c that the run writes (informational)"] = {
        "pass": True, "detail": f"{len(nt)} ({'none: its input contains t1c, so I4 compares nothing' if not nt else ''})"}
    if ded is not None:
        own = "+".join(ded)
        same = all(v == by[own] for v in by.values()) if own in by else False
        ok &= check(f"W1 {exp}: dedicated network: own subset {own} present; one prediction written for every superset",
                    own in by and same)
    return ok


def main():
    stamp = subprocess.run(["date"], capture_output=True, text=True).stdout.strip()
    torch.set_num_threads(4)
    args = sys.argv[1:] or list(IL.RUNS_L7)
    res, secs = {}, {}
    for r in args:
        exp = r if r.startswith("K_") else f"K_brats2024_gli_{r}"
        t0 = time.time()
        try:
            res[exp] = TI.test_run(exp, 15)
            _, cfg, _ = T.load_model_from_run(IL.PROJ / "runs" / exp, "best", torch.device("cpu"))
            res[exp] &= parity_checks(exp, cfg)
            res[exp] &= wrapper_rows(exp, cfg)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            res[exp] = False
            RESULTS[f"{exp} crashed"] = {"pass": False, "detail": traceback.format_exc()[-1500:]}
        secs[exp] = round(time.time() - t0, 1)
    try:  # one of the eleven runs: the expected count stays 15 subsets
        _, cfg, _ = T.load_model_from_run(IL.PROJ / "runs" / "K_brats2024_gli_unet_k", "best", torch.device("cpu"))
        res["unet_k parity count"] = check("P2 K_brats2024_gli_unet_k (one of the eleven): 15 parity subsets",
                                           len(IL.parity_subsets(cfg)) == 15)
        res["unet_k parity"] = parity_checks("K_brats2024_gli_unet_k", cfg)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        res["unet_k parity"] = False
        RESULTS["unet_k parity crashed"] = {"pass": False, "detail": traceback.format_exc()[-1500:]}
    out = {"date_stamp_start": stamp, "date_stamp_end": subprocess.run(["date"], capture_output=True,
                                                                      text=True).stdout.strip(),
           "args": args, "seconds_per_run": secs,
           "all_pass": all(res.values()) and all(v["pass"] for v in RESULTS.values()), "n_checks": len(RESULTS),
           "checks": RESULTS, "analysis_k_files": AK.STATE["files"], "analysis_k_warnings": AK.STATE["warnings"],
           "analysis_k_stage": {"stage": AK.STATE["stage"], "test_open": AK.STATE["test_open"]},
           "guard": TI.lumiere_guard.counts(), "infer_lumiere_sha256": IL.sha256_file(Path(IL.__file__))}
    tag = "all" if not sys.argv[1:] else "_".join(a.replace(":", "-") for a in args)
    (HERE / "logs" / f"test_infer_l7_{tag}.json").write_text(json.dumps(out, indent=1, default=str))
    print("ALL PASS" if out["all_pass"] else "FAILURES")
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
