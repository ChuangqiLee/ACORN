#!/usr/bin/env python
"""Builds rule_C_parameters.json (ACORN weights and ACORN-R coefficients) from the validation and calibration pairs
only (BraTS 2024 GLI validation + calibration roles, protocol coreg; NO reference volume is used: vol_gt_ml is dropped
right after loading).

    python -I results/analysis/change_fusion/frozen/build_parameters.py

Files are discovered and opened exactly as confirm_rule_c.py does (analysis_k.discover / load_eval_file under the
audit hook that refuses test-role paths). Parameters, for the cube-root scale (primary) and the ln(V + 0.5 mL) scale
(sensitivity analysis):
  beta[region][direction] (ACORN weight) = 1 - S_AB / S_AA, S_AB = sum over the six multimodal systems x 14 subsets x
      roles x pairs of the run-averaged R_A R_B (R_A^2 for S_AA);
  G[system][region][subset][direction] = (a, g, h) (ACORN-R): ordinary least squares (numpy.linalg.lstsq) of R_B on
      [1, R_A, m_c(B)] over every pair of both roles and every run of the system, stacked;
  trim_p95_abs_R[system][region][subset] (cube root only) = numpy.quantile(|R|, 0.95, linear interpolation) over the
      revisions of both visits of every pair (R1 and R2 stacked, a visit in two pairs counted twice), both roles and
      every run stacked; direction-free.
The cube-root weights are checked against the published values (three decimals). Writes rule_C_parameters.json and
build_inputs.json (input files, sha256, opened-file log) next to this file."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import confirm_rule_c as C  # noqa: E402

# published cube-root ACORN weights (full_first, full_second) per region, three decimals
RULE_TEXT = {"WT": (0.450, 0.333), "TC": (0.365, 0.304), "ET": (0.360, 0.312)}


def main():
    C.install_audit()
    date0 = C.date_stamp()
    frames, files_all, skipped_all = {}, [], []
    for role in ("val", "calib"):
        d, files, skipped = C.load_role(role, ("coreg",))
        d = d.drop(columns=["vol_gt_ml", "gt_empty"])          # no reference enters the parameters
        assert "vol_gt_ml" not in d.columns
        frames[role] = d
        files_all += files
        skipped_all += skipped
    S = {r: C.role_structure(frames[r]) for r in frames}
    params = {"written": date0, "data": "BraTS 2024 GLI, roles val + calib (discovery), protocol coreg, K-family "
              "per-case files through analysis_k.load_eval_file; no reference used",
              "systems_beta": C.MULTI, "systems_G": C.ALLSYS, "subsets": C.SUBSETS, "regions": list(C.REGIONS),
              "directions": {"full_first": "visit 1 (earlier) has every source, visit 2 only the subset",
                             "full_second": "visit 2 (later) has every source, visit 1 only the subset"},
              "estimators": {
                  "beta": "1 - S_AB / S_AA per region x direction; S_AB = sum over six systems x 14 subsets x roles "
                          "x pairs of the run-averaged R_A R_B; S_AA likewise with R_A^2 "
                          "(beta = 1 - sum(R_A R_B) / sum(R_A^2))",
                  "G": "OLS (numpy.linalg.lstsq) of R_B on [1, R_A, m_c(B)] over all discovery pairs of both roles "
                       "and all runs of the system stacked; coef = (a, g, h); imputed revision a + g R_A + h m_c(B)",
                  "trim": "numpy.quantile(|R|, 0.95) over R1 and R2 of all discovery pairs, both roles, all runs; "
                          "a test pair is trimmed when max(|R1|, |R2|) exceeds it"},
              "n_pairs": {r: int(len(S[r]["pairs"])) for r in S},
              "n_patients_with_pair": {r: int(len(S[r]["pats"])) for r in S},
              "runs": {r: {m: sorted(map(int, frames[r].loc[frames[r]["method"] == m, "seed"].unique()))
                           for m in C.ALLSYS} for r in frames},
              "beta": {}, "beta_sums": {}, "G": {}, "trim_p95_abs_R": {}}
    for kind in ("cube", "log"):
        # run-level revision arrays per (role, method, run, region, subset)
        acc_b = {(rg, dd): [0.0, 0.0] for rg in C.REGIONS for dd in C.DIRS}
        G, T = {}, {}
        for method in C.ALLSYS:
            G[method], T[method] = {}, {}
            for region in C.REGIONS:
                G[method][region], T[method][region] = {}, {}
                Vs = {}
                for role in frames:
                    d = frames[role]
                    for s in sorted(d.loc[d["method"] == method, "seed"].unique()):
                        V = C.vmatrix(d, method, s, region, S[role]["cases"])
                        if V is None:
                            raise SystemExit(f"{role} {method} {s} {region}: incomplete readings")
                        Vs[(role, int(s))] = V
                for c in C.SUBSETS:
                    G[method][region][c] = {}
                    absR = []
                    for dirn in C.DIRS:
                        RA_, RB_, mcB_ = [], [], []
                        for role in frames:
                            runs = [s for (r, s) in Vs if r == role]
                            qs = [C.revision_arrays(Vs[(role, s)], c, kind, S[role], dirn) for s in runs]
                            for q in qs:
                                RA_.append(q["RA"]); RB_.append(q["RB"]); mcB_.append(q["mcB"])
                                if dirn == "full_first":
                                    absR.append(np.abs(np.r_[q["R1"], q["R2"]]))
                            if method in C.MULTI:
                                acc_b[(region, dirn)][0] += float(np.mean([q["RA"] * q["RB"] for q in qs], 0).sum())
                                acc_b[(region, dirn)][1] += float(np.mean([q["RA"] ** 2 for q in qs], 0).sum())
                        RA, RB, mcB = np.concatenate(RA_), np.concatenate(RB_), np.concatenate(mcB_)
                        X = np.c_[np.ones_like(RA), RA, mcB]
                        coef, *_ = np.linalg.lstsq(X, RB, rcond=None)
                        G[method][region][c][dirn] = {"coef": [float(x) for x in coef], "n_obs": int(len(RB)),
                                                      "n_pairs_val": int(len(S["val"]["pairs"])),
                                                      "n_pairs_calib": int(len(S["calib"]["pairs"])),
                                                      "runs": {r: [s for (rr, s) in Vs if rr == r] for r in frames}}
                    if kind == "cube":
                        a = np.concatenate(absR)
                        T[method][region][c] = float(np.quantile(a, 0.95))
        params["beta"][kind] = {rg: {dd: 1 - acc_b[(rg, dd)][0] / acc_b[(rg, dd)][1] for dd in C.DIRS}
                                for rg in C.REGIONS}
        params["beta_sums"][kind] = {f"{rg}|{dd}": {"S_AB": acc_b[(rg, dd)][0], "S_AA": acc_b[(rg, dd)][1]}
                                     for rg in C.REGIONS for dd in C.DIRS}
        params["G"][kind] = G
        if kind == "cube":
            params["trim_p95_abs_R"]["cube"] = T
    # check against the published cube-root weights (three decimals)
    chk = {"rule_text_3dp": {}}
    ok = True
    for rg, (b1, b2) in RULE_TEXT.items():
        for dd, b in zip(C.DIRS, (b1, b2)):
            mine = params["beta"]["cube"][rg][dd]
            hit = round(mine, 3) == b
            ok &= hit
            chk["rule_text_3dp"][f"{rg}|{dd}"] = {"rule_text": b, "frozen": mine, "agrees_to_3dp": hit}
    params["checks"] = chk
    params["checks"]["all_pass"] = bool(ok)
    if not ok:
        print(json.dumps(chk, indent=1))
        raise SystemExit("beta does not reproduce the published values: STOP (nothing written)")
    (HERE / "rule_C_parameters.json").write_text(json.dumps(params, indent=1))
    data_open = sorted({o["path"] for o in C.OPENED if o["path"].startswith(("runs/", "data/"))})
    (HERE / "build_inputs.json").write_text(json.dumps({
        "written": C.date_stamp(), "label": "parameter build, DISCOVERY DATA (val + calib, coreg)",
        "files_loaded": [{"path": C.rel(f), "sha256": C.sha256(f),
                          "role": C.AK.parse_name(f)["split"], "protocol": C.AK.parse_name(f)["proto"],
                          "run": Path(f).parents[1].name} for f in files_all],
        "files_skipped_not_newer_than_ckpt": skipped_all,
        "manifest": {"path": "data/splits/public_multimodal/brats2024_gli_v2.json",
                     "sha256": C.sha256(C.ROOT / "data/splits/public_multimodal/brats2024_gli_v2.json")},
        "data_files_opened": data_open,
        "roles_of_data_files_opened": sorted({(C.AK.parse_name(p) or {}).get("split", "manifest/other")
                                              for p in data_open}),
        "analysis_k_warnings": C.AK.STATE["warnings"]}, indent=1))
    print("beta cube:", {k: {d: round(v, 4) for d, v in x.items()} for k, x in params["beta"]["cube"].items()})
    print("beta log:", {k: {d: round(v, 4) for d, v in x.items()} for k, x in params["beta"]["log"].items()})
    print("files:", len(files_all), "skipped:", len(skipped_all), "checks pass:", ok)


if __name__ == "__main__":
    main()
