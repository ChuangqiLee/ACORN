"""Agreement of the LUMIERE script's label-free dry run (DRY RUN, DISCOVERY DATA, NOT LUMIERE) with what the BraTS
dry run of confirm_rule_c.py implies (frozen/dryrun/<role>/cells_coreg_cube.csv, rule_C_parameters.json).

Against F (the system's own complete-source change); estimator columns: naive = as-acquired, meet = common-subset,
W = ACORN, G = ACORN-R:
  * mse_ff = 0 in every setting (estimator ff has no error against F);
  * mse_naive = E[R_B^2] and mse_meet = E[(R_A - R_B)^2] setting by setting, i.e. equal to the BraTS dry run's
    label-free columns plf_naive and plf_meet (672 settings per role);
  * plf_naive / plf_meet equal those of the BraTS dry run;
  * pooled ACORN against F over both roles: for each region x direction, sum_r n_r sum_settings mse_W =
    (1 - beta)^2 S_AA - 2 (1 - beta) S_AB + sum_r n_r sum_settings plf_naive, with S_AA, S_AB the stored beta_sums
    (six systems x 14 subsets);
  * ACORN-R against F: per setting, sum_r n_r mse_G <= sum_r n_r mse_W (the stored coefficients are the least-squares
    fit of R_B on [1, R_A, m_c(B)] over these pairs, stacked over runs; ACORN is the member a = h = 0, g = 1 - beta).
Run after confirm_rule_c_lumiere.py --dry-run-discovery val and calib. Writes logs/check_dryrun_discovery.json.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
FROZEN = HERE.parent / "frozen"
MULTI = ["acorn_k", "rfnet_k", "mmformer_k", "hemis_k", "unet_k", "dynunet_k"]
KEY = ["method", "region", "subset", "direction"]


def main():
    stamp = subprocess.run(["date"], capture_output=True, text=True).stdout.strip()
    P = json.loads((FROZEN / "rule_C_parameters.json").read_text())
    res, ok, mine = {}, True, {}
    for role in ("val", "calib"):
        a = pd.read_csv(HERE / "dryrun_discovery" / role / "cells_coreg_cube_against_F.csv")
        b = pd.read_csv(FROZEN / "dryrun" / role / "cells_coreg_cube.csv")
        j = a.merge(b, on=KEY, suffixes=("_F", "_v"))
        r = {"n_cells_mine": len(a), "n_cells_verified": len(b), "n_joined": len(j),
             "max_abs_mse_ff_F": float(j["mse_ff_F"].abs().max()),
             "max_rel_mse_naive_F_vs_plf_naive_verified": float((j["mse_naive_F"] / j["plf_naive_v"] - 1).abs().max()),
             "max_rel_mse_meet_F_vs_plf_meet_verified": float((j["mse_meet_F"] / j["plf_meet_v"] - 1).abs().max()),
             "max_rel_plf_naive": float((j["plf_naive_F"] / j["plf_naive_v"] - 1).abs().max()),
             "max_rel_plf_meet": float((j["plf_meet_F"] / j["plf_meet_v"] - 1).abs().max()),
             "n_pairs": int(a["n_pairs"].iloc[0])}
        r["pass"] = (len(j) == len(a) == len(b) == 672 and r["max_abs_mse_ff_F"] == 0.0 and
                     max(r[k] for k in r if k.startswith("max_rel")) < 1e-9)
        ok &= r["pass"]
        res[role] = r
        mine[role] = a
    # pooled ACORN (W) over both roles from the stored beta sums
    pw = {}
    for reg in ("WT", "TC", "ET"):
        for dirn in ("full_first", "full_second"):
            beta = P["beta"]["cube"][reg][dirn]
            s = P["beta_sums"]["cube"][f"{reg}|{dirn}"]
            lhs, rnb = 0.0, 0.0
            for role in ("val", "calib"):
                a = mine[role]
                g = a[a["method"].isin(MULTI) & (a["region"] == reg) & (a["direction"] == dirn)]
                n = P["n_pairs"][role]
                lhs += n * g["mse_W"].sum()
                rnb += n * g["plf_naive"].sum()
            rhs = (1 - beta) ** 2 * s["S_AA"] - 2 * (1 - beta) * s["S_AB"] + rnb
            pw[f"{reg}|{dirn}"] = {"sum_nr_mse_W": lhs, "implied_by_beta_sums": rhs, "rel_diff": abs(lhs / rhs - 1)}
    res["pooled_W_from_beta_sums"] = pw
    ok &= all(v["rel_diff"] < 1e-9 for v in pw.values())
    # ACORN-R (G) <= ACORN (W) per setting over both roles
    j = mine["val"].merge(mine["calib"], on=KEY, suffixes=("_val", "_cal"))
    nv, nc = P["n_pairs"]["val"], P["n_pairs"]["calib"]
    g = nv * j["mse_G_val"] + nc * j["mse_G_cal"]
    w = nv * j["mse_W_val"] + nc * j["mse_W_cal"]
    viol = int((g > w * (1 + 1e-10) + 1e-12).sum())
    res["G_le_W_per_cell_both_roles"] = {"n_cells": int(len(j)), "n_violations": viol,
                                         "median_ratio_G_over_W": float(np.median(g / w))}
    ok &= viol == 0
    out = {"date_stamp": stamp, "label": "DRY RUN, DISCOVERY DATA, NOT LUMIERE", "all_pass": bool(ok), **res}
    (HERE / "logs" / "check_dryrun_discovery.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
