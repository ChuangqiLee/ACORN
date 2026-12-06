"""Writes results/analysis/change_fusion/frozen/FREEZE_LUMIERE.json, the record that confirm_rule_c_lumiere.py checks.

  python -I -B results/analysis/change_fusion/lumiere/write_freeze_lumiere.py [--reason ...]

1. refuses if READING_TAKEN_LUMIERE.json exists (the LUMIERE analysis has already been run);
2. runs the LUMIERE script's label-free dry run on the BraTS discovery roles (val, calib; guarded loader; outputs
   under lumiere/dryrun_discovery/, 'DRY RUN, DISCOVERY DATA, NOT LUMIERE') and checks that the files it loaded are
   exactly the coreg inputs recorded in FREEZE.json (input_files) with the same sha256;
3. computes, for the 504 settings of the six systems, the as-acquired error E[R_B^2] in the BraTS discovery pairs
   (both roles pooled: sum over the 118 pairs of the run-averaged R_B^2 / 118) and checks it against the BraTS dry
   runs of confirm_rule_c.py (frozen/dryrun/<role>/cells_coreg_cube.csv, column plf_naive);
4. writes FREEZE_LUMIERE.json: `date` stamp; sha256 of confirm_rule_c_lumiere.py, lumiere_pairs.json,
   rule_C_parameters.json, the helpers it imports (confirm_rule_c.py, analysis_k.py) and FREEZE.json; the 504
   discovery values (CL4); the sha256 of the LUMIERE build files (recorded, not checked).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FROZEN = HERE.parent / "frozen"
sys.path.insert(0, str(FROZEN))
import confirm_rule_c_lumiere as CL  # noqa: E402

CR = CL.CR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reason", default="first record of the LUMIERE analysis script",
                    help="why a previous FREEZE_LUMIERE.json is superseded")
    a = ap.parse_args()
    if CL.MARKER.exists():
        raise SystemExit("READING_TAKEN_LUMIERE.json exists: the LUMIERE analysis has already been run; the record "
                         "is not rewritten")
    prov = {}  # hashed before the dry run installs its audit hook (which refuses names with the token 'test')
    for p in sorted(list(HERE.glob("*.py")) + list((HERE / "tests").glob("*.py")) + [HERE / "inventory_by_name.csv"]):
        prov[CR.rel(p)] = CL.sha256(p)
    fz_b = json.loads(CR.FREEZE.read_text())
    want = {f["path"]: f["sha256"] for f in fz_b["input_files"] if f["protocol"] == "coreg"}
    per_role, loaded = {}, {}
    for role in ("val", "calib"):
        r = CL.dry_run_discovery(role)
        per_role[role] = r["V"]
        loaded.update({f: CL.sha256(CR.ROOT / f) for f in r["res"]["files"]})
    if loaded != want:
        diff = sorted(set(loaded.items()) ^ set(want.items()))[:6]
        raise SystemExit(f"discovery inputs differ from the coreg inputs recorded in FREEZE.json: {diff}")
    key = ["method", "region", "subset", "direction"]
    cv, cc = per_role["val"]["cells"], per_role["calib"]["cells"]
    nv, nc = per_role["val"]["n_pairs"], per_role["calib"]["n_pairs"]
    j = cv[cv["method"].isin(CR.MULTI)][key + ["plf_naive"]].merge(
        cc[cc["method"].isin(CR.MULTI)][key + ["plf_naive"]], on=key, suffixes=("_val", "_cal"))
    j["E_RB2"] = (nv * j["plf_naive_val"] + nc * j["plf_naive_cal"]) / (nv + nc)
    ver = []
    for role in ("val", "calib"):
        b = pd.read_csv(FROZEN / "dryrun" / role / "cells_coreg_cube.csv")
        ver.append(b[b["method"].isin(CR.MULTI)][key + ["plf_naive"]].rename(columns={"plf_naive": f"v_{role}"}))
    jv = j.merge(ver[0], on=key).merge(ver[1], on=key)
    jv["E_RB2_verified"] = (nv * jv["v_val"] + nc * jv["v_calib"]) / (nv + nc)
    rel = float((jv["E_RB2"] / jv["E_RB2_verified"] - 1).abs().max())
    if len(j) != 504 or len(jv) != 504 or rel > 1e-12:
        raise SystemExit(f"discovery E[R_B^2]: {len(j)} settings, {len(jv)} matched, max rel diff {rel}")
    values = {f"{r.method}|{r.region}|{r.subset}|{r.direction}": float(r.E_RB2) for r in j.itertuples()}
    stamp = subprocess.run(["date"], capture_output=True, text=True).stdout.strip()
    files = {name: {"path": CR.rel(p), "sha256": CL.sha256(p)} for name, p in CL.freeze_targets().items()}
    rec = {"written": stamp, "reason": a.reason,
           "what": "Record of the LUMIERE analysis script: the script, the pair list built from file names, the "
                   "BraTS parameters it reads and the helpers it imports. Written before any LUMIERE output exists; "
                   "no LUMIERE segmentation or table was opened.",
           "files": files,
           "discovery_E_RB2_cells": {
               "definition": "CL4: per setting (system | region | subset | direction, six systems, 504 settings), the "
                             "as-acquired error E[R_B^2] (cube root) over the 118 BraTS discovery pairs (validation 74 + "
                             "calibration 44): (74 x setting mean in validation + 44 x setting mean in calibration) / 118, "
                             "each setting mean per run then averaged over runs",
               "n_cells": len(values), "values": values,
               "check_against_verified_dry_runs_max_rel_diff": rel,
               "source_files_sha256": dict(sorted(loaded.items()))},
           "provenance_not_frozen": prov,
           "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                           "interpreter": "python -I"}}
    if CL.FREEZE_L.exists():
        old = json.loads(CL.FREEZE_L.read_text())
        rec["supersedes"] = {"FREEZE_LUMIERE.json_sha256": CL.sha256(CL.FREEZE_L), "written": old.get("written"),
                             "files": old.get("files")}
    tmp = CL.FREEZE_L.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.replace(CL.FREEZE_L)
    print(json.dumps({"written": stamp, "FREEZE_LUMIERE.json_sha256": CL.sha256(CL.FREEZE_L),
                      **{k: v["sha256"] for k, v in files.items()}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
