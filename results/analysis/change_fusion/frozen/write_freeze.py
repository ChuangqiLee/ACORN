#!/usr/bin/env python
"""Writes FREEZE.json: sha256 of the parameters (rule_C_parameters.json), the analysis script (confirm_rule_c.py), the
build scripts and every input file used to build the parameters; `date` stamp. Run after build_parameters.py;
confirm_rule_c.py refuses to run unless the sha256 values recorded here match.

    python -I results/analysis/change_fusion/frozen/write_freeze.py [--reason TEXT]

If a FREEZE.json exists, the new one records it under 'supersedes' (its sha256, its date stamp, its files and, in a
chain, what it superseded itself) together with --reason."""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import confirm_rule_c as C  # noqa: E402
import numpy, pandas, scipy  # noqa: E402,E401

ap = argparse.ArgumentParser()
ap.add_argument("--reason", default=None, help="why a previous FREEZE.json is superseded")
args = ap.parse_args()
prev = HERE / "FREEZE.json"
supersedes = None
if prev.exists():
    old = json.loads(prev.read_text())
    supersedes = {"FREEZE.json_sha256": C.sha256(prev), "written": old.get("written"),
                  "frozen_files": old.get("frozen_files"), "reason": args.reason,
                  "supersedes": old.get("supersedes")}
b = json.loads((HERE / "build_inputs.json").read_text())
p = json.loads((HERE / "rule_C_parameters.json").read_text())
for f in b["files_loaded"]:  # inputs unchanged since the build
    if C.sha256(C.ROOT / f["path"]) != f["sha256"]:
        raise SystemExit(f"input changed since the parameter build: {f['path']}")
R = C.ROOT
fz = {
    "written": C.date_stamp(),
    "what": "Parameters and analysis script, parameters from DISCOVERY data only (BraTS 2024 GLI validation + "
            "calibration roles). No test-role file was opened.",
    "frozen_files": {n: {"path": C.rel(HERE / n), "sha256": C.sha256(HERE / n)}
                     for n in ("rule_C_parameters.json", "confirm_rule_c.py")},
    "build_files": {n: {"path": C.rel(HERE / n), "sha256": C.sha256(HERE / n)}
                    for n in ("build_parameters.py", "build_inputs.json", "write_freeze.py")},
    "guard": {"analysis_k.py_sha256": C.sha256(R / "results/analysis/kfam/analysis_k.py"),
              "path": "results/analysis/kfam/analysis_k.py"},
    "manifest": b["manifest"],
    "input_files": b["files_loaded"],
    "n_input_files": len(b["files_loaded"]),
    "roles_of_input_files": sorted({f["role"] for f in b["files_loaded"]}),
    "parameters_summary": {"beta_cube": p["beta"]["cube"], "beta_log": p["beta"]["log"], "n_pairs": p["n_pairs"],
                           "n_patients_with_pair": p["n_patients_with_pair"]},
    "environment": {"python": sys.version.split()[0], "numpy": numpy.__version__, "pandas": pandas.__version__,
                    "scipy": scipy.__version__, "host": platform.node(),
                    "interpreter": "python -I"},
    "supersedes": supersedes,
}
(HERE / "FREEZE.json").write_text(json.dumps(fz, indent=1))
print("FREEZE.json written", fz["written"])
for n, v in fz["frozen_files"].items():
    print(n, v["sha256"])
