"""Splits v2: move a calibration fold out of the v1 training split.

    python -I scripts/public_multimodal/make_splits_v2.py [--dataset brats2024_gli ...]

For each dataset the v1 training groups (patients / subjects / cases) are sorted, permuted with
``numpy.random.default_rng(20261108)`` and the first n_calib groups become the ``calib`` role (all cases of a group move
together): BraTS 2024 GLI round(10 % of the training patients); the other supported datasets have fixed counts. ``val`` and ``test``
are copied from v1 and asserted byte-identical (JSON serialisation of the id lists and of the group lists). Writes
``data/splits/public_multimodal/<dataset>_v2.json``; refuses to overwrite a different existing v2.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
SPL = _ROOT / "data/splits/public_multimodal"
SEED = 20261108
CALIB = {"brats2024_gli": ("fraction", 0.10), "msd_task01": ("count", 60), "isles2022": ("count", 40)}
PROTOCOL = "calibration fold of the v1 training split"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build(ds: str) -> dict:
    v1_path = SPL / f"{ds}_v1.json"
    v1 = json.loads(v1_path.read_text())
    train_groups = sorted(v1["group_splits"]["train"])
    kind, val = CALIB[ds]
    n_cal = int(round(val * len(train_groups))) if kind == "fraction" else int(val)
    perm = np.random.default_rng(SEED).permutation(len(train_groups))
    cal_groups = sorted(train_groups[i] for i in perm[:n_cal])
    cal_set = set(cal_groups)
    new_train_groups = sorted(g for g in train_groups if g not in cal_set)
    g_of = {c["case_id"]: c["group_id"] for c in v1["cases"]}
    v2 = copy.deepcopy(v1)
    v2["version"] = "v2"
    v2["created"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    v2["derived_from"] = {"manifest": f"data/splits/public_multimodal/{ds}_v1.json", "sha256": sha256_file(v1_path)}
    v2["calibration_fold"] = {
        "protocol": PROTOCOL, "seed": SEED, "rule": f"{kind} {val} of the v1 training groups",
        "method": "sorted v1 training group ids -> numpy.random.default_rng(seed).permutation -> first n_calib groups "
                  "-> role 'calib'; all cases of a group move together; val and test copied from v1 unchanged",
        "n_groups": n_cal}
    v2["roles"] = {"train": "fit", "calib": "conformal quantiles, thresholds, drift-alarm reference",
                   "val": "checkpoint selection only", "test": "reporting only"}
    v2["ratios"] = None
    v2["splits"] = {"train": sorted(c for c in v1["splits"]["train"] if g_of[c] not in cal_set),
                    "calib": sorted(c for c in v1["splits"]["train"] if g_of[c] in cal_set),
                    "val": v1["splits"]["val"], "test": v1["splits"]["test"]}
    v2["group_splits"] = {"train": new_train_groups, "calib": cal_groups,
                          "val": v1["group_splits"]["val"], "test": v1["group_splits"]["test"]}
    role = {c: r for r, lst in v2["splits"].items() for c in lst}
    for c in v2["cases"]:
        c["split"] = role[c["case_id"]]
    v2["counts"] = {r: {"cases": len(v2["splits"][r]), "groups": len(v2["group_splits"][r])} for r in v2["splits"]}
    # --- assertions -------------------------------------------------------------------------------------------
    for r in ("val", "test"):
        assert json.dumps(v2["splits"][r]) == json.dumps(v1["splits"][r]), f"{ds}: {r} ids changed"
        assert json.dumps(v2["group_splits"][r]) == json.dumps(v1["group_splits"][r]), f"{ds}: {r} groups changed"
    assert sorted(v2["splits"]["train"] + v2["splits"]["calib"]) == sorted(v1["splits"]["train"]), f"{ds}: train+calib != v1 train"
    assert not set(v2["group_splits"]["train"]) & cal_set, f"{ds}: a group is in train and calib"
    assert len(cal_groups) == n_cal
    allc = [c for lst in v2["splits"].values() for c in lst]
    assert len(allc) == len(set(allc)) == len(v1["cases"]), f"{ds}: cases lost or duplicated"
    return v2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", action="append", choices=sorted(CALIB))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    for ds in a.dataset or sorted(CALIB):
        v2 = build(ds)
        path = SPL / f"{ds}_v2.json"
        if path.exists() and not a.force:
            old = json.loads(path.read_text())
            if old.get("splits") != v2["splits"]:
                print(f"{path} exists with a different split; refusing (use --force)", file=sys.stderr)
                return 2
            print(f"{ds}: {path} exists and is identical; not rewritten")
            continue
        path.write_text(json.dumps(v2, indent=1))
        # re-read and re-check val/test against v1 from disk
        v1 = json.loads((SPL / f"{ds}_v1.json").read_text())
        back = json.loads(path.read_text())
        for r in ("val", "test"):
            assert json.dumps(back["splits"][r]) == json.dumps(v1["splits"][r])
        print(json.dumps({"dataset": ds, "path": str(path), "counts": v2["counts"],
                          "val_test_identical_to_v1": True, "sha256": sha256_file(path)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
