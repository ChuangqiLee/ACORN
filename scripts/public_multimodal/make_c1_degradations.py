"""Write the c1 degradation list (degraded-acquisition protocol) as per-case JSON, without running any degradation.

    python -I scripts/public_multimodal/make_c1_degradations.py [--dataset brats2024_gli ...] [--version v2]

For every case of the ``calib`` and ``test`` roles of ``data/splits/public_multimodal/<dataset>_<version>.json`` it lists
18 conditions = {t2f alone, t1c alone, t2f and t1c} x {3, 5, 7 mm axial} x {tilt 0, 10 deg}. Each re-sliced source gets
its own slab offset drawn uniformly in [0, thickness) (one slab; box profile, no gap, native in-plane spacing). The
per-case seed is a stable hash of the case id: ``int(sha256(case_id)[:16], 16) mod 2**63``; condition k of the case
uses ``numpy.random.default_rng([case_seed, k])`` and draws one offset per re-sliced source in the order t2f, t1c. The
``kwargs`` of each source are the keyword arguments of ``anvs.data.public_multimodal.geometry.degrade_source`` (or
``degrade_case_source(case, family, **kwargs)``); sources not listed stay on their native grid, the label keeps its grid.
Only case ids are read from the manifest: no image, label or number of the test split is touched.

Output: ``data/splits/public_multimodal/<dataset>_c1_degradations_<version>.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
SPL = _ROOT / "data/splits/public_multimodal"
ROLES = ("calib", "test")
SOURCE_SETS = (("t2f",), ("t1c",), ("t2f", "t1c"))
THICKNESS_MM = (3.0, 5.0, 7.0)
TILTS_DEG = (0.0, 10.0)
TILT_AXIS = (1.0, 0.0, 0.0)  # world R axis: a 10 deg tilt of the axial plane about left-right (pitch)
DATASETS = ("brats2024_gli", "msd_task01")  # c1 is defined for the datasets with four sources


def case_seed(case_id: str) -> int:
    return int(hashlib.sha256(case_id.encode("utf-8")).hexdigest()[:16], 16) % (2 ** 63)


def level_name(sources, t, tilt) -> str:
    return f"{'+'.join(sources)}_{t:g}mm_tilt{tilt:g}"


def conditions(case_id: str) -> list:
    seed = case_seed(case_id)
    out, k = [], 0
    for src in SOURCE_SETS:
        for t in THICKNESS_MM:
            for tilt in TILTS_DEG:
                rng = np.random.default_rng([seed, k])
                per = {}
                for f in src:
                    kw = {"thickness_mm": t, "orientation": "axial", "tilt_deg": tilt, "offset_mm": round(float(rng.uniform(0.0, t)), 4),
                          "gap_mm": 0.0, "profile": "box"}
                    if tilt:
                        kw["tilt_axis"] = list(TILT_AXIS)
                    per[f] = kw
                out.append({"k": k, "level": level_name(src, t, tilt), "sources": list(src), "thickness_mm": t,
                            "tilt_deg": tilt, "kwargs": per})
                k += 1
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", action="append", choices=DATASETS)
    ap.add_argument("--version", default="v2")
    a = ap.parse_args(argv)
    for ds in a.dataset or DATASETS:
        mp = SPL / f"{ds}_{a.version}.json"
        man = json.loads(mp.read_text())
        for r in ROLES:
            if r not in man["splits"]:
                raise KeyError(f"{mp} has no {r!r} split")
        cases = {r: {cid: {"case_seed": case_seed(cid), "conditions": conditions(cid)} for cid in man["splits"][r]}
                 for r in ROLES}
        rec = {"dataset": ds, "protocol": "c1 degraded-acquisition conditions",
               "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
               "manifest": {"path": str(mp.relative_to(_ROOT)), "sha256": hashlib.sha256(mp.read_bytes()).hexdigest()},
               "design": {"source_sets": [list(s) for s in SOURCE_SETS], "thickness_mm": list(THICKNESS_MM),
                          "orientation": "axial", "tilt_deg": list(TILTS_DEG), "tilt_axis_world": list(TILT_AXIS),
                          "offset": "uniform [0, thickness) per re-sliced source", "profile": "box", "gap_mm": 0.0,
                          "inplane": "native", "n_conditions_per_case": len(SOURCE_SETS) * len(THICKNESS_MM) * len(TILTS_DEG),
                          "case_seed": "int(sha256(case_id utf-8).hexdigest()[:16], 16) mod 2**63",
                          "condition_rng": "numpy.random.default_rng([case_seed, k]); offsets drawn in source order t2f, t1c",
                          "levels": [c["level"] for c in conditions("x")],
                          "notes": "for a dataset with identity affines, 'axial' = array axis k and the tilt axis = array axis i"},
               "counts": {r: len(cases[r]) for r in ROLES}, "cases": cases}
        out = SPL / f"{ds}_c1_degradations_{a.version}.json"
        out.write_text(json.dumps(rec, indent=1))
        print(json.dumps({"dataset": ds, "path": str(out), "counts": rec["counts"],
                          "conditions_per_case": rec["design"]["n_conditions_per_case"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
