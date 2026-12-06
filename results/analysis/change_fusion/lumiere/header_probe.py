"""Header-level facts of the LUMIERE images (engineering input of the LUMIERE cache builder, build_cache.py).

For every image file of the unpacked tree (native, DeepBraTumIA atlas skull-strip, HD-GLIO registered) the NIfTI
HEADER is read (nibabel lazy load: shape, voxel size, affine, orientation codes, data type, sform / qform codes).
No voxel data are read, except --range N: the global min / max of the voxel array of N files per kind (global
intensity range), chosen by a fixed rule (the first N dates in inventory order with all four sequences).
No image is displayed; nothing derived from voxel content beyond min / max is computed or written.

Output: logs/header_probe.json (per kind: distinct shapes, spacings, orientation codes, dtypes, counts; per date
whether the four co-registered images share one grid; whether native sequences of a date share one grid).
Run: python -I -B header_probe.py [--range 3]
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lumiere_guard  # noqa: E402

lumiere_guard.install("header_probe.py")
PROJ = os.path.normpath(os.path.join(HERE, "../../../.."))
sys.path.insert(0, os.path.join(PROJ, "src"))
from anvs.data.public_multimodal.dataset import _nib  # noqa: E402
import numpy as np  # noqa: E402

DATA = os.path.join(os.environ.get("ACORN_WORK", "/tmp/acorn_work"), "public_data/lumiere/Imaging")
from build_inventory import FAMILIES, NATIVE, COREG_DBT, COREG_HDG  # noqa: E402

KINDS = {"native": NATIVE, "coreg_dbt": COREG_DBT, "coreg_hdg": COREG_HDG}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--range", type=int, default=3)
    a = ap.parse_args()
    nib = _nib()
    stamp = subprocess.run(["date"], capture_output=True, text=True).stdout.strip()
    inv = list(csv.DictReader(open(os.path.join(HERE, "inventory_by_name.csv"))))
    out = {"date_stamp": stamp, "kinds": {}}
    per_date = {}
    full_dates = [r for r in inv if r["n_native"] == "4"][:a.range]
    ranges = []
    for kind, names in KINDS.items():
        shapes, sp, orn, dts, codes, n = Counter(), Counter(), Counter(), Counter(), Counter(), 0
        for r in inv:
            d = os.path.join(DATA, r["patient"], r["date"])
            for f in FAMILIES:
                p = os.path.join(d, names[f])
                if not os.path.exists(p):
                    continue
                img = nib.load(p)
                h = img.header
                n += 1
                shapes[str(tuple(int(v) for v in img.shape))] += 1
                zooms = tuple(round(float(v), 3) for v in h.get_zooms()[:3])
                sp[str(zooms)] += 1
                orn[str("".join(nib.aff2axcodes(img.affine)))] += 1
                dts[str(h.get_data_dtype())] += 1
                codes[f"sform{int(h['sform_code'])}_qform{int(h['qform_code'])}"] += 1
                key = (r["patient"], r["date"])
                per_date.setdefault(key, {}).setdefault(kind, []).append(
                    (f, tuple(int(v) for v in img.shape), np.round(np.asarray(img.affine, float), 3).tolist()))
                if r in full_dates:
                    arr = np.asarray(img.dataobj)
                    ranges.append({"kind": kind, "family": f, "date_index": full_dates.index(r),
                                   "min": float(arr.min()), "max": float(arr.max()), "dtype": str(arr.dtype)})
        out["kinds"][kind] = {"n_files": n, "shapes": dict(shapes.most_common(15)),
                              "n_distinct_shapes": len(shapes), "spacings": dict(sp.most_common(15)),
                              "n_distinct_spacings": len(sp), "axcodes": dict(orn), "dtypes": dict(dts),
                              "sform_qform": dict(codes)}
    same = Counter()
    for key, kinds in per_date.items():
        for kind, lst in kinds.items():
            if len(lst) < 2:
                continue
            s0, a0 = lst[0][1], np.asarray(lst[0][2])
            ok = all(s == s0 and np.allclose(np.asarray(af), a0, atol=1e-3) for _, s, af in lst[1:])
            same[f"{kind}_{'one_grid' if ok else 'several_grids'}"] += 1
    out["dates_grid_sharing"] = dict(same)
    # do the co-registered spaces coincide across dates (one common atlas grid)?
    for kind in ("coreg_dbt", "coreg_hdg"):
        grids = Counter()
        for key, kinds in per_date.items():
            for f, s, af in kinds.get(kind, []):
                grids[str((s, np.round(np.asarray(af), 1).tolist()))] += 1
        out["kinds"][kind]["n_distinct_grids_over_all_files"] = len(grids)
        out["kinds"][kind]["most_common_grid"] = grids.most_common(1)[0] if grids else None
    out["intensity_range_examples"] = ranges
    out["guard"] = lumiere_guard.counts()
    with open(os.path.join(HERE, "logs", "header_probe.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "intensity_range_examples"}, indent=1))
    print(json.dumps(ranges, indent=0))


if __name__ == "__main__":
    sys.exit(main())
