"""Inventory of an extracted public multi-source dataset (headers, grids, label classes, co-registration checks).

    python -I scripts/public_multimodal/inventory.py --dataset brats2024_gli --root EXTRACTED_DIR
        [--out results/analysis/public_data/inventory] [--workers 12]

Writes ``<out>/<dataset>_cases.csv`` (one row per case; public data only) and ``<out>/<dataset>_summary.json``
(counts and distributions). Reads the data read-only; executes nothing from it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))
_PYLIBS = os.environ.get("ANVS_PYLIBS", "")
if _PYLIBS and Path(_PYLIBS).is_dir():
    sys.path.append(_PYLIBS)

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from anvs.data.public_multimodal.specs import discover_cases, get_spec  # noqa: E402
from anvs.data.public_multimodal.subsets import target_volumes  # noqa: E402

G = {}


def _geom(img) -> dict:
    a = np.asarray(img.affine, np.float64)
    sp = np.sqrt((a[:3, :3] ** 2).sum(0))
    return {"shape": tuple(int(s) for s in img.shape[:3]), "nvol": int(img.shape[3]) if len(img.shape) > 3 else 1,
            "spacing": tuple(round(float(v), 4) for v in sp), "axcodes": "".join(nib.aff2axcodes(a)), "affine": a,
            "dtype": str(img.get_data_dtype()), "sform": int(img.header["sform_code"]),
            "qform": int(img.header["qform_code"])}


def _normal(a):
    n = np.cross(a[:3, 0], a[:3, 1])
    n /= np.linalg.norm(n)
    return n


def _rot_deg(a, b) -> float:
    """Angle (deg) of the rotation between the direction-cosine frames of two affines (after axis matching)."""
    da = a[:3, :3] / np.linalg.norm(a[:3, :3], axis=0)
    db = b[:3, :3] / np.linalg.norm(b[:3, :3], axis=0)
    # match axes of b to a by |cos| (handles axis permutations / flips), then measure the residual rotation
    c = np.abs(da.T @ db)
    perm = [int(np.argmax(c[i])) for i in range(3)]
    if len(set(perm)) < 3:
        perm = [0, 1, 2]
    dbp = db[:, perm] * np.sign(np.sum(da * db[:, perm], axis=0))
    r = da.T @ dbp
    u, _, vt = np.linalg.svd(r)
    r = u @ vt
    return float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))))


def _centre(a, shape):
    return (a @ np.r_[(np.asarray(shape[:3]) - 1) / 2.0, 1.0])[:3]


def _fov_cover(a_in, sh_in, a_ref, sh_ref, step=4) -> float:
    """Share of the ref grid's voxel centres (subsampled) that fall inside the other grid's field of view."""
    ii, jj, kk = np.meshgrid(*[np.arange(0, s, step) for s in sh_ref[:3]], indexing="ij")
    pts = np.stack([ii.ravel(), jj.ravel(), kk.ravel(), np.ones(ii.size)])
    v = np.linalg.inv(a_in) @ a_ref @ pts
    inside = np.all((v[:3] >= -0.5) & (v[:3] <= (np.asarray(sh_in[:3])[:, None] - 0.5)), axis=0)
    return float(inside.mean())


def _dice(a, b) -> float:
    s = a.sum() + b.sum()
    return float(2 * np.logical_and(a, b).sum() / s) if s else 1.0


def case_row(rec: dict) -> dict:
    name, root = G["name"], Path(G["root"])
    spec = get_spec(name)
    row = {"case_id": rec["case_id"], "group_id": rec["group_id"], "families": "+".join(sorted(rec["files"])),
           "n_families": len(rec["files"])}
    try:
        geo = {}
        arrays = {}
        for f, rel in rec["files"].items():
            img = nib.load(str(root / rel))
            g = _geom(img)
            geo[f] = g
            for k in ("shape", "spacing", "axcodes", "dtype", "sform", "qform", "nvol"):
                row[f"{f}_{k}"] = "x".join(map(str, g[k])) if isinstance(g[k], tuple) else g[k]
            if name in ("msd_task01", "brats2024_gli"):
                ch = rec.get("channel", {}).get(f)
                arr = np.asarray(img.dataobj[..., ch] if ch is not None else img.dataobj, dtype=np.float32)
                arrays[f] = arr != 0
            elif name == "isles2022":
                side = (root / rel).with_name((root / rel).name.replace(".nii.gz", ".json"))
                if side.exists():
                    try:
                        meta = json.loads(side.read_text())
                        row[f"{f}_manufacturer"] = str(meta.get("Manufacturer", ""))
                        row[f"{f}_model"] = str(meta.get("ManufacturerModelName", ""))
                        row[f"{f}_field_T"] = meta.get("MagneticFieldStrength")
                        row[f"{f}_acq"] = str(meta.get("MRAcquisitionType", ""))
                        row[f"{f}_slice_thickness"] = meta.get("SliceThickness")
                    except Exception:
                        pass
        lab_img = nib.load(str(root / rec["label"]))
        lg = _geom(lab_img)
        raw = np.asarray(lab_img.dataobj)
        uniq = np.unique(raw)
        row["label_raw_dtype"] = str(raw.dtype)
        row["label_raw_values"] = " ".join(f"{float(v):g}" for v in uniq[:12]) + (" ..." if uniq.size > 12 else "")
        row["label_integer_valued"] = bool(np.all(np.isclose(uniq, np.rint(uniq))))
        lab = np.rint(raw).astype(np.int64)
        for k in ("shape", "spacing", "axcodes"):
            row[f"label_{k}"] = "x".join(map(str, lg[k])) if isinstance(lg[k], tuple) else lg[k]
        counts = np.bincount(lab.ravel(), minlength=max(spec.class_names) + 1)
        for c, cn in spec.class_names.items():
            if c:
                row[f"n_vox_class{c}"] = int(counts[c]) if c < counts.size else 0
        row["n_vox_other_classes"] = int(counts[max(spec.class_names) + 1:].sum()) if counts.size > max(spec.class_names) + 1 else 0
        row["label_empty"] = bool((lab > 0).sum() == 0)
        for r, v in target_volumes(lab.astype(np.uint8), lg["affine"], spec.regions).items():
            row[f"vol_{r}_ml"] = round(v, 4)
        # grid relations
        fams = [f for f in spec.families if f in geo]
        ref = spec.families[0] if spec.label_grid == "all" else spec.label_grid
        if ref in geo:
            for f in fams:
                g = geo[f]
                row[f"{f}_same_grid_as_{ref}"] = bool(g["shape"] == geo[ref]["shape"]
                                                    and np.allclose(g["affine"], geo[ref]["affine"], atol=1e-3))
            row[f"label_same_grid_as_{ref}"] = bool(lg["shape"] == geo[ref]["shape"]
                                                  and np.allclose(lg["affine"], geo[ref]["affine"], atol=1e-3))
        if name == "isles2022" and "flair" in geo and "dwi" in geo:
            a, b = geo["dwi"]["affine"], geo["flair"]["affine"]
            row["flair_vs_dwi_rot_deg"] = round(_rot_deg(a, b), 3)
            row["flair_vs_dwi_normal_angle_deg"] = round(float(np.degrees(np.arccos(min(1.0, abs(_normal(a) @ _normal(b)))))), 3)
            row["flair_vs_dwi_centre_mm"] = round(float(np.linalg.norm(_centre(a, geo["dwi"]["shape"]) - _centre(b, geo["flair"]["shape"]))), 2)
            row["dwi_fov_inside_flair"] = round(_fov_cover(b, geo["flair"]["shape"], a, geo["dwi"]["shape"]), 4)
            row["flair_vs_dwi_voxel_volume_ratio"] = round(float(np.prod(geo["dwi"]["spacing"]) / np.prod(geo["flair"]["spacing"])), 3)
            row["flair_dwi_same_axcodes"] = geo["flair"]["axcodes"] == geo["dwi"]["axcodes"]
            # share of DWI brain (non-zero DWI) and lesion voxels whose centres fall inside the FLAIR field of view
            dwi_arr = np.asarray(nib.load(str(root / rec["files"]["dwi"])).dataobj, dtype=np.float32)
            for tag, m in (("dwi_brain", dwi_arr != 0), ("lesion", lab > 0)):
                idx = np.argwhere(m)
                if idx.size:
                    v = np.linalg.inv(b) @ a @ np.c_[idx, np.ones(len(idx))].T
                    ins = np.all((v[:3] >= -0.5) & (v[:3] <= (np.asarray(geo["flair"]["shape"])[:, None] - 0.5)), axis=0)
                    row[f"{tag}_inside_flair_fov"] = round(float(ins.mean()), 4)
            row["dwi_slice_mm"] = float(max(geo["dwi"]["spacing"]))
            row["flair_slice_mm"] = float(max(geo["flair"]["spacing"]))
            row["dwi_aniso"] = round(float(max(geo["dwi"]["spacing"]) / min(geo["dwi"]["spacing"])), 3)
            row["flair_aniso"] = round(float(max(geo["flair"]["spacing"]) / min(geo["flair"]["spacing"])), 3)
            row["flair_slice_axis"] = int(np.argmax(geo["flair"]["spacing"]))
            row["flair_slice_dir"] = "RAS"[int(np.argmax(np.abs(b[:3, int(np.argmax(geo["flair"]["spacing"]))])))]
            row["dwi_slice_dir"] = "RAS"[int(np.argmax(np.abs(a[:3, int(np.argmax(geo["dwi"]["spacing"]))])))]
        if arrays:
            fl = list(arrays)
            ds = [_dice(arrays[fl[0]], arrays[f]) for f in fl[1:]]
            row["nonzero_mask_dice_min"] = round(min(ds), 4) if ds else None
            row["iso_1mm_all"] = bool(all(np.allclose(geo[f]["spacing"], 1.0, atol=1e-3) for f in fams))
        row["ok"] = True
    except Exception as e:  # recorded, not fatal
        row["ok"] = False
        row["error"] = f"{type(e).__name__}: {e}"
    return row


def _init(name, root):
    G["name"], G["root"] = name, root


def summarise(df: pd.DataFrame, name: str, cases: list) -> dict:
    spec = get_spec(name)
    s = {"dataset": name, "n_cases": int(len(df)), "n_groups": int(df["group_id"].nunique()), "n_failed": int((~df["ok"]).sum())}
    s["family_sets"] = dict(Counter(df["families"]))
    for f in spec.families + ("label",):
        for k in ("shape", "spacing", "axcodes", "dtype", "sform", "qform", "nvol"):
            col = f"{f}_{k}"
            if col in df:
                s.setdefault("grids", {}).setdefault(f, {})[k] = dict(Counter(df[col].astype(str)).most_common(12))
                s["grids"][f][k + "_n_distinct"] = int(df[col].astype(str).nunique())
    for col in df.columns:
        if col.endswith("_same_grid_as_" + (spec.families[0] if spec.label_grid == "all" else spec.label_grid)):
            s.setdefault("same_grid", {})[col] = int(df[col].fillna(False).astype(bool).sum())
    s["label_raw_values"] = dict(Counter(df["label_raw_values"].astype(str)).most_common(10))
    s["label_raw_dtype"] = dict(Counter(df["label_raw_dtype"].astype(str)))
    s["label_integer_valued"] = int(df["label_integer_valued"].sum())
    s["label_empty"] = int(df["label_empty"].sum())
    cls = {}
    for c, cn in spec.class_names.items():
        if c:
            v = df[f"n_vox_class{c}"]
            cls[f"{c}:{cn}"] = {"cases_present": int((v > 0).sum()), "voxels_total": int(v.sum()),
                                "voxel_share_of_foreground": None}
    fg = sum(d["voxels_total"] for d in cls.values())
    for d in cls.values():
        d["voxel_share_of_foreground"] = round(d["voxels_total"] / fg, 4) if fg else None
    s["classes"] = cls
    s["other_class_voxels"] = int(df["n_vox_other_classes"].sum())
    vols = {}
    for r in spec.regions:
        v = df[f"vol_{r}_ml"]
        q = v.quantile([0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]).round(3).tolist()
        vols[r] = {"n_zero": int((v == 0).sum()), "min": q[0], "p5": q[1], "p25": q[2], "median": q[3], "p75": q[4],
                   "p95": q[5], "max": q[6], "mean": round(float(v.mean()), 3),
                   "n_le_1ml": int(((v > 0) & (v <= 1)).sum()), "n_le_5ml": int(((v > 0) & (v <= 5)).sum())}
    s["volumes_ml"] = vols
    num = ["dwi_brain_inside_flair_fov", "lesion_inside_flair_fov", "flair_vs_dwi_rot_deg", "flair_vs_dwi_normal_angle_deg", "flair_vs_dwi_centre_mm", "dwi_fov_inside_flair",
           "flair_vs_dwi_voxel_volume_ratio", "dwi_slice_mm", "flair_slice_mm", "dwi_aniso", "flair_aniso",
           "nonzero_mask_dice_min"]
    for col in num:
        if col in df:
            v = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(v):
                s.setdefault("numeric", {})[col] = {k: round(float(x), 4) for k, x in
                                                    zip(("min", "p5", "p25", "median", "p75", "p95", "max"),
                                                        v.quantile([0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]))}
    for col in ("flair_dwi_same_axcodes", "iso_1mm_all", "flair_slice_axis", "flair_slice_dir", "dwi_slice_dir",
                "dwi_manufacturer", "dwi_model", "dwi_field_T", "flair_acq", "dwi_acq", "flair_slice_thickness",
                "dwi_slice_thickness"):
        if col in df:
            s.setdefault("categorical", {})[col] = {str(k): int(v) for k, v in Counter(df[col].astype(str)).most_common(12)}
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=str(_ROOT / "results/analysis/public_data/inventory"))
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args(argv)
    t0 = time.time()
    cases = discover_cases(a.dataset, a.root)
    print(f"{a.dataset}: {len(cases)} labelled cases", flush=True)
    with get_context("spawn").Pool(a.workers, initializer=_init, initargs=(a.dataset, a.root)) as pool:
        rows = pool.map(case_row, cases, chunksize=2)
    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{a.dataset}_cases.csv", index=False)
    s = summarise(df, a.dataset, cases)
    s["root"] = str(Path(a.root).resolve())
    s["seconds"] = round(time.time() - t0, 1)
    (out / f"{a.dataset}_summary.json").write_text(json.dumps(s, indent=1, default=str))
    print(json.dumps({k: s[k] for k in ("n_cases", "n_groups", "n_failed", "label_empty", "seconds")}))
    if s["n_failed"]:
        print(df.loc[~df["ok"], ["case_id", "error"]].head(10).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
