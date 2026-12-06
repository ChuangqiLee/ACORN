"""Smoke checks for the public multi-source loader (synthetic geometry tests + 5 real cases per dataset).

    python -I scripts/public_multimodal/smoke_check.py --dataset brats2024_gli --root EXTRACTED_DIR \
        --manifest data/splits/public_multimodal/brats2024_gli_v1.json [--n 5] [--split train]
    python -I scripts/public_multimodal/smoke_check.py --selftest

Per real case: cold full load (timed), per-family loads (timed), all non-empty subsets assembled (sources /
subset_mask checked), target volumes, a resampled early-fusion stack for the full set and one single-source subset,
and the degradation helper on one source at several thicknesses / orientations, with the label region carried along
to check volume conservation (sum of slab occupancies x voxel volume vs the thin-grid volume). Uses train cases only
(the test split is reporting-only). Writes ``results/analysis/public_data/smoke/<dataset>.json``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))

import numpy as np  # noqa: E402

from anvs.data.public_multimodal import PublicMultiSourceDataset, enumerate_subsets, subset_name  # noqa: E402
from anvs.data.public_multimodal.geometry import (degrade_source, resample_case, resample_to_grid,  # noqa: E402
                                                  spacing, slice_normal)
from anvs.data.public_multimodal.subsets import region_masks, subset_mask, voxel_volume_ml  # noqa: E402

DEGRADE_PLAN = [
    dict(thickness_mm=3.0, orientation="native", offset_mm=0.0),
    dict(thickness_mm=5.0, orientation="axial", offset_mm=1.3, profile="gauss"),
    dict(thickness_mm=4.0, orientation="coronal", offset_mm=0.0, gap_mm=0.5, profile="trapezoid"),
    dict(thickness_mm=6.0, orientation="sagittal", offset_mm=2.0),
    dict(thickness_mm=5.0, orientation="axial", tilt_deg=12.0, offset_mm=0.0, inplane_mm=1.5),
]
DEGRADE_SOURCE = {"msd_task01": ("t2f", "WT"), "brats2024_gli": ("t2f", "WT"), "isles2022": ("dwi", "lesion")}


# ====================================================================================================================
def selftest() -> dict:
    """Synthetic checks of subset enumeration, resampling and degradation geometry."""
    out = {}
    assert len(enumerate_subsets(("t1n", "t1c", "t2w", "t2f"))) == 15
    assert len(enumerate_subsets(("dwi", "adc", "flair"))) == 7
    out["subsets"] = {"K4": 15, "K3": 7}
    # a 1 mm ball of radius 12 mm in an oblique-ish grid
    Z, H, W = 80, 96, 90
    aff = np.diag([1.0, 1.0, 1.0, 1.0])
    aff[:3, 3] = [-45, -48, -40]
    zz, yy, xx = np.meshgrid(np.arange(Z), np.arange(H), np.arange(W), indexing="ij")
    world = np.stack([xx, yy, zz], -1) + aff[:3, 3]
    r = np.linalg.norm(world - np.array([3.0, -2.0, 1.0]), axis=-1)
    ball = (r <= 12.0).astype(np.uint8)
    img = (1000.0 * ball + 50.0 * np.sin(world[..., 0] / 7.0)).astype(np.float32)
    v0 = float(ball.sum()) * voxel_volume_ml(aff)
    res = {}
    for kw in DEGRADE_PLAN:
        d = degrade_source(img, aff, mask=ball, **kw)
        v = float(d["occ"].sum()) * voxel_volume_ml(d["affine"])
        n = slice_normal(d["affine"])
        res[f"{kw['orientation']}_{kw['thickness_mm']}mm" + ("_tilt" if kw.get("tilt_deg") else "")] = {
            "shape": list(d["image"].shape), "spacing": [round(float(x), 3) for x in spacing(d["affine"])],
            "normal": [round(float(x), 3) for x in n], "exact_reslice": d["exact_reslice"],
            "vol_rel_err": round(v / v0 - 1.0, 4)}
        # the slab image must sit where the affine says: centroid of image intensity ~ ball centre
        m = d["image"] > 500
        if m.any():
            idx = np.argwhere(m)[:, ::-1]
            c = (d["affine"] @ np.r_[idx.mean(0), 1.0])[:3]
            res[list(res)[-1]]["centroid_err_mm"] = round(float(np.linalg.norm(c - [3.0, -2.0, 1.0])), 3)
    out["degrade_synthetic_ball"] = res
    # permutation exactness: coronal re-slice of a 1 mm grid at 1 mm 'thickness' (box) == transposed array
    d = degrade_source(img, aff, thickness_mm=1.0, orientation="coronal")
    out["coronal_1mm_is_permutation"] = bool(d["exact_reslice"] and d["image"].shape == (H, Z, W))
    # resample round trip onto a shifted / rotated grid and back (linear) keeps the ball volume within a few %
    th = np.radians(10)
    rot = np.eye(4)
    rot[:3, :3] = [[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]]
    aff2 = rot @ aff
    b2 = resample_to_grid(ball.astype(np.float32), aff, aff2, ball.shape, order=1)
    out["resample_rotated_vol_rel_err"] = round(float(b2.sum()) / float(ball.sum()) - 1.0, 4)
    return out


# ====================================================================================================================
def real_cases(name: str, root: str, manifest: str, n: int, split: str) -> dict:
    ds = PublicMultiSourceDataset(name, root, manifest=manifest, split=split)
    fam = ds.families
    src_f, region = DEGRADE_SOURCE[name]
    rep = {"dataset": name, "split": split, "n_cases_in_split": len(ds), "families": list(fam),
           "n_subsets": len(ds.subsets), "subsets": [subset_name(s) for s in ds.subsets], "cases": []}
    for i in range(min(n, len(ds))):
        cid = ds.case_ids[i]
        c = {"case_id": cid}
        t = time.perf_counter()
        full = ds.load(i)
        c["t_load_full_s"] = round(time.perf_counter() - t, 3)
        c["t_load_single_s"] = {}
        for f in full["available"]:
            t = time.perf_counter()
            one = ds.load(i, subset=(f,))
            c["t_load_single_s"][f] = round(time.perf_counter() - t, 3)
            assert list(one["sources"]) == [f] and one["subset_mask"].sum() == 1
        c["grids"] = {f: {"shape": list(s["shape"]), "spacing": [round(v, 4) for v in s["spacing"]]}
                      for f, s in full["sources"].items()}
        c["label_grid"] = {"shape": list(full["label"]["shape"]), "spacing": [round(v, 4) for v in full["label"]["spacing"]]}
        # all subsets
        t = time.perf_counter()
        n_sub = 0
        for sub, view in ds.iter_subsets(i):
            assert tuple(view["sources"]) == sub
            assert np.array_equal(view["subset_mask"], subset_mask(sub, fam))
            assert view["targets"] == full["targets"]
            n_sub += 1
        c["n_subsets_assembled"] = n_sub
        c["t_all_subsets_s"] = round(time.perf_counter() - t, 3)
        c["targets_ml"] = {k: round(v, 3) for k, v in full["targets"].items()}
        # resampled early fusion: full set and one single-source subset, on the label grid
        t = time.perf_counter()
        rf = resample_case(full, target="label")
        c["t_resample_full_s"] = round(time.perf_counter() - t, 3)
        c["resampled_stack_shape"] = list(rf["image"].shape)
        c["resampled_mask"] = rf["subset_mask"].astype(int).tolist()
        lab_vol = float((rf["label"] > 0).sum()) * voxel_volume_ml(rf["affine"])
        c["label_vol_after_resample_ml"] = round(lab_vol, 3)
        single = resample_case(dict(full, subset=(fam[-1],)), target="label")
        c["resampled_single_mask"] = single["subset_mask"].astype(int).tolist()
        assert single["subset_mask"].sum() == 1 and not single["image"][:-1].any()
        # degradation of one source; carry the label region along when the label shares the source grid
        s = full["sources"][src_f]
        same_grid = s["image"].shape == full["label"]["array"].shape and np.allclose(s["affine"], full["label"]["affine"])
        reg = region_masks(full["label"]["array"], ds.spec.regions)[region] if same_grid else None
        v_thin = None if reg is None else float(reg.sum()) * voxel_volume_ml(s["affine"])
        c["degrade"] = []
        for kw in DEGRADE_PLAN:
            t = time.perf_counter()
            try:
                d = degrade_source(s["image"], s["affine"], mask=reg, **kw)
            except ValueError as e:  # e.g. volume shorter than the slab along that axis
                c["degrade"].append({"params": kw, "error": str(e)})
                continue
            row = {"params": {k: v for k, v in kw.items()}, "t_s": round(time.perf_counter() - t, 3),
                   "shape": list(d["image"].shape), "spacing": [round(float(x), 3) for x in spacing(d["affine"])],
                   "exact_reslice": d["exact_reslice"]}
            if reg is not None and v_thin:
                row["region_vol_rel_err"] = round(float(d["occ"].sum()) * voxel_volume_ml(d["affine"]) / v_thin - 1.0, 4)
            c["degrade"].append(row)
        if name == "isles2022" and "flair" in full["sources"]:
            # natively unaligned: FLAIR onto the DWI grid (what the resampled early-fusion baseline does)
            fl = full["sources"]["flair"]
            t = time.perf_counter()
            on_dwi = resample_to_grid(fl["image"], fl["affine"], full["sources"]["dwi"]["affine"],
                                      full["sources"]["dwi"]["shape"], order=1)
            c["t_flair_to_dwi_s"] = round(time.perf_counter() - t, 3)
            c["flair_on_dwi_nonzero_share"] = round(float((on_dwi != 0).mean()), 4)
        rep["cases"].append(c)
    cs = rep["cases"]
    rep["timing_summary"] = {
        "t_load_full_s_median": float(np.median([c["t_load_full_s"] for c in cs])),
        "t_load_full_s_max": float(np.max([c["t_load_full_s"] for c in cs])),
        "t_load_single_s_median": {f: float(np.median([c["t_load_single_s"][f] for c in cs])) for f in fam},
        "t_resample_full_s_median": float(np.median([c["t_resample_full_s"] for c in cs])),
        "t_degrade_s_median": float(np.median([r["t_s"] for c in cs for r in c["degrade"] if "t_s" in r])),
    }
    errs = [r["region_vol_rel_err"] for c in cs for r in c["degrade"] if "region_vol_rel_err" in r]
    if errs:
        rep["degrade_region_vol_rel_err"] = {"min": float(np.min(errs)), "max": float(np.max(errs)),
                                             "median_abs": float(np.median(np.abs(errs)))}
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset")
    ap.add_argument("--root")
    ap.add_argument("--manifest")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default=str(_ROOT / "results/analysis/public_data/smoke"))
    a = ap.parse_args(argv)
    if a.split == "test":
        print("smoke checks never touch the test split", file=sys.stderr)
        return 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.selftest:
        r = selftest()
        (out / "selftest.json").write_text(json.dumps(r, indent=1))
        print(json.dumps(r, indent=1))
        return 0
    r = real_cases(a.dataset, a.root, a.manifest, a.n, a.split)
    (out / f"{a.dataset}.json").write_text(json.dumps(r, indent=1, default=str))
    print(json.dumps({k: r[k] for k in r if k != "cases"}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
