"""Tests of build_cache.py (synthetic volumes and BraTS validation-role cases; no LUMIERE file).

  python -I -B tests/test_build_cache.py [--brats-only | --synthetic-only]

A. Synthetic NIfTI volumes with known geometry (a smooth phantom defined in WORLD coordinates, sampled on grids with
   LPS / PIR-oblique / LIP / RAS orientations, 0.43-1 mm in-plane, 1-6 mm slices, uint16 / int16 / float64 data,
   sform 0 with qform 1): round trip of affines (every cached voxel maps to the world point whose native voxel holds
   the same value), orientation (closest RAS, slice axis last), crop (non-zero box + 8 voxels), scaling (z-score of the
   non-zero voxels, background 0, float16), header-geometry maps of the off-grid families (the phantom resampled
   through src_to_ref matches the phantom at the reference voxels), the all-zero label, the t1c placeholder of a date
   without t1c, and the guard (a segmentation path is refused before it is opened).
B. Two BraTS 2024 GLI validation-role cases (BraTS-GLI-00060-100, -101) exported to the LUMIERE layout (symlinks to
   the BraTS files under both protocols' names): every cached family array, affine, crop, z-score and grid equals the
   existing BraTS K-family cache of the case (float16 arrays exactly equal); the label differs by design (placeholder).
Writes logs/test_build_cache.json.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import lumiere_guard  # noqa: E402

lumiere_guard.LOG = str(HERE / "logs" / "opened_files_tests.txt")
lumiere_guard.install("tests/test_build_cache.py")
import build_cache as BC  # noqa: E402
import numpy as np  # noqa: E402
from anvs.data.common import load_npz  # noqa: E402
from anvs.data.public_multimodal import cache as KC  # noqa: E402
from anvs.data.public_multimodal.dataset import _nib  # noqa: E402

WORK = Path(os.environ.get("ACORN_WORK", "/tmp/acorn_work"))
TMP = WORK / "lumiere_build_tests"
BRATS_CACHE = WORK / "public_data/cache_kfam/brats2024_gli"
BRATS_MANIFEST = BC.PROJ / "data/splits/public_multimodal/brats2024_gli_v2.json"
BRATS_CASES = ("BraTS-GLI-00060-100", "BraTS-GLI-00060-101")
RESULTS = {}


def check(name, cond, detail=""):
    RESULTS[name] = {"pass": bool(cond), "detail": detail}
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)
    return bool(cond)


# ======================================================================================== A. synthetic
def phantom(world):  # world [3, N] mm -> intensity, 0 outside an ellipsoid brain (centre 0, radii 60 / 70 / 50 mm)
    x, y, z = world
    inside = (x / 60.0) ** 2 + (y / 70.0) ** 2 + (z / 50.0) ** 2 <= 1.0
    v = 300.0 + 1.2 * x + 0.8 * y - 0.6 * z + 40.0 * np.sin(x / 15.0) * np.cos(y / 20.0)
    return np.where(inside, v, 0.0)


def rot(axis, deg):
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    if axis == "x":
        return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


def grid_affine(dirs, spacing, shape):
    """Affine whose voxel axes are the columns of ``dirs`` (unit), spacing (x, y, z), centred on world 0."""
    a = np.eye(4)
    a[:3, :3] = np.asarray(dirs, float) * np.asarray(spacing, float)
    centre = (np.asarray(shape, float) - 1) / 2.0
    a[:3, 3] = -a[:3, :3] @ centre
    return a


GRIDS = {  # family -> (axis directions as columns, spacing xyz, shape xyz, dtype, sform code)
    "t1c": (np.diag([-1.0, -1.0, 1.0]), (1.0, 1.0, 1.0), (150, 170, 130), np.uint16, 1),           # LPS, 1 mm
    "t1n": (rot("x", 8) @ np.array([[0, 0, -1.0], [-1.0, 0, 0], [0, -1.0, 0]]).T, (0.5, 0.5, 4.0), (300, 300, 34),
            np.int16, 1),                                                                               # oblique, 4 mm
    "t2w": (np.array([[-1.0, 0, 0], [0, 0, -1.0], [0, -1.0, 0]]).T, (0.43, 0.43, 6.0), (330, 330, 26), np.uint16, 0),
    "t2f": (np.eye(3), (1.0, 1.0, 3.0), (150, 170, 44), np.float64, 1),                                # RAS, 3 mm
}


def write_nifti(path, arr_xyz, aff, dtype, sform_code):
    nib = _nib()
    img = nib.Nifti1Image(arr_xyz.astype(dtype), aff)
    img.set_qform(aff, code=1)
    img.set_sform(aff, code=sform_code)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(img, str(path))


def sample_grid(aff, shape):
    ii = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), 0).reshape(3, -1)
    w = (aff @ np.r_[ii, np.ones((1, ii.shape[1]))])[:3]
    return phantom(w).reshape(shape)


def make_synthetic(root: Path):
    d1 = root / "Imaging/Patient-901/week-005"
    d2 = root / "Imaging/Patient-901/week-009-1"
    affs = {}
    for f, (dirs, sp, shp, dt, sc) in GRIDS.items():
        aff = grid_affine(dirs, sp, shp)
        affs[f] = aff
        write_nifti(d1 / BC.FILES["as_stored"][f], sample_grid(aff, shp), aff, dt, sc)
        if f != "t1c":
            write_nifti(d2 / BC.FILES["as_stored"][f], sample_grid(aff, shp), aff, dt, sc)
    # coreg: every family on one LAS 1 mm grid (as the DeepBraTumIA atlas images), float32, sform 0 / qform 1
    caff = grid_affine(np.diag([-1.0, 1.0, 1.0]), (1.0, 1.0, 1.0), (140, 160, 120))
    for k, f in enumerate(BC.FAMILIES):
        arr = sample_grid(caff, (140, 160, 120)) * (1.0 + 0.1 * k)
        write_nifti(d1 / BC.FILES["coreg"][f], arr, caff, np.float32, 0)
    rows = [{"patient": "Patient-901", "date": "week-005", "week": "5", "suffix": "0", "order": "0", "first_date": "1"},
            {"patient": "Patient-901", "date": "week-009-1", "week": "9", "suffix": "1", "order": "1", "first_date": "0"}]
    return rows, affs, caff


def test_synthetic():
    root = TMP / "synthetic" / "data"
    croot = TMP / "synthetic" / "cache"
    shutil.rmtree(TMP / "synthetic", ignore_errors=True)
    rows, affs, caff = make_synthetic(root)
    nib = _nib()
    ok = True
    for proto in ("coreg", "as_stored"):
        for row in rows:
            rec = BC.date_record(row, proto, root)
            if rec is None:
                ok &= check(f"synthetic {proto} {row['date']}: no image under this protocol (expected for coreg "
                            f"week-009-1)", proto == "coreg" and row["date"] == "week-009-1")
                continue
            m = BC.build_date(rec, proto, croot, root, force=True)
            cdir = croot / proto / BC.DS / rec["case_id"]
            ok &= check(f"synthetic {proto} {row['date']}: status ok, label placeholder flagged",
                        m["status"] == "ok" and m["lumiere"]["label_placeholder"] and
                        all(v == 0 for v in m["targets_ml"].values()))
            lab = load_npz(cdir / "label.npz")
            ok &= check(f"synthetic {proto} {row['date']}: label.npz all zero", not lab["class_map"].any())
            ref = rec["ref_family"]
            R = load_npz(cdir / f"{ref}.npz")
            # ---- orientation: closest RAS (positive diagonal dominant), slice axis = largest spacing last
            A = R["affine"]
            dirs = A[:3, :3] / KC.spacing(A)
            dom = [int(np.argmax(np.abs(dirs[:, j]))) for j in range(3)]
            pos = all(dirs[dom[j], j] > 0 for j in range(3))
            s_ax = int(np.argmax(KC.spacing(A)))
            perm_ok = sorted(dom) == [0, 1, 2] and (dom == [0, 1, 2] or
                                                   dom == [a for a in (0, 1, 2) if a != dom[2]] + [dom[2]])
            ok &= check(f"synthetic {proto} {row['date']}: reference axes = closest RAS axes (positive), "
                        f"slice axis moved last", pos and perm_ok and (dom == [0, 1, 2] or s_ax == 2),
                        f"dominant world axis per voxel axis {dom}")
            sp = KC.spacing(A)
            ok &= check(f"synthetic {proto} {row['date']}: slice axis last", float(sp[2]) >= float(sp.max()) - 1e-6,
                        f"spacing xyz {np.round(sp, 3).tolist()}")
            # ---- round trip: each cached voxel maps (cached affine) to the world point of the native voxel
            src = nib.load(str(root / rec["files"][ref]))
            nat = np.asarray(src.dataobj, np.float64)
            n_mean, n_std = float(R["norm"][0]), float(R["norm"][1])
            img = R["image"].astype(np.float64)
            rng = np.random.default_rng(0)
            idx = np.stack([rng.integers(0, s, 4000) for s in img.shape], 0)  # z, y, x
            vox = np.r_[idx[::-1], np.ones((1, idx.shape[1]))]
            nv = np.rint((np.linalg.inv(np.asarray(src.affine)) @ (A @ vox))[:3]).astype(int)
            inb = np.all((nv >= 0) & (nv < np.array(nat.shape)[:, None]), 0)
            expect = np.where(nat[tuple(nv[:, inb])] != 0, (nat[tuple(nv[:, inb])] - n_mean) / n_std, 0.0)
            got = img[tuple(idx[:, inb])]
            err = float(np.max(np.abs(got - expect)))
            frac_int = float(np.max(np.abs((np.linalg.inv(np.asarray(src.affine)) @ (A @ vox))[:3] -
                                           np.rint((np.linalg.inv(np.asarray(src.affine)) @ (A @ vox))[:3]))))
            ok &= check(f"synthetic {proto} {row['date']}: affine round trip (cached voxel -> native voxel exact)",
                        frac_int < 1e-6 and err < 2e-3 * max(1.0, float(np.abs(expect).max())),
                        f"max non-integer {frac_int:.1e}, max |cached - expected| {err:.2e}")
            # ---- crop: non-zero box of the reference + 8 voxels (label is empty)
            ro, _, _ = KC.reorient_zyx(nat.transpose(2, 1, 0).astype(np.float32), np.asarray(src.affine))
            bb = KC.bbox_zyx(ro != 0)
            lo = np.maximum(bb[0] - 8, 0)
            hi = np.minimum(bb[1] + 8, np.array(ro.shape))
            same_others = [f for f, v in m["families_meta"].items() if v["same_grid_as_ref"] and f != ref]
            if not same_others:
                ok &= check(f"synthetic {proto} {row['date']}: crop = non-zero box + 8 voxels",
                            list(lo) == m["crop_lo_zyx"] and list(hi) == m["crop_hi_zyx"],
                            f"{m['crop_lo_zyx']}..{m['crop_hi_zyx']} vs {lo.tolist()}..{hi.tolist()}")
            else:  # union of the same-grid families (coreg)
                u = ro != 0
                for f in same_others:
                    fo = KC.reorient_zyx(np.asarray(nib.load(str(root / rec["files"][f])).dataobj, np.float32
                                                    ).transpose(2, 1, 0), np.asarray(src.affine))[0]
                    u |= fo != 0
                bb = KC.bbox_zyx(u)
                lo, hi = np.maximum(bb[0] - 8, 0), np.minimum(bb[1] + 8, np.array(ro.shape))
                ok &= check(f"synthetic {proto} {row['date']}: crop = union non-zero box + 8 voxels",
                            list(lo) == m["crop_lo_zyx"] and list(hi) == m["crop_hi_zyx"])
            # ---- scaling: z-score over the non-zero voxels (cropping keeps every non-zero voxel)
            for f in m["families_meta"]:
                F = load_npz(cdir / f"{f}.npz")
                if bool(F.get("placeholder", False)):
                    continue
                v = F["image"].astype(np.float64)
                nz = v != 0
                if not bool(F["resampled"]):
                    ok &= check(f"synthetic {proto} {row['date']} {f}: z-score (mean 0, sd 1 over non-zero; "
                                f"background 0)", abs(v[nz].mean()) < 2e-3 and abs(v[nz].std() - 1) < 2e-3,
                                f"mean {v[nz].mean():.2e} sd {v[nz].std():.4f}")
                else:
                    ok &= check(f"synthetic {proto} {row['date']} {f}: resampled to the 1 mm floor",
                                np.all(KC.spacing(F["affine"]) >= 1.0 - 1e-6) and F["image"].dtype == np.float16,
                                f"spacing {np.round(KC.spacing(F['affine']), 3).tolist()}")
            # ---- header-geometry maps: phantom through src_to_ref (trilinear) vs phantom at the reference voxels
            s2r = json.loads((cdir / "src_to_ref.json").read_text())
            for f, s in s2r.items():
                if s.get("same_grid_as_ref") or s.get("placeholder"):
                    continue
                F = load_npz(cdir / f"{f}.npz")
                M = np.asarray(s["affine_only"])
                ok &= check(f"synthetic {proto} {row['date']} {f}: map = inv(ref affine) @ family affine",
                            np.allclose(M, np.linalg.inv(A) @ F["affine"], atol=1e-9))
                from scipy.ndimage import map_coordinates

                zz = np.stack([rng.integers(0, s_, 3000) for s_ in img.shape], 0)
                wref = (A @ np.r_[zz[::-1], np.ones((1, zz.shape[1]))])
                truth = phantom(wref[:3])
                fv = np.linalg.inv(M) @ np.r_[zz[::-1], np.ones((1, zz.shape[1]))]  # ref voxel -> family voxel xyz
                val = map_coordinates(F["image"].astype(np.float32), fv[:3][::-1], order=1, cval=0.0)
                fmean, fstd = float(F["norm"][0]), float(F["norm"][1])
                truth_z = np.where(truth != 0, (truth - fmean) / fstd, 0.0)
                deep = phantom(wref[:3] * 1.15) != 0  # well inside the brain (no boundary voxels)
                inside = np.all((fv[:3] >= 0) & (fv[:3] <= np.array(F["image"].shape[::-1])[:, None] - 1), 0) & deep
                e = np.abs(val[inside] - truth_z[inside])
                ok &= check(f"synthetic {proto} {row['date']} {f}: header-geometry map lands on the same world point",
                            inside.sum() > 300 and float(np.median(e)) < 0.05 and np.corrcoef(val[inside],
                                                                                            truth_z[inside])[0, 1] > 0.99,
                            f"n {int(inside.sum())}, median |err| {float(np.median(e)):.3f} sd, "
                            f"r {np.corrcoef(val[inside], truth_z[inside])[0, 1]:.4f}")
            # ---- date without t1c
            if row["date"] == "week-009-1":
                T = load_npz(cdir / "t1c.npz")
                G = load_npz(cdir / f"{ref}.npz")
                ok &= check(f"synthetic {proto}: date without t1c -> reference t1n, zero t1c placeholder on its grid",
                            ref == "t1n" and m["lumiere"]["t1c_placeholder"] and not T["image"].any() and
                            T["image"].shape == G["image"].shape and np.allclose(T["affine"], G["affine"]) and
                            s2r["t1c"]["placeholder"] and "t1c" in m["available"] and
                            m["lumiere"]["real_available"] == ["t1n", "t2w", "t2f"])
            if proto == "coreg":
                ok &= check("synthetic coreg: every family on the reference grid, identity maps, nothing resampled",
                            all(v["same_grid_as_ref"] and not v["resampled"] for v in m["families_meta"].values()))
    # ---- REF_FAMILY restored
    ok &= check("cache.REF_FAMILY unchanged after the builds", KC.REF_FAMILY["brats2024_gli"] == "t1c")
    # ---- guard: a segmentation path under the real LUMIERE root is refused before the OS opens it (path absent)
    bad = lumiere_guard.ROOTS[0] + "/Imaging/Patient-999/week-000/" \
        "DeepBraTumIA-segmentation/atlas/segmentation/seg_mask.nii.gz"
    try:
        open(bad, "rb")
        refused = False
    except lumiere_guard.LumiereAccessError:
        refused = True
    except FileNotFoundError:
        refused = False
    ok &= check("guard refuses a segmentation path before opening it", refused)
    for tbl in ("LUMIERE-ExpertRating-v202211.csv", "LUMIERE-Demographics_Pathology.csv",
                "LUMIERE-datacompleteness.csv"):
        p = f"{lumiere_guard.ROOTS[1]}/NONEXISTENT_{tbl}"
        try:
            open(p)
            r = False
        except lumiere_guard.LumiereAccessError:
            r = True
        except FileNotFoundError:
            r = False
        ok &= check(f"guard refuses a table path ({tbl} pattern)", r)
    return ok


# ======================================================================================== B. BraTS validation cases
def test_brats():
    man = json.loads(BRATS_MANIFEST.read_text())
    recs = {c["case_id"]: c for c in man["cases"] if c["case_id"] in BRATS_CASES}
    ok = check("BraTS cases are validation role", all(recs[c]["split"] == "val" for c in BRATS_CASES))
    droot = Path(man["data_root"])
    root = TMP / "brats_export" / "data"
    croot = TMP / "brats_export" / "cache"
    shutil.rmtree(TMP / "brats_export", ignore_errors=True)
    rows = []
    for k, cid in enumerate(BRATS_CASES):
        r = recs[cid]
        date = f"week-{k:03d}"
        d = root / "Imaging" / "Patient-B060" / date
        for proto in ("as_stored", "coreg"):
            for f in BC.FAMILIES:
                dst = d / BC.FILES[proto][f]
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(droot / r["files"][f], dst)
        rows.append({"patient": "Patient-B060", "date": date, "week": str(k), "suffix": "0", "order": str(k),
                     "first_date": str(int(k == 0)), "cid": cid})
    for proto in ("coreg", "as_stored"):
        for row in rows:
            rec = BC.date_record(row, proto, root)
            m = BC.build_date(rec, proto, croot, root, force=True)
            mine = croot / proto / BC.DS / rec["case_id"]
            theirs = BRATS_CACHE / row["cid"]
            tm = json.loads((theirs / "meta.json").read_text())
            ok &= check(f"BraTS {row['cid']} {proto}: crop box equals the BraTS cache",
                        m["crop_lo_zyx"] == tm["crop_lo_zyx"] and m["crop_hi_zyx"] == tm["crop_hi_zyx"] and
                        m["ref_shape"] == tm["ref_shape"],
                        f"{m['crop_lo_zyx']}..{m['crop_hi_zyx']} vs {tm['crop_lo_zyx']}..{tm['crop_hi_zyx']}")
            for f in BC.FAMILIES:
                a, b = load_npz(mine / f"{f}.npz"), load_npz(theirs / f"{f}.npz")
                same_img = a["image"].shape == b["image"].shape and np.array_equal(a["image"], b["image"])
                maxd = float(np.max(np.abs(a["image"].astype(np.float32) - b["image"].astype(np.float32)))) \
                    if a["image"].shape == b["image"].shape else float("nan")
                geo = all(np.allclose(a[k], b[k], atol=1e-9, rtol=0) for k in
                          ("affine", "spacing", "z_mm", "orig_affine", "native_spacing", "crop_lo_zyx")) and \
                    np.array_equal(a["orig_shape_zyx"], b["orig_shape_zyx"])
                nrm = np.allclose(a["norm"], b["norm"], rtol=1e-12, atol=0)
                ok &= check(f"BraTS {row['cid']} {proto} {f}: image equal to BraTS cache, geometry and z-score equal",
                            same_img and geo and nrm and bool(a["is_ref"]) == bool(b["is_ref"]),
                            f"max |diff| {maxd:.3g}; geometry {geo}; norm {nrm}")
            la, lb = load_npz(mine / "label.npz"), load_npz(theirs / "label.npz")
            ok &= check(f"BraTS {row['cid']} {proto}: label on the same grid; placeholder all zero (by design)",
                        la["class_map"].shape == lb["class_map"].shape and np.allclose(la["affine"], lb["affine"]) and
                        not la["class_map"].any())
            s2r = json.loads((mine / "src_to_ref.json").read_text())
            ok &= check(f"BraTS {row['cid']} {proto}: all families on the reference grid (identity)",
                        all(v["same_grid_as_ref"] for v in s2r.values()))
    return ok


def main():
    stamp = subprocess.run(["date"], capture_output=True, text=True).stdout.strip()
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    res = {}
    for name, fn in (("synthetic", test_synthetic), ("brats", test_brats)):
        if (only == "--brats-only" and name != "brats") or (only == "--synthetic-only" and name != "synthetic"):
            continue
        try:
            res[name] = fn()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            res[name] = False
            RESULTS[f"{name} crashed"] = {"pass": False, "detail": traceback.format_exc()[-1500:]}
    out = {"date_stamp": stamp, "all_pass": all(res.values()) and all(v["pass"] for v in RESULTS.values()),
           "n_checks": len(RESULTS), "n_fail": sum(not v["pass"] for v in RESULTS.values()), "checks": RESULTS,
           "guard": lumiere_guard.counts()}
    (HERE / "logs" / "test_build_cache.json").write_text(json.dumps(out, indent=1))
    print("ALL PASS" if out["all_pass"] else f"FAILURES: {out['n_fail']}")
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
