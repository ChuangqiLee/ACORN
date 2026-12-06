"""Working cache of the public multi-source datasets for the K-family experiments.

    python -I scripts/public_multimodal/build_cache.py --dataset brats2024_gli --workers 32       # build
    python -I scripts/public_multimodal/build_cache.py --dataset brats2024_gli --finalize         # index + manifest

Layout (``<root>`` = ``$ANVS_KFAM_CACHE`` or ``$ACORN_WORK/public_data/cache_kfam``)::

    <root>/<dataset>/<case_id>/<family>.npz     uncompressed npz (memory-mappable): float16 image [Z,H,W] + geometry
    <root>/<dataset>/<case_id>/label.npz        uint8 class map [Z,H,W] on the reference grid + geometry
    <root>/<dataset>/<case_id>/src_to_ref.json  per family {affine_only, rigid, selected, world_rigid, metric}
    <root>/<dataset>/<case_id>/meta.json        case record: inputs + sha256, shapes, crops, targets, QC (written last)
    <root>/<dataset>/index.csv                  one row per (case, family | label)
    <root>/<dataset>/cases_qc.csv               one row per case (QC flags)
    <root>/<dataset>/manifest.json              inputs (split manifest sha256, data root, per-file digests), code
                                                sha256, counts, sizes, QC summary

Per volume (identical for every dataset):

1. **Reorientation**: exact reorientation to the closest RAS axes (``nibabel.orientations``; only permutations and
   flips), then the slice axis (largest spacing, anisotropy > 1.2 x the median spacing) is moved last. Arrays are
   ``[Z, H, W]`` with Z the slice axis; the affine stays exact (voxel (x, y, z) -> world mm, the ``anvs.data`` rule).
2. **Working spacing**: the reference family and the label are never resampled. Every other family gets, per axis,
   ``max(native, 1.0 mm)`` with a Gaussian anti-alias filter (sigma = sqrt(f^2 - 1) / 2.355 voxels) and trilinear
   interpolation (BraTS is 1 mm already, so nothing is resampled there).
3. **Crop**: brain bounding box + 8 voxels on the reference grid, always containing the label. The brain is the
   non-zero region of the (skull-stripped) images: the union over the families that share the reference grid and the
   label. Families on their own grid: their own non-zero box + 8 voxels, intersected with the reference crop box
   + 20 mm mapped into that grid under both the identity (scanner geometry) and the rigid registration.
4. **Intensity**: z-score over the non-zero voxels of the native volume, background (zero) voxels stay 0
   (= ``PublicMultiSourceDataset(normalise='zscore_nonzero')``); stored as float16.
5. **Registration**: identity for every family on the reference grid; a family on its own grid uses the label-free
   rigid registration of ``registration.py`` (run first).

QC per case: label voxel counts after the crop equal the native counts (nothing is resampled) and the inventory counts
(``INVENTORY_DIR``); finite images with non-zero spread.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..common import save_npz_atomic, voxel_shift, z_positions
from .dataset import _nib, read_volume, read_volume_4d
from .geometry import make_grid, resample_to_grid, spacing
from .specs import get_spec, load_manifest, split_cases

CACHE_VERSION = 1
DEFAULT_CACHE_ROOT = Path(os.environ.get("ANVS_KFAM_CACHE",
                                         os.path.join(os.environ.get("ACORN_WORK", "/tmp/acorn_work"),
                                                      "public_data/cache_kfam")))
PROJECT_ROOT = Path(__file__).resolve().parents[4]
SPLITS_DIR = PROJECT_ROOT / "data/splits/public_multimodal"
INVENTORY_DIR = PROJECT_ROOT / "results/analysis/public_data/inventory"

#: reference family = the family whose grid carries the label and every output
REF_FAMILY = {"brats2024_gli": "t1c", "msd_task01": "t1c", "isles2022": "dwi"}
WORK_MIN_MM = 1.0          # working spacing floor for non-reference families
CROP_MARGIN_VOX = 8
FOV_MARGIN_MM = 20.0       # non-reference families: reference crop box + 20 mm
ANISO = 1.2                # slice axis = largest spacing when > 1.2 x the median spacing
REG_SUBDIR = "_registration"


def cache_root(root: Optional[os.PathLike] = None) -> Path:
    return Path(root) if root is not None else DEFAULT_CACHE_ROOT


def sha256_file(path: os.PathLike, bufsize: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ====================================================================================================================
# Geometry
# ====================================================================================================================
def reorient_zyx(arr_zyx: np.ndarray, affine: np.ndarray, aniso: float = ANISO,
                 slice_axis: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Exact reorientation of a ``[Z, H, W]`` array (NIfTI array transposed) to the closest RAS axes, slice axis last.

    Returns ``(array [Z', H', W'], affine', info)``; ``info`` = ``{'ornt': nibabel ornt, 'perm': output axis order,
    'slice_axis_orig': original NIfTI axis that became z}``. ``slice_axis`` (0/1/2 in the reoriented RAS frame) forces
    the slice axis (used to give the label exactly the reference family's permutation).
    """
    nio = _nib().orientations
    a = np.asarray(affine, np.float64)
    xyz = np.asarray(arr_zyx).transpose(2, 1, 0)
    ornt = nio.io_orientation(a)
    out_aff = a @ nio.inv_ornt_aff(ornt, xyz.shape)
    out = nio.apply_orientation(xyz, ornt)
    sp = spacing(out_aff)
    if slice_axis is None:
        s_ax = int(np.argmax(sp))
        if not (sp[s_ax] > aniso * float(np.median(sp))):
            s_ax = 2
    else:
        s_ax = int(slice_axis)
    order = [v for v in (0, 1, 2) if v != s_ax] + [s_ax]
    if s_ax != 2:
        out = out.transpose(order)
        out_aff = out_aff[:, order + [3]]
    inv = {int(o): i for i, (o, _) in enumerate(ornt)}
    info = {"ornt": ornt.tolist(), "perm": order, "slice_axis_rascan": s_ax, "slice_axis_orig": int(inv[s_ax])}
    return np.ascontiguousarray(out.transpose(2, 1, 0)), out_aff, info


def bbox_zyx(mask: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """(lo, hi) voxel bounds ``[z, y, x]`` (hi exclusive) of a boolean mask, or None when empty."""
    if not mask.any():
        return None
    lo, hi = [], []
    for ax in range(3):
        other = tuple(a for a in range(3) if a != ax)
        p = np.where(mask.any(axis=other))[0]
        lo.append(int(p[0]))
        hi.append(int(p[-1]) + 1)
    return np.array(lo), np.array(hi)


def _box_corners_xyz(lo_zyx: Sequence[int], hi_zyx: Sequence[int]) -> np.ndarray:
    z0, y0, x0 = lo_zyx
    z1, y1, x1 = (v - 1 for v in hi_zyx)
    return np.array([[x, y, z, 1.0] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]).T


def crop_arr(arr: np.ndarray, lo_zyx: Sequence[int], hi_zyx: Sequence[int]) -> np.ndarray:
    return np.ascontiguousarray(arr[lo_zyx[0]:hi_zyx[0], lo_zyx[1]:hi_zyx[1], lo_zyx[2]:hi_zyx[2]])


def crop_affine(affine: np.ndarray, lo_zyx: Sequence[int]) -> np.ndarray:
    return np.asarray(affine, np.float64) @ voxel_shift(lo_zyx[2], lo_zyx[1], lo_zyx[0])


def zscore_nonzero(img: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
    """Z-score over the non-zero voxels; zero voxels stay 0."""
    nz = img != 0
    if not nz.any():
        return np.zeros_like(img, np.float32), {"mean": 0.0, "std": 1.0, "n_nonzero": 0}
    v = img[nz].astype(np.float64)
    m, s = float(v.mean()), float(v.std())
    s = s if s > 1e-8 else 1.0
    return np.where(nz, (img - m) / s, 0.0).astype(np.float32), {"mean": m, "std": s, "n_nonzero": int(nz.sum())}


def to_working_spacing(img: np.ndarray, affine: np.ndarray, floor_mm: float = WORK_MIN_MM
                       ) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Per axis max(native, floor) with a Gaussian anti-alias filter + trilinear interpolation (no-op when >= floor)."""
    from scipy.ndimage import gaussian_filter

    sp = spacing(affine)
    new = np.maximum(sp, floor_mm)
    if np.allclose(new, sp, atol=1e-4):
        return img, np.asarray(affine, np.float64), False
    f = new / sp  # (x, y, z)
    sig_zyx = [float(math.sqrt(max(v * v - 1.0, 0.0)) / 2.355) for v in (f[2], f[1], f[0])]
    sm = gaussian_filter(img.astype(np.float32), sigma=sig_zyx, mode="nearest")
    g_aff, g_shape = make_grid(affine, img.shape, new)
    out = resample_to_grid(sm, affine, g_aff, g_shape, order=1)
    return out, g_aff, True


# ====================================================================================================================
# Inputs
# ====================================================================================================================
def _inventory(name: str) -> Dict[str, Dict[str, str]]:
    p = INVENTORY_DIR / f"{name}_cases.csv"
    if not p.exists():
        return {}
    with open(p, newline="") as fh:
        return {r["case_id"]: r for r in csv.DictReader(fh)}


def registration_path(root: Path, name: str, case_id: str) -> Path:
    return root / name / REG_SUBDIR / f"{case_id}.json"


def _read_native(rec: Mapping[str, Any], data_root: Path, families: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    """Native volumes (``[Z, H, W]`` float32 + NIfTI affine) of every family on disk; 4-D files read once."""
    out: Dict[str, Dict[str, Any]] = {}
    chans = rec.get("channel", {}) or {}
    shared: Dict[str, Dict[str, Any]] = {}
    for f in families:
        if f not in rec["files"]:
            continue
        p = data_root / rec["files"][f]
        if not p.exists():
            continue
        ch = chans.get(f)
        if ch is not None:
            if str(p) not in shared:
                shared[str(p)] = read_volume_4d(p)
            v = {"array": np.ascontiguousarray(shared[str(p)]["array"][int(ch)]), "affine": shared[str(p)]["affine"]}
        else:
            v = read_volume(p, None)
        out[f] = {"array": v["array"], "affine": v["affine"], "path": p, "channel": ch}
    return out


# ====================================================================================================================
# One case
# ====================================================================================================================
def build_case(name: str, rec: Mapping[str, Any], data_root: os.PathLike, root: Optional[os.PathLike] = None,
               force: bool = False, inventory: Optional[Mapping[str, Mapping[str, str]]] = None,
               split_of: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Build the cache entry of one case; returns its meta record (skips when meta.json exists unless ``force``)."""
    spec = get_spec(name)
    root = cache_root(root)
    data_root = Path(data_root)
    cid = rec["case_id"]
    cdir = root / name / cid
    meta_p = cdir / "meta.json"
    if meta_p.exists() and not force:
        m = json.loads(meta_p.read_text())
        if m.get("cache_version") == CACHE_VERSION and m.get("status") == "ok":
            return m
    t0 = time.time()
    ref = REF_FAMILY[name]
    fams = tuple(spec.families)
    nat = _read_native(rec, data_root, fams)
    if ref not in nat:
        raise FileNotFoundError(f"{cid}: reference family {ref} missing")
    lv = read_volume(data_root / rec["label"], None, dtype=np.float32)
    lab_native = np.rint(lv["array"]).astype(np.uint8)
    inputs = {}
    for f, v in nat.items():
        key = str(Path(rec["files"][f]))
        if key not in inputs:
            inputs[key] = sha256_file(v["path"])
    inputs[str(Path(rec["label"]))] = sha256_file(data_root / rec["label"])

    # ---- reference grid -------------------------------------------------------------------------------------------
    ref_arr, ref_aff, ref_info = reorient_zyx(nat[ref]["array"], nat[ref]["affine"])
    lab_r, lab_aff, _ = reorient_zyx(lab_native, lv["affine"], slice_axis=ref_info["slice_axis_rascan"])
    if lab_r.shape != ref_arr.shape or not np.allclose(lab_aff, ref_aff, atol=1e-3):
        raise ValueError(f"{cid}: label is not on the {ref} grid")
    same_grid = {}
    for f, v in nat.items():
        same_grid[f] = (v["array"].shape == nat[ref]["array"].shape and np.allclose(v["affine"], nat[ref]["affine"], atol=1e-3))
    brain = lab_r > 0
    on_ref = {}
    for f, v in nat.items():
        if not same_grid[f]:
            continue
        a, aff, _ = reorient_zyx(v["array"], v["affine"], slice_axis=ref_info["slice_axis_rascan"])
        on_ref[f] = a
        brain |= a != 0
    bb = bbox_zyx(brain)
    shp = np.array(ref_arr.shape)
    if bb is None:
        lo, hi = np.zeros(3, int), shp.copy()
    else:
        lo = np.maximum(bb[0] - CROP_MARGIN_VOX, 0)
        hi = np.minimum(bb[1] + CROP_MARGIN_VOX, shp)
    ref_crop_aff = crop_affine(ref_aff, lo)
    ref_crop_shape = tuple(int(v) for v in (hi - lo))
    lab_c = crop_arr(lab_r, lo, hi)
    n_native = np.bincount(lab_native.ravel(), minlength=max(spec.class_names) + 1)
    n_cache = np.bincount(lab_c.ravel(), minlength=max(spec.class_names) + 1)
    vv = float(abs(np.linalg.det(ref_aff[:3, :3]))) / 1000.0
    targets = {r: float(sum(int(n_cache[c]) for c in cls if c < n_cache.size)) * vv for r, cls in spec.regions.items()}

    # ---- registration (families on their own grid) --------------------------------------------------------------------
    world_rigid: Dict[str, Optional[np.ndarray]] = {}
    reg_rec: Dict[str, Any] = {}
    for f in nat:
        if same_grid[f]:
            continue
        rp = registration_path(root, name, cid)
        if not rp.exists():
            raise FileNotFoundError(f"{cid}: {f} is on its own grid and needs the registration file {rp} "
                                    f"(run the registration first)")
        r = json.loads(rp.read_text())["families"][f]
        reg_rec[f] = r
        world_rigid[f] = None if r.get("world_rigid") is None else np.asarray(r["world_rigid"], np.float64)

    # ---- write families ---------------------------------------------------------------------------------------------
    cdir.mkdir(parents=True, exist_ok=True)
    fam_meta: Dict[str, Any] = {}
    s2r: Dict[str, Any] = {}
    qc: Dict[str, Any] = {"issues": []}
    for f, v in nat.items():
        img_n, norm = zscore_nonzero(v["array"])
        if same_grid[f]:
            img_r = on_ref[f] if f in on_ref else reorient_zyx(img_n, v["affine"], slice_axis=ref_info["slice_axis_rascan"])[0]
            if f in on_ref:  # on_ref holds the raw reoriented array; normalise with the native statistics
                nz = img_r != 0
                img_r = np.where(nz, (img_r - norm["mean"]) / norm["std"], 0.0).astype(np.float32)
            img_c = crop_arr(img_r, lo, hi)
            aff_c, resampled, crop_lo = ref_crop_aff, False, lo
            ident = np.eye(4)
            s2r[f] = {"affine_only": ident.tolist(), "rigid": None, "world_rigid": None, "metric": None,
                      "selected": "identity", "same_grid_as_ref": True}
        else:
            img_r, aff_r, _ = reorient_zyx(img_n, v["affine"])
            nzb = bbox_zyx(img_r != 0)
            fshp = np.array(img_r.shape)
            if nzb is None:
                flo, fhi = np.zeros(3, int), fshp.copy()
            else:
                flo, fhi = np.maximum(nzb[0] - CROP_MARGIN_VOX, 0), np.minimum(nzb[1] + CROP_MARGIN_VOX, fshp)
            # reference crop box (+20 mm) in this family's voxels under the identity and the rigid map
            corners = ref_crop_aff @ _box_corners_xyz((0, 0, 0), ref_crop_shape)
            sp_f = spacing(aff_r)
            marg = np.ceil(FOV_MARGIN_MM / sp_f).astype(int)  # (x, y, z)
            ulo, uhi = None, None
            for M in [np.eye(4)] + ([world_rigid[f]] if world_rigid.get(f) is not None else []):
                # M maps family-world -> ref-world; a ref-world point p is family-world inv(M) p
                u = (np.linalg.inv(aff_r) @ np.linalg.inv(M) @ corners)[:3]
                a_lo, a_hi = np.floor(u.min(axis=1)).astype(int), np.ceil(u.max(axis=1)).astype(int) + 1
                ulo = a_lo if ulo is None else np.minimum(ulo, a_lo)
                uhi = a_hi if uhi is None else np.maximum(uhi, a_hi)
            fov_lo_zyx = (ulo - marg)[::-1]
            fov_hi_zyx = (uhi + marg)[::-1]
            clo, chi = np.maximum(flo, fov_lo_zyx), np.minimum(fhi, fov_hi_zyx)
            if np.any(chi <= clo):
                clo, chi = flo, fhi
                qc["issues"].append(f"{f}_no_fov_overlap")
            img_c0 = crop_arr(img_r, clo, chi)
            aff_c0 = crop_affine(aff_r, clo)
            img_c, aff_c, resampled = to_working_spacing(img_c0, aff_c0)
            crop_lo = clo
            aff_only = np.linalg.inv(ref_crop_aff) @ aff_c
            rigid = None if world_rigid.get(f) is None else np.linalg.inv(ref_crop_aff) @ world_rigid[f] @ aff_c
            r = reg_rec[f]
            s2r[f] = {"affine_only": aff_only.tolist(), "rigid": None if rigid is None else rigid.tolist(),
                      "world_rigid": None if world_rigid.get(f) is None else world_rigid[f].tolist(),
                      "metric": r.get("metric"), "selected": r.get("selected", "affine_only"),
                      "same_grid_as_ref": False}
        if not np.all(np.isfinite(img_c)):
            qc["issues"].append(f"{f}_nonfinite")
        nzf = float((img_c != 0).mean())
        sd = float(img_c[img_c != 0].std()) if nzf > 0 else 0.0
        if nzf == 0 or sd < 1e-3:
            qc["issues"].append(f"{f}_flat")
        save_npz_atomic(cdir / f"{f}.npz", {
            "image": img_c.astype(np.float16), "affine": aff_c, "spacing": spacing(aff_c),
            "z_mm": z_positions(aff_c, img_c.shape[0]), "orig_affine": np.asarray(v["affine"], np.float64),
            "orig_shape_zyx": np.array(v["array"].shape), "native_spacing": spacing(v["affine"]),
            "resampled": np.array(bool(resampled)), "norm": np.array([norm["mean"], norm["std"], norm["n_nonzero"]]),
            "crop_lo_zyx": np.asarray(crop_lo), "family": np.array(f), "is_ref": np.array(f == ref)})
        fam_meta[f] = {"shape": list(img_c.shape), "spacing": [round(float(s), 5) for s in spacing(aff_c)],
                       "native_spacing": [round(float(s), 5) for s in spacing(v["affine"])],
                       "resampled": bool(resampled), "nonzero_frac": round(nzf, 4), "same_grid_as_ref": same_grid[f],
                       "file": rec["files"][f], "channel": v["channel"]}
    save_npz_atomic(cdir / "label.npz", {
        "class_map": lab_c, "affine": ref_crop_aff, "spacing": spacing(ref_crop_aff),
        "z_mm": z_positions(ref_crop_aff, lab_c.shape[0]), "orig_affine": np.asarray(lv["affine"], np.float64),
        "orig_shape_zyx": np.array(lab_native.shape), "crop_lo_zyx": lo})

    # ---- QC ---------------------------------------------------------------------------------------------------------
    qc["label_preserved"] = bool(np.array_equal(n_native[1:], n_cache[1:]))  # foreground classes
    if not qc["label_preserved"]:
        qc["issues"].append("label_cropped")
    inv = (inventory or {}).get(cid)
    if inv is not None:
        ok = True
        for c in spec.class_names:
            if c == 0:
                continue
            k = f"n_vox_class{c}"
            if k in inv and inv[k] != "" and int(float(inv[k])) != int(n_cache[c] if c < n_cache.size else 0):
                ok = False
        qc["inventory_match"] = ok
        if not ok:
            qc["issues"].append("inventory_mismatch")
    else:
        qc["inventory_match"] = None
    if name == "isles2022":
        qc["adc_on_dwi_grid"] = bool(same_grid.get("adc", False))
        if not qc["adc_on_dwi_grid"]:
            qc["issues"].append("adc_not_on_dwi_grid")
        if "flair" in s2r:
            sel = s2r["flair"]["selected"]
            m = np.asarray(s2r["flair"]["rigid"] if (sel == "rigid" and s2r["flair"]["rigid"] is not None)
                           else s2r["flair"]["affine_only"])
            fshape = fam_meta["flair"]["shape"]
            dwi_c = crop_arr(on_ref["dwi"], lo, hi) != 0
            idx = np.argwhere(dwi_c)[::7]  # subsample (z, y, x)
            pts = np.c_[idx[:, ::-1], np.ones(len(idx))].T
            u = (np.linalg.inv(m) @ pts)[:3]
            inside = np.all((u > -0.5) & (u < np.array(fshape[::-1])[:, None] - 0.5), axis=0)
            qc["flair_fov_brain_frac"] = round(float(inside.mean()) if inside.size else 0.0, 4)
            idl = np.argwhere(lab_c > 0)
            if idl.size:
                ul = (np.linalg.inv(m) @ np.c_[idl[:, ::-1], np.ones(len(idl))].T)[:3]
                qc["flair_fov_label_frac"] = round(float(np.all((ul > -0.5) & (ul < np.array(fshape[::-1])[:, None] - 0.5),
                                                               axis=0).mean()), 4)
    qc["ok"] = not qc["issues"]
    meta = {"cache_version": CACHE_VERSION, "status": "ok", "dataset": name, "case_id": cid, "group_id": rec["group_id"],
            "split": (split_of or {}).get(cid), "ref_family": ref, "families": list(fams),
            "available": [f for f in fams if f in nat], "ref_shape": list(ref_crop_shape),
            "ref_spacing": [round(float(s), 5) for s in spacing(ref_crop_aff)],
            "crop_lo_zyx": lo.tolist(), "crop_hi_zyx": hi.tolist(), "ref_reorient": ref_info, "families_meta": fam_meta,
            "targets_ml": {k: round(v, 6) for k, v in targets.items()}, "label_counts": n_cache.tolist(),
            "inputs_sha256": inputs, "qc": qc, "seconds": round(time.time() - t0, 2),
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    (cdir / "src_to_ref.json").write_text(json.dumps(s2r, indent=1))
    tmp = cdir / "meta.tmp.json"
    tmp.write_text(json.dumps(meta, indent=1))
    os.replace(tmp, meta_p)
    return meta


def _build_star(args: Tuple) -> Dict[str, Any]:
    name, rec, data_root, root, force, inventory, split_of = args
    from ..common import worker_init_single_thread

    worker_init_single_thread()
    try:
        return build_case(name, rec, data_root, root, force, inventory, split_of)
    except Exception as e:  # noqa: BLE001 -- reported per case, never silent
        return {"status": "error", "case_id": rec["case_id"], "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc()[-2000:]}


def build_dataset_cache(name: str, manifest: Optional[os.PathLike] = None, root: Optional[os.PathLike] = None,
                        workers: int = 8, force: bool = False, only: Sequence[str] = (), shard: Tuple[int, int] = (0, 1),
                        log=print) -> List[Dict[str, Any]]:
    from multiprocessing import get_context

    mp = Path(manifest) if manifest is not None else SPLITS_DIR / f"{name}_v2.json"
    man = load_manifest(mp)
    data_root = Path(man["data_root"])
    cases = split_cases(man, None)
    if only:
        cases = [c for c in cases if c["case_id"] in set(only)]
    i, n = shard
    cases = cases[i::n]
    split_of = {cid: r for r, ids in man["splits"].items() for cid in ids}
    inv = _inventory(name)
    jobs = [(name, c, data_root, cache_root(root), force, inv, split_of) for c in cases]
    out: List[Dict[str, Any]] = []
    t0 = time.time()
    if workers <= 1:
        it = map(_build_star, jobs)
        for k, m in enumerate(it):
            out.append(m)
            if (k + 1) % 25 == 0:
                log(f"[cache] {name} {k + 1}/{len(jobs)} {time.time() - t0:.0f}s")
    else:
        with get_context("spawn").Pool(workers, maxtasksperchild=50) as pool:
            for k, m in enumerate(pool.imap_unordered(_build_star, jobs, chunksize=1)):
                out.append(m)
                if m.get("status") != "ok":
                    log(f"[cache] ERROR {m.get('case_id')}: {m.get('error')}")
                if (k + 1) % 25 == 0:
                    log(f"[cache] {name} {k + 1}/{len(jobs)} {time.time() - t0:.0f}s")
    return out


# ====================================================================================================================
# Index + manifest
# ====================================================================================================================
def _dir_size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def finalize(name: str, manifest: Optional[os.PathLike] = None, root: Optional[os.PathLike] = None) -> Dict[str, Any]:
    """Write ``index.csv``, ``cases_qc.csv`` and ``manifest.json`` from the per-case meta files."""
    mp = Path(manifest) if manifest is not None else SPLITS_DIR / f"{name}_v2.json"
    man = load_manifest(mp)
    root = cache_root(root)
    droot = root / name
    rows, qrows, missing, metas = [], [], [], []
    for c in man["cases"]:
        p = droot / c["case_id"] / "meta.json"
        if not p.exists():
            missing.append(c["case_id"])
            continue
        m = json.loads(p.read_text())
        metas.append(m)
        for f, fm in m["families_meta"].items():
            rows.append({"case_id": m["case_id"], "group_id": m["group_id"], "split": m["split"], "family": f,
                         "is_ref": f == m["ref_family"], "Z": fm["shape"][0], "H": fm["shape"][1], "W": fm["shape"][2],
                         "sx": fm["spacing"][0], "sy": fm["spacing"][1], "sz": fm["spacing"][2],
                         "resampled": fm["resampled"], "path": f"{m['case_id']}/{f}.npz",
                         "input": fm["file"], "input_sha256": m["inputs_sha256"].get(fm["file"], "")})
        rows.append({"case_id": m["case_id"], "group_id": m["group_id"], "split": m["split"], "family": "label",
                     "is_ref": True, "Z": m["ref_shape"][0], "H": m["ref_shape"][1], "W": m["ref_shape"][2],
                     "sx": m["ref_spacing"][0], "sy": m["ref_spacing"][1], "sz": m["ref_spacing"][2], "resampled": False,
                     "path": f"{m['case_id']}/label.npz", "input": c["label"],
                     "input_sha256": m["inputs_sha256"].get(c["label"], "")})
        q = m["qc"]
        qrows.append({"case_id": m["case_id"], "split": m["split"], "ok": q["ok"], "label_preserved": q["label_preserved"],
                      "inventory_match": q.get("inventory_match"), "issues": ";".join(q["issues"]),
                      "flair_fov_brain_frac": q.get("flair_fov_brain_frac", ""),
                      "flair_fov_label_frac": q.get("flair_fov_label_frac", ""), "seconds": m["seconds"]})
    for fn, rr in (("index.csv", rows), ("cases_qc.csv", qrows)):
        if rr:
            with open(droot / fn, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rr[0]))
                w.writeheader()
                w.writerows(rr)
    code = Path(__file__)
    agg = hashlib.sha256()
    for r in rows:
        agg.update(f"{r['input']}:{r['input_sha256']}\n".encode())
    sizes = _dir_size(droot) if droot.exists() else 0
    rec = {"dataset": name, "cache_version": CACHE_VERSION, "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
           "ref_family": REF_FAMILY[name], "split_manifest": {"path": str(mp), "sha256": sha256_file(mp)},
           "data_root": man["data_root"],
           "code_sha256": {code.name: sha256_file(code),
                           "registration.py": sha256_file(code.with_name("registration.py"))
                           if code.with_name("registration.py").exists() else None},
           "rules": {"reorientation": "closest RAS, slice axis (spacing > 1.2 x median) last; no interpolation",
                     "working_spacing": f"reference + label native; others max(native, {WORK_MIN_MM} mm) per axis",
                     "crop": f"non-zero brain box + {CROP_MARGIN_VOX} voxels, contains the label; other grids "
                             f"intersected with the reference box + {FOV_MARGIN_MM:g} mm",
                     "intensity": "z-score over non-zero voxels, background 0; float16"},
           "counts": {"cases_in_manifest": len(man["cases"]), "cached": len(metas), "missing": len(missing),
                      "qc_ok": sum(1 for q in qrows if q["ok"]), "label_preserved": sum(1 for q in qrows if q["label_preserved"]),
                      "inventory_match": sum(1 for q in qrows if q["inventory_match"] is True)},
           "issues": sorted({i for q in qrows for i in q["issues"].split(";") if i}),
           "n_issue_cases": sum(1 for q in qrows if not q["ok"]),
           "inputs_digest_sha256": agg.hexdigest(),
           "index_sha256": sha256_file(droot / "index.csv") if (droot / "index.csv").exists() else None,
           "size_bytes": sizes, "size_gb": round(sizes / 1e9, 2), "missing_cases": missing[:50]}
    (droot / "manifest.json").write_text(json.dumps(rec, indent=1))
    return rec
