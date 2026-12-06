"""Build the per-case, per-sequence ``.npz`` caches of the two-series cohorts.

    python -m anvs.data.cache --cohort <id> [--workers 24] [--force] [--only <case>,<case>]
                                             # any cohort with <PROC_ROOT>/<dir>/manifest.csv

Pipeline per volume (identical for every sequence and cohort):
 1. reorient to the closest canonical RAS axes (nibabel); for non-axial acquisitions the slice axis (largest spacing)
    is moved to the last voxel axis so that arrays are always ``[Z, H, W]`` with Z = acquisition slice axis;
 2. in-plane resample to 0.7 mm (bilinear image, nearest mask); slice count and z spacing are kept unchanged;
 3. Otsu head mask -> in-plane head bounding box + 10 mm margin (always enlarged to contain the label);
 4. per-volume robust z-score: clip to the 1st-99th percentile inside the (hole-filled) head mask, subtract the
    mean and divide by the SD of the clipped head voxels;
 5. save an uncompressed npz (float16 image, uint8 mask, uint8 head mask, RAS affine of the cached grid, spacing,
    z_mm, original shape/affine/spacing, seq, QC json).

Label hygiene: masks flagged ``seg_offtarget_component`` by the converter keep only the target component(s), i.e. the
component whose group (components within 30 mm) matches ``tumour_volume_ml_target`` / ``laterality_target`` of the
harmonised manifest (hygiene ``target_component``; flagged in index.csv).
Slice axis (public cohorts): the acquisition slice axis is the harmonised manifest's ``slice_axis`` (NIfTI axis with the
largest spacing, anisotropy > 1.2x) whenever it is >= 0; otherwise the rule in ``reorient_ras``.
Per-case skip-if-exists; ``--force`` rebuilds. Work runs in a spawn pool (<= 24 single-threaded workers).
"""
from __future__ import annotations

from .common import single_thread_env

single_thread_env()  # before numpy/scipy import: workers inherit the env

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple  # noqa: E402

import numpy as np  # noqa: E402

from .common import (CACHE_ROOT, CROP_MARGIN_MM, INPLANE_MM, PROC_ROOT,  # noqa: E402
                     PUBLIC_COHORTS, SEQ_FAMILIES, cohort_id, load_npz, log_event, save_npz_atomic, seq_path,
                     spacing_from_affine, worker_init_single_thread, write_json_atomic, z_positions)

CACHE_VERSION = 4  # v2: masks bilinear + 0.5; v3: convex-hull head mask; v4: manifest slice_axis forced,
#                    target-component hygiene
#: in-plane mask resampling: bilinear followed by a 0.5 threshold (closer to the native volume than nearest-neighbour).
MASK_INTERP = "linear"
INDEX_COLS = ["cohort", "case_id", "patient_id", "timepoint_index", "seq_file", "seq", "seq_detail", "has_mask",
              "Z", "H", "W", "sx", "sy", "sz", "mask_vol_ml", "mask_vol_ml_orig", "n_components", "laterality",
              "lat_text", "site", "slice_thickness", "flags", "path", "status", "error", "hygiene"]
OFFTARGET_DIST_MM = 30.0  # converter rule: components with centroid > 30 mm from the target are off-target


# ====================================================================================================================
# Geometry
# ====================================================================================================================
def reorient_ras(arrays: Sequence[Optional[np.ndarray]], affine: np.ndarray, slice_axis: Optional[int] = None
                 ) -> Tuple[List[Optional[np.ndarray]], np.ndarray, int]:
    """Reorient nibabel-ordered (i, j, k) arrays to the closest canonical RAS axes; move the slice axis last.

    ``slice_axis`` (original NIfTI voxel axis 0/1/2, e.g. the harmonised manifest's ``slice_axis``) forces which
    acquisition axis becomes Z; None/-1 = clearly-largest spacing (> 1.25x the median), else the canonical S axis.
    The permutation is applied to the arrays and to the affine columns together, so the affine stays exact and
    ``z_mm`` (computed from the in-plane axes' normal) runs along the true slice normal.
    Returns (arrays in (x, y, z) order, affine of those arrays, original voxel axis that became z).
    """
    import nibabel.orientations as nio

    affine = np.asarray(affine, dtype=np.float64)
    shape = next(a.shape for a in arrays if a is not None)[:3]
    ornt = nio.io_orientation(affine)
    out_aff = affine @ nio.inv_ornt_aff(ornt, shape)
    out = [None if a is None else np.asarray(nio.apply_orientation(a, ornt)) for a in arrays]
    # slice axis: clearly-largest spacing; otherwise (near-isotropic 3D) keep the canonical S axis.
    sp = spacing_from_affine(out_aff)
    if slice_axis is not None and int(slice_axis) in (0, 1, 2):
        s_ax = int(ornt[int(slice_axis)][0])  # the output (canonical) axis the forced input axis maps to
    else:
        s_ax = int(np.argmax(sp))
        if not (sp[s_ax] > 1.25 * np.median(sp)):
            s_ax = 2
    # nibabel: ornt[input_axis] = (output_axis, flip) -> invert to find the input axis that became s_ax
    inv = {int(o): i for i, (o, _) in enumerate(ornt)}
    orig_axis = inv[s_ax]
    if s_ax != 2:
        order = [a for a in (0, 1, 2) if a != s_ax] + [s_ax]
        out = [None if a is None else np.ascontiguousarray(a.transpose(order)) for a in out]
        out_aff = out_aff[:, order + [3]]
    return out, out_aff, orig_axis


def _inplane_coords(n_old: int, sp_old: float, target: float) -> Tuple[int, np.ndarray, float]:
    """New sample count, old-index coordinate of each new sample, and the scale r = target / sp_old."""
    r = target / sp_old
    n_new = max(1, int(round(n_old / r)))
    x_old = (np.arange(n_new, dtype=np.float64) + 0.5) * r - 0.5
    return n_new, x_old, r


def _interp_axis(arr: np.ndarray, axis: int, x: np.ndarray, order: int) -> np.ndarray:
    n = arr.shape[axis]
    if order == 0:
        idx = np.clip(np.floor(x + 0.5).astype(np.int64), 0, n - 1)
        return np.take(arr, idx, axis=axis)
    xc = np.clip(x, 0.0, n - 1.0)
    i0 = np.floor(xc).astype(np.int64)
    i1 = np.minimum(i0 + 1, n - 1)
    w = (xc - i0).astype(np.float32)
    shp = [1] * arr.ndim
    shp[axis] = -1
    w = w.reshape(shp)
    return np.take(arr, i0, axis=axis) * (1.0 - w) + np.take(arr, i1, axis=axis) * w


def inplane_resample(xyz: np.ndarray, affine: np.ndarray, order: int, target: float = INPLANE_MM
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """Resample axes 0 and 1 of an (x, y, z) array to ``target`` mm. Field of view edges are preserved."""
    sp = spacing_from_affine(affine)
    out = xyz.astype(np.float32) if order == 1 else xyz
    new_aff = np.array(affine, dtype=np.float64)
    for ax in (0, 1):
        n_new, x_old, r = _inplane_coords(xyz.shape[ax], float(sp[ax]), target)
        out = _interp_axis(out, ax, x_old, order)
        new_aff[:3, 3] = new_aff[:3, 3] + affine[:3, ax] * (0.5 * r - 0.5)
        new_aff[:3, ax] = affine[:3, ax] * r
    return out, new_aff


# ====================================================================================================================
# Head mask, crop, normalisation
# ====================================================================================================================
def head_mask_otsu(img: np.ndarray) -> Tuple[np.ndarray, float]:
    """Otsu foreground -> opening -> largest 3D component -> per-slice convex hull. ``img`` is (x, y, z)."""
    from scipy import ndimage as ndi
    from skimage.filters import threshold_otsu

    sample = img[::2, ::2, :].ravel()
    thr = float(threshold_otsu(sample)) if sample.max() > sample.min() else float(sample.min())
    fg = img > thr
    fg = ndi.binary_opening(fg, structure=np.ones((3, 3, 1), bool))
    lab, n = ndi.label(fg)
    if n > 1:
        sizes = ndi.sum_labels(fg, lab, index=np.arange(1, n + 1))
        fg = lab == (int(np.argmax(sizes)) + 1)
    elif n == 0:
        fg = img > thr
    # per-slice convex hull: dark CSF / bone / air cavities connected to the outside are part of the head
    from skimage.morphology import convex_hull_image

    for k in range(fg.shape[2]):
        if fg[:, :, k].sum() >= 3:
            fg[:, :, k] = convex_hull_image(fg[:, :, k])
    return fg, thr


def crop_box(head: np.ndarray, mask: Optional[np.ndarray], margin_px: int) -> Tuple[Tuple[int, int, int, int], bool]:
    """In-plane bounding box (x0, x1, y0, y1) of the head (+margin), enlarged to contain the label."""
    X, Y = head.shape[:2]
    proj = head.any(axis=2)
    if proj.any():
        xs, ys = np.where(proj.any(axis=1))[0], np.where(proj.any(axis=0))[0]
        x0, x1, y0, y1 = xs[0] - margin_px, xs[-1] + 1 + margin_px, ys[0] - margin_px, ys[-1] + 1 + margin_px
    else:
        x0, x1, y0, y1 = 0, X, 0, Y
    enlarged = False
    if mask is not None and mask.any():
        mp = mask.any(axis=2)
        mx, my = np.where(mp.any(axis=1))[0], np.where(mp.any(axis=0))[0]
        nx0, nx1 = min(x0, mx[0] - 2), max(x1, mx[-1] + 3)
        ny0, ny1 = min(y0, my[0] - 2), max(y1, my[-1] + 3)
        enlarged = (nx0, nx1, ny0, ny1) != (x0, x1, y0, y1)
        x0, x1, y0, y1 = nx0, nx1, ny0, ny1
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(X, int(x1)), min(Y, int(y1))
    return (x0, x1, y0, y1), enlarged


def robust_zscore(img: np.ndarray, head: np.ndarray, lo: float = 1.0, hi: float = 99.0
                  ) -> Tuple[np.ndarray, Dict[str, float]]:
    vals = img[head] if head.any() else img.ravel()
    p_lo, p_hi = (float(v) for v in np.percentile(vals, [lo, hi]))
    if p_hi <= p_lo:
        p_hi = p_lo + 1.0
    c = np.clip(img, p_lo, p_hi)
    cv = np.clip(vals, p_lo, p_hi)
    mu, sd = float(cv.mean()), float(cv.std())
    sd = sd if sd > 1e-6 else 1.0
    return (c - mu) / sd, {"p1": p_lo, "p99": p_hi, "mean": mu, "std": sd}


def n_components(mask: np.ndarray) -> Tuple[int, float]:
    """26-connected component count and fraction of voxels in the largest component."""
    from scipy import ndimage as ndi

    if not mask.any():
        return 0, 0.0
    lab, n = ndi.label(mask, structure=np.ones((3, 3, 3), bool))
    sizes = ndi.sum_labels(mask, lab, index=np.arange(1, n + 1))
    return int(n), float(sizes.max() / sizes.sum())


def keep_target_component(mask: np.ndarray, affine: np.ndarray, target_ml: float, laterality: str = "",
                          midline_x: Optional[float] = None, dist_mm: float = OFFTARGET_DIST_MM,
                          tol: float = 0.02) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Keep the target of a multi-component mask (off-target hygiene) on its own (i, j, k) grid.

    Every component is tried as anchor; its group = all components whose world centroid lies within ``dist_mm`` of the
    anchor's (the converter's off-target rule). The group whose volume is closest to ``target_ml`` (the manifest's
    ``tumour_volume_ml_target``) is kept; its relative volume error must be <= ``tol``. When ``midline_x`` (RAS x of the
    head midline) and ``laterality`` are given, the kept group's side must match (RAS +x = patient right).
    Returns (mask, info) and raises ValueError if no group matches.
    """
    from scipy import ndimage as ndi

    m = np.asarray(mask) > 0
    lab, n = ndi.label(m, structure=np.ones((3, 3, 3), bool))
    vox_ml = float(np.prod(spacing_from_affine(affine))) / 1000.0
    if n == 0:
        raise ValueError("empty mask")
    idx = np.arange(1, n + 1)
    vol = ndi.sum_labels(m, lab, index=idx) * vox_ml
    cen_ijk = np.array(ndi.center_of_mass(m, lab, idx), dtype=np.float64).reshape(n, 3)
    cen = (np.asarray(affine, np.float64) @ np.c_[cen_ijk, np.ones(n)].T)[:3].T
    best = None
    for a in range(n):
        grp = np.where(np.linalg.norm(cen - cen[a], axis=1) <= dist_mm)[0]
        gv = float(vol[grp].sum())
        err = abs(gv - target_ml) / max(target_ml, 1e-9)
        if best is None or err < best[0] - 1e-12 or (abs(err - best[0]) <= 1e-12 and gv > best[2]):
            best = (err, grp, gv)
    err, grp, gv = best
    gx = float((cen[grp, 0] * vol[grp]).sum() / vol[grp].sum())
    side = "" if midline_x is None else ("R" if gx > float(midline_x) else "L")
    info = {"n_components": int(n), "kept_components": int(len(grp)), "kept_ml": gv, "target_ml": float(target_ml),
            "removed_ml": float(vol.sum() - gv), "rel_err": float(err), "side": side,
            "laterality_target": laterality or ""}
    if err > tol:
        raise ValueError(f"no component group matches the target volume: {info}")
    if side and laterality in ("L", "R") and side != laterality:
        raise ValueError(f"kept component is on the wrong side: {info}")
    out = np.isin(lab, grp + 1).astype(np.asarray(mask).dtype)
    return out, info


def apply_hygiene(lab: np.ndarray, affine: np.ndarray, hygiene: str, params: Optional[Mapping[str, Any]] = None
                  ) -> Tuple[np.ndarray, Dict[str, Any]]:
    """The label hygiene of the cache (and of ``load_original_mask``) on an original-grid (i, j, k) mask."""
    if hygiene == "largest_component":
        return keep_largest_component(lab), {}
    if hygiene == "target_component":
        p = dict(params or {})
        return keep_target_component(lab, affine, float(p["target_ml"]), str(p.get("laterality") or ""),
                                     p.get("midline_x"))
    if hygiene:
        raise ValueError(f"unknown hygiene {hygiene!r}")
    return lab, {}


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    from scipy import ndimage as ndi

    lab, n = ndi.label(mask, structure=np.ones((3, 3, 3), bool))
    if n <= 1:
        return mask
    sizes = ndi.sum_labels(mask, lab, index=np.arange(1, n + 1))
    return (lab == (int(np.argmax(sizes)) + 1)).astype(mask.dtype)


# ====================================================================================================================
# One volume
# ====================================================================================================================
def process_volume(image_path: str, mask_path: Optional[str], seq: str, hygiene: str = "",
                   target: float = INPLANE_MM, margin_mm: float = CROP_MARGIN_MM,
                   mask_interp: str = MASK_INTERP, slice_axis: Optional[int] = None,
                   hygiene_params: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Run the full cache pipeline on one NIfTI image (+ optional label). Returns the npz member dict.

    ``mask_interp``: ``linear`` (bilinear interpolation of the binary mask, thresholded at 0.5 -- the nnU-Net
    segmentation-resampling rule; default) or ``nearest``. ``slice_axis``: original NIfTI axis of the acquisition
    slices (forced onto Z; None = automatic). ``hygiene``: '' | 'largest_component' | 'target_component' (with
    ``hygiene_params`` {target_ml, laterality, midline_x}).
    """
    import nibabel as nib

    img_nii = nib.load(image_path)
    orig_affine = np.asarray(img_nii.affine, dtype=np.float64)
    data = np.asarray(img_nii.dataobj, dtype=np.float32)
    if data.ndim == 4:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"expected a 3D image, got shape {data.shape}")
    orig_shape = np.array(data.shape, dtype=np.int64)
    lab = None
    if mask_path:
        lab_nii = nib.load(mask_path)
        lab = (np.asarray(lab_nii.dataobj) > 0.5).astype(np.uint8)
        if lab.ndim == 4:
            lab = lab[..., 0]
        if tuple(lab.shape) != tuple(data.shape):
            raise ValueError(f"label shape {lab.shape} != image shape {data.shape}")
        if np.abs(np.asarray(lab_nii.affine) - orig_affine).max() > 1e-3:
            raise ValueError("label affine differs from image affine")
    qc: Dict[str, Any] = {"cache_version": CACHE_VERSION, "hygiene": hygiene or "", "mask_interp": mask_interp}
    orig_sp = spacing_from_affine(orig_affine)
    if lab is not None:
        nc0, frac0 = n_components(lab)
        qc.update(mask_vol_ml_orig=float(lab.sum() * np.prod(orig_sp) / 1000.0), n_components_orig=nc0)
        if hygiene:
            lab, hinfo = apply_hygiene(lab, orig_affine, hygiene, hygiene_params)
            qc["mask_vol_ml_after_hygiene_orig"] = float(lab.sum() * np.prod(orig_sp) / 1000.0)
            if hinfo:
                qc["hygiene_info"] = hinfo

    (xyz, lab_xyz), aff_ras, slice_axis_orig = reorient_ras([data, lab], orig_affine, slice_axis)
    img_r, aff_c = inplane_resample(xyz, aff_ras, order=1, target=target)
    lab_r = None
    if lab_xyz is not None:
        if mask_interp == "nearest":
            lab_r, aff_m = inplane_resample(lab_xyz, aff_ras, order=0, target=target)
        else:
            lab_f, aff_m = inplane_resample(lab_xyz.astype(np.float32), aff_ras, order=1, target=target)
            lab_r = (lab_f > 0.5).astype(np.uint8)
        assert np.allclose(aff_m, aff_c)
    head, otsu = head_mask_otsu(img_r)
    margin_px = int(math.ceil(margin_mm / target))
    (x0, x1, y0, y1), enlarged = crop_box(head, lab_r, margin_px)
    img_r = img_r[x0:x1, y0:y1]
    head = head[x0:x1, y0:y1]
    if lab_r is not None:
        lab_r = lab_r[x0:x1, y0:y1]
    aff_c = aff_c.copy()
    aff_c[:3, 3] = aff_c[:3, 3] + aff_c[:3, 0] * x0 + aff_c[:3, 1] * y0
    norm_img, norm = robust_zscore(img_r, head)
    sp = spacing_from_affine(aff_c)
    Zn = img_r.shape[2]
    out: Dict[str, Any] = {
        "image": np.ascontiguousarray(norm_img.transpose(2, 1, 0)).astype(np.float16),
        "head": np.ascontiguousarray(head.transpose(2, 1, 0)).astype(np.uint8),
        "affine": aff_c, "spacing": sp, "z_mm": z_positions(aff_c, Zn),
        "orig_shape": orig_shape, "orig_affine": orig_affine, "orig_spacing": orig_sp,
        "crop_xy": np.array([x0, x1, y0, y1], dtype=np.int64), "seq": np.array(seq),
        "norm": np.array([norm["p1"], norm["p99"], norm["mean"], norm["std"], otsu], dtype=np.float64),
    }
    qc.update(slice_axis_orig=slice_axis_orig, slice_axis_forced=slice_axis is not None and int(slice_axis) >= 0,
              otsu=otsu, head_frac=float(head.mean()), crop_enlarged_for_label=enlarged,
              shape_zyx=list(out["image"].shape), spacing_xyz=[float(s) for s in sp])
    if lab_r is not None:
        m = np.ascontiguousarray(lab_r.transpose(2, 1, 0)).astype(np.uint8)
        out["mask"] = m
        nc, frac = n_components(m)
        qc.update(mask_vol_ml=float(m.sum() * np.prod(sp) / 1000.0), n_components=nc, largest_frac=frac,
                  mask_slices=int(m.any(axis=(1, 2)).sum()), mask_in_head=float((m & out["head"]).sum() / max(1, m.sum())))
    out["qc"] = np.array(json.dumps(qc))
    return out


def resample_cached_mask_to_original(c: Dict[str, Any]) -> np.ndarray:
    """Nearest-neighbour map of the cached mask back onto the original NIfTI voxel grid (i, j, k order)."""
    shape = tuple(int(s) for s in c["orig_shape"])
    ii, jj, kk = np.meshgrid(*[np.arange(s, dtype=np.float64) for s in shape], indexing="ij")
    vox = np.stack([ii.ravel(), jj.ravel(), kk.ravel(), np.ones(ii.size)])
    m = np.linalg.inv(c["affine"]) @ c["orig_affine"] @ vox
    x, y, z = (np.floor(m[i] + 0.5).astype(np.int64) for i in range(3))
    Z, H, W = c["mask"].shape
    ok = (x >= 0) & (x < W) & (y >= 0) & (y < H) & (z >= 0) & (z < Z)
    out = np.zeros(ii.size, np.uint8)
    out[ok] = c["mask"][z[ok], y[ok], x[ok]]
    return out.reshape(shape)


# ====================================================================================================================
# Jobs
# ====================================================================================================================
#: sequences cached for public cohorts by default (the T1/T2 families; DWI/ADC/SWI/FLAIR/ASL/other are skipped)
PUBLIC_DEFAULT_SEQS = tuple(dict.fromkeys(s for fam in SEQ_FAMILIES.values() for s in fam))


_HARMONISED: Dict[str, Any] = {}


def _harmonised_by_path() -> Dict[str, Dict[str, str]]:
    """image_path -> harmonised manifest row (``manifest_public.csv``: slice_axis, tumour_volume_ml_target, ...)."""
    if "rows" not in _HARMONISED:
        import pandas as pd

        p = PROC_ROOT / "manifest_public.csv"
        _HARMONISED["rows"] = ({} if not p.exists() else
                               {r["image_path"]: r for r in pd.read_csv(p, dtype=str, keep_default_na=False)
                                .to_dict("records")})
    return _HARMONISED["rows"]


def _int_or_none(v: Any) -> Optional[int]:
    try:
        i = int(float(v))
    except (TypeError, ValueError):
        return None
    return i if i >= 0 else None


def _public_jobs(cohort: str, sequences: Sequence[str] = PUBLIC_DEFAULT_SEQS) -> List[Dict[str, Any]]:
    import pandas as pd

    cid = cohort_id(cohort)
    man_path = PROC_ROOT / PUBLIC_COHORTS[cid] / "manifest.csv"
    if not man_path.exists():
        raise FileNotFoundError(f"manifest not found: {man_path} (public conversion not finished?)")
    man = pd.read_csv(man_path, dtype=str, keep_default_na=False)
    harm = _harmonised_by_path()
    jobs: List[Dict[str, Any]] = []
    seen: Dict[Tuple[str, str], int] = {}
    for r in man.to_dict("records"):
        if not r.get("image_path") or not os.path.exists(r["image_path"]):
            continue
        case = f"{r['patient_id']}_tp{r['timepoint_index']}"
        seq = r.get("sequence") or "other"
        if sequences and seq not in sequences:
            continue
        n = seen.get((case, seq), 0)
        seen[(case, seq)] = n + 1
        seq_file = seq if n == 0 else f"{seq}_{n + 1}"
        mp = r.get("mask_path") or ""
        h = harm.get(r["image_path"], {})
        hygiene, hparams, flags = "", None, r.get("flags", "")
        if mp and "seg_offtarget_component" in str(r.get("flags", "")):
            hygiene = "target_component"
            hparams = {"target_ml": float(h.get("tumour_volume_ml_target") or r.get("tumour_volume_ml_vs")),
                       "laterality": h.get("laterality_target") or r.get("laterality_vs", ""),
                       "midline_x": float(r["head_midline_x_ras"]) if r.get("head_midline_x_ras") else None}
            flags = ";".join(f for f in (flags, "hygiene_target_component") if f)
        jobs.append(dict(
            cohort=cid, case_id=case, patient_id=r["patient_id"], timepoint_index=r["timepoint_index"],
            seq_file=seq_file, seq=seq, seq_detail=r.get("series_description", "") or seq,
            image_path=r["image_path"], mask_path=mp if (mp and os.path.exists(mp)) else "",
            hygiene=hygiene, hygiene_params=hparams,
            laterality=(h.get("laterality_target") or r.get("laterality", "")) if hygiene else r.get("laterality", ""),
            lat_text="", site=r.get("site", ""), slice_thickness=_thickness(r), flags=flags,
            slice_axis=_int_or_none(h.get("slice_axis"))))
    return jobs


def _thickness(r: Dict[str, str]) -> Optional[float]:
    for k in ("slice_thickness", "tsv_slice_thickness"):
        try:
            v = float(r.get(k, "") or "nan")
        except ValueError:
            continue
        if np.isfinite(v) and v > 0:
            return v
    return None


def build_jobs(cohort: str) -> List[Dict[str, Any]]:
    return _public_jobs(cohort)


def _index_row(job: Dict[str, Any], c: Optional[Dict[str, Any]], status: str, err: str = "") -> Dict[str, Any]:
    row = {k: job.get(k, "") for k in ("cohort", "case_id", "patient_id", "timepoint_index", "seq_file", "seq",
                                         "seq_detail", "laterality", "lat_text", "site", "slice_thickness", "flags",
                                         "hygiene")}
    row.update(path=str(seq_path(job["cohort"], job["case_id"], job["seq_file"])), status=status, error=err,
               has_mask=False)
    if c is not None:
        qc = json.loads(c["qc"])
        Z, H, W = qc["shape_zyx"]
        sx, sy, sz = qc["spacing_xyz"]
        row.update(Z=Z, H=H, W=W, sx=sx, sy=sy, sz=sz, has_mask="mask_vol_ml" in qc,
                   mask_vol_ml=qc.get("mask_vol_ml"), mask_vol_ml_orig=qc.get("mask_vol_ml_orig"),
                   n_components=qc.get("n_components"))
    return row


def _run_job(job: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    out = seq_path(job["cohort"], job["case_id"], job["seq_file"])
    try:
        if out.exists() and not force:
            return _index_row(job, load_npz(out, keys=["qc"]), "cached")
        t0 = time.time()
        c = process_volume(job["image_path"], job["mask_path"] or None, job["seq"], job["hygiene"],
                           slice_axis=job.get("slice_axis"), hygiene_params=job.get("hygiene_params"))
        c["case_id"] = np.array(job["case_id"])
        c["cohort"] = np.array(job["cohort"])
        c["seq_detail"] = np.array(job["seq_detail"])
        save_npz_atomic(out, c)
        row = _index_row(job, {"qc": str(c["qc"])}, "built")
        row["seconds"] = round(time.time() - t0, 2)
        return row
    except Exception as e:  # keep going; error is recorded in the index
        return _index_row(job, None, "error", f"{type(e).__name__}: {e} | {traceback.format_exc(limit=2)[-300:]}")


def _run_job_star(args: Tuple[Dict[str, Any], bool]) -> Dict[str, Any]:
    return _run_job(*args)


def build_cache(cohort: str, workers: int = 24, force: bool = False, only: Sequence[str] = ()) -> List[Dict[str, Any]]:
    import pandas as pd

    cid = cohort_id(cohort)
    jobs = build_jobs(cid)
    if only:
        sel = set(only)
        jobs = [j for j in jobs if j["case_id"] in sel]
    workers = max(1, min(int(workers), 24))
    t0 = time.time()
    rows: List[Dict[str, Any]] = []
    if workers == 1:
        rows = [_run_job(j, force) for j in jobs]
    else:
        with get_context("spawn").Pool(workers, initializer=worker_init_single_thread) as pool:
            for i, r in enumerate(pool.imap_unordered(_run_job_star, [(j, force) for j in jobs], chunksize=2)):
                rows.append(r)
                if (i + 1) % 200 == 0:
                    print(f"[cache:{cid}] {i + 1}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    for c in INDEX_COLS:
        if c not in df.columns:
            df[c] = None
    df = df[INDEX_COLS + [c for c in df.columns if c not in INDEX_COLS]].sort_values(["case_id", "seq_file"])
    root = CACHE_ROOT / cid
    root.mkdir(parents=True, exist_ok=True)
    if only and (root / "index.csv").exists():  # merge partial rebuild into the existing index
        old = pd.read_csv(root / "index.csv", dtype=str, keep_default_na=False)
        keep = ~(old.case_id + "/" + old.seq_file).isin(df.case_id + "/" + df.seq_file)
        df = pd.concat([old[keep], df.astype(object).fillna("").astype(str)],
                       ignore_index=True).sort_values(["case_id", "seq_file"])
    tmp = root / "index.csv.tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, root / "index.csv")
    n_err = int((df.status == "error").sum())
    summary = {"cohort": cid, "n_volumes": int(len(df)), "n_cases": int(df.case_id.nunique()),
               "n_built": int((df.status == "built").sum()), "n_cached": int((df.status == "cached").sum()),
               "n_errors": n_err, "seconds": round(time.time() - t0, 1), "cache_version": CACHE_VERSION,
               "inplane_mm": INPLANE_MM, "crop_margin_mm": CROP_MARGIN_MM}
    if only:  # partial rebuild: the index is merged; record what this run touched (older entries keep their version)
        prev = {}
        try:
            prev = json.loads((root / "cache_summary.json").read_text())
        except (OSError, ValueError):
            pass
        summary.update(cache_version=f"mixed (rebuilt entries v{CACHE_VERSION})",
                       last_partial_rebuild={"ts": __import__("anvs.data.common", fromlist=["utc_now"]).utc_now(),
                                             "cases": sorted(set(only)), "n_volumes_built": sum(
                                                 r["status"] == "built" for r in rows)},
                       partial_rebuilds=(prev.get("partial_rebuilds") or []) + [sorted(set(only))])
    write_json_atomic(root / "cache_summary.json", summary)
    print(json.dumps(summary), flush=True)
    if n_err:
        print(df[df.status == "error"][["case_id", "seq_file", "error"]].head(20).to_string(), flush=True)
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", required=True, help="cohort id or proc dir name (anvs.data.common.PUBLIC_COHORTS)")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--force", action="store_true", help="rebuild even if the npz exists")
    ap.add_argument("--only", default="", help="comma-separated case ids")
    a = ap.parse_args(argv)
    cid = cohort_id(a.cohort)
    rows = build_cache(cid, a.workers, a.force, [s for s in a.only.split(",") if s])
    n_err = sum(r["status"] == "error" for r in rows)
    if not a.only:
        n_cases = len({r["case_id"] for r in rows})
        log_event("milestone" if n_err == 0 else "warn", "info" if n_err == 0 else "warn",
                  f"Data cache built ({cid}): {n_cases} cases / {len(rows)} volumes; {n_err} errors",
                  f"Data cache built ({cid}): {n_cases} cases / {len(rows)} volumes, 0.7 mm in-plane + head crop + "
                  f"robust z-score; {n_err} errors")
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())


# ====================================================================================================================
# Original-grid labels for native-grid evaluation (hook used by anvs.evaluate.original_grid)
# ====================================================================================================================
_ORIG_MASK_PATHS: Dict[str, Dict[Tuple[str, str], Tuple[str, str, Any]]] = {}


def _orig_mask_lookup(cohort: str) -> Dict[Tuple[str, str], Tuple[str, str, Any]]:
    """``{(case_id, seq_file): (raw mask path, hygiene, hygiene_params)}`` for one cohort (built once per process)."""
    cid = cohort_id(cohort)
    if cid not in _ORIG_MASK_PATHS:
        _ORIG_MASK_PATHS[cid] = {(str(j["case_id"]), str(j["seq_file"])): (str(j.get("mask_path") or ""),
                                                                           str(j.get("hygiene") or ""),
                                                                           j.get("hygiene_params"))
                                 for j in build_jobs(cid)}
    return _ORIG_MASK_PATHS[cid]


def load_original_mask(sample: Dict[str, Any], part: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Ground-truth mask of ``sample[part]`` on its ORIGINAL NIfTI grid, ``(mask[i,j,k] bool, affine 4x4)``.

    The raw label is read with nibabel (data only; nothing is executed from the raw tree), checked against the
    ``orig_shape`` / ``orig_affine`` stored in the cache npz, and gets the same hygiene as the cache
    (``largest_component`` / ``target_component``, as recorded for the job). Cross-sequence
    evaluation samples (``meta['ref_label_xref']``, see ``anvs.data.eval_cohorts``) return the reference label of the
    other series mapped onto this series' original grid. Returns ``None`` when the case has no raw label, when the sample is not
    on a cached grid that maps 1:1 onto the npz (e.g. thick-slice degraded samples), or on any mismatch -- the
    evaluator then falls back to the cached grid and flags ``grid = cached``.
    """
    import nibabel as nib

    if sample.get(part) is None:
        return None
    meta = sample.get("meta") or {}
    if meta.get("degraded"):
        return None
    if meta.get(f"{part}_label_xref"):
        from .eval_cohorts import load_xref_original

        return load_xref_original(meta[f"{part}_label_xref"])
    seq_file = meta.get(f"{part}_seq_file")
    npz_path = meta.get(f"{part}_path")
    if not seq_file or not npz_path:
        return None
    mp, hyg, hpar = _orig_mask_lookup(str(sample["cohort"])).get((str(sample["case_id"]), str(seq_file)),
                                                                  ("", "", None))
    if not mp or not os.path.exists(mp):
        return None
    with np.load(npz_path, allow_pickle=False) as c:
        o_shape = tuple(int(v) for v in c["orig_shape"])
        o_aff = np.asarray(c["orig_affine"], np.float64)
    nii = nib.load(mp)
    m = np.asarray(nii.dataobj) > 0.5
    if m.ndim == 4:
        m = m[..., 0]
    if tuple(m.shape) != o_shape or np.abs(np.asarray(nii.affine) - o_aff).max() > 1e-3:
        return None
    if hyg and m.any():
        m = apply_hygiene(m.astype(np.uint8), o_aff, hyg, hpar)[0].astype(bool)
    return m, o_aff
