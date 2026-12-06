"""Grid helpers for the public multi-source datasets.

Two helpers, both in the ``anvs.data`` conventions (arrays ``[Z, H, W]``, ``affine`` maps voxel ``(x, y, z, 1)`` to
world mm):

``resample_to_grid`` / ``resample_case``
    Put sources (and the label) on one common grid. **Only for the 'resampled early-fusion' baselines**; the
    native-grid models read each source on its own grid and never call this.

``degrade_source`` / ``degrade_case_source``
    Simulate an unaligned, thick-slice acquisition of one source: re-slice the thin (1 mm) volume so that the slice
    axis points along a chosen orientation (axial / coronal / sagittal / native, optionally tilted by ``tilt_deg``),
    then integrate thin slices into slabs of ``thickness_mm`` (slice profile box / gauss / trapezoid, optional gap and
    slab offset) with ``anvs.data.degrade.simulate_thick_slices`` -- the same operator ``VSDataset._degrade`` uses --
    and optionally coarsen the in-plane spacing. The degraded source gets its own exact
    affine (``anvs.data.degrade.thick_affine``), so a native-grid model sees a genuinely different grid; the reference
    label stays on its original grid. When the target slice axis is one of the voxel axes and there is no tilt, the
    re-slicing is an exact axis permutation (no interpolation); otherwise the thin volume is first resampled
    (trilinear) onto a rotated thin grid.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter

from ..degrade import PROFILES, simulate_thick_slices, thick_affine

_P = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=np.float64)  # (x, y, z) <-> (z, y, x)
WORLD_AXES = {"sagittal": np.array([1.0, 0.0, 0.0]), "coronal": np.array([0.0, 1.0, 0.0]),
              "axial": np.array([0.0, 0.0, 1.0])}


# ====================================================================================================================
# Basic geometry
# ====================================================================================================================
def spacing(affine: np.ndarray) -> np.ndarray:
    return np.sqrt((np.asarray(affine, np.float64)[:3, :3] ** 2).sum(axis=0))


def slice_normal(affine: np.ndarray) -> np.ndarray:
    """Unit normal of the (x, y) planes, oriented along +z (same as ``anvs.data.common.slice_normal``)."""
    a = np.asarray(affine, np.float64)
    n = np.cross(a[:3, 0], a[:3, 1])
    n /= np.linalg.norm(n)
    return -n if float(n @ a[:3, 2]) < 0 else n


def z_positions(affine: np.ndarray, n_slices: int) -> np.ndarray:
    """Slice positions (mm) along the slice normal."""
    a = np.asarray(affine, np.float64)
    n = slice_normal(a)
    return float(n @ a[:3, 3]) + np.arange(n_slices) * float(n @ a[:3, 2])


def grid_corners_world(affine: np.ndarray, shape_zyx: Sequence[int]) -> np.ndarray:
    Z, H, W = (int(s) for s in shape_zyx)
    c = np.array([[x, y, z, 1.0] for x in (0, W - 1) for y in (0, H - 1) for z in (0, Z - 1)]).T
    return (np.asarray(affine, np.float64) @ c)[:3].T


def make_grid(affine: np.ndarray, shape_zyx: Sequence[int], spacing_mm: float | Sequence[float]) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """Grid with the axis directions and field of view of (affine, shape) but a new voxel spacing (x, y, z)."""
    a = np.asarray(affine, np.float64)
    old = spacing(a)
    new = np.broadcast_to(np.asarray(spacing_mm, np.float64), (3,))
    dirs = a[:3, :3] / old
    Z, H, W = (int(s) for s in shape_zyx)
    ext = (np.array([W, H, Z]) - 1) * old
    n = np.maximum(np.floor(ext / new + 1e-6).astype(int) + 1, 1)
    out = np.eye(4)
    out[:3, :3] = dirs * new
    out[:3, 3] = a[:3, 3]
    return out, (int(n[2]), int(n[1]), int(n[0]))


def resample_to_grid(arr: np.ndarray, src_affine: np.ndarray, dst_affine: np.ndarray, dst_shape_zyx: Sequence[int],
                     order: int = 1, cval: float = 0.0, out_dtype: Any = np.float32) -> np.ndarray:
    """Resample ``arr`` (``[Z, H, W]`` on ``src_affine``) onto the grid (``dst_affine``, ``dst_shape_zyx``).

    ``order=1`` trilinear (images), ``order=0`` nearest (label maps). Voxels outside the source get ``cval``.
    """
    m = np.linalg.inv(np.asarray(src_affine, np.float64)) @ np.asarray(dst_affine, np.float64)  # dst xyz -> src xyz
    mat = _P @ m[:3, :3] @ _P
    off = _P @ m[:3, 3]
    a = np.asarray(arr)
    if order == 0:
        a = a.astype(np.float32) if a.dtype.kind == "f" else a
    else:
        a = a.astype(np.float32, copy=False)
    out = affine_transform(a, mat, offset=off, output_shape=tuple(int(s) for s in dst_shape_zyx), order=order,
                           mode="constant", cval=cval, prefilter=False)
    return out.astype(out_dtype, copy=False)


# ====================================================================================================================
# Resampled early fusion (baselines only)
# ====================================================================================================================
def resample_case(case: Mapping[str, Any], target: str = "label", spacing_mm: Optional[float | Sequence[float]] = None,
                  subset: Optional[Sequence[str]] = None, order: int = 1, fill: float = 0.0) -> Dict[str, Any]:
    """Stack the sources of a loaded case on one grid for a resampled early-fusion baseline.

    ``target``: ``'label'`` (the reference label grid) or a family name (that source's grid); ``spacing_mm`` optionally
    changes the voxel size of the target grid (same orientation and field of view). Families outside ``subset`` (default:
    the case's requested subset) are filled with ``fill`` and flagged in ``subset_mask``. Returns
    ``{'image' [K, Z, H, W] float32, 'subset_mask' [K] bool, 'label' [Z, H, W] uint8, 'affine', 'families'}``.
    """
    fams = list(case["all_families"])
    subset = tuple(case["subset"] if subset is None else subset)
    if target == "label":
        t_aff, t_shape = case["label"]["affine"], case["label"]["array"].shape
    else:
        src = case["sources"].get(target)
        if src is None:
            raise KeyError(f"target family {target!r} not loaded for {case['case_id']}")
        t_aff, t_shape = src["affine"], src["image"].shape
    if spacing_mm is not None:
        t_aff, t_shape = make_grid(t_aff, t_shape, spacing_mm)
    img = np.full((len(fams),) + tuple(t_shape), fill, np.float32)
    mask = np.zeros(len(fams), bool)
    for k, f in enumerate(fams):
        s = case["sources"].get(f)
        if f not in subset or s is None:
            continue
        same = s["image"].shape == tuple(t_shape) and np.allclose(s["affine"], t_aff, atol=1e-4)
        img[k] = s["image"] if same else resample_to_grid(s["image"], s["affine"], t_aff, t_shape, order=order)
        mask[k] = True
    lab = case["label"]
    same = lab["array"].shape == tuple(t_shape) and np.allclose(lab["affine"], t_aff, atol=1e-4)
    label = lab["array"] if same else resample_to_grid(lab["array"], lab["affine"], t_aff, t_shape, order=0,
                                                         out_dtype=np.uint8)
    return {"image": img, "subset_mask": mask, "label": np.asarray(label, np.uint8), "affine": np.asarray(t_aff),
            "families": fams}


# ====================================================================================================================
# Degradation: re-slice to a chosen orientation / thickness
# ====================================================================================================================
def _rotation(axis: np.ndarray, deg: float) -> np.ndarray:
    u = np.asarray(axis, np.float64) / np.linalg.norm(axis)
    t = math.radians(deg)
    k = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + math.sin(t) * k + (1 - math.cos(t)) * (k @ k)


def target_normal(affine: np.ndarray, orientation: str, tilt_deg: float = 0.0,
                  tilt_axis: Optional[Sequence[float]] = None) -> np.ndarray:
    if orientation == "native":
        n = slice_normal(affine)
    elif orientation in WORLD_AXES:
        n = WORLD_AXES[orientation].copy()
    else:
        raise ValueError(f"orientation must be native|axial|coronal|sagittal, got {orientation!r}")
    if tilt_deg:
        if tilt_axis is None:  # default: tilt about the world axis that is 'first' in the slice plane
            cand = [v for k, v in WORLD_AXES.items() if abs(float(v @ n)) < 0.9]
            tilt_axis = cand[0]
        ax = np.asarray(tilt_axis, np.float64)
        ax = ax - (ax @ n) * n
        n = _rotation(ax, tilt_deg) @ n
    return n / np.linalg.norm(n)


def _permute_to_axis(arr: np.ndarray, affine: np.ndarray, a: int) -> Tuple[np.ndarray, np.ndarray]:
    """Exact axis permutation that makes voxel axis ``a`` (0 = x, 1 = y, 2 = z) the slice axis."""
    if a == 2:
        return arr, np.asarray(affine, np.float64)
    b, c = [v for v in (0, 1, 2) if v != a]
    A = np.asarray(affine, np.float64)
    new = np.eye(4)
    new[:3, 0], new[:3, 1], new[:3, 2], new[:3, 3] = A[:3, b], A[:3, c], A[:3, a], A[:3, 3]
    return np.ascontiguousarray(np.asarray(arr).transpose(2 - a, 2 - c, 2 - b)), new


def _rotated_thin_grid(affine: np.ndarray, shape_zyx: Sequence[int], n: np.ndarray,
                       thin_mm: float) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """Orthonormal thin grid (spacing ``thin_mm``) with slice normal ``n`` covering the source field of view."""
    e3 = n / np.linalg.norm(n)
    w = min(WORLD_AXES.values(), key=lambda v: abs(float(v @ e3)))  # world axis most perpendicular to n
    e1 = w - (w @ e3) * e3
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(e3, e1)  # e1 x e2 = e3
    R = np.stack([e1, e2, e3], axis=1)
    pts = grid_corners_world(affine, shape_zyx) @ R  # coordinates in the new frame
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    nvox = np.floor((hi - lo) / thin_mm + 1e-6).astype(int) + 1
    out = np.eye(4)
    out[:3, :3] = R * thin_mm
    out[:3, 3] = R @ lo
    return out, (int(nvox[2]), int(nvox[1]), int(nvox[0]))


def degrade_source(image: np.ndarray, affine: np.ndarray, thickness_mm: float, orientation: str = "native",
                   tilt_deg: float = 0.0, tilt_axis: Optional[Sequence[float]] = None, offset_mm: float = 0.0,
                   gap_mm: float = 0.0, profile: str = "box", ramp: float = 0.4,
                   inplane_mm: Optional[float | Sequence[float]] = None, mask: Optional[np.ndarray] = None,
                   thin_mm: Optional[float] = None) -> Dict[str, Any]:
    """Re-slice one thin source to a thick-slice acquisition with its own grid.

    Arguments: ``thickness_mm`` slab thickness; ``orientation`` ``native`` (current z axis) | ``axial`` | ``coronal`` |
    ``sagittal`` (slice normal = world S / A / R); ``tilt_deg`` rotates that normal about ``tilt_axis`` (default: a
    world axis in the slice plane) to make an oblique stack; ``offset_mm`` shifts the slab grid (0 <= offset < pitch);
    ``gap_mm`` inter-slab gap (pitch = thickness + gap); ``profile`` box | gauss | trapezoid (``ramp`` for trapezoid);
    ``inplane_mm`` optional coarser in-plane spacing (Gaussian pre-filter, then trilinear); ``mask`` an optional binary
    (or fractional) mask on the source grid to carry along (returns its exact slab occupancy ``occ``).

    Returns ``{'image' [K, H', W'] float32, 'affine' 4x4, 'z_mm' [K], 'occ' | None, 'mask' (occ > 0.5) | None,
    'thin_affine', 'thin_shape', 'exact_reslice' (True = no interpolation before slab integration), 'params'}``.
    """
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}")
    A = np.asarray(affine, np.float64)
    img = np.asarray(image, np.float32)
    msk = None if mask is None else np.asarray(mask, np.float32)
    n = target_normal(A, orientation, tilt_deg, tilt_axis)
    cos = np.abs((A[:3, :3] / spacing(A)).T @ n)  # |cos| between each voxel axis (x, y, z) and the target normal
    a = int(np.argmax(cos))
    if cos[a] > 0.9995:
        img_t, aff_t = _permute_to_axis(img, A, a)
        msk_t = None if msk is None else _permute_to_axis(msk, A, a)[0]
        exact = True
    else:
        tm = float(thin_mm or spacing(A).min())
        aff_t, shp = _rotated_thin_grid(A, img.shape, n, tm)
        img_t = resample_to_grid(img, A, aff_t, shp, order=1)
        msk_t = None if msk is None else resample_to_grid(msk, A, aff_t, shp, order=1)
        exact = False
    z_thin = z_positions(aff_t, img_t.shape[0])
    d = simulate_thick_slices(img_t, msk_t, z_thin, float(thickness_mm), offset=float(offset_mm), gap=float(gap_mm),
                              profile=profile, ramp=float(ramp))
    new_aff, _ = thick_affine(aff_t, z_thin, d["z_mm"])
    out_img, occ = d["image"], d["occ"]
    if inplane_mm is not None:
        sp = spacing(new_aff)
        target = np.broadcast_to(np.asarray(inplane_mm, np.float64), (2,))
        g_aff, g_shape = make_grid(new_aff, out_img.shape, (target[0], target[1], sp[2]))
        f = target / sp[:2]
        sig = [0.0] + [float(math.sqrt(max(v * v - 1.0, 0.0)) / 2.355) for v in (f[1], f[0])]
        out_img = resample_to_grid(gaussian_filter(out_img, sigma=sig, mode="nearest"), new_aff, g_aff, g_shape, order=1)
        if occ is not None:
            occ = np.clip(resample_to_grid(gaussian_filter(occ, sigma=sig, mode="nearest"), new_aff, g_aff, g_shape,
                                           order=1), 0.0, 1.0)
        new_aff = g_aff
    return {"image": np.ascontiguousarray(out_img, np.float32), "affine": new_aff, "z_mm": z_positions(new_aff, out_img.shape[0]),
            "occ": occ, "mask": None if occ is None else (occ > 0.5).astype(np.uint8),
            "thin_affine": aff_t, "thin_shape": tuple(img_t.shape), "exact_reslice": exact,
            "params": {"thickness_mm": float(thickness_mm), "orientation": orientation, "tilt_deg": float(tilt_deg),
                       "offset_mm": float(offset_mm), "gap_mm": float(gap_mm), "profile": profile,
                       "inplane_mm": None if inplane_mm is None else list(np.broadcast_to(inplane_mm, (2,)).astype(float)),
                       "normal": [float(v) for v in n]}}


def degrade_case_source(case: Dict[str, Any], family: str, **kw: Any) -> Dict[str, Any]:
    """Replace ``case['sources'][family]`` by its degraded version (the label keeps its own grid). Returns ``case``."""
    s = case["sources"][family]
    d = degrade_source(s["image"], s["affine"], **kw)
    s.update(image=d["image"], affine=d["affine"], spacing=tuple(float(v) for v in spacing(d["affine"])),
             shape=tuple(d["image"].shape), degraded=d["params"], exact_reslice=d["exact_reslice"])
    return case
