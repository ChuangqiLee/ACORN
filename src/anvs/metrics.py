"""Segmentation and volumetry metrics on (anisotropic) voxel grids.

All functions take boolean-like numpy arrays ``pred`` and ``gt`` of identical shape and ``spacing`` given in the SAME axis
order as the arrays (mm). Distances are physical (mm) and computed in 3-D with the anisotropic spacing.

Definitions
-----------
* ``dice``            2|P∩G| / (|P|+|G|).
* ``hd95``            max(P95 d(∂P→∂G), P95 d(∂G→∂P)), surfaces = mask minus its 6-connected 3-D erosion, Euclidean
                      distance transform with ``sampling=spacing`` (exact, computed in a bounding-box crop).
* ``assd``            (Σ d(∂P→∂G) + Σ d(∂G→∂P)) / (|∂P| + |∂G|).
* ``rve``             (Vp − Vg) / Vg.
* ``abs_vol_err_ml``  |Vp − Vg| in mL;  ``vol_pred_ml`` / ``vol_gt_ml`` = voxel count × voxel volume / 1000.
* ``hd95_inplane`` / ``assd_inplane``  the same distances computed per slice in 2-D (in-plane spacing only) and
                      pooled over the slices where BOTH masks are non-empty (3-D HD95 is quantised by the
                      slab thickness); NaN when no slice has both masks (then the 3-D numbers carry the error).
* ``bdice``           in-plane Boundary-Dice: per slice (slice axis = axis of largest spacing unless given) the inner
                      boundary band B(M) = M \\ erode2d(M, 2 iterations, 4-connectivity); Dice of B(P) and B(G) summed
                      over all slices.
* ``detected``        1 if P∩G ≠ ∅ (GT non-empty) else 0; NaN when GT is empty (no target to detect).
* ``fp_components``   number of 26-connected components of P that do not overlap G.

Empty-mask conventions (documented, used consistently across this code base)
----------------------------------------------------------------------------
=====================  ======  =====  ===============  ===============  ======  =========  =============
case                   dice    bdice  hd95 / assd      rve              detected  fp_comp  abs_vol_err
=====================  ======  =====  ===============  ===============  ======  =========  =============
GT ∅, P ∅              1       1      0                0                NaN     0          0
GT ∅, P ≠ ∅            0       0      ``empty_dist``   NaN (undefined)  NaN     #comp(P)   Vp
GT ≠ ∅, P ∅            0       0      ``empty_dist``   −1               0       0          Vg
=====================  ======  =====  ===============  ===============  ======  =========  =============

``empty_dist`` defaults to the physical diagonal of the array extent (a finite worst-case penalty so that failures stay
in means and are not silently dropped); pass ``empty_distance='nan'`` to get NaN instead. Every result also carries
``gt_empty`` / ``pred_empty`` flags so downstream code can filter.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import ndimage as ndi

__all__ = ["dice", "volume_ml", "surface_distances", "inplane_distances", "hd95", "assd", "boundary_dice", "fp_components",
           "detected", "compute_all", "METRIC_NAMES", "HIGHER_IS_BETTER"]

METRIC_NAMES = ("dice", "hd95", "assd", "hd95_inplane", "assd_inplane", "rve", "abs_vol_err_ml", "bdice", "detected",
                "fp_components")
HIGHER_IS_BETTER = {"dice": True, "hd95": False, "assd": False, "hd95_inplane": False, "assd_inplane": False,
                    "rve": False, "abs_vol_err_ml": False, "bdice": True, "detected": True, "fp_components": False,
                    "vol_pred_ml": False}

ArrayLike = Union[np.ndarray, "torch.Tensor"]  # noqa: F821


def _b(a: ArrayLike) -> np.ndarray:
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    a = np.asarray(a)
    return a if a.dtype == bool else a > 0


def _sp(spacing: Optional[Sequence[float]], ndim: int) -> Tuple[float, ...]:
    if spacing is None:
        return (1.0,) * ndim
    sp = tuple(float(s) for s in spacing)
    if len(sp) != ndim:
        raise ValueError(f"spacing {sp} does not match ndim {ndim}")
    return sp


def _diag(shape: Sequence[int], spacing: Sequence[float]) -> float:
    return float(math.sqrt(sum((n * s) ** 2 for n, s in zip(shape, spacing))))


def dice(pred: ArrayLike, gt: ArrayLike) -> float:
    """Dice coefficient; 1.0 when both masks are empty."""
    p, g = _b(pred), _b(gt)
    sp, sg = int(p.sum()), int(g.sum())
    if sp + sg == 0:
        return 1.0
    return 2.0 * int(np.logical_and(p, g).sum()) / float(sp + sg)


def volume_ml(mask: ArrayLike, spacing: Sequence[float]) -> float:
    m = _b(mask)
    return float(m.sum()) * float(np.prod(_sp(spacing, m.ndim))) / 1000.0


def _crop_union(p: np.ndarray, g: np.ndarray, margin: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    u = np.logical_or(p, g)
    idx = np.nonzero(u)
    sl = tuple(slice(max(int(i.min()) - margin, 0), min(int(i.max()) + margin + 1, n)) for i, n in zip(idx, u.shape))
    return p[sl], g[sl]


def _surface(m: np.ndarray) -> np.ndarray:
    if not m.any():
        return m.copy()
    er = ndi.binary_erosion(m, structure=ndi.generate_binary_structure(m.ndim, 1), border_value=0)
    return np.logical_and(m, ~er)


def surface_distances(pred: ArrayLike, gt: ArrayLike, spacing: Optional[Sequence[float]] = None
                      ) -> Tuple[np.ndarray, np.ndarray]:
    """Return (d(∂P→∂G), d(∂G→∂P)) in mm. Both masks must be non-empty."""
    p, g = _b(pred), _b(gt)
    if not p.any() or not g.any():
        raise ValueError("surface_distances requires two non-empty masks")
    sp = _sp(spacing, p.ndim)
    p, g = _crop_union(p, g)
    sp_, sg_ = _surface(p), _surface(g)
    dt_g = ndi.distance_transform_edt(~sg_, sampling=sp)
    dt_p = ndi.distance_transform_edt(~sp_, sampling=sp)
    return dt_g[sp_], dt_p[sg_]


def _empty_dist(shape: Sequence[int], spacing: Sequence[float], mode: str) -> float:
    return float("nan") if mode == "nan" else _diag(shape, spacing)


def hd95(pred: ArrayLike, gt: ArrayLike, spacing: Optional[Sequence[float]] = None, empty_distance: str = "diag"
         ) -> float:
    p, g = _b(pred), _b(gt)
    sp = _sp(spacing, p.ndim)
    if not p.any() and not g.any():
        return 0.0
    if not p.any() or not g.any():
        return _empty_dist(p.shape, sp, empty_distance)
    a, b = surface_distances(p, g, sp)
    return float(max(np.percentile(a, 95), np.percentile(b, 95)))


def assd(pred: ArrayLike, gt: ArrayLike, spacing: Optional[Sequence[float]] = None, empty_distance: str = "diag"
         ) -> float:
    p, g = _b(pred), _b(gt)
    sp = _sp(spacing, p.ndim)
    if not p.any() and not g.any():
        return 0.0
    if not p.any() or not g.any():
        return _empty_dist(p.shape, sp, empty_distance)
    a, b = surface_distances(p, g, sp)
    return float((a.sum() + b.sum()) / max(a.size + b.size, 1))


def _slice_axis(spacing: Sequence[float], slice_axis: Optional[int]) -> int:
    return int(np.argmax(np.asarray(spacing))) if slice_axis is None else int(slice_axis)


def _band2d(m: np.ndarray, axis: int, width: int = 2) -> np.ndarray:
    if not m.any():
        return m.copy()
    st = np.zeros((3,) * m.ndim, dtype=bool)
    st2 = ndi.generate_binary_structure(2, 1)
    idx = [slice(None)] * m.ndim
    idx[axis] = 1
    st[tuple(idx)] = st2
    er = ndi.binary_erosion(m, structure=st, iterations=width, border_value=0)
    return np.logical_and(m, ~er)


def boundary_dice(pred: ArrayLike, gt: ArrayLike, spacing: Optional[Sequence[float]] = None,
                  slice_axis: Optional[int] = None, width: int = 2) -> float:
    """In-plane Boundary-Dice with a ``width``-voxel inner band per slice (see module docstring)."""
    p, g = _b(pred), _b(gt)
    if not p.any() and not g.any():
        return 1.0
    if not p.any() or not g.any():
        return 0.0
    ax = _slice_axis(_sp(spacing, p.ndim), slice_axis)
    bp, bg = _band2d(p, ax, width), _band2d(g, ax, width)
    return dice(bp, bg)


def inplane_distances(pred: ArrayLike, gt: ArrayLike, spacing: Optional[Sequence[float]] = None,
                      slice_axis: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Pooled per-slice 2-D surface distances (d(∂P→∂G), d(∂G→∂P)) over slices where both masks are non-empty."""
    p, g = _b(pred), _b(gt)
    sp = _sp(spacing, p.ndim)
    ax = _slice_axis(sp, slice_axis)
    sp2 = tuple(s for i, s in enumerate(sp) if i != ax)
    pm, gm = np.moveaxis(p, ax, 0), np.moveaxis(g, ax, 0)
    a_all, b_all = [], []
    for k in range(pm.shape[0]):
        if pm[k].any() and gm[k].any():
            a, b = surface_distances(pm[k], gm[k], sp2)
            a_all.append(a)
            b_all.append(b)
    if not a_all:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(a_all), np.concatenate(b_all)


def fp_components(pred: ArrayLike, gt: ArrayLike) -> int:
    """Number of 26-connected predicted components that do not touch the GT."""
    p, g = _b(pred), _b(gt)
    if not p.any():
        return 0
    lab, n = ndi.label(p, structure=np.ones((3,) * p.ndim, dtype=bool))
    if n == 0:
        return 0
    hit = np.unique(lab[np.logical_and(g, lab > 0)])
    return int(n - hit.size)


def detected(pred: ArrayLike, gt: ArrayLike) -> float:
    p, g = _b(pred), _b(gt)
    if not g.any():
        return float("nan")
    return 1.0 if np.logical_and(p, g).any() else 0.0


def compute_all(pred: ArrayLike, gt: ArrayLike, spacing: Optional[Sequence[float]] = None,
                slice_axis: Optional[int] = None, empty_distance: str = "diag") -> Dict[str, float]:
    """All metrics of the module docstring as a flat dict (+ volumes and empty flags)."""
    p, g = _b(pred), _b(gt)
    if p.shape != g.shape:
        raise ValueError(f"shape mismatch pred {p.shape} vs gt {g.shape}")
    sp = _sp(spacing, p.ndim)
    vp, vg = volume_ml(p, sp), volume_ml(g, sp)
    pe, ge = not p.any(), not g.any()
    out: Dict[str, float] = {"dice": dice(p, g), "vol_pred_ml": vp, "vol_gt_ml": vg,
                             "abs_vol_err_ml": abs(vp - vg), "gt_empty": float(ge), "pred_empty": float(pe)}
    if ge:
        out["rve"] = 0.0 if pe else float("nan")
    else:
        out["rve"] = (vp - vg) / vg
    if pe or ge:
        d = 0.0 if (pe and ge) else _empty_dist(p.shape, sp, empty_distance)
        out["hd95"] = d
        out["assd"] = d
    else:
        a, b = surface_distances(p, g, sp)
        out["hd95"] = float(max(np.percentile(a, 95), np.percentile(b, 95)))
        out["assd"] = float((a.sum() + b.sum()) / max(a.size + b.size, 1))
    a2, b2 = inplane_distances(p, g, sp, slice_axis) if not (pe or ge) else (np.zeros(0), np.zeros(0))
    if a2.size and b2.size:
        out["hd95_inplane"] = float(max(np.percentile(a2, 95), np.percentile(b2, 95)))
        out["assd_inplane"] = float((a2.sum() + b2.sum()) / (a2.size + b2.size))
    else:
        out["hd95_inplane"] = 0.0 if (pe and ge) else float("nan")
        out["assd_inplane"] = out["hd95_inplane"]
    out["bdice"] = boundary_dice(p, g, sp, slice_axis)
    out["detected"] = detected(p, g)
    out["fp_components"] = float(fp_components(p, g))
    return out
