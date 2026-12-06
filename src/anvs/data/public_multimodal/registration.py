"""Label-free rigid FLAIR -> DWI registration.

Method: SimpleITK 6-DoF rigid (Euler3D) registration of the native FLAIR onto the native DWI, Mattes mutual
information (32 bins, random sampling with a fixed seed) inside the dilated DWI brain mask, three resolution levels
(about 6, 3 and 1.5-2 mm voxels by bin-shrinking each image to the level's target spacing), regular-step gradient
descent with physical-shift scales, initialised from the scanner geometry (identity in world coordinates). Only image
intensities are used (never the lesion mask), so the same procedure serves train, calibration, validation and test.

Geometry: both images are put into the DWI-centred frame of ``anvs.data.degrade._frame`` (world RAS mm -> frame),
as in ``anvs.data.degrade.register_rigid``. The result is stored as ``world_rigid`` = the 4x4 map
**FLAIR world (RAS mm) -> DWI world (RAS mm)**; the identity is the scanner geometry ('affine_only'). A voxel map on any
pair of grids follows as ``inv(A_dwi) @ world_rigid @ A_flair``.

Acceptance (label-free; otherwise 'affine_only' is selected):
  * the mutual information at full resolution improves (Mattes value decreases) relative to the scanner geometry,
  * the brain-mask Dice (DWI non-zero vs FLAIR non-zero mapped onto the DWI grid, inside the FLAIR field of view) does
    not drop by more than 0.01,
  * rotation <= 15 deg and translation (at the DWI grid centre) <= 40 mm.
Flags (kept, reported): accepted with rotation > 5 deg or translation > 10 mm, or brain Dice < 0.85.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional

import numpy as np

from ..degrade import _euler_matrix, _frame, _to_sitk
from .geometry import spacing

MAX_ROT_DEG = 15.0
MAX_TRANS_MM = 40.0
DICE_DROP_TOL = 0.01
LEVELS_MM = (6.0, 3.0, 1.5)


def _shrink_factors(sp_xyz, target_mm: float):
    return [max(1, int(round(target_mm / float(s)))) for s in sp_xyz]


def _level(img, target_mm: float):
    import SimpleITK as sitk

    f = _shrink_factors(img.GetSpacing(), target_mm)
    return img if max(f) == 1 else sitk.BinShrink(img, f)


def _metric(fixed, moving, mask, transform, seed: int, full: bool = True) -> float:
    import SimpleITK as sitk

    r = sitk.ImageRegistrationMethod()
    r.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    if full:
        r.SetMetricSamplingStrategy(r.NONE)
    else:
        r.SetMetricSamplingStrategy(r.RANDOM)
        r.SetMetricSamplingPercentage(0.2, seed)
    r.SetInterpolator(sitk.sitkLinear)
    if mask is not None:
        r.SetMetricFixedMask(mask)
    r.SetInitialTransform(transform, inPlace=False)
    return float(r.MetricEvaluate(fixed, moving))


def _brain_dice(fixed_nz, moving_nz, transform) -> Dict[str, float]:
    """Dice of the DWI brain and the FLAIR brain mapped onto the DWI grid, inside the FLAIR field of view."""
    import SimpleITK as sitk

    m = sitk.Resample(moving_nz, fixed_nz, transform, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    ones = sitk.Image(moving_nz.GetSize(), sitk.sitkUInt8) + 1
    ones.CopyInformation(moving_nz)
    fov = sitk.Resample(ones, fixed_nz, transform, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    brain = sitk.GetArrayFromImage(fixed_nz) > 0
    b = sitk.GetArrayFromImage(m) > 0
    v = sitk.GetArrayFromImage(fov) > 0
    a, b = brain & v, b & v
    den = float(a.sum() + b.sum())
    return {"dice": float(2.0 * (a & b).sum() / den) if den else 0.0,
            "fov_frac": float(v[brain].mean()) if brain.any() else 0.0}


def register_flair_to_dwi(dwi: np.ndarray, dwi_affine: np.ndarray, flair: np.ndarray, flair_affine: np.ndarray,
                          seed: int = 2026, time_limit_s: float = 240.0) -> Dict[str, Any]:
    """Rigid registration of a native FLAIR ``[Z,H,W]`` onto the native DWI ``[Z,H,W]`` (both with NIfTI affines).

    Returns ``{'world_rigid': 4x4 FLAIR world -> DWI world, 'accepted', 'selected' ('rigid' | 'affine_only'),
    'metric': {...}, 'rot_deg', 'translation_mm', 'levels', 'flags', 'seconds'}``.
    """
    import SimpleITK as sitk

    t0 = time.time()
    q = _frame(dwi_affine, dwi.shape)
    fixed = sitk.Cast(_to_sitk(dwi, dwi_affine, q), sitk.sitkFloat32)
    moving = sitk.Cast(_to_sitk(flair, flair_affine, q), sitk.sitkFloat32)
    fixed_nz = _to_sitk((np.asarray(dwi) != 0).astype(np.uint8), dwi_affine, q, dtype=np.uint8)
    moving_nz = _to_sitk((np.asarray(flair) != 0).astype(np.uint8), flair_affine, q, dtype=np.uint8)
    mask = sitk.BinaryDilate(fixed_nz, [3, 3, 3])
    tx = sitk.Euler3DTransform()
    tx.SetCenter((0.0, 0.0, 0.0))
    ident = sitk.Euler3DTransform(tx)
    stopped = {"timeout": False}
    levels = []
    for k, (tgt, iters, lr, frac) in enumerate(zip(LEVELS_MM, (200, 150, 80), (2.0, 1.0, 0.5), (0.25, 0.15, 0.1))):
        if stopped["timeout"]:
            break
        f_l = _level(fixed, tgt)
        m_l = _level(moving, max(tgt, 1.0))
        mk = sitk.Cast(_level(sitk.Cast(mask, sitk.sitkFloat32), tgt) > 0.25, sitk.sitkUInt8)
        r = sitk.ImageRegistrationMethod()
        r.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
        r.SetMetricSamplingStrategy(r.RANDOM)
        r.SetMetricSamplingPercentage(frac, seed + k)
        r.SetMetricUseMovingImageGradientFilter(False)
        r.SetMetricUseFixedImageGradientFilter(False)
        r.SetMetricFixedMask(mk)
        r.SetInterpolator(sitk.sitkLinear)
        r.SetOptimizerAsRegularStepGradientDescent(learningRate=lr, minStep=1e-3, numberOfIterations=iters,
                                                   relaxationFactor=0.6, gradientMagnitudeTolerance=1e-6)
        r.SetOptimizerScalesFromPhysicalShift()
        r.SetInitialTransform(tx, inPlace=True)

        def cb(r=r) -> None:
            if time.time() - t0 > time_limit_s:
                stopped["timeout"] = True
                r.StopRegistration()
        r.AddCommand(sitk.sitkIterationEvent, cb)
        try:
            r.Execute(f_l, m_l)
            levels.append({"target_mm": tgt, "iters": int(r.GetOptimizerIteration()), "metric": float(r.GetMetricValue()),
                           "stop": r.GetOptimizerStopConditionDescription()[:100]})
        except RuntimeError as e:  # e.g. too few samples at a coarse level
            levels.append({"target_mm": tgt, "error": str(e)[:200]})
    m_id = _metric(fixed, moving, mask, ident, seed)
    m_fin = _metric(fixed, moving, mask, tx, seed)
    d_id = _brain_dice(fixed_nz, moving_nz, ident)
    d_fin = _brain_dice(fixed_nz, moving_nz, tx)
    par = list(tx.GetParameters())
    m_fm = _euler_matrix(tx)  # frame(DWI) point -> frame(FLAIR) point
    world_rigid = np.linalg.inv(q) @ np.linalg.inv(m_fm) @ q  # FLAIR world -> DWI world
    rot = float(np.degrees(np.arccos(np.clip((np.trace(m_fm[:3, :3]) - 1.0) / 2.0, -1.0, 1.0))))
    trans_c = float(np.linalg.norm(par[3:]))  # translation at the DWI grid centre
    ok = (np.isfinite(m_fin) and m_fin < m_id and d_fin["dice"] >= d_id["dice"] - DICE_DROP_TOL
          and rot <= MAX_ROT_DEG and trans_c <= MAX_TRANS_MM and not any("error" in lv for lv in levels[-1:]))
    flags = []
    if not ok:
        flags.append("rejected")
    if ok and (rot > 5.0 or trans_c > 10.0):
        flags.append("large_correction")
    if d_fin["dice"] < 0.85 and ok:
        flags.append("low_brain_dice")
    if stopped["timeout"]:
        flags.append("timeout")
    return {"world_rigid": world_rigid.tolist(), "accepted": bool(ok), "selected": "rigid" if ok else "affine_only",
            "metric": {"mi_identity": m_id, "mi_rigid": m_fin, "mi_gain": m_id - m_fin,
                       "brain_dice_identity": d_id["dice"], "brain_dice_rigid": d_fin["dice"],
                       "fov_frac_identity": d_id["fov_frac"], "fov_frac_rigid": d_fin["fov_frac"]},
            "rot_deg": rot, "translation_mm": trans_c, "params_rad_mm": [float(p) for p in par], "levels": levels,
            "flags": flags, "seconds": round(time.time() - t0, 2),
            "flair_spacing": [float(s) for s in spacing(flair_affine)],
            "dwi_spacing": [float(s) for s in spacing(dwi_affine)]}
