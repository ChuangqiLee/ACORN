"""Thick-slice simulation and classical rigid T2->T1 registration.

Thick-slice simulation
    ``simulate_thick_slices(image, mask, z_mm, thickness, offset)`` integrates a thin volume over box slice profiles of
    width ``thickness`` mm (slab k covers ``[start + k t, start + (k+1) t)``, ``start = first thin-slice edge + offset``;
    only slabs fully covered by thin data are kept). Returns the degraded image, the fractional tumour occupancy of each
    thick voxel (exact box-profile average of the thin binary mask) and the binary mask ``occ > 0.5``.

    Profiles: ``box`` (width t), ``gauss`` (FWHM = t, truncated at +-t), ``trapezoid`` (FWHM = t, linear ramps of width
    ``ramp`` x t). Slab pitch = t + gap. The image is the profile-weighted average; the occupancy target ``occ`` is the
    EXACT fraction of each thick voxel's cell (the pitch-wide interval [c - p/2, c + p/2] around the slab centre) that the
    thin mask occupies, so ``sum(occ) * voxel volume`` is the thin-mask volume inside the covered cells for every profile
    and gap (``occ_profile`` = the profile-weighted fraction, what the image "sees"). For box / no gap both coincide.
    ``sample_resolution_sim(rng, params)`` draws a randomised training degradation:
    profile box/gauss/trapezoid, gap 0-15 %, continuous thickness 3-7.5 mm, mild in-plane blur and noise
    (``DEFAULT_RESOLUTION_SIM``); ``apply_inplane_blur_noise`` applies the last two.

Rigid registration
    ``register_rigid(aux_img, ref_img, aux_affine, ref_affine)`` -> 4x4 voxel(aux)->voxel(ref) matrix. SimpleITK,
    Mattes mutual information, in-plane multi-resolution pyramid (in-plane shrink 4, 2, 1; z never shrunk), Euler3D
    transform expressed in the reference slice frame: coarse levels optimise the in-plane rotation and the 3
    translations (in-plane + z shift); the finest level also frees the two out-of-plane rotations (kept only if they
    stay small). Hard cap of 30 s per case. Label-free acceptance: the final metric must improve on the identity
    (= header affines) and the transform must stay within plausible head-motion bounds; otherwise the pure-affine
    mapping is returned.

Cohort ``vsseg`` ships T1<->T2 registrations (``t1_to_t2.tfm`` = ITK point map T2 (LPS) -> T1 (LPS));
``register --cohort vsseg`` converts them instead of running the optimiser (``reg_info.source = 'vsseg_tfm'``).
``--labelfree-only`` makes the label-QC choice equal to the label-free one, so no ground-truth label ever selects a
registration (label Dice is still recorded as a diagnostic).

CLI
    python -m anvs.data.degrade register --cohort vsseg                      # converts the shipped tfm files
    python -m anvs.data.degrade register --cohort <id> --labelfree-only [--workers 24] [--force]
    python -m anvs.data.degrade verify   --cohort <id> [--n 30]
writes ``data/cache/<cohort>/<case>/aux_to_ref.json`` (both the registered and the pure-affine matrix, the label-free
choice and a label-QC choice) and ``data/cache/<cohort>/registration_summary.json`` / ``verify_registration.json``.
"""
from __future__ import annotations

from .common import single_thread_env

single_thread_env()

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union  # noqa: E402

import numpy as np  # noqa: E402

from .common import (CACHE_ROOT, SEQ_FAMILIES, affine_only_aux_to_ref, case_dir, cohort_id, load_npz,  # noqa: E402
                     log_event, spacing_from_affine, utc_now, worker_init_single_thread, write_json_atomic)

REG_VERSION = 1
MAX_INPLANE_ROT_DEG = 15.0
MAX_OUTPLANE_ROT_DEG = 5.0
MAX_TRANSLATION_MM = 25.0
LABEL_QC_TOL = 0.05
PROFILES = ("box", "gauss", "trapezoid")

#: randomised training degradation (VSDataset(resolution_sim=...) / data.resolution_sim overrides any subset).
#: thickness: [lo, hi] mm continuous (or ``thickness_set``: list -> discrete choice); gap_frac: [lo, hi] fraction of t;
#: trapezoid_ramp: [lo, hi] ramp width as a fraction of t; blur_sigma_mm: in-plane Gaussian sigma; noise_std: additive
#: Gaussian noise in z-score units (relative to the degraded image's SD).
DEFAULT_RESOLUTION_SIM: Dict[str, Any] = {
    "thickness": (3.0, 7.5), "thickness_set": None, "profiles": PROFILES, "profile_p": (1 / 3, 1 / 3, 1 / 3),
    "gap_frac": (0.0, 0.15), "trapezoid_ramp": (0.2, 0.6), "p_blur": 0.5, "blur_sigma_mm": (0.0, 0.5),
    "p_noise": 0.5, "noise_std": (0.0, 0.05),
}
#: the earlier fixed scheme (box, no gap, t in {3, 5, 6.5}, no blur/noise)
LEGACY_RESOLUTION_SIM: Dict[str, Any] = dict(DEFAULT_RESOLUTION_SIM, thickness_set=(3.0, 5.0, 6.5), profiles=("box",),
                                             profile_p=(1.0,), gap_frac=(0.0, 0.0), p_blur=0.0, p_noise=0.0)


# ====================================================================================================================
# Thick-slice simulation
# ====================================================================================================================
def slice_edges(z_mm: np.ndarray, thickness: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Lower/upper physical extent of each slice (contiguous slices: midpoints between neighbours)."""
    z = np.asarray(z_mm, dtype=np.float64)
    if z.size == 1:
        h = 0.5 * (thickness or 1.0)
        return z - h, z + h
    mid = 0.5 * (z[1:] + z[:-1])
    lo = np.r_[z[0] - (mid[0] - z[0]), mid]
    hi = np.r_[mid, z[-1] + (z[-1] - mid[-1])]
    return lo, hi


def _trapezoid_cdf(u: np.ndarray, a: float, b: float) -> np.ndarray:
    """Integral of the trapezoid w(u) (1 on |u| <= b, linear to 0 at |u| = a) from -inf to u."""
    r = max(a - b, 1e-12)
    u = np.asarray(u, np.float64)
    return np.select(
        [u <= -a, u <= -b, u <= b, u < a],
        [0.0, (u + a) ** 2 / (2 * r), r / 2 + (u + b), r / 2 + 2 * b + r / 2 - (a - u) ** 2 / (2 * r)],
        default=a + b)


def thick_slab_weights(z_mm: np.ndarray, thickness: float, offset: float = 0.0, start: Optional[float] = None,
                       gap: float = 0.0, profile: str = "box", ramp: float = 0.4,
                       return_cell: bool = False) -> Tuple[np.ndarray, ...]:
    """Slice-profile weights W[k, j] (thin slice j -> thick slab k) and slab centres (mm along the normal).

    Slab k nominally covers ``[s + k p, s + k p + t)`` with pitch ``p = t + gap`` and ``s = first thin edge + offset``
    (or the absolute ``start`` -- used to give ref and aux the same physical slabs). Only slabs whose support lies inside
    the thin data are kept. ``profile='box'``: W = overlap / t (rows sum to 1). ``profile='gauss'``: Gaussian with
    FWHM = t centred on the slab, truncated at +-t, integrated over each thin slice and normalised per slab.
    ``profile='trapezoid'``: FWHM = t, linear ramps of total width ``ramp * t`` (flat top t(1-ramp), support t(1+ramp)).
    ``return_cell=True`` also returns C[k, j] = overlap(cell_k, thin slice j) / pitch, the exact cell-occupancy
    operator (cell_k = [c_k - p/2, c_k + p/2]); slabs are kept only if the profile support AND the cell are inside.
    """
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}")
    lo, hi = slice_edges(z_mm)
    z0, z1 = float(lo.min()), float(hi.max())
    s = (z0 + float(offset)) if start is None else float(start)
    pitch = float(thickness) + float(gap)
    half_support = {"box": 0.5 * thickness, "gauss": thickness, "trapezoid": 0.5 * thickness * (1.0 + ramp)}[profile]
    half_support = max(half_support, 0.5 * pitch) if return_cell else half_support
    centres = []
    k = int(math.floor((z0 - s) / pitch)) - 1
    while True:
        c = s + k * pitch + 0.5 * thickness
        if c + half_support > z1 + 1e-6:
            break
        if c - half_support >= z0 - 1e-6:
            centres.append(c)
        k += 1
    zc = np.asarray(centres, dtype=np.float64)
    if zc.size == 0:
        e = np.zeros((0, len(z_mm)))
        return (e, np.zeros(0), e) if return_cell else (e, np.zeros(0))

    def overlap(width: float) -> np.ndarray:
        a, b = zc[:, None] - 0.5 * width, zc[:, None] + 0.5 * width
        return np.clip(np.minimum(b, hi[None, :]) - np.maximum(a, lo[None, :]), 0.0, None) / width

    if profile == "box":
        w = overlap(thickness)
    elif profile == "trapezoid":
        a_, b_ = 0.5 * thickness * (1.0 + ramp), 0.5 * thickness * (1.0 - ramp)
        w = np.clip(_trapezoid_cdf(hi[None, :] - zc[:, None], a_, b_) - _trapezoid_cdf(lo[None, :] - zc[:, None], a_, b_),
                    0.0, None)
        w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    else:
        from scipy.special import erf

        sig = thickness / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        a = np.clip(lo[None, :], zc[:, None] - thickness, zc[:, None] + thickness)
        b = np.clip(hi[None, :], zc[:, None] - thickness, zc[:, None] + thickness)
        cdf = lambda x: 0.5 * (1.0 + erf((x - zc[:, None]) / (sig * math.sqrt(2.0))))  # noqa: E731
        w = np.clip(cdf(b) - cdf(a), 0.0, None)
        w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    if return_cell:
        return w, zc, overlap(pitch)
    return w, zc


def simulate_thick_slices(image: np.ndarray, mask: Optional[np.ndarray], z_mm: np.ndarray, thickness: float,
                          offset: float = 0.0, start: Optional[float] = None,
                          rng: Optional[np.random.Generator] = None, gap: float = 0.0,
                          profile: str = "box", ramp: float = 0.4) -> Dict[str, Any]:
    """Thick-slice simulation of a thin ``[Z, H, W]`` volume (box profile by default).

    ``offset`` in ``[0, thickness)`` shifts the slab grid; pass ``rng`` instead to draw it uniformly. ``gap`` adds an
    inter-slab gap (slab pitch = thickness + gap); ``profile`` is ``box`` or ``gauss`` (see ``thick_slab_weights``).
    Returns ``{'image' [K,H,W] float32, 'mask' [K,H,W] uint8 | None (occ > 0.5), 'occ' [K,H,W] float32 | None
    (exact fractional tumour occupancy of each voxel cell, see module doc), 'occ_profile' (profile-weighted
    fraction), 'z_mm' [K] slab centres, 'weights' [K,Z], 'cell_weights' [K,Z], 'thickness', 'offset', 'gap',
    'profile', 'ramp'}``. Slab pitch (= z spacing of the result) is ``thickness + gap``.
    """
    if rng is not None and start is None:
        offset = float(rng.uniform(0.0, thickness + gap))
    w, zc, cw = thick_slab_weights(np.asarray(z_mm), thickness, offset, start, gap, profile, ramp, return_cell=True)
    if w.shape[0] == 0:
        raise ValueError(f"volume too short ({np.ptp(z_mm):.1f} mm) for {thickness} mm slabs")
    Z, H, W = image.shape
    flat = np.asarray(image, dtype=np.float32).reshape(Z, H * W)
    wn = (w / w.sum(axis=1, keepdims=True)).astype(np.float32)
    out: Dict[str, Any] = {"image": (wn @ flat).reshape(-1, H, W), "z_mm": zc, "weights": w, "cell_weights": cw,
                           "thickness": float(thickness), "offset": float(offset), "gap": float(gap),
                           "profile": profile, "ramp": float(ramp), "mask": None, "occ": None, "occ_profile": None}
    if mask is not None:
        mflat = np.asarray(mask, dtype=np.float32).reshape(Z, H * W)
        occ = np.clip((cw.astype(np.float32) @ mflat).reshape(-1, H, W), 0.0, 1.0)
        out["occ"] = occ
        out["occ_profile"] = np.clip((wn @ mflat).reshape(-1, H, W), 0.0, 1.0)
        out["mask"] = (occ > 0.5).astype(np.uint8)
    return out


def sample_resolution_sim(rng: np.random.Generator, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Draw one randomised thick-slice protocol from ``params`` (defaults: ``DEFAULT_RESOLUTION_SIM``).

    Returns {thickness_mm, profile, gap_frac, gap_mm, ramp, offset_mm, blur_sigma_mm, noise_std}.
    """
    p = dict(DEFAULT_RESOLUTION_SIM, **(params or {}))
    if p.get("thickness_set"):
        t = float(rng.choice(np.asarray(p["thickness_set"], float)))
    else:
        lo, hi = (float(v) for v in p["thickness"])
        t = float(rng.uniform(lo, hi))
    profs = tuple(p["profiles"])
    pr = np.asarray(p.get("profile_p") or [1.0] * len(profs), float)
    pr = pr[:len(profs)] / pr[:len(profs)].sum() if pr.size >= len(profs) else np.full(len(profs), 1.0 / len(profs))
    prof = str(profs[int(rng.choice(len(profs), p=pr))])
    g = float(rng.uniform(*(float(v) for v in p["gap_frac"])))
    ramp = float(rng.uniform(*(float(v) for v in p["trapezoid_ramp"]))) if prof == "trapezoid" else 0.4
    blur = float(rng.uniform(*(float(v) for v in p["blur_sigma_mm"]))) if rng.random() < float(p["p_blur"]) else 0.0
    noise = float(rng.uniform(*(float(v) for v in p["noise_std"]))) if rng.random() < float(p["p_noise"]) else 0.0
    return {"thickness_mm": t, "profile": prof, "gap_frac": g, "gap_mm": g * t, "ramp": ramp,
            "offset_mm": float(rng.uniform(0.0, t * (1.0 + g))), "blur_sigma_mm": blur, "noise_std": noise}


def apply_inplane_blur_noise(image: np.ndarray, inplane_mm: Sequence[float], blur_sigma_mm: float, noise_std: float,
                             rng: np.random.Generator) -> np.ndarray:
    """Mild in-plane Gaussian blur (sigma in mm, per slice) and additive Gaussian noise (``noise_std`` x image SD)."""
    out = np.asarray(image, np.float32)
    if blur_sigma_mm > 0:
        from scipy.ndimage import gaussian_filter

        sy, sx = blur_sigma_mm / float(inplane_mm[1]), blur_sigma_mm / float(inplane_mm[0])
        out = gaussian_filter(out, sigma=(0.0, sy, sx), mode="nearest").astype(np.float32)
    if noise_std > 0:
        sd = float(out.std()) or 1.0
        out = out + rng.normal(0.0, noise_std * sd, size=out.shape).astype(np.float32)
    return out


def thick_affine(affine: np.ndarray, z_mm_old: np.ndarray, z_mm_new: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Affine of the degraded grid and the 4x4 map new voxel -> old voxel (z only, assumes uniform thin spacing)."""
    z_old = np.asarray(z_mm_old, np.float64)
    dz = float(np.median(np.diff(z_old))) if z_old.size > 1 else 1.0
    z_new = np.asarray(z_mm_new, np.float64)
    step = (float(z_new[1] - z_new[0]) if z_new.size > 1 else dz) / dz
    k0 = float(z_new[0] - z_old[0]) / dz
    s = np.eye(4)
    s[2, 2], s[2, 3] = step, k0
    return np.asarray(affine, np.float64) @ s, s


# ====================================================================================================================
# Resampling helpers (numpy; the dataset has torch equivalents)
# ====================================================================================================================
def warp_to_ref(aux_arr: np.ndarray, aux_to_ref: np.ndarray, ref_shape: Sequence[int], order: int = 0) -> np.ndarray:
    """Resample an aux ``[Z,H,W]`` array onto the ref ``[Z,H,W]`` grid given voxel(aux)->voxel(ref)."""
    from scipy.ndimage import map_coordinates

    Z, H, W = (int(s) for s in ref_shape)
    zz, yy, xx = np.meshgrid(np.arange(Z), np.arange(H), np.arange(W), indexing="ij")
    v = np.stack([xx.ravel(), yy.ravel(), zz.ravel(), np.ones(xx.size)]).astype(np.float64)
    u = np.linalg.inv(aux_to_ref) @ v
    coords = np.stack([u[2], u[1], u[0]])  # (z, y, x) array index order
    out = map_coordinates(np.asarray(aux_arr, np.float32), coords, order=order, mode="constant", cval=0.0,
                          prefilter=False)
    return out.reshape(Z, H, W)


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a) > 0.5, np.asarray(b) > 0.5
    s = int(a.sum()) + int(b.sum())
    return 1.0 if s == 0 else 2.0 * float((a & b).sum()) / s


# ====================================================================================================================
# Rigid registration
# ====================================================================================================================
def _orthonormal(m: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(m)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r


def _frame(ref_affine: np.ndarray, ref_shape_zyx: Sequence[int]) -> np.ndarray:
    """4x4 world -> reference-slice frame (origin at the ref grid centre, axes = ref voxel axes)."""
    a = np.asarray(ref_affine, np.float64)
    sp = spacing_from_affine(a)
    r = _orthonormal(a[:3, :3] / sp)
    Z, H, W = ref_shape_zyx
    c = (a @ np.array([(W - 1) / 2.0, (H - 1) / 2.0, (Z - 1) / 2.0, 1.0]))[:3]
    q = np.eye(4)
    q[:3, :3] = r.T
    q[:3, 3] = -r.T @ c
    return q


def _to_sitk(arr_zyx: np.ndarray, affine: np.ndarray, q: np.ndarray, dtype=np.float32):
    import SimpleITK as sitk

    a = q @ np.asarray(affine, np.float64)  # voxel -> frame
    sp = spacing_from_affine(a)
    img = sitk.GetImageFromArray(np.ascontiguousarray(arr_zyx, dtype=dtype))
    img.SetSpacing([float(s) for s in sp])
    img.SetOrigin([float(v) for v in a[:3, 3]])
    d = a[:3, :3] / sp
    try:
        img.SetDirection([float(v) for v in d.ravel()])
    except RuntimeError:
        img.SetDirection([float(v) for v in _orthonormal(d).ravel()])
    return img


def _euler_matrix(t) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = np.asarray(t.GetMatrix(), np.float64).reshape(3, 3)
    c = np.asarray(t.GetCenter(), np.float64)
    m[:3, 3] = np.asarray(t.GetTranslation(), np.float64) + c - m[:3, :3] @ c
    return m


def register_rigid(aux_img: np.ndarray, ref_img: np.ndarray, aux_affine: np.ndarray, ref_affine: np.ndarray,
                   ref_head: Optional[np.ndarray] = None, time_limit_s: float = 30.0, seed: int = 2026,
                   return_info: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """Rigid registration of the aux volume onto the ref volume (both ``[Z,H,W]`` arrays with RAS affines).

    Returns the 4x4 voxel(aux)->voxel(ref) matrix (and an info dict when ``return_info``). When the registration is not
    accepted by the label-free checks the pure-affine matrix ``inv(ref_affine) @ aux_affine`` is returned and
    ``info['accepted']`` is False.
    """
    import SimpleITK as sitk

    t_start = time.time()
    aff_only = affine_only_aux_to_ref(aux_affine, ref_affine)
    q = _frame(ref_affine, ref_img.shape)
    fixed_full = _to_sitk(ref_img, ref_affine, q)
    moving_full = _to_sitk(aux_img, aux_affine, q)
    mask_full = None
    if ref_head is not None and np.asarray(ref_head).any():
        mask_full = _to_sitk(np.asarray(ref_head) > 0, ref_affine, q, dtype=np.uint8)
    tx = sitk.Euler3DTransform()
    tx.SetCenter((0.0, 0.0, 0.0))
    info: Dict[str, Any] = {"levels": [], "accepted": False}
    stopped = {"timeout": False}

    def make_method(weights: Sequence[float], iters: int, lr: float, frac: float) -> "sitk.ImageRegistrationMethod":
        r = sitk.ImageRegistrationMethod()
        r.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
        r.SetMetricSamplingStrategy(r.RANDOM)
        r.SetMetricSamplingPercentage(frac, seed)
        # The pre-computed (smoothed) image-gradient filter gives wrong gradients on 6.5 mm slices (the optimiser
        # walked uphill in tests); on-the-fly central differences behave.
        r.SetMetricUseMovingImageGradientFilter(False)
        r.SetMetricUseFixedImageGradientFilter(False)
        r.SetInterpolator(sitk.sitkLinear)
        r.SetOptimizerAsRegularStepGradientDescent(learningRate=lr, minStep=1e-3, numberOfIterations=iters,
                                                   relaxationFactor=0.6, gradientMagnitudeTolerance=1e-6)
        r.SetOptimizerScalesFromPhysicalShift()
        r.SetOptimizerWeights(list(weights))

        def cb() -> None:
            if time.time() - t_start > time_limit_s:
                stopped["timeout"] = True
                r.StopRegistration()
        r.AddCommand(sitk.sitkIterationEvent, cb)
        return r

    def metric(fixed, moving, mask, transform) -> float:
        r = sitk.ImageRegistrationMethod()
        r.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
        r.SetMetricSamplingStrategy(r.RANDOM)
        r.SetMetricSamplingPercentage(0.1, seed + 1)
        r.SetInterpolator(sitk.sitkLinear)
        if mask is not None:
            r.SetMetricFixedMask(mask)
        r.SetInitialTransform(transform, inPlace=False)
        return float(r.MetricEvaluate(fixed, moving))

    m_identity = metric(fixed_full, moving_full, mask_full, sitk.Euler3DTransform(tx))
    # (in-plane shrink, weights for (rx, ry, rz, tx, ty, tz), iterations, learning rate, sampling fraction)
    plan = [(4, [0, 0, 1, 1, 1, 1], 100, 1.0, 0.3), (2, [0, 0, 1, 1, 1, 1], 60, 0.5, 0.12),
            (1, [1, 1, 1, 1, 1, 1], 30, 0.25, 0.05)]
    for shrink, weights, iters, lr, frac in plan:
        if stopped["timeout"]:
            break
        if shrink > 1:
            fixed = sitk.BinShrink(fixed_full, [shrink, shrink, 1])
            moving = sitk.BinShrink(moving_full, [shrink, shrink, 1])
            mask = sitk.BinShrink(mask_full, [shrink, shrink, 1]) if mask_full is not None else None
            if mask is not None:
                mask = sitk.Cast(mask > 0, sitk.sitkUInt8)
        else:
            fixed, moving, mask = fixed_full, moving_full, mask_full
        r = make_method(weights, iters, lr, frac)
        if mask is not None:
            r.SetMetricFixedMask(mask)
        r.SetInitialTransform(tx, inPlace=True)
        try:
            r.Execute(sitk.Cast(fixed, sitk.sitkFloat32), sitk.Cast(moving, sitk.sitkFloat32))
        except RuntimeError as e:  # e.g. too few samples inside the mask at a coarse level
            info["levels"].append({"shrink": shrink, "error": str(e)[:200]})
            continue
        info["levels"].append({"shrink": shrink, "iters": r.GetOptimizerIteration(),
                               "metric": float(r.GetMetricValue()), "stop": r.GetOptimizerStopConditionDescription()[:120]})
    par = list(tx.GetParameters())  # (rx, ry, rz, tx, ty, tz) in the ref-slice frame
    out_of_plane = max(abs(math.degrees(par[0])), abs(math.degrees(par[1])))
    if out_of_plane > MAX_OUTPLANE_ROT_DEG:  # keep only the in-plane solution
        tx.SetParameters([0.0, 0.0] + par[2:])
        info["outplane_rotation_reset_deg"] = out_of_plane
        par = list(tx.GetParameters())
    m_final = metric(fixed_full, moving_full, mask_full, tx)
    m_fm = _euler_matrix(tx)  # frame(ref) point -> frame(aux) point
    reg = np.linalg.inv(ref_affine) @ np.linalg.inv(q) @ np.linalg.inv(m_fm) @ q @ np.asarray(aux_affine, np.float64)
    trans = float(np.linalg.norm(par[3:]))
    info.update(params_rad_mm=[float(p) for p in par], rot_inplane_deg=abs(math.degrees(par[2])),
                rot_outplane_deg=max(abs(math.degrees(par[0])), abs(math.degrees(par[1]))), translation_mm=trans,
                metric_identity=m_identity, metric_final=m_final, timeout=stopped["timeout"],
                seconds=round(time.time() - t_start, 2))
    ok = (np.isfinite(m_final) and m_final < m_identity - 1e-4 and info["rot_inplane_deg"] <= MAX_INPLANE_ROT_DEG
          and info["rot_outplane_deg"] <= MAX_OUTPLANE_ROT_DEG and trans <= MAX_TRANSLATION_MM)
    info["accepted"] = bool(ok)
    info["rigid_matrix"] = reg.tolist()
    mat = reg if ok else aff_only
    return (mat, info) if return_info else mat


# ====================================================================================================================
# Per-case precompute
# ====================================================================================================================
def _pick_pair(cohort: str, case_id: str) -> Optional[Tuple[str, str]]:
    """(ref seq_file, aux seq_file) of a case, chosen like ``VSDataset(sequences=('T1','T2'), require_mask=True)``:
    per family the first LABELLED member, else the first member present."""
    d = case_dir(cohort, case_id)
    files = {p.stem: p for p in d.glob("*.npz") if not p.stem.startswith("xref__")}
    seqs: Dict[str, str] = {}
    labelled: Dict[str, str] = {}
    for stem, p in sorted(files.items()):
        z = load_npz(p, keys=["seq", "qc"])
        s = str(z.get("seq", stem))
        seqs.setdefault(s, stem)
        if "mask_vol_ml" in json.loads(z.get("qc", "{}") or "{}"):
            labelled.setdefault(s, stem)

    def first(fam: Sequence[str]) -> Optional[str]:
        return next((labelled[s] for s in fam if s in labelled), None) or next((seqs[s] for s in fam if s in seqs), None)

    ref, aux = first(SEQ_FAMILIES["T1"]), first(SEQ_FAMILIES["T2"])
    return (ref, aux) if (ref and aux) else None


def _itk_point_map(path: str) -> np.ndarray:
    """4x4 point map of an ITK (affine/rigid) transform file, in the file's (LPS) world."""
    import SimpleITK as sitk

    t = sitk.ReadTransform(str(path))
    if t.GetName() == "CompositeTransform":
        t = sitk.CompositeTransform(t).GetNthTransform(0)
    try:
        t = sitk.AffineTransform(t)
    except RuntimeError:
        pass
    A = np.asarray(t.GetMatrix(), np.float64).reshape(3, 3)
    c = np.asarray(t.GetCenter(), np.float64)
    m = np.eye(4)
    m[:3, :3] = A
    m[:3, 3] = np.asarray(t.GetTranslation(), np.float64) + c - A @ c
    return m


def vsseg_world_t1_from_t2(case_id: str) -> Tuple[np.ndarray, str]:
    """RAS world map T2 point -> T1 point of a ``vsseg`` case from the shipped ``t1_to_t2.tfm`` (LPS point map T2->T1)."""
    from .common import PROC_ROOT, PUBLIC_COHORTS

    pid, tp = case_id.rsplit("_tp", 1)
    p = PROC_ROOT / PUBLIC_COHORTS["vsseg"] / pid / f"tp{tp}" / "t1_to_t2.tfm"
    f = np.diag([-1.0, -1.0, 1.0, 1.0])
    return f @ _itk_point_map(str(p)) @ f, str(p)


def register_case_tfm(cohort: str, case_id: str, force: bool = False) -> Dict[str, Any]:
    """``vsseg``: aux_to_ref.json from the shipped registration (same schema as ``register_case``)."""
    out = case_dir(cohort, case_id) / "aux_to_ref.json"
    if out.exists() and not force:
        return json.loads(out.read_text())
    pair = _pick_pair(cohort, case_id)
    if pair is None:
        return {"case_id": case_id, "status": "no_pair"}
    ref_f, aux_f = pair
    ref = load_npz(case_dir(cohort, case_id) / f"{ref_f}.npz")
    aux = load_npz(case_dir(cohort, case_id) / f"{aux_f}.npz")
    a_ref, a_aux = np.asarray(ref["affine"], np.float64), np.asarray(aux["affine"], np.float64)
    w, src = vsseg_world_t1_from_t2(case_id)
    a0 = affine_only_aux_to_ref(a_aux, a_ref)
    m = np.linalg.inv(a_ref) @ w @ a_aux
    m_inv = np.linalg.inv(a_ref) @ np.linalg.inv(w) @ a_aux  # wrong direction, diagnostic only
    lq: Dict[str, Any] = {"tolerance": LABEL_QC_TOL}
    if "mask" in ref and "mask" in aux:
        lq["dice_affine_only"] = dice(warp_to_ref(aux["mask"], a0, ref["mask"].shape, 0), ref["mask"])
        lq["dice_rigid"] = dice(warp_to_ref(aux["mask"], m, ref["mask"].shape, 0), ref["mask"])
        lq["dice_inverse_direction"] = dice(warp_to_ref(aux["mask"], m_inv, ref["mask"].shape, 0), ref["mask"])
        lq["worse_by_gt_tol"] = bool(lq["dice_rigid"] < lq["dice_affine_only"] - LABEL_QC_TOL)
    r = w[:3, :3]
    rot = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(r) - 1) / 2))))
    rec: Dict[str, Any] = {
        "version": REG_VERSION, "ts": utc_now(), "cohort": cohort_id(cohort), "case_id": case_id,
        "ref_seq_file": ref_f, "aux_seq_file": aux_f, "ref_seq": ref["seq"], "aux_seq": aux["seq"],
        "convention": "voxel(aux)->voxel(ref); voxel index order (x=W, y=H, z=Z)",
        "affine_only": a0.tolist(), "rigid": m.tolist(),
        "reg_info": {"source": "vsseg_tfm", "file": src, "accepted": True, "rotation_deg": rot,
                     "translation_mm": float(np.linalg.norm(w[:3, 3])), "seconds": 0.0, "timeout": False},
        "selected_labelfree": "rigid", "selected_labelqc": "rigid", "label_qc": lq}
    rec["matrix_labelfree"] = rec["matrix_labelqc"] = rec["rigid"]
    for suf in ("labelfree", "labelqc"):
        rec[f"world_ref_from_aux_{suf}"] = w.tolist()
    rec["world_ref_from_aux"] = w.tolist()
    rec["aux_to_ref"] = rec["matrix_labelfree"]
    rec["ref_affine"], rec["aux_affine"] = a_ref.tolist(), a_aux.tolist()
    rec["status"] = "ok"
    write_json_atomic(out, rec)
    return rec


def register_case(cohort: str, case_id: str, force: bool = False, time_limit_s: float = 30.0,
                  labelfree_only: bool = False) -> Dict[str, Any]:
    out = case_dir(cohort, case_id) / "aux_to_ref.json"
    if out.exists() and not force:
        return json.loads(out.read_text())
    pair = _pick_pair(cohort, case_id)
    if pair is None:
        return {"case_id": case_id, "status": "no_pair"}
    ref_f, aux_f = pair
    ref = load_npz(case_dir(cohort, case_id) / f"{ref_f}.npz")
    aux = load_npz(case_dir(cohort, case_id) / f"{aux_f}.npz")
    rec: Dict[str, Any] = {"version": REG_VERSION, "ts": utc_now(), "cohort": cohort_id(cohort), "case_id": case_id,
                           "ref_seq_file": ref_f, "aux_seq_file": aux_f, "ref_seq": ref["seq"], "aux_seq": aux["seq"],
                           "convention": "voxel(aux)->voxel(ref); voxel index order (x=W, y=H, z=Z)"}
    a0 = affine_only_aux_to_ref(aux["affine"], ref["affine"])
    rec["affine_only"] = a0.tolist()
    try:
        _, info = register_rigid(aux["image"].astype(np.float32), ref["image"].astype(np.float32), aux["affine"],
                                 ref["affine"], ref_head=ref.get("head"), time_limit_s=time_limit_s, return_info=True)
        rec["rigid"] = info.pop("rigid_matrix")
        rec["reg_info"] = info
        rec["selected_labelfree"] = "rigid" if info["accepted"] else "affine_only"
    except Exception as e:
        rec["rigid"] = None
        rec["reg_info"] = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=3)[-400:]}
        rec["selected_labelfree"] = "affine_only"
    # label QC (diagnostic + fallback): Dice(warped aux mask, ref mask) on the ref grid
    lq: Dict[str, Any] = {"tolerance": LABEL_QC_TOL}
    if "mask" in ref and "mask" in aux:
        lq["dice_affine_only"] = dice(warp_to_ref(aux["mask"], a0, ref["mask"].shape, 0), ref["mask"])
        if rec["rigid"] is not None:
            lq["dice_rigid"] = dice(warp_to_ref(aux["mask"], np.asarray(rec["rigid"]), ref["mask"].shape, 0),
                                    ref["mask"])
            lq["worse_by_gt_tol"] = bool(lq["dice_rigid"] < lq["dice_affine_only"] - LABEL_QC_TOL)
    rec["label_qc"] = lq
    sel = rec["selected_labelfree"]
    if sel == "rigid" and lq.get("worse_by_gt_tol") and not labelfree_only:
        sel = "affine_only"
    rec["selected_labelqc"] = sel
    rec["labelfree_only"] = bool(labelfree_only)
    rec["matrix_labelfree"] = rec[rec["selected_labelfree"]]
    rec["matrix_labelqc"] = rec[sel]
    # world-space versions (RAS mm, maps an aux/T2 world point to the ref/T1 world point) for consumers working on the
    # native NIfTI grids: world_ref_from_aux = A_ref . M . A_aux^-1. The un-suffixed key is label-free.
    a_ref, a_aux = np.asarray(ref["affine"], np.float64), np.asarray(aux["affine"], np.float64)
    for suf, key in (("labelfree", "matrix_labelfree"), ("labelqc", "matrix_labelqc")):
        rec[f"world_ref_from_aux_{suf}"] = (a_ref @ np.asarray(rec[key]) @ np.linalg.inv(a_aux)).tolist()
    rec["world_ref_from_aux"] = rec["world_ref_from_aux_labelfree"]
    rec["aux_to_ref"] = rec["matrix_labelfree"]
    rec["ref_affine"], rec["aux_affine"] = a_ref.tolist(), a_aux.tolist()
    rec["status"] = "ok"
    write_json_atomic(out, rec)
    return rec


def _register_star(args: Tuple[str, str, bool, bool]) -> Dict[str, Any]:
    cohort, case_id, force, lf_only = args
    try:
        if cohort_id(cohort) == "vsseg":
            r = register_case_tfm(cohort, case_id, force)
        else:
            r = register_case(cohort, case_id, force, labelfree_only=lf_only)
    except Exception as e:
        r = {"case_id": case_id, "status": "error", "error": f"{type(e).__name__}: {e}"}
    keep = ("case_id", "status", "selected_labelfree", "selected_labelqc", "error")
    s = {k: r.get(k) for k in keep}
    s.update({k: r.get("reg_info", {}).get(k) for k in ("seconds", "timeout", "rot_inplane_deg", "rot_outplane_deg",
                                                        "translation_mm", "metric_identity", "metric_final")})
    s.update({k: r.get("label_qc", {}).get(k) for k in ("dice_affine_only", "dice_rigid", "worse_by_gt_tol",
                                                         "dice_inverse_direction")})
    s.update(source=r.get("reg_info", {}).get("source", "sitk_rigid"), ref_seq_file=r.get("ref_seq_file"),
             aux_seq_file=r.get("aux_seq_file"))
    return s


def register_cohort(cohort: str, workers: int = 24, force: bool = False, only: Sequence[str] = (),
                    labelfree_only: bool = False) -> List[Dict]:
    import pandas as pd

    cid = cohort_id(cohort)
    root = CACHE_ROOT / cid
    cases = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("_"))
    if only:
        cases = [c for c in cases if c in set(only)]
    t0 = time.time()
    with get_context("spawn").Pool(max(1, min(workers, 24)), initializer=worker_init_single_thread) as pool:
        rows = []
        for i, r in enumerate(pool.imap_unordered(_register_star, [(cid, c, force, labelfree_only) for c in cases],
                                                  chunksize=1)):
            rows.append(r)
            if (i + 1) % 100 == 0:
                print(f"[register:{cid}] {i + 1}/{len(cases)} ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows).sort_values("case_id")
    for col in ("dice_affine_only", "dice_rigid", "dice_inverse_direction", "seconds"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df.to_csv(root / "registration_index.csv", index=False)
    ok = df[df.status == "ok"]
    summ = {"cohort": cid, "ts": utc_now(), "n_cases": int(len(df)), "n_ok": int(len(ok)),
            "n_no_pair": int((df.status == "no_pair").sum()), "n_error": int((df.status == "error").sum()),
            "n_rigid_labelfree": int((ok.selected_labelfree == "rigid").sum()),
            "n_rigid_labelqc": int((ok.selected_labelqc == "rigid").sum()),
            "n_label_worse_gt_tol": int(ok.worse_by_gt_tol.fillna(False).astype(bool).sum()),
            "n_timeout": int(ok.timeout.fillna(False).astype(bool).sum()),
            "seconds_median": float(ok.seconds.median()) if len(ok) else None,
            "n_with_both_labels": int(ok.dice_affine_only.notna().sum()) if len(ok) else 0,
            "dice_affine_only_mean_all": float(ok.dice_affine_only.mean()) if len(ok) else None,
            "dice_labelfree_mean_all": float(np.nanmean(np.where(ok.selected_labelfree == "rigid", ok.dice_rigid,
                                                                 ok.dice_affine_only))) if len(ok) else None,
            "dice_labelqc_mean_all": float(np.nanmean(np.where(ok.selected_labelqc == "rigid", ok.dice_rigid,
                                                               ok.dice_affine_only))) if len(ok) else None,
            "wall_seconds": round(time.time() - t0, 1), "labelfree_only": bool(labelfree_only),
            "sources": {str(k): int(v) for k, v in ok.source.value_counts().items()} if len(ok) else {},
            "n_dice_rigid_better": int((ok.dice_rigid > ok.dice_affine_only + 1e-6).sum()) if len(ok) else 0,
            "n_dice_rigid_worse": int((ok.dice_rigid < ok.dice_affine_only - 1e-6).sum()) if len(ok) else 0}
    if "dice_inverse_direction" in ok and ok.dice_inverse_direction.notna().any():
        summ["dice_inverse_direction_mean_all"] = float(ok.dice_inverse_direction.mean())
    summ = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in summ.items()}
    write_json_atomic(root / "registration_summary.json", summ)
    print(json.dumps(summ, indent=1), flush=True)
    return rows


def verify_registration(cohort: str, n: int = 30, seed: int = 2026) -> Dict[str, Any]:
    """Label Dice of warped aux mask vs ref mask, affine-only vs rigid, on ``n`` random registered cases."""
    import pandas as pd

    cid = cohort_id(cohort)
    root = CACHE_ROOT / cid
    df = pd.read_csv(root / "registration_index.csv")
    df = df[(df.status == "ok") & df.dice_rigid.notna()]
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(df.case_id.to_numpy(), size=min(n, len(df)), replace=False).tolist())
    s = df.set_index("case_id").loc[pick]
    d0, d1 = s.dice_affine_only.to_numpy(float), s.dice_rigid.to_numpy(float)
    dq = np.where(s.selected_labelqc == "rigid", d1, d0)
    dl = np.where(s.selected_labelfree == "rigid", d1, d0)
    worse = s[d1 < d0 - LABEL_QC_TOL]
    res = {"cohort": cid, "ts": utc_now(), "n": len(pick), "cases": pick, "seed": seed,
           "dice_affine_only_mean": float(d0.mean()), "dice_rigid_raw_mean": float(d1.mean()),
           "dice_labelfree_selected_mean": float(dl.mean()), "dice_labelqc_selected_mean": float(dq.mean()),
           "dice_affine_only_median": float(np.median(d0)), "dice_labelqc_selected_median": float(np.median(dq)),
           "n_rigid_better": int((d1 > d0 + 1e-6).sum()), "n_rigid_worse": int((d1 < d0 - 1e-6).sum()),
           "flagged_worse_gt_0p05": worse.index.tolist(),
           "per_case": [{"case_id": c, "dice_affine_only": float(a), "dice_rigid": float(b),
                         "selected_labelfree": sl, "selected_labelqc": sq}
                        for c, a, b, sl, sq in zip(pick, d0, d1, s.selected_labelfree, s.selected_labelqc)],
           "pass_not_decreased": bool(dq.mean() >= d0.mean() - 1e-9 and (dq >= d0 - LABEL_QC_TOL - 1e-9).all())}
    write_json_atomic(root / "verify_registration.json", res)
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["register", "verify", "all"])
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--labelfree-only", action="store_true",
                    help="label-QC choice = label-free choice (no GT-label-informed selection)")
    a = ap.parse_args(argv)
    cid = cohort_id(a.cohort)
    if a.stage in ("register", "all"):
        register_cohort(cid, a.workers, a.force, [s for s in a.only.split(",") if s], a.labelfree_only)
    if a.stage in ("verify", "all"):
        r = verify_registration(cid, a.n)
        print(json.dumps({k: v for k, v in r.items() if k != "per_case"}, indent=1))
        log_event("milestone" if r["pass_not_decreased"] else "warn", "info" if r["pass_not_decreased"] else "warn",
                  f"T2->T1 rigid registration ({cid}) check on {r['n']} random cases",
                  f"T2->T1 rigid registration ({cid}) check on {r['n']} random cases: label Dice affine-only "
                  f"{r['dice_affine_only_mean']:.3f} -> registered {r['dice_labelqc_selected_mean']:.3f}; "
                  f"{len(r['flagged_worse_gt_0p05'])} cases worse by >0.05 fall back to affine-only")
    return 0


if __name__ == "__main__":
    sys.exit(main())
