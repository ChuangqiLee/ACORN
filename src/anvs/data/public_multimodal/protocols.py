"""Deterministic grid protocols for evaluation and the random mismatch augmentation for training.

Protocols (``plan(protocol, ...)`` -> ``{family: degrade_source kwargs}``; families not listed stay on their grid):

* ``coreg``      the native co-registered 1 mm grids (nothing degraded).
* ``thick5``     every non-reference family re-sliced to 5 mm in its native (axial) orientation, box profile, no tilt,
                 exact re-slice; offset U[0, 5) mm from ``default_rng([case_seed, 5, k])`` (k = family index).
* ``unaligned``  t1n sagittal 4 mm; t2w coronal 5 mm, 10 deg tilt; t2f axial 6 mm, 15 deg tilt; box profile, 1 mm
                 in-plane (the thin grid), default tilt axis; offsets from ``default_rng([case_seed, 7, k])``.
* ``c1``         calib and test only: the fixed per-case lists
                 ``data/splits/public_multimodal/<dataset>_c1_degradations_v2.json`` (18 conditions per case; t2f, t1c
                 or both re-sliced to 3 / 5 / 7 mm axial, tilt 0 / 10 deg about world R). These lists re-slice the
                 reference family t1c too; see ``kfam_dataset`` for how the label grid is kept.

``case_seed(case_id)`` is the C1 seed: ``int(sha256(case_id).hexdigest()[:16], 16) mod 2**63``.

Offsets are defined on the **released (native) grid**, as ``degrade_source`` would apply them to the arrays that
``PublicMultiSourceDataset.load`` returns. The cache reorients and crops, which moves the first slice; ``anchored_offset``
converts an offset so that the slab planes land at the same world positions on the cached grid (exact for both the
permutation path and the rotated-thin-grid path; the in-plane sampling lattice of a rotated grid may differ by a
sub-voxel shift).
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..degrade import DEFAULT_RESOLUTION_SIM, PROFILES
from .geometry import _rotated_thin_grid, slice_normal, spacing, target_normal, z_positions

PROJECT_ROOT = Path(__file__).resolve().parents[4]
SPLITS_DIR = PROJECT_ROOT / "data/splits/public_multimodal"

PROTOCOLS: Dict[str, Tuple[str, ...]] = {
    "brats2024_gli": ("coreg", "thick5", "unaligned", "c1"),
    "msd_task01": ("coreg", "thick5", "unaligned", "c1"),
    "isles2022": ("native", "flair5"),
}
DEFAULT_PROTOCOL = {"brats2024_gli": "coreg", "msd_task01": "coreg", "isles2022": "native"}
C1_SPLITS = ("calib", "test")
_PROTO_CODE = {"thick5": 5, "unaligned": 7, "flair5": 9}
UNALIGNED = {"t1n": {"orientation": "sagittal", "thickness_mm": 4.0, "tilt_deg": 0.0},
             "t2w": {"orientation": "coronal", "thickness_mm": 5.0, "tilt_deg": 10.0},
             "t2f": {"orientation": "axial", "thickness_mm": 6.0, "tilt_deg": 15.0}}

#: training mismatch augmentation; identical for every method
DEFAULT_MISMATCH: Dict[str, Any] = {
    "p_sample": 0.5, "p_family": 0.5, "thickness": (2.0, 7.0), "orientations": ("native", "coronal", "sagittal"),
    "p_tilt": 0.5, "tilt_deg": (0.0, 20.0), "profiles": tuple(DEFAULT_RESOLUTION_SIM["profiles"]),
    "profile_p": tuple(DEFAULT_RESOLUTION_SIM["profile_p"]), "gap_frac": tuple(DEFAULT_RESOLUTION_SIM["gap_frac"]),
    "trapezoid_ramp": tuple(DEFAULT_RESOLUTION_SIM["trapezoid_ramp"]),
}


def case_seed(case_id: str) -> int:
    return int(hashlib.sha256(case_id.encode("utf-8")).hexdigest()[:16], 16) % (2 ** 63)


# ====================================================================================================================
# C1 condition lists
# ====================================================================================================================
@lru_cache(maxsize=4)
def load_c1(dataset: str, version: str = "v2") -> Dict[str, Any]:
    p = SPLITS_DIR / f"{dataset}_c1_degradations_{version}.json"
    if not p.exists():
        raise FileNotFoundError(f"no C1 list for {dataset}: {p}")
    rec = json.loads(p.read_text())
    rec["_path"] = str(p)
    rec["_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return rec


def c1_conditions(dataset: str, case_id: str, version: str = "v2") -> List[Dict[str, Any]]:
    """The 18 C1 conditions of a calib or test case (``KeyError`` for any other case)."""
    rec = load_c1(dataset, version)
    for role in C1_SPLITS:
        if case_id in rec["cases"][role]:
            return rec["cases"][role][case_id]["conditions"]
    raise KeyError(f"{case_id} is not a calib/test case of the C1 list ({rec['_path']})")


# ====================================================================================================================
# Plans
# ====================================================================================================================
def plan(protocol: str, dataset: str, case_id: str, families: Sequence[str], ref_family: str,
         condition: Optional[int] = None, native_slice_mm: Optional[Mapping[str, float]] = None,
         c1_version: str = "v2") -> Dict[str, Any]:
    """``{'protocol', 'level', 'kwargs': {family: degrade_source kwargs}, 'anchor': 'native' | 'cache'}``."""
    if protocol not in PROTOCOLS.get(dataset, ()):
        raise ValueError(f"protocol {protocol!r} is not defined for {dataset}; known {PROTOCOLS.get(dataset)}")
    seed = case_seed(case_id)
    if protocol in ("coreg", "native"):
        return {"protocol": protocol, "level": protocol, "kwargs": {}, "anchor": "native"}
    if protocol == "thick5":
        kw = {}
        for k, f in enumerate(families):
            if f == ref_family:
                continue
            rng = np.random.default_rng([seed, _PROTO_CODE["thick5"], k])
            kw[f] = {"thickness_mm": 5.0, "orientation": "native", "tilt_deg": 0.0, "gap_mm": 0.0, "profile": "box",
                     "offset_mm": round(float(rng.uniform(0.0, 5.0)), 4)}
        return {"protocol": protocol, "level": "thick5", "kwargs": kw, "anchor": "native"}
    if protocol == "unaligned":
        kw = {}
        for k, f in enumerate(families):
            if f not in UNALIGNED or f == ref_family:
                continue
            u = UNALIGNED[f]
            rng = np.random.default_rng([seed, _PROTO_CODE["unaligned"], k])
            kw[f] = dict(u, gap_mm=0.0, profile="box", offset_mm=round(float(rng.uniform(0.0, u["thickness_mm"])), 4))
        return {"protocol": protocol, "level": "unaligned", "kwargs": kw, "anchor": "native"}
    if protocol == "c1":
        if condition is None:
            raise ValueError("protocol c1 needs a condition index (0..17) or level name")
        conds = c1_conditions(dataset, case_id, c1_version)
        c = next((x for x in conds if x["k"] == condition or x["level"] == condition), None)
        if c is None:
            raise KeyError(f"{case_id}: no C1 condition {condition!r}")
        return {"protocol": "c1", "level": c["level"], "k": c["k"], "kwargs": {f: dict(v) for f, v in c["kwargs"].items()},
                "anchor": "native"}
    if protocol == "flair5":
        kw = {}
        if native_slice_mm is not None and float(native_slice_mm.get("flair", 99.0)) <= 1.5:
            rng = np.random.default_rng([seed, _PROTO_CODE["flair5"], 0])
            kw["flair"] = {"thickness_mm": 5.0, "orientation": "native", "tilt_deg": 0.0, "gap_mm": 0.0, "profile": "box",
                           "offset_mm": round(float(rng.uniform(0.0, 5.0)), 4)}
        return {"protocol": protocol, "level": "flair5" if kw else "flair5_unchanged", "kwargs": kw, "anchor": "cache"}
    raise ValueError(protocol)


# ====================================================================================================================
# Slab anchoring (native grid -> cached grid)
# ====================================================================================================================
def slab_anchor(affine: np.ndarray, shape_zyx: Sequence[int], kw: Mapping[str, Any]) -> Tuple[np.ndarray, float, bool]:
    """(unit slice-axis direction u, lower edge e0 of the first thin slice along u, exact) of the thin grid that
    ``degrade_source(image, affine, **kw)`` integrates; slab k covers ``[e0 + offset + k pitch, ... + thickness)``."""
    A = np.asarray(affine, np.float64)
    n = target_normal(A, kw.get("orientation", "native"), float(kw.get("tilt_deg", 0.0)), kw.get("tilt_axis"))
    cos = np.abs((A[:3, :3] / spacing(A)).T @ n)
    a = int(np.argmax(cos))
    if cos[a] > 0.9995:
        col = A[:3, a]
        dz = float(np.linalg.norm(col))
        u = col / dz
        return u, float(u @ A[:3, 3]) - 0.5 * dz, True
    tm = float(kw.get("thin_mm") or spacing(A).min())
    aff_t, _ = _rotated_thin_grid(A, shape_zyx, n, tm)
    u = slice_normal(aff_t)
    return u, float(z_positions(aff_t, 1)[0]) - 0.5 * tm, False


def anchored_offset(native_affine: np.ndarray, native_shape_zyx: Sequence[int], cache_affine: np.ndarray,
                    cache_shape_zyx: Sequence[int], kw: Mapping[str, Any]) -> float:
    """Offset that puts the slabs of ``kw`` (defined on the native grid) at the same world planes on the cached grid."""
    t = float(kw["thickness_mm"])
    p = t + float(kw.get("gap_mm", 0.0))
    u_n, e_n, _ = slab_anchor(native_affine, native_shape_zyx, kw)
    u_c, e_c, _ = slab_anchor(cache_affine, cache_shape_zyx, kw)
    s = e_n + float(kw.get("offset_mm", 0.0))
    sigma = float(np.sign(u_n @ u_c))
    if abs(abs(float(u_n @ u_c)) - 1.0) > 1e-6:
        raise ValueError("native and cached slab directions differ; cannot anchor")
    start_c = s if sigma > 0 else -s - t
    return float((start_c - e_c) % p)


# ====================================================================================================================
# Training mismatch augmentation
# ====================================================================================================================
def mismatch_draw(rng: np.random.Generator, families: Sequence[str], ref_family: str,
                  params: Optional[Mapping[str, Any]] = None) -> Dict[str, Dict[str, Any]]:
    """Random re-slicing plan for one training sample: with ``p_sample`` the sample is mismatched, then each
    non-reference family independently with ``p_family``: thickness U[2, 7] mm, orientation uniform over
    native (axial) / coronal / sagittal, tilt U[0, 20] deg with p 0.5, profile / gap / ramp as
    ``anvs.data.degrade.DEFAULT_RESOLUTION_SIM``, offset U[0, pitch). The reference family is never degraded."""
    p = dict(DEFAULT_MISMATCH, **(params or {}))
    unknown = set(params or {}) - set(DEFAULT_MISMATCH)
    if unknown:
        raise ValueError(f"unknown mismatch_aug keys {sorted(unknown)}; known {sorted(DEFAULT_MISMATCH)}")
    out: Dict[str, Dict[str, Any]] = {}
    if rng.random() >= float(p["p_sample"]):
        return out
    profs = tuple(p["profiles"])
    pr = np.asarray(p["profile_p"], float)[:len(profs)]
    pr = pr / pr.sum()
    for f in families:
        if f == ref_family or rng.random() >= float(p["p_family"]):
            continue
        t = float(rng.uniform(*p["thickness"]))
        orient = str(p["orientations"][int(rng.integers(len(p["orientations"])))])
        tilt = float(rng.uniform(*p["tilt_deg"])) if rng.random() < float(p["p_tilt"]) else 0.0
        prof = str(profs[int(rng.choice(len(profs), p=pr))])
        if prof not in PROFILES:
            raise ValueError(prof)
        g = float(rng.uniform(*p["gap_frac"])) * t
        ramp = float(rng.uniform(*p["trapezoid_ramp"])) if prof == "trapezoid" else 0.4
        out[f] = {"thickness_mm": t, "orientation": orient, "tilt_deg": tilt, "gap_mm": g, "profile": prof,
                  "ramp": ramp, "offset_mm": float(rng.uniform(0.0, t + g))}
    return out
