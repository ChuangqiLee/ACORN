"""Source subsets and target volumes.

``enumerate_subsets(families)`` lists every non-empty subset (2^K - 1: 15 for K = 4, 7 for K = 3) in a fixed order
(by size, then by the canonical family order), so subset indices are stable across runs and datasets of equal K.
``target_volumes(label, affine, regions)`` returns region volumes in mL from a label map on its own grid.
"""
from __future__ import annotations

from itertools import combinations
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np


def enumerate_subsets(families: Sequence[str]) -> List[Tuple[str, ...]]:
    fams = tuple(families)
    if len(set(fams)) != len(fams):
        raise ValueError(f"duplicate families: {fams}")
    return [c for r in range(1, len(fams) + 1) for c in combinations(fams, r)]


def subset_name(subset: Iterable[str]) -> str:
    return "+".join(subset)


def subset_mask(subset: Iterable[str], families: Sequence[str]) -> np.ndarray:
    """Boolean ``[K]`` mask in the canonical family order (True = source present)."""
    s = set(subset)
    unknown = s - set(families)
    if unknown:
        raise ValueError(f"unknown families {sorted(unknown)}; expected a subset of {tuple(families)}")
    return np.array([f in s for f in families], dtype=bool)


def mask_to_subset(mask: Sequence[bool], families: Sequence[str]) -> Tuple[str, ...]:
    return tuple(f for f, m in zip(families, mask) if m)


def voxel_volume_ml(affine: np.ndarray) -> float:
    return float(abs(np.linalg.det(np.asarray(affine, np.float64)[:3, :3]))) / 1000.0


def target_volumes(label: np.ndarray, affine: np.ndarray, regions: Mapping[str, Sequence[int]]) -> Dict[str, float]:
    """Region volumes (mL) of an integer label map: voxel count of the classes in each region x voxel volume."""
    lab = np.asarray(label)
    counts = np.bincount(lab.ravel().astype(np.int64), minlength=int(max(max(c) for c in regions.values())) + 1)
    vv = voxel_volume_ml(affine)
    return {r: float(sum(int(counts[c]) for c in cls if c < counts.size)) * vv for r, cls in regions.items()}


def region_masks(label: np.ndarray, regions: Mapping[str, Sequence[int]]) -> Dict[str, np.ndarray]:
    lab = np.asarray(label)
    return {r: np.isin(lab, np.asarray(cls)).astype(np.uint8) for r, cls in regions.items()}


# ====================================================================================================================
# Subset codes and training-time draws
# ====================================================================================================================
def subset_code(subset: Iterable[str], families: Sequence[str]) -> int:
    """c = sum 2^k over the members (bit k = ``families[k]``); the availability-embedding index is c - 1."""
    m = subset_mask(subset, families)
    return int(sum(1 << k for k, v in enumerate(m) if v))


def subset_from_code(code: int, families: Sequence[str]) -> Tuple[str, ...]:
    if not 0 < int(code) < (1 << len(families)):
        raise ValueError(f"code {code} outside 1..{(1 << len(families)) - 1}")
    return tuple(f for k, f in enumerate(families) if int(code) & (1 << k))


def subset_bits(subset: Iterable[str], families: Sequence[str]) -> str:
    """K-character string in canonical order, e.g. '0101' = t1c+t2f for (t1n, t1c, t2w, t2f)."""
    return "".join("1" if v else "0" for v in subset_mask(subset, families))


def _as_mask(avail: Sequence, families: Sequence[str] = None) -> np.ndarray:
    a = np.asarray(avail)
    if a.dtype == bool or a.dtype.kind in "iu":
        return a.astype(bool)
    if families is None:
        raise ValueError("family names need the canonical family order")
    return subset_mask(list(a), families)


def draw_uniform_subset(avail: Sequence, rng: np.random.Generator) -> np.ndarray:
    """Uniform draw over the 2^n - 1 non-empty subsets of the available families (bool ``[K]`` mask in, mask out).

    c' ~ U{1 .. 2^n - 1}, bit j of c' -> j-th available position: the numpy twin of
    ``anvs.models.baselines.mmfusion_common.draw_training_subset`` (same law; n <= 1 returns the input)."""
    a = _as_mask(avail)
    idx = np.flatnonzero(a)
    if idx.size <= 1:
        return a.copy()
    code = int(rng.integers(1, (1 << idx.size)))  # 1 .. 2^n - 1
    out = np.zeros_like(a)
    for j, k in enumerate(idx):
        if code & (1 << j):
            out[k] = True
    return out


def draw_withheld(avail: Sequence, rng: np.random.Generator) -> np.ndarray:
    """CXD student withholding: W uniform over the 2^n - 2 non-empty proper subsets of the present set S (n >= 2), so
    the kept set S \\ W is uniform over the non-empty proper subsets of S. Returns the bool ``[K]`` mask of W (all
    False when n < 2: no student pass)."""
    a = _as_mask(avail)
    idx = np.flatnonzero(a)
    out = np.zeros_like(a)
    if idx.size < 2:
        return out
    code = int(rng.integers(1, (1 << idx.size) - 1))  # 1 .. 2^n - 2
    for j, k in enumerate(idx):
        if code & (1 << j):
            out[k] = True
    return out
