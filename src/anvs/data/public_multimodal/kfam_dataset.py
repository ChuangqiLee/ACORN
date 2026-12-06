"""``KFamDataset``: K-family samples on native grids (BraTS 2024 GLI).

Implements the K-family sample contract (an additive extension of ``anvs.contracts``), the training crops and
augmentation, the training mismatch augmentation, the evaluation protocols (``protocols.py``: coreg / thick5 /
unaligned / c1) and the split roles train / calib / val / test (test refused unless ``allow_test=True``).

    from anvs.data.public_multimodal.kfam_dataset import KFamDataset, build_dataset, collate_list
    ds = KFamDataset("brats2024_gli", "train", mode="kfam_native", train=True)         # ACORN-K list batches
    ds = KFamDataset("brats2024_gli", "val", mode="kfam_resampled")                     # tensor models, coreg
    ds = KFamDataset("brats2024_gli", "calib", protocol="c1")                           # 18 items per case
    ds = KFamDataset("brats2024_gli", "test", allow_test=True)                          # reporting only

Sample keys: 'families', 'ref_family', 'sources' {f: SeqDict on its own grid, mask None except the reference},
'src_to_ref' {f: float64 [4,4] torch tensor, voxel(f, xyz) -> voxel(ref, xyz), identity for the reference}, 'avail'
bool [K], 'ref' is sources[ref_family] (the same dict object) with 'mask' [1,Z,H,W] = channel-0 region,
'region_masks' uint8 [R,Z,H,W], 'class_map' uint8 [1,Z,H,W]; 'aux' None, 'aux_to_ref' None, 'side' 0; 'image'
float32 [K,Z,H,W] in mode kfam_resampled (None in kfam_native); 'meta' with dataset, group_id, protocol, withhold,
subset, conditions {f: {thickness_mm, orientation, tilt_deg, gap_mm, profile, exact_reslice, spacing,
registration}}, targets_ml, z_crop, patch, aug. ``validate_sample`` passes on every sample.

Notes:
 * Outside a family's field of view the resampled stack ('image') holds 0, which equals the background value of the
   z-score over non-zero voxels. ``outside_fov_fill='min'`` fills with the family's minimum instead. A present
   channel is never identically zero (asserted in evaluation), so ``mmfusion_common.modality_availability`` works.
 * The C1 lists also re-slice the reference family t1c. The label grid stays the reference grid in every case. When
   the reference family is degraded, ``sources['t1c']`` (= ``ref``) holds the degraded t1c resampled back onto the
   reference grid (trilinear, outside = 0), so the identity map still holds, and two additional keys carry the
   genuine thick grid: ``sample['ref_native']`` = SeqDict of the degraded t1c on its own grid and
   ``sample['ref_native_to_ref']`` = float64 [4,4] voxel map onto the reference grid (both None otherwise);
   ``meta['conditions']['t1c']['resampled_to_ref'] = True``.
 * Training crops: families that share the reference grid and are not re-sliced are cropped with exactly the
   reference box (no margin), so their src_to_ref stays the identity (identity-warp skip, exact). Families on another
   grid get the footprint + (8, 8, 1) voxels; families re-sliced by the mismatch augmentation get the footprint + 8
   voxels on every axis (room for 7 mm slabs) before re-slicing.
 * The cache crops the non-zero brain box + 8 voxels and stores the z-score over non-zero voxels (background 0).
 Additional keys: 'ref_native', 'ref_native_to_ref'; meta keys 'split', 'condition', 'cond_key', 'registration',
 'mismatch', 'case_seed', 'empty_channels'.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from ..common import load_npz, slice_normal, spacing_from_affine, voxel_shift, worker_init_single_thread, z_positions
from .cache import REF_FAMILY, cache_root
from .geometry import degrade_source
from .protocols import (C1_SPLITS, DEFAULT_PROTOCOL, PROTOCOLS, anchored_offset, case_seed, load_c1, mismatch_draw,
                        plan as protocol_plan)
from .specs import SPLIT_ROLES, get_spec, load_manifest, split_cases
from .subsets import enumerate_subsets, subset_mask

PROJECT_ROOT = Path(__file__).resolve().parents[4]
SPLITS_DIR = PROJECT_ROOT / "data/splits/public_multimodal"
MODES = ("kfam_native", "kfam_resampled")
DEFAULT_REGIONS = {"brats2024_gli": ("WT", "TC", "ET"), "msd_task01": ("WT", "TC", "ET"), "isles2022": ("lesion",)}
#: training crops
DEFAULT_CROP = {"brats2024_gli": {"z_crop": (32, 48), "inplane_patch": (160, 160), "pad_multiple": None},
                "msd_task01": {"z_crop": (32, 48), "inplane_patch": (160, 160), "pad_multiple": None},
                "isles2022": {"z_crop": (24, 40), "inplane_patch": None, "pad_multiple": 16}}
#: = anvs.data.datasets.DEFAULT_AUG (copied: that module imports MONAI at import time)
DEFAULT_AUG: Dict[str, Any] = {
    "p_flip_lr": 0.5, "p_rotate": 0.5, "rot_deg": 15.0, "p_scale": 0.3, "scale": (0.9, 1.1),
    "p_gamma": 0.3, "gamma": (0.7, 1.5), "p_contrast": 0.3, "contrast": 0.15, "p_brightness": 0.3,
    "brightness": 0.1, "p_bezier": 0.3, "p_noise": 0.15, "noise_std": 0.1,
}
FOOTPRINT_MARGIN = (8, 8, 1)      # (x, y, z) voxels, other grids
DEGRADE_MARGIN = (8, 8, 8)        # (x, y, z) voxels, families re-sliced by the mismatch augmentation
WORLD_AXIS_NAMES = ("sagittal", "coronal", "axial")


# ====================================================================================================================
# Geometry helpers (torch). Copies of anvs.data.datasets._project_inplane / _inplane_world_transform / _warp_inplane /
# resample_to_ref (identical code; that module needs MONAI at import time).
# ====================================================================================================================
def _project_inplane(g: np.ndarray) -> np.ndarray:
    p = np.eye(4)
    p[:2, :2] = g[:2, :2]
    p[:2, 3] = g[:2, 3]
    return p


def _inplane_world_transform(ref_affine: np.ndarray, center_vox: np.ndarray, flip: bool, angle_rad: float,
                             scale: float) -> np.ndarray:
    a = np.asarray(ref_affine, np.float64)
    c = (a @ np.r_[center_vox, 1.0])[:3]
    n = slice_normal(a)
    ex = a[:3, 0] / np.linalg.norm(a[:3, 0])
    ex = ex - (ex @ n) * n
    ex /= np.linalg.norm(ex)
    ey = np.cross(n, ex)
    basis = np.stack([ex, ey, n], axis=1)
    cs, sn = math.cos(angle_rad), math.sin(angle_rad)
    local = np.array([[cs, -sn, 0.0], [sn, cs, 0.0], [0.0, 0.0, 1.0]]) @ np.diag([scale, scale, 1.0])
    if flip:
        local = local @ np.diag([-1.0, 1.0, 1.0])
    r = basis @ local @ basis.T
    w = np.eye(4)
    w[:3, :3] = r
    w[:3, 3] = c - r @ c
    return w


def _warp_inplane(arr: torch.Tensor, g2: np.ndarray, mode: str, padding: str) -> torch.Tensor:
    x = arr.float()
    x = x[None] if x.ndim == 3 else x
    C, Z, H, W = x.shape
    sx, sy = (2.0 / max(W - 1, 1)), (2.0 / max(H - 1, 1))
    nrm = np.array([[sx, 0, -1.0], [0, sy, -1.0], [0, 0, 1.0]])
    g = np.array([[g2[0, 0], g2[0, 1], g2[0, 3]], [g2[1, 0], g2[1, 1], g2[1, 3]], [0, 0, 1.0]])
    theta = (nrm @ g @ np.linalg.inv(nrm))[:2]
    th = torch.as_tensor(theta, dtype=torch.float32).unsqueeze(0)
    grid = F.affine_grid(th, [1, 1, H, W], align_corners=True).expand(Z, H, W, 2)
    out = F.grid_sample(x.permute(1, 0, 2, 3), grid, mode=mode, padding_mode=padding, align_corners=True)
    out = out.permute(1, 0, 2, 3)
    return out[0] if arr.ndim == 3 else out


def resample_to_ref(aux: torch.Tensor, aux_to_ref: np.ndarray, ref_shape: Sequence[int], mode: str = "bilinear",
                    padding: str = "zeros") -> torch.Tensor:
    """Trilinear/nearest resampling of a [Z',H',W'] (or [C,Z',H',W']) tensor onto the ref [Z,H,W] grid through
    voxel(src) -> voxel(ref) (align_corners voxel-centre convention, as the ``dual_resampled`` path of
    ``anvs.data.datasets``)."""
    Z, H, W = (int(s) for s in ref_shape)
    Za, Ha, Wa = aux.shape[-3:]
    inv = np.linalg.inv(np.asarray(aux_to_ref, np.float64))
    nrm = np.diag([2.0 / max(Wa - 1, 1), 2.0 / max(Ha - 1, 1), 2.0 / max(Za - 1, 1), 1.0])
    nrm[:3, 3] = -1.0
    m = torch.as_tensor(nrm @ inv, dtype=torch.float32)[:3]
    xs = torch.arange(W, dtype=torch.float32)[None, None, :, None] * m[:, 0]
    ys = torch.arange(H, dtype=torch.float32)[None, :, None, None] * m[:, 1]
    zs = torch.arange(Z, dtype=torch.float32)[:, None, None, None] * m[:, 2]
    grid = (xs + ys + zs + m[:, 3]).unsqueeze(0)
    if Za == 1:
        grid[..., 2] = torch.where(grid[..., 2].abs() < 1.0 + 1e-6, torch.zeros_like(grid[..., 2]), grid[..., 2] * 9)
    x = aux.float()[None, None] if aux.ndim == 3 else aux.float()[None]
    out = F.grid_sample(x, grid, mode=mode, padding_mode=padding, align_corners=True)
    return out[0, 0] if aux.ndim == 3 else out[0]


def _is_identity(m: np.ndarray, atol: float = 1e-6) -> bool:
    return bool(np.allclose(np.asarray(m, np.float64), np.eye(4), atol=atol))


def _crop_np(arr: np.ndarray, off_zyx: Sequence[int], size_zyx: Sequence[int], fill: float = 0.0,
             dtype: Any = np.float32) -> np.ndarray:
    """Crop (or pad, for negative offsets / oversize) a [Z,H,W] array (memory-mapped is fine) into a new array."""
    Z, H, W = arr.shape
    z0, y0, x0 = (int(v) for v in off_zyx)
    sz, sy, sx = (int(v) for v in size_zyx)
    out = np.full((sz, sy, sx), fill, dtype=dtype)
    zs, ys, xs = max(z0, 0), max(y0, 0), max(x0, 0)
    ze, ye, xe = min(z0 + sz, Z), min(y0 + sy, H), min(x0 + sx, W)
    if ze > zs and ye > ys and xe > xs:
        out[zs - z0:ze - z0, ys - y0:ye - y0, xs - x0:xe - x0] = arr[zs:ze, ys:ye, xs:xe]
    return out


def _shift(off_zyx: Sequence[int]) -> np.ndarray:
    return voxel_shift(off_zyx[2], off_zyx[1], off_zyx[0])


def _orientation_of(affine: np.ndarray) -> Tuple[str, float]:
    n = slice_normal(affine)
    a = int(np.argmax(np.abs(n)))
    return WORLD_AXIS_NAMES[a], float(np.degrees(np.arccos(min(1.0, abs(float(n[a]))))))


def _seqdict(image: torch.Tensor, affine: np.ndarray, seq: str, mask: Optional[torch.Tensor] = None) -> Dict[str, Any]:
    return {"image": image.float()[None].contiguous(), "mask": None if mask is None else mask.to(torch.uint8)[None].contiguous(),
            "occ": None, "affine": torch.as_tensor(np.asarray(affine, np.float64), dtype=torch.float64),
            "spacing": torch.as_tensor(spacing_from_affine(affine), dtype=torch.float32),
            "z_mm": torch.as_tensor(z_positions(affine, int(image.shape[0])), dtype=torch.float32), "seq": seq}


# ====================================================================================================================
# Intensity augmentation (torch / numpy twin of the MONAI chain of anvs.data.datasets, independent per family)
# ====================================================================================================================
def _bezier_lut(rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    p1, p2 = rng.uniform(0, 1, 2), rng.uniform(0, 1, 2)
    t = np.linspace(0, 1, 1000)
    bx = 3 * (1 - t) ** 2 * t * p1[0] + 3 * (1 - t) * t ** 2 * p2[0] + t ** 3
    by = 3 * (1 - t) ** 2 * t * p1[1] + 3 * (1 - t) * t ** 2 * p2[1] + t ** 3
    o = np.argsort(bx)
    bx, by = bx[o], by[o]
    if rng.random() < 0.5:
        by, bx = 1.0 - by[::-1], 1.0 - bx[::-1]
        o = np.argsort(bx)
        bx, by = bx[o], by[o]
    return bx, by


def intensity_augment(x: torch.Tensor, rng: np.random.Generator, p: Mapping[str, Any]) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Gamma (contrast) / multiplicative scale / additive shift / Bezier curve / Gaussian noise, as
    ``build_intensity_transform`` (MONAI RandAdjustContrast, RandScaleIntensity, RandShiftIntensity, RandBezier,
    RandGaussianNoise with std ~ U(0, noise_std))."""
    rec: Dict[str, Any] = {}
    x = x.float()
    if rng.random() < p["p_gamma"]:
        g = float(rng.uniform(*p["gamma"]))
        lo, hi = float(x.min()), float(x.max())
        if hi - lo > 1e-6:
            x = ((x - lo) / (hi - lo + 1e-7)).clamp_(0, 1).pow(g) * (hi - lo) + lo
        rec["gamma"] = g
    if rng.random() < p["p_contrast"]:
        f = float(rng.uniform(-p["contrast"], p["contrast"]))
        x = x * (1.0 + f)
        rec["scale"] = f
    if rng.random() < p["p_brightness"]:
        o = float(rng.uniform(-p["brightness"], p["brightness"]))
        x = x + o
        rec["shift"] = o
    if rng.random() < p["p_bezier"]:
        lo, hi = float(x.min()), float(x.max())
        if hi - lo > 1e-6:
            bx, by = _bezier_lut(rng)
            lut = torch.as_tensor(np.interp(np.linspace(0, 1, 4096), bx, by), dtype=torch.float32)
            idx = ((x - lo) * (4095.0 / (hi - lo))).round_().clamp_(0, 4095).long()
            x = lut[idx] * (hi - lo) + lo
            rec["bezier"] = True
    if rng.random() < p["p_noise"]:
        sd = float(rng.uniform(0.0, p["noise_std"]))
        g = torch.Generator().manual_seed(int(rng.integers(0, 2 ** 62)))
        x = x + torch.randn(x.shape, generator=g) * sd
        rec["noise"] = sd
    return x.contiguous(), rec


# ====================================================================================================================
# Resampled stack (tensor models)
# ====================================================================================================================
def resample_sources_to_ref(sample: Mapping[str, Any], families: Optional[Sequence[str]] = None,
                            fill: str = "zero", withhold: Optional[Iterable[str]] = None) -> torch.Tensor:
    """``[K, Z, H, W]`` float32 stack of ``families`` (default: the sample's families) on the reference grid.

    Present families: trilinear through ``src_to_ref`` (identity map + same shape: plain copy); outside the family's
    field of view 0 (``fill='zero'``) or the family's minimum (``fill='min'``). Absent or
    withheld families (``withhold`` or ``meta['withhold']``): 0. Labels are never resampled.
    """
    fams = tuple(sample["families"] if families is None else families)
    ref = sample["ref"]
    shp = tuple(int(v) for v in ref["image"].shape[1:])
    wh = set(sample.get("meta", {}).get("withhold") or ()) if withhold is None else set(withhold)
    out = torch.zeros((len(fams),) + shp, dtype=torch.float32)
    for k, f in enumerate(fams):
        s = sample["sources"].get(f)
        if s is None or f in wh:
            continue
        img = s["image"][0]
        m = sample["src_to_ref"][f].numpy() if torch.is_tensor(sample["src_to_ref"][f]) else np.asarray(sample["src_to_ref"][f])
        if tuple(img.shape) == shp and _is_identity(m):
            out[k] = img
            continue
        if fill == "min":
            mn = float(img.min())
            out[k] = resample_to_ref(img - mn, m, shp, "bilinear", "zeros") + mn
        elif fill == "zero":
            out[k] = resample_to_ref(img, m, shp, "bilinear", "zeros")
        else:
            raise ValueError(f"fill must be 'zero' or 'min', got {fill!r}")
    return out


def apply_withhold(sample: Dict[str, Any], withhold: Iterable[str]) -> Dict[str, Any]:
    """Shallow copy of an evaluation sample with ``meta['withhold']`` / ``meta['subset']`` set and, in tensor mode, the
    withheld channels of ``image`` zeroed (families are withheld, never deleted: ``sources`` and the reference grid
    stay). Use it to evaluate all 2^K - 1 subsets from one loaded sample."""
    wh = tuple(f for f in sample["families"] if f in set(withhold))
    if set(withhold) - set(sample["families"]):
        raise ValueError(f"unknown families {sorted(set(withhold) - set(sample['families']))}")
    out = dict(sample)
    meta = dict(sample["meta"])
    used = tuple(f for f in sample["families"] if f in sample["sources"] and f not in wh)
    if not used:
        raise ValueError("withholding every available family leaves an empty subset")
    meta.update(withhold=list(wh), subset=used)
    out["meta"] = meta
    if sample.get("image") is not None:
        img = sample["image"].clone()
        chans = meta.get("input_families") or sample["families"]
        for k, f in enumerate(chans):
            if f in wh:
                img[k] = 0
        out["image"] = img
    return out


def check_kfam_sample(s: Mapping[str, Any]) -> None:
    """The checks of the K-family sample contract (``contracts.validate_kfam_sample`` belongs to the engine side;
    this is the data-side twin, run on every sample when ``validate=True``)."""
    fams = tuple(s["families"])
    assert len(set(fams)) == len(fams), "families must be unique"
    assert s["ref_family"] in fams, "ref_family must be one of families"
    assert set(s["sources"]) <= set(fams), "sources must be a subset of families"
    for f in s["sources"]:
        assert f in s["src_to_ref"], f"src_to_ref missing {f}"
    assert np.allclose(s["src_to_ref"][s["ref_family"]].numpy(), np.eye(4), atol=1e-6), "reference map must be identity"
    assert s["ref"] is s["sources"][s["ref_family"]], "ref must be sources[ref_family]"
    rm = s["ref"]["region_masks"]
    assert tuple(rm.shape[1:]) == tuple(s["ref"]["image"].shape[1:]), "region_masks must be [R] + reference grid"
    assert s["ref"]["class_map"].shape == s["ref"]["image"].shape, "class_map must be [1] + reference grid"
    av = s["avail"]
    assert av.dtype == torch.bool and av.shape[0] == len(fams)
    assert [bool(v) for v in av] == [f in s["sources"] for f in fams], "avail must match sources"
    for f, d in s["sources"].items():
        if f != s["ref_family"]:
            assert d["mask"] is None, "non-reference sources carry no mask"
        assert d["image"].ndim == 4 and d["image"].shape[0] == 1
        assert d["z_mm"].shape[0] == d["image"].shape[1]


# ====================================================================================================================
# Dataset
# ====================================================================================================================
class KFamDataset(Dataset):
    """K-family dataset over the working cache (``cache.py``).

    Args:
        dataset: a key of ``specs.DATASETS`` (e.g. ``brats2024_gli``).
        split: ``train`` | ``calib`` | ``val`` | ``test`` (splits v2; ``test`` needs ``allow_test=True``), or an
            explicit list of case ids (must not contain test cases unless ``allow_test``).
        mode: ``kfam_native`` (list models: every family on its own grid, ``image`` None) or ``kfam_resampled``
            (tensor models: ``image`` = [K,Z,H,W] stack on the reference grid).
        train: random crops (list mode), in-plane spatial + intensity augmentation and the mismatch augmentation;
            False = deterministic whole volumes.
        protocol: evaluation grid protocol (``protocols.PROTOCOLS``); default per dataset (``coreg`` for BraTS).
            ``c1`` (calib/test only) makes one item per case and condition (18 per case).
        condition: with ``c1``: restrict to one condition (index 0..17 or level name such as ``t1c_5mm_tilt10``).
        regions: trained regions in channel order (default WT, TC, ET for BraTS).
        registration: map of a family on its own grid: ``rigid`` (the selected rigid registration; falls back to the
            scanner geometry where the label-free checks rejected it, recorded per sample) | ``affine_only`` (scanner geometry).
        withhold: families withheld in every sample (``meta['withhold']``; tensor mode: zeroed channels).
        input_families: tensor mode only: the channels of ``image`` (default all families; dedicated networks
            use ``[f]``).
        z_crop / inplane_patch / pad_multiple / p_fg_patch: list-mode training crops (defaults per dataset).
        tensor_crop: optional (Z, H, W) foreground-biased pre-crop of the reference grid in tensor-mode training
            (default None = whole volume, the engine crops ``data.patch``).
        mismatch_aug: True (defaults of ``protocols.DEFAULT_MISMATCH``), a dict of overrides, or False; default: on
            in training (dataset-dependent).
        aug_params: overrides of ``DEFAULT_AUG``.
        outside_fov_fill: ``zero`` (default) | ``min`` (see the module notes).
        cache_root / split_version / allow_test / case_ids / max_cases / validate / seed: as named.
    """

    def __init__(self, dataset: str, split: Union[str, Sequence[str]] = "train", *, mode: str = "kfam_native",
                 train: bool = False, protocol: Optional[str] = None, condition: Union[None, int, str] = None,
                 regions: Optional[Sequence[str]] = None, registration: str = "rigid",
                 withhold: Optional[Sequence[str]] = None, input_families: Optional[Sequence[str]] = None,
                 z_crop: Any = "default", inplane_patch: Any = "default", pad_multiple: Any = "default",
                 p_fg_patch: float = 0.67, tensor_crop: Optional[Sequence[int]] = None,
                 mismatch_aug: Union[None, bool, Mapping[str, Any]] = None,
                 aug_params: Optional[Mapping[str, Any]] = None, outside_fov_fill: str = "zero",
                 cache_root_dir: Optional[os.PathLike] = None, split_version: str = "v2", allow_test: bool = False,
                 case_ids: Optional[Iterable[str]] = None, max_cases: Optional[int] = None, validate: bool = True,
                 seed: int = 2026, mmap: bool = True) -> None:
        self.spec = get_spec(dataset)
        self.dataset = dataset
        self.families: Tuple[str, ...] = tuple(self.spec.families)
        self.ref_family = REF_FAMILY[dataset]
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode, self.train = mode, bool(train)
        self.protocol = protocol or DEFAULT_PROTOCOL[dataset]
        if self.protocol not in PROTOCOLS[dataset]:
            raise ValueError(f"protocol {self.protocol!r} not defined for {dataset}; known {PROTOCOLS[dataset]}")
        if self.train and self.protocol not in ("coreg", "native"):
            raise ValueError("training uses the native grids plus the mismatch augmentation, not an evaluation protocol")
        self.regions = tuple(regions or DEFAULT_REGIONS[dataset])
        bad = set(self.regions) - set(self.spec.regions)
        if bad:
            raise ValueError(f"unknown regions {sorted(bad)} for {dataset}; known {sorted(self.spec.regions)}")
        if registration not in ("rigid", "affine_only"):
            raise ValueError("registration must be 'rigid' or 'affine_only'")
        self.registration = registration
        self.withhold = tuple(f for f in self.families if f in set(withhold or ()))
        if set(withhold or ()) - set(self.families):
            raise ValueError(f"unknown withhold families {sorted(set(withhold) - set(self.families))}")
        self.input_families = None if input_families is None else tuple(input_families)
        if self.input_families is not None and (set(self.input_families) - set(self.families)):
            raise ValueError(f"unknown input_families {self.input_families}")
        dc = DEFAULT_CROP[dataset]
        self.z_crop = dc["z_crop"] if z_crop == "default" else (None if z_crop is None else tuple(int(v) for v in z_crop))
        self.inplane_patch = dc["inplane_patch"] if inplane_patch == "default" else (
            None if inplane_patch is None else tuple(int(v) for v in inplane_patch))
        self.pad_multiple = dc["pad_multiple"] if pad_multiple == "default" else pad_multiple
        self.p_fg = float(p_fg_patch)
        self.tensor_crop = None if tensor_crop is None else tuple(int(v) for v in tensor_crop)
        if mismatch_aug is None:
            mismatch_aug = dataset != "isles2022"
        self.mismatch = (dict() if mismatch_aug is True else dict(mismatch_aug)) if mismatch_aug else None
        if self.mismatch is not None:
            mismatch_draw(np.random.default_rng(0), self.families, self.ref_family, self.mismatch)  # validates keys
        self.aug = dict(DEFAULT_AUG, **(aug_params or {}))
        if outside_fov_fill not in ("zero", "min"):
            raise ValueError("outside_fov_fill must be 'zero' or 'min'")
        self.fill = outside_fov_fill
        self.root = cache_root(cache_root_dir) / dataset
        self.validate, self.seed, self.mmap = bool(validate), int(seed), bool(mmap)
        self.split_version = split_version
        mp = SPLITS_DIR / f"{dataset}_{split_version}.json"
        man = load_manifest(mp)
        self.manifest_path = mp
        test_ids = set(man["splits"].get("test", ()))
        if isinstance(split, str):
            if split not in SPLIT_ROLES:
                raise ValueError(f"unknown split {split!r}; roles are {SPLIT_ROLES}")
            if split == "test" and not allow_test:
                raise PermissionError("test split is reporting-only: pass allow_test=True to read it")
            ids = [c["case_id"] for c in split_cases(man, split)]
            self.split = split
        else:
            ids = list(split)
            if (set(ids) & test_ids) and not allow_test:
                raise PermissionError("the case list contains test cases; pass allow_test=True")
            self.split = "custom"
        self._split_of = {cid: r for r, v in man["splits"].items() for cid in v}
        self._group_of = {c["case_id"]: c["group_id"] for c in man["cases"]}
        if case_ids is not None:
            want = set(case_ids)
            ids = [c for c in ids if c in want]
        missing = [c for c in ids if not (self.root / c / "meta.json").exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} cases of {dataset}/{self.split} are not cached under {self.root} "
                                    f"(e.g. {missing[:3]}); run scripts/public_multimodal/build_cache.py")
        if max_cases is not None:
            ids = ids[:int(max_cases)]
        self.items: List[Tuple[str, Optional[int]]] = []
        if self.protocol == "c1":
            rec = load_c1(dataset)
            self.c1_sha256 = rec["_sha256"]
            for cid in ids:
                role = self._split_of.get(cid)
                if role not in C1_SPLITS:
                    raise ValueError(f"C1 is defined for calib and test only; {cid} is {role}")
                conds = rec["cases"][role][cid]["conditions"]
                for c in conds:
                    if condition is None or c["k"] == condition or c["level"] == condition:
                        self.items.append((cid, int(c["k"])))
            if condition is not None and not self.items and ids:
                raise KeyError(f"no C1 condition {condition!r}")
        else:
            self.items = [(cid, None) for cid in ids]
        self._meta_cache: Dict[str, Dict[str, Any]] = {}

    # ---------------------------------------------------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.items)

    @property
    def case_ids(self) -> List[str]:
        return list(dict.fromkeys(c for c, _ in self.items))

    @property
    def subsets(self) -> List[Tuple[str, ...]]:
        return enumerate_subsets(self.families)

    def conditions(self, case_id: str) -> List[Dict[str, Any]]:
        """Registered C1 conditions of a calib/test case (empty for other protocols)."""
        if self.protocol != "c1":
            return []
        role = self._split_of[case_id]
        return load_c1(self.dataset)["cases"][role][case_id]["conditions"]

    def index_of(self, case_id: str, condition: Optional[int] = None) -> int:
        return self.items.index((case_id, condition))

    def get(self, case_id: str, condition: Optional[int] = None) -> Dict[str, Any]:
        return self[self.index_of(case_id, condition)]

    def _rng(self, i: int) -> np.random.Generator:
        if self.train:
            return np.random.default_rng(int(torch.randint(0, 2 ** 62, (1,)).item()))
        return np.random.default_rng([self.seed, i])

    def _case_meta(self, cid: str) -> Dict[str, Any]:
        m = self._meta_cache.get(cid)
        if m is None:
            d = self.root / cid
            m = json.loads((d / "meta.json").read_text())
            m["_s2r"] = json.loads((d / "src_to_ref.json").read_text())
            self._meta_cache[cid] = m
        return m

    # ---------------------------------------------------------------------------------------------------------------
    def _open(self, cid: str) -> Dict[str, Any]:
        m = self._case_meta(cid)
        d = self.root / cid
        fam = {}
        for f in m["available"]:
            c = load_npz(d / f"{f}.npz", mmap=self.mmap)
            s2 = m["_s2r"][f]
            if f == self.ref_family:
                mat, reg = np.eye(4), "identity"
            elif s2.get("same_grid_as_ref"):
                mat, reg = np.asarray(s2["affine_only"], np.float64), "identity"
            elif self.registration == "rigid" and s2.get("selected") == "rigid" and s2.get("rigid") is not None:
                mat, reg = np.asarray(s2["rigid"], np.float64), "rigid"
            else:
                mat, reg = np.asarray(s2["affine_only"], np.float64), "affine_only"
            fam[f] = {"arr": c["image"], "affine": np.asarray(c["affine"], np.float64), "s2r": mat, "reg": reg,
                      "orig_affine": np.asarray(c["orig_affine"], np.float64),
                      "orig_shape": tuple(int(v) for v in c["orig_shape_zyx"]),
                      "native_spacing": [float(v) for v in c["native_spacing"]]}
        lab = load_npz(d / "label.npz", mmap=self.mmap)
        return {"meta": m, "fam": fam, "class_map": lab["class_map"]}

    def _region_masks(self, cm: torch.Tensor) -> torch.Tensor:
        return torch.stack([torch.isin(cm, torch.as_tensor(self.spec.regions[r], dtype=cm.dtype)) for r in self.regions]
                           ).to(torch.uint8)

    # ---------------------------------------------------------------------------------------------------------------
    def __getitem__(self, i: int) -> Dict[str, Any]:
        cid, cond = self.items[i]
        rng = self._rng(i)
        case = self._open(cid)
        m = case["meta"]
        fam = case["fam"]
        ref = self.ref_family
        R = fam[ref]
        ref_shape = tuple(int(v) for v in R["arr"].shape)
        work: Dict[str, Dict[str, Any]] = {}
        conds: Dict[str, Dict[str, Any]] = {}
        info: Dict[str, Any] = {"z_crop": None, "patch": None, "aug": None, "mismatch": None, "ref_native": None,
                                "empty_channels": []}
        cm_full = case["class_map"]

        if self.train:
            mm_plan = mismatch_draw(rng, [f for f in self.families if f in fam], ref, self.mismatch) \
                if self.mismatch is not None else {}
            info["mismatch"] = {f: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in kw.items()}
                                for f, kw in mm_plan.items()} or None
            box = self._train_box(cm_full, ref_shape, rng)  # (off_zyx, size_zyx) on the reference grid or None
        else:
            mm_plan, box = {}, None
        # ---- crop / load ------------------------------------------------------------------------------------------
        if box is None:
            off, size = (0, 0, 0), ref_shape
        else:
            off, size = box
        ref_aff = R["affine"] @ _shift(off)
        cm = torch.from_numpy(_crop_np(cm_full, off, size, 0, np.uint8))
        for f, v in fam.items():
            if f == ref or (_is_identity(v["s2r"]) and v["arr"].shape == R["arr"].shape and f not in mm_plan):
                img = _crop_np(v["arr"], off, size, 0.0)
                work[f] = {"image": torch.from_numpy(img), "affine": v["affine"] @ _shift(off), "s2r": v["s2r"].copy()}
                continue
            if box is None:
                work[f] = {"image": torch.from_numpy(np.asarray(v["arr"], np.float32)), "affine": v["affine"].copy(),
                           "s2r": v["s2r"].copy()}
                work[f]["s2r"] = np.linalg.inv(_shift(off)) @ work[f]["s2r"]
                continue
            margin = DEGRADE_MARGIN if f in mm_plan else FOOTPRINT_MARGIN
            f_off, f_size = self._footprint(v["s2r"], off, size, v["arr"].shape, margin)
            img = _crop_np(v["arr"], f_off, f_size, 0.0)
            work[f] = {"image": torch.from_numpy(img), "affine": v["affine"] @ _shift(f_off),
                       "s2r": np.linalg.inv(_shift(off)) @ v["s2r"] @ _shift(f_off)}
        if box is not None:
            info["z_crop"] = [int(off[0]), int(off[0] + size[0])]
            info["patch"] = [int(off[2]), int(off[1]), int(size[2]), int(size[1])]
        # ---- grid protocol (evaluation) or mismatch augmentation (training) -----------------------------------------
        plan = {"protocol": self.protocol, "level": self.protocol, "kwargs": {}, "anchor": "native"}
        if not self.train:
            nat_sl = {f: max(v["native_spacing"]) for f, v in fam.items()}
            plan = protocol_plan(self.protocol, self.dataset, cid, self.families, ref, condition=cond,
                                 native_slice_mm=nat_sl)
        degrade = dict(mm_plan) if self.train else {}
        if not self.train:
            for f, kw in plan["kwargs"].items():
                if f not in work:
                    continue
                kw = dict(kw)
                if plan["anchor"] == "native":
                    v = fam[f]
                    kw["offset_mm"] = anchored_offset(v["orig_affine"], v["orig_shape"], work[f]["affine"],
                                                      tuple(work[f]["image"].shape), kw)
                degrade[f] = kw
        for f, kw in degrade.items():
            w = work[f]
            try:
                d = degrade_source(w["image"].numpy(), w["affine"], **kw)
            except ValueError:
                if not self.train:
                    raise
                continue  # training: sub-volume too short for these slabs -> keep the family on its grid
            new_aff = np.asarray(d["affine"], np.float64)
            vox = np.linalg.inv(w["affine"]) @ new_aff  # new voxel -> old voxel (same world)
            conds[f] = {"thickness_mm": float(kw["thickness_mm"]), "orientation": kw.get("orientation", "native"),
                        "tilt_deg": float(kw.get("tilt_deg", 0.0)), "gap_mm": float(kw.get("gap_mm", 0.0)),
                        "profile": kw.get("profile", "box"), "exact_reslice": bool(d["exact_reslice"]),
                        "offset_mm": float(kw.get("offset_mm", 0.0))}
            if f == ref:
                # degraded reference -> genuine thick grid in ref_native, resampled copy on the reference grid
                img_d = torch.from_numpy(d["image"])
                to_ref = vox  # degraded-ref voxel -> reference voxel
                info["ref_native"] = (_seqdict(img_d, new_aff, ref), to_ref)
                w["image"] = resample_to_ref(img_d, to_ref, tuple(w["image"].shape), "bilinear", "zeros")
                conds[f]["resampled_to_ref"] = True
            else:
                w["image"] = torch.from_numpy(np.ascontiguousarray(d["image"]))
                w["s2r"] = w["s2r"] @ vox
                w["affine"] = new_aff
        # ---- spatial + intensity augmentation (training) ------------------------------------------------------------
        rm = self._region_masks(cm)
        if self.train:
            rm, cm, aug = self._spatial(work, ref, rm, cm, rng)
            for f in work:
                work[f]["image"], rec = intensity_augment(work[f]["image"], rng, self.aug)
                if rec:
                    aug.setdefault("intensity", {})[f] = rec
            info["aug"] = aug
        return self._finalise(cid, cond, m, fam, work, conds, rm, cm, plan, info)

    # ---------------------------------------------------------------------------------------------------------------
    def _train_box(self, cm: np.ndarray, shape: Tuple[int, int, int], rng: np.random.Generator):
        Z, H, W = shape
        if self.mode == "kfam_resampled":
            if self.tensor_crop is None:
                return None
            sz, sy, sx = self.tensor_crop
            want = [(sz, Z), (sy, H), (sx, W)]
        else:
            want = []
            if self.z_crop is not None and Z > self.z_crop[1]:
                want.append((int(rng.integers(self.z_crop[0], self.z_crop[1] + 1)), Z))
            else:
                want.append((Z, Z))
            if self.inplane_patch is not None:
                want += [(self.inplane_patch[0], H), (self.inplane_patch[1], W)]
            elif self.pad_multiple:
                pm = int(self.pad_multiple)
                want += [(int(math.ceil(H / pm) * pm), H), (int(math.ceil(W / pm) * pm), W)]
            else:
                want += [(H, H), (W, W)]
        if all(L == N for L, N in want):
            return None
        centre = None
        if rng.random() < self.p_fg:
            r0 = self.spec.regions[self.regions[0]]
            fg = np.argwhere(np.isin(np.asarray(cm), r0))
            if fg.size:
                centre = fg[int(rng.integers(0, fg.shape[0]))]
        off = []
        for ax, (L, N) in enumerate(want):
            if L >= N:
                off.append(-((L - N) // 2))  # pad symmetrically (whole axis)
                continue
            if centre is not None:
                c = int(centre[ax]) + int(rng.integers(-(L // 4), L // 4 + 1))
                o = int(np.clip(c - L // 2, 0, N - L))
            else:
                o = int(rng.integers(0, N - L + 1))
            off.append(o)
        return tuple(off), tuple(L for L, _ in want)

    @staticmethod
    def _footprint(s2r: np.ndarray, off: Sequence[int], size: Sequence[int], shape: Sequence[int],
                   margin_xyz: Sequence[int]) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
        z0, y0, x0 = off
        sz, sy, sx = size
        corners = np.array([[x, y, z, 1.0] for x in (x0, x0 + sx - 1) for y in (y0, y0 + sy - 1)
                            for z in (z0, z0 + sz - 1)]).T
        u = (np.linalg.inv(s2r) @ corners)[:3]  # family voxels (x, y, z)
        Za, Ha, Wa = shape
        lo = np.floor(u.min(axis=1)).astype(int) - np.asarray(margin_xyz)
        hi = np.ceil(u.max(axis=1)).astype(int) + np.asarray(margin_xyz) + 1
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, [Wa, Ha, Za])
        if np.any(hi <= lo):  # no overlap: keep the whole family volume
            lo, hi = np.zeros(3, int), np.array([Wa, Ha, Za])
        return (int(lo[2]), int(lo[1]), int(lo[0])), (int(hi[2] - lo[2]), int(hi[1] - lo[1]), int(hi[0] - lo[0]))

    def _spatial(self, work: Dict[str, Dict[str, Any]], ref: str, rm: torch.Tensor, cm: torch.Tensor,
                 rng: np.random.Generator):
        """One physical in-plane transform for every family (generalised ``RandInPlaneAffineDualD``)."""
        p = self.aug
        flip = rng.random() < p["p_flip_lr"]
        ang = math.radians(rng.uniform(-p["rot_deg"], p["rot_deg"])) if rng.random() < p["p_rotate"] else 0.0
        sc = float(rng.uniform(*p["scale"])) if rng.random() < p["p_scale"] else 1.0
        aug = {"flip_lr": bool(flip), "rot_deg": math.degrees(ang), "scale": sc}
        if not flip and ang == 0.0 and sc == 1.0:
            return rm, cm, aug
        wr = work[ref]
        Z, H, W = wr["image"].shape
        centre = np.array([(W - 1) / 2.0, (H - 1) / 2.0, (Z - 1) / 2.0])
        wt = _inplane_world_transform(wr["affine"], centre, flip, ang, sc)
        G_ref = np.linalg.inv(wr["affine"]) @ np.linalg.inv(wt) @ wr["affine"]  # new ref voxel -> old ref voxel
        g_ref = _project_inplane(G_ref)
        out = _warp_inplane(torch.cat([wr["image"][None], rm.float()]), g_ref, "bilinear", "zeros")
        wr["image"] = out[0]
        rm = (out[1:] > 0.5).to(torch.uint8)
        cm = _warp_inplane(cm[None].float(), g_ref, "nearest", "zeros")[0].round().to(torch.uint8)
        for f, w in work.items():
            if f == ref:
                continue
            if _is_identity(w["s2r"]) and tuple(w["image"].shape) == (Z, H, W):
                w["image"] = _warp_inplane(w["image"], g_ref, "bilinear", "zeros")  # same grid: same warp, map stays I
                continue
            G_f = np.linalg.inv(w["s2r"]) @ g_ref @ w["s2r"]  # the reference warp seen in f's voxels
            g_f = _project_inplane(G_f)
            w["image"] = _warp_inplane(w["image"], g_f, "bilinear", "zeros")
            w["s2r"] = np.linalg.inv(g_ref) @ w["s2r"] @ g_f
        return rm, cm, aug

    # ---------------------------------------------------------------------------------------------------------------
    def _finalise(self, cid, cond, m, fam, work, conds, rm, cm, plan, info) -> Dict[str, Any]:
        ref = self.ref_family
        sources: Dict[str, Dict[str, Any]] = {}
        s2r: Dict[str, torch.Tensor] = {}
        cond_out: Dict[str, Dict[str, Any]] = {}
        for f in self.families:
            if f not in work:
                continue
            w = work[f]
            sd = _seqdict(w["image"], w["affine"], f, mask=rm[0] if f == ref else None)
            if f == ref:
                sd["region_masks"] = rm.contiguous()
                sd["class_map"] = cm[None].contiguous()
            sources[f] = sd
            s2r[f] = torch.as_tensor(np.eye(4) if f == ref else w["s2r"], dtype=torch.float64)
            c = conds.get(f)
            if c is None:
                orient, tilt = _orientation_of(w["affine"])
                c = {"thickness_mm": float(spacing_from_affine(w["affine"])[2]), "orientation": "native",
                     "native_axis": orient, "tilt_deg": round(tilt, 3), "gap_mm": 0.0, "profile": "native",
                     "exact_reslice": True}
            c["spacing"] = [round(float(v), 4) for v in spacing_from_affine(w["affine"] if not c.get("resampled_to_ref")
                                                                            else info["ref_native"][0]["affine"].numpy())]
            c["registration"] = fam[f]["reg"]
            c["native_spacing"] = [round(v, 4) for v in fam[f]["native_spacing"]]
            cond_out[f] = c
        avail = torch.tensor([f in sources for f in self.families], dtype=torch.bool)
        used = tuple(f for f in self.families if f in sources and f not in self.withhold)
        cond_key = "|".join(f"{f}:{cond_out[f]['orientation']}:{cond_out[f]['thickness_mm']:g}:"
                            f"{cond_out[f]['tilt_deg']:g}" for f in self.families if f in cond_out)
        meta = {"dataset": self.dataset, "group_id": m["group_id"], "split": self._split_of.get(cid),
                "protocol": plan["protocol"], "condition": plan.get("level") if self.protocol == "c1" else None,
                "condition_k": cond, "withhold": list(self.withhold), "subset": used, "conditions": cond_out,
                "cond_key": cond_key, "targets_ml": dict(m["targets_ml"]), "regions": list(self.regions),
                "registration": self.registration, "z_crop": info["z_crop"], "patch": info["patch"], "aug": info["aug"],
                "mismatch": info["mismatch"], "case_seed": case_seed(cid), "train": self.train,
                "input_families": list(self.input_families) if self.input_families else None, "empty_channels": []}
        sample: Dict[str, Any] = {
            "case_id": cid, "cohort": self.dataset, "families": self.families, "ref_family": ref, "sources": sources,
            "src_to_ref": s2r, "avail": avail, "ref": sources[ref], "aux": None, "aux_to_ref": None, "side": 0,
            "image": None, "ref_native": None, "ref_native_to_ref": None, "meta": meta}
        if info["ref_native"] is not None:
            sample["ref_native"] = info["ref_native"][0]
            sample["ref_native_to_ref"] = torch.as_tensor(info["ref_native"][1], dtype=torch.float64)
        if self.mode == "kfam_resampled":
            chans = self.input_families or self.families
            img = resample_sources_to_ref(sample, chans, fill=self.fill, withhold=self.withhold)
            for k, f in enumerate(chans):
                if f in sources and f not in self.withhold and not bool(img[k].max() > img[k].min()):
                    meta["empty_channels"].append(f)
            if meta["empty_channels"] and not self.train:
                raise AssertionError(f"{cid}: present channel(s) {meta['empty_channels']} constant on the reference grid")
            sample["image"] = img
        if self.validate:
            from ...contracts import validate_sample

            validate_sample(sample)
            check_kfam_sample(sample)
        return sample


# ====================================================================================================================
# Loader helpers and engine factory
# ====================================================================================================================
def collate_list(batch: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return list(batch)


def worker_init_fn(worker_id: int) -> None:
    worker_init_single_thread(worker_id)


_FORWARD = ("protocol", "condition", "regions", "registration", "withhold", "input_families", "z_crop", "inplane_patch",
            "pad_multiple", "p_fg_patch", "tensor_crop", "mismatch_aug", "aug_params", "outside_fov_fill",
            "split_version", "allow_test", "case_ids", "max_cases", "validate", "seed", "mmap")
#: keys of a ``data:`` block that belong to the engine / other components (accepted and ignored here)
_ENGINE_KEYS = {"dataset", "mode", "patch", "subset_dropout", "batch_size", "num_workers", "augment", "cache_root",
                "families", "ref_family", "pin_memory", "prefetch_factor", "persistent_workers", "sw_overlap", "sw_mode"}


def build_dataset(data_cfg: Mapping[str, Any], split: Union[str, Sequence[str]], train: bool) -> KFamDataset:
    """``KFamDataset`` from a config ``data:`` block (what ``anvs.train.build_dataset`` calls for public datasets).

    ``data.dataset`` (required), ``data.mode`` (``kfam_resampled`` | ``kfam_native``; default kfam_native),
    ``data.augment`` (default = ``train``), ``data.cache_root``, and the keyword arguments of :class:`KFamDataset`
    listed in ``_FORWARD``. Engine keys (``patch``, ``subset_dropout``, ...) are ignored; any other key raises.
    ``seq_dropout_p`` / ``fixed_drop`` are refused (two-channel options; use ``subset_dropout``)."""
    d = dict(data_cfg or {})
    for k in ("seq_dropout_p", "fixed_drop"):
        if d.get(k):
            raise ValueError(f"data.{k} is a two-channel option; K-family configs use data.subset_dropout")
    unknown = set(d) - set(_FORWARD) - _ENGINE_KEYS - {"seq_dropout_p", "fixed_drop"}
    if unknown:
        raise ValueError(f"unknown data keys for a K-family dataset: {sorted(unknown)}")
    kw = {k: d[k] for k in _FORWARD if d.get(k) is not None}
    if "z_crop" in d and d["z_crop"] is None:
        kw["z_crop"] = None
    if "inplane_patch" in d and d["inplane_patch"] is None:
        kw["inplane_patch"] = None
    return KFamDataset(str(d["dataset"]), split, mode=str(d.get("mode") or "kfam_native"),
                       train=bool(d.get("augment", train)) and bool(train), cache_root_dir=d.get("cache_root"), **kw)
