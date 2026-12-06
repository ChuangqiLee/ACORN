"""Torch datasets returning ``anvs.contracts`` sample dicts + augmentations (two-series cohorts).

    from anvs.data.datasets import VSDataset, collate_list
    ds = VSDataset("train", mode="dual_native", sequences=("T1", "T2"), cohorts=("vsseg",), augment=True)
    loader = DataLoader(ds, batch_size=2, num_workers=8, collate_fn=collate_list, worker_init_fn=worker_init_fn)

Modes
    ``ref_only``        ``ref`` = first available sequence of ``sequences``; ``aux`` = None.
    ``dual_native``     ``ref`` + ``aux`` each on its own cached grid, ``aux_to_ref`` = voxel(aux)->voxel(ref).
    ``dual_resampled``  as dual_native, plus ``sample['image']`` = [2,Z,H,W] (ref, aux resampled onto the ref grid
                        through ``aux_to_ref``) and ``sample['aux_on_ref']`` = {'image','mask'} on the ref grid.
    In every mode ``sample['image']`` is the stacked network input on the ref grid ([1,Z,H,W] in ref_only, [2,Z,H,W]
    in dual_resampled, None in dual_native) -- the tensor the training loop stacks for ``expects_tensor`` models.

All geometric augmentation is in-plane only (no z resampling) and is applied *consistently* to ref and aux: one physical
transform (left-right flip about the ref mid-plane, rotation about the ref slice normal, isotropic in-plane scale) is
converted into each grid's voxel space, and ``aux_to_ref`` is updated exactly, so the pair stays aligned. A flip swaps
the side token. Intensity augmentation (gamma, contrast/brightness, Bezier curve, Gaussian noise) is drawn independently
per sequence with MONAI dictionary transforms. :class:`VSDataset` documents every option.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from ..contracts import validate_sample
from .common import (CACHE_ROOT, SEQ_FAMILIES, SPLITS_ROOT, THIN_Z_MM, affine_only_aux_to_ref, cohort_id,
                     laterality_to_side, load_npz, slice_normal, spacing_from_affine, voxel_shift,
                     worker_init_single_thread)
from .degrade import (DEFAULT_RESOLUTION_SIM, LEGACY_RESOLUTION_SIM, apply_inplane_blur_noise, sample_resolution_sim,
                      simulate_thick_slices, slice_edges, thick_affine)

#: public split used when nothing else is configured (public_v1 is deprecated: it leaks duplicates across sides;
#: public_v3 = public_v2 with a held-out pub_calib subset of pub_train, identical pub_test)
DEFAULT_PUBLIC_SPLIT = "public_v3"

MODES = ("ref_only", "dual_native", "dual_resampled")
TEST_SPLITS = {"test", "pub_test"}
#: calibration splits (split-conformal CAL): processed like test splits (label-free aux_to_ref) so that calibration and
#: test samples are exchangeable; never used for training
CALIB_SPLITS = {"calib", "pub_calib"}
#: generic split name -> public split key (``train`` -> pub_train, ``calib`` -> pub_calib, ``test`` -> pub_test)
PUBLIC_SPLIT_KEYS = {"train": "pub_train", "pub_train": "pub_train", "calib": "pub_calib", "pub_calib": "pub_calib",
                     "test": "pub_test", "pub_test": "pub_test"}

#: default augmentation parameters (override any subset through ``VSDataset(aug_params={...})``)
DEFAULT_AUG: Dict[str, Any] = {
    "p_flip_lr": 0.5, "p_rotate": 0.5, "rot_deg": 15.0, "p_scale": 0.3, "scale": (0.9, 1.1),
    "p_gamma": 0.3, "gamma": (0.7, 1.5), "p_contrast": 0.3, "contrast": 0.15, "p_brightness": 0.3,
    "brightness": 0.1, "p_bezier": 0.3, "p_noise": 0.15, "noise_std": 0.1,
}


def worker_init_fn(worker_id: int) -> None:
    """DataLoader ``worker_init_fn``: single-threaded BLAS/torch in workers (PID-limit rule)."""
    worker_init_single_thread(worker_id)


def collate_list(batch: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Batches are python lists of sample dicts (variable shapes are kept)."""
    return list(batch)


def stack_ref(batch: Sequence[Dict[str, Any]], key: str = "image", pad_multiple: int = 1,
              pad_value: Optional[float] = None) -> Dict[str, Any]:
    """Pad (end-aligned zero/edge padding) and stack per-sample tensors on the ref grid.

    Returns ``{'image': [B,C,Z,H,W], 'mask': [B,1,Z,H,W] | None, 'occ': ... | None, 'valid': [B,1,Z,H,W] bool,
    'shapes': [(Z,H,W), ...]}``. ``key='image'`` uses ``sample['image']`` (falls back to ``ref.image``).
    """
    imgs = [(s.get(key) if s.get(key) is not None else s["ref"]["image"]) for s in batch]
    shapes = [tuple(int(v) for v in t.shape[1:]) for t in imgs]
    tgt = [max(sh[d] for sh in shapes) for d in range(3)]
    if pad_multiple > 1:
        tgt = [int(math.ceil(t / pad_multiple) * pad_multiple) for t in tgt]

    def pad(t: torch.Tensor, value: float) -> torch.Tensor:
        z, h, w = t.shape[1:]
        return F.pad(t, (0, tgt[2] - w, 0, tgt[1] - h, 0, tgt[0] - z), value=value)

    out: Dict[str, Any] = {"shapes": shapes}
    out["image"] = torch.stack([pad(t.float(), float(t.min()) if pad_value is None else pad_value) for t in imgs])
    for k in ("mask", "occ"):
        vals = [s["ref"][k] for s in batch]
        out[k] = None if any(v is None for v in vals) else torch.stack([pad(v, 0) for v in vals])
    out["valid"] = torch.stack([pad(torch.ones((1,) + sh, dtype=torch.bool), 0) for sh in shapes])
    return out


# ====================================================================================================================
# Geometry helpers (numpy + torch)
# ====================================================================================================================
def _project_inplane(g: np.ndarray) -> np.ndarray:
    """Drop the z coupling of a voxel->voxel 4x4 (keep the 2D in-plane affine; z is the identity)."""
    p = np.eye(4)
    p[:2, :2] = g[:2, :2]
    p[:2, 3] = g[:2, 3]
    return p


def _inplane_world_transform(ref_affine: np.ndarray, center_vox: np.ndarray, flip: bool, angle_rad: float,
                             scale: float) -> np.ndarray:
    """World 4x4 W: flip across the plane (ref x-axis normal) through the centre, rotate about the slice normal, scale
    isotropically in-plane -- all about the world point of ``center_vox`` (x, y, z voxel of the ref grid)."""
    a = np.asarray(ref_affine, np.float64)
    c = (a @ np.r_[center_vox, 1.0])[:3]
    n = slice_normal(a)
    ex = a[:3, 0] / np.linalg.norm(a[:3, 0])
    ex = ex - (ex @ n) * n
    ex /= np.linalg.norm(ex)
    ey = np.cross(n, ex)
    basis = np.stack([ex, ey, n], axis=1)  # columns: in-plane x, in-plane y, normal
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
    """out[..., z, y, x] = arr[..., z, G(y, x)] for a [Z,H,W] or [C,Z,H,W] tensor and a 4x4 voxel map ``g2``
    (only its in-plane part is used; the same 2D warp is applied to every slice)."""
    x = arr.float()
    x = x[None] if x.ndim == 3 else x
    C, Z, H, W = x.shape
    # normalised (align_corners=True) <-> voxel: n = 2 v / (N-1) - 1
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
    """Trilinear/nearest resampling of an aux [Z',H',W'] (or [C,Z',H',W']) tensor onto the ref [Z,H,W] grid through
    voxel(aux)->voxel(ref). Returns [Z,H,W] (or [C,Z,H,W])."""
    Z, H, W = (int(s) for s in ref_shape)
    Za, Ha, Wa = aux.shape[-3:]
    inv = np.linalg.inv(np.asarray(aux_to_ref, np.float64))
    nrm = np.diag([2.0 / max(Wa - 1, 1), 2.0 / max(Ha - 1, 1), 2.0 / max(Za - 1, 1), 1.0])
    nrm[:3, 3] = -1.0
    m = torch.as_tensor(nrm @ inv, dtype=torch.float32)[:3]  # ref voxel (x,y,z,1) -> normalised aux coords
    xs = torch.arange(W, dtype=torch.float32)[None, None, :, None] * m[:, 0]
    ys = torch.arange(H, dtype=torch.float32)[None, :, None, None] * m[:, 1]
    zs = torch.arange(Z, dtype=torch.float32)[:, None, None, None] * m[:, 2]
    grid = (xs + ys + zs + m[:, 3]).unsqueeze(0)  # [1,Z,H,W,3] (x, y, z) order for grid_sample
    if Za == 1:  # single-slice aux: put it exactly on its plane
        grid[..., 2] = torch.where(grid[..., 2].abs() < 1.0 + 1e-6, torch.zeros_like(grid[..., 2]), grid[..., 2] * 9)
    x = aux.float()[None, None] if aux.ndim == 3 else aux.float()[None]
    out = F.grid_sample(x, grid, mode=mode, padding_mode=padding, align_corners=True)
    return out[0, 0] if aux.ndim == 3 else out[0]


# ====================================================================================================================
# MONAI dictionary transforms
# ====================================================================================================================
def _monai():
    from monai.transforms import MapTransform, RandomizableTransform
    return MapTransform, RandomizableTransform


_MapTransform, _RandomizableTransform = _monai()


class RandBezierIntensityd(_RandomizableTransform, _MapTransform):
    """Models-Genesis-style monotone Bezier intensity curve on the [min, max] range of each key (independent draw)."""

    def __init__(self, keys: Sequence[str], prob: float = 0.3, allow_missing_keys: bool = True) -> None:
        _MapTransform.__init__(self, keys, allow_missing_keys)
        _RandomizableTransform.__init__(self, prob)

    def __call__(self, data: Mapping[str, Any]) -> Dict[str, Any]:
        d = dict(data)
        for k in self.key_iterator(d):
            self.randomize(None)
            if not self._do_transform:
                continue
            x = d[k]
            lo, hi = float(x.min()), float(x.max())
            if hi - lo < 1e-6:
                continue
            p1, p2 = self.R.uniform(0, 1, 2), self.R.uniform(0, 1, 2)
            t = np.linspace(0, 1, 1000)
            bx = 3 * (1 - t) ** 2 * t * p1[0] + 3 * (1 - t) * t ** 2 * p2[0] + t ** 3
            by = 3 * (1 - t) ** 2 * t * p1[1] + 3 * (1 - t) * t ** 2 * p2[1] + t ** 3
            order = np.argsort(bx)
            bx, by = bx[order], by[order]
            if self.R.rand() < 0.5:
                by = 1.0 - by[::-1]
                bx = 1.0 - bx[::-1]
                order = np.argsort(bx)
                bx, by = bx[order], by[order]
            lut = torch.as_tensor(np.interp(np.linspace(0, 1, 4096), bx, by), dtype=torch.float32)
            xt = torch.as_tensor(x, dtype=torch.float32)
            idx = ((xt - lo) * (4095.0 / (hi - lo))).round_().clamp_(0, 4095).long()
            d[k] = lut[idx] * (hi - lo) + lo
        return d


def build_intensity_transform(keys: Sequence[str], p: Mapping[str, Any]):
    """MONAI Compose of intensity transforms; one instance per key so draws are independent per sequence."""
    from monai.transforms import (Compose, RandAdjustContrastd, RandGaussianNoised, RandScaleIntensityd,
                                  RandShiftIntensityd)

    per_key = []
    for k in keys:
        per_key += [
            RandAdjustContrastd(keys=[k], prob=p["p_gamma"], gamma=tuple(p["gamma"]), allow_missing_keys=True),
            RandScaleIntensityd(keys=[k], factors=p["contrast"], prob=p["p_contrast"], allow_missing_keys=True),
            RandShiftIntensityd(keys=[k], offsets=p["brightness"], prob=p["p_brightness"], allow_missing_keys=True),
            RandBezierIntensityd(keys=[k], prob=p["p_bezier"]),
            RandGaussianNoised(keys=[k], prob=p["p_noise"], std=p["noise_std"], allow_missing_keys=True),
        ]
    return Compose(per_key)


class RandInPlaneAffineDualD(_RandomizableTransform, _MapTransform):
    """Consistent in-plane flip / rotation / scale of the ref and aux grids of a working sample (see module doc).

    Operates on the internal working dict {'ref': SeqWork, 'aux': SeqWork | None, 'aux_to_ref': 4x4, 'side': int}.
    """

    def __init__(self, params: Mapping[str, Any]) -> None:
        _MapTransform.__init__(self, ["ref"], True)
        _RandomizableTransform.__init__(self, 1.0)
        self.p = dict(params)

    def __call__(self, w: Dict[str, Any]) -> Dict[str, Any]:
        p = self.p
        flip = self.R.rand() < p["p_flip_lr"]
        ang = math.radians(self.R.uniform(-p["rot_deg"], p["rot_deg"])) if self.R.rand() < p["p_rotate"] else 0.0
        sc = self.R.uniform(*p["scale"]) if self.R.rand() < p["p_scale"] else 1.0
        w.setdefault("aug", {}).update(flip_lr=bool(flip), rot_deg=math.degrees(ang), scale=float(sc))
        if not flip and ang == 0.0 and sc == 1.0:
            return w
        ref = w["ref"]
        Z, H, W = ref["image"].shape
        center = np.array([(W - 1) / 2.0, (H - 1) / 2.0, (Z - 1) / 2.0])
        if flip and ang == 0.0 and sc == 1.0 and w.get("aux") is None:
            # exact and cheap: a pure left-right flip of a single grid is an index reversal along x
            g_ref = np.eye(4)
            g_ref[0, 0], g_ref[0, 3] = -1.0, W - 1.0
            for k in ("image", "mask", "occ"):
                if ref.get(k) is not None:
                    ref[k] = torch.flip(ref[k], dims=[-1])
            w["side"] = {1: 2, 2: 1}.get(w["side"], 0)
            w["lat_flipped"] = True
            return w
        wt = _inplane_world_transform(ref["affine"], center, flip, ang, sc)
        winv = np.linalg.inv(wt)
        g_ref = _project_inplane(np.linalg.inv(ref["affine"]) @ winv @ ref["affine"])
        _apply_grid(ref, g_ref)
        aux = w.get("aux")
        if aux is not None:
            g_aux = _project_inplane(np.linalg.inv(aux["affine"]) @ winv @ aux["affine"])
            _apply_grid(aux, g_aux)
            w["aux_to_ref"] = np.linalg.inv(g_ref) @ w["aux_to_ref"] @ g_aux
        if flip:
            w["side"] = {1: 2, 2: 1}.get(w["side"], 0)
            w["lat_flipped"] = True
        return w


def _apply_grid(s: Dict[str, Any], g: np.ndarray) -> None:
    """Warp image, mask and occ of one working sequence in a single bilinear pass (image: outside = its minimum;
    mask: bilinear + 0.5 threshold; occ: bilinear)."""
    mn = float(s["image"].min())
    chans = [s["image"].float() - mn]
    if s.get("mask") is not None:
        chans.append(s["mask"].float())
    if s.get("occ") is not None:
        chans.append(s["occ"].float())
    out = _warp_inplane(torch.stack(chans), g, "bilinear", "zeros")
    s["image"] = out[0] + mn
    i = 1
    if s.get("mask") is not None:
        s["mask"] = (out[i] > 0.5).to(torch.uint8)
        i += 1
    if s.get("occ") is not None:
        s["occ"] = out[i].clamp(0, 1)


# ====================================================================================================================
# Dataset
# ====================================================================================================================
def _read_index(cohort: str) -> "Any":
    import pandas as pd

    p = CACHE_ROOT / cohort / "index.csv"
    if not p.exists():
        raise FileNotFoundError(f"cache index missing: {p} (run python -m anvs.data.cache --cohort {cohort})")
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    return df[df.status != "error"]


def resolve_split(split: Union[str, Sequence[str]], cohort: str, splits_root: Path = SPLITS_ROOT,
                  public_split: str = DEFAULT_PUBLIC_SPLIT) -> List[str]:
    """Case ids of ``split`` for one cohort (train/val/test/calib/pub_train/pub_calib/pub_test/all).

    Cohorts are read from ``<splits_root>/<public_split>.json`` (default ``public_v3``; its case lists already
    exclude the excluded scans): ``train`` -> pub_train, ``calib`` -> pub_calib (public_v3 and later only; a split
    file without pub_calib raises), ``test`` -> pub_test, ``all`` = every side of the file, ``val`` -> none."""
    if not isinstance(split, str):
        return list(split)
    cid = cohort_id(cohort)
    p = splits_root / f"{public_split}.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing (python -m anvs.data.splits {public_split})")
    full = json.loads(p.read_text())
    if full.get("deprecated"):
        import warnings

        warnings.warn(f"{public_split} is deprecated ({full.get('deprecation_reason', '')}); use {DEFAULT_PUBLIC_SPLIT}",
                      stacklevel=2)
    d = full["cohorts"].get(cid)
    if d is None:
        raise KeyError(f"cohort {cid} not in {public_split}.json")
    key = PUBLIC_SPLIT_KEYS.get(split)
    if split == "all":
        return [c for k in ("pub_train", "pub_calib", "pub_test") for c in d["cases"].get(k, [])]
    if key is not None and key not in d["cases"]:
        raise KeyError(f"split {split!r} -> {key!r} is not defined in {public_split}.json (pub_calib exists from "
                       f"public_v3 on)")
    return [] if key is None else list(d["cases"][key])


class VSDataset(Dataset):
    """Two-series (T1 / T2 family) dataset over cached cohorts (returns ``anvs.contracts`` sample dicts).

    Args:
        split: split name (``train``, ``val``, ``test``, ``calib``, ``pub_train``, ``pub_calib``, ``pub_test``,
            ``all``) resolved per cohort (:func:`resolve_split`: ``train`` -> pub_train, ``calib`` -> pub_calib,
            ``test`` -> pub_test), or an explicit list
            of case ids (used for every cohort).
        mode: ``ref_only`` | ``dual_native`` | ``dual_resampled``.
        sequences: ordered sequence families/names, e.g. ``("T1", "T2")``; families: ``T1`` = T1w_IR/T1c/T1c_IAC/T1,
            ``T2`` = T2/hrT2/T2_IAC; exact seq names (``"hrT2"``) are allowed. ``ref`` = first available, ``aux`` =
            second (dual modes); a case lacking the first falls back to the second as ``ref`` (aux None).
        cohorts: cohort ids or names (``anvs.data.common.PUBLIC_COHORTS``).
        augment: random spatial (in-plane) + intensity augmentation, random z-slab crops of thin volumes, side-token
            dropout; False = deterministic.
        resolution_aug: thin volumes (z spacing <= ``thin_z_mm``) are thick-slice simulated with probability
            ``p_degrade`` (thickness from ``degrade_thickness``, random offset) and get ``occ`` targets.
        side_prompt: fill ``sample['side']`` (else always 0).
        mmap: memory-map the uncompressed npz members (fast mode).
        require_mask: drop cases whose ref sequence has no mask.
        require_aux: (dual modes) drop cases without the second sequence.
        aux_to_ref_policy: ``auto`` (label-QC registration for non-test splits, label-free for test splits),
            ``labelqc``, ``labelfree``, ``rigid``, ``affine_only``; calibration splits (``calib``, ``pub_calib``) are
            label-free like test splits.
        z_crop: (min, max) slices of the random z-slab crop for native thin volumes in augment mode; None disables.
        force_degrade: deterministic (thickness_mm, offset_mm) degradation of thin volumes (evaluation, e.g. N5).
        force_degrade_profile / force_degrade_gap: slice profile (``box`` | ``gauss`` | ``trapezoid``) and gap as a
            FRACTION of the thickness (0.1 = 10 %) of the forced degradation.
        resolution_sim: overrides of ``degrade.DEFAULT_RESOLUTION_SIM`` for the randomised training degradation
            (profile, gap, continuous thickness, blur, noise); ``"legacy"`` = the old box / {3, 5, 6.5} mm scheme.
        public_split: public split file stem (default ``public_v3``).
        strict_ref: never fall back to the second sequence when the first is missing (evaluation cohorts).
        labelled_ref: (dual modes, with ``require_mask`` and without ``strict_ref`` / ``xref_label``) when the
            first-family ref of a session is unlabelled but the second family has a labelled member, swap the roles
            instead of dropping the session: ``ref`` = that labelled second-family series (``ref_slot`` 1, its own
            mask), ``aux`` = the first-family series with ``mask`` None (image/affine/spacing kept). Sessions whose
            first family is labelled are untouched. Default False. ``dual_resampled`` with
            ``family_slots`` keeps the family channel order ([aux T1-family resampled, ref T2-family]).
        xref_label: cross-sequence evaluation: ``{'label_seqs': (...), 'mode': 'nearest'|'occupancy'}`` -- the ref series
            need not be labelled; its mask is the label of the first labelled ``label_seqs`` member of the same session
            mapped onto the ref grid through the affines (``anvs.data.eval_cohorts``).
        inplane_patch: optional (H, W) in-plane crop/pad of the ref grid (aux cropped to the matching region).
        family_slots: (``dual_resampled``) a single-sequence session keeps its family channel (``sequences`` order,
            e.g. hrT2-only -> [zeros, hrT2]); False = legacy [ref, zeros]. None (default) = on in training datasets
            (``augment``) only: evaluation paths are slotted by ``anvs.evaluate.prepare_inputs``, which expects the
            legacy layout and would otherwise swap the channels twice.
        p_fg_patch: probability that random z-slab / patch crops are centred on tumour.
        aug_params: overrides of ``DEFAULT_AUG``.
        validate: run ``anvs.contracts.validate_sample`` on every sample.
        case_ids / max_cases: optional extra filtering (debug).
    """

    def __init__(self, split: Union[str, Sequence[str]] = "train", mode: str = "ref_only",
                 sequences: Sequence[str] = ("T1", "T2"), cohorts: Sequence[str] = ("vsseg",),
                 augment: bool = False, resolution_aug: bool = False, side_prompt: bool = False, *,
                 mmap: bool = True, require_mask: bool = True, require_aux: bool = False,
                 aux_to_ref_policy: str = "auto", z_crop: Optional[Tuple[int, int]] = (24, 48),
                 thin_z_mm: float = THIN_Z_MM, p_degrade: float = 0.5,
                 degrade_thickness: Sequence[float] = (3.0, 5.0, 6.5),
                 force_degrade: Optional[Tuple[float, float]] = None, force_degrade_profile: str = "box",
                 force_degrade_gap: float = 0.0, resolution_sim: Optional[Union[str, Mapping[str, Any]]] = None,
                 public_split: str = DEFAULT_PUBLIC_SPLIT, strict_ref: bool = False, labelled_ref: bool = False,
                 xref_label: Optional[Mapping[str, Any]] = None, p_side_unknown: float = 0.3,
                 inplane_patch: Optional[Tuple[int, int]] = None, p_fg_patch: float = 0.67,
                 aug_params: Optional[Mapping[str, Any]] = None, validate: bool = True,
                 family_slots: Optional[bool] = None,
                 case_ids: Optional[Iterable[str]] = None, max_cases: Optional[int] = None,
                 splits_root: Path = SPLITS_ROOT) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if aux_to_ref_policy not in ("auto", "labelqc", "labelfree", "rigid", "affine_only"):
            raise ValueError("bad aux_to_ref_policy")
        self.split, self.mode, self.sequences = split, mode, tuple(sequences)
        self.cohorts = tuple(cohort_id(c) for c in cohorts)
        self.augment, self.resolution_aug, self.side_prompt = augment, resolution_aug, side_prompt
        self.mmap, self.require_mask, self.require_aux = mmap, require_mask, require_aux
        self.z_crop, self.thin_z_mm, self.p_degrade = z_crop, thin_z_mm, p_degrade
        self.degrade_thickness = tuple(float(t) for t in degrade_thickness)
        self.force_degrade, self.p_side_unknown = force_degrade, p_side_unknown
        self.force_degrade_profile, self.force_degrade_gap = str(force_degrade_profile), float(force_degrade_gap)
        if resolution_sim == "legacy":
            self.resolution_sim = dict(LEGACY_RESOLUTION_SIM, thickness_set=self.degrade_thickness)
        else:
            unknown = set(resolution_sim or {}) - set(DEFAULT_RESOLUTION_SIM)
            if unknown:
                raise ValueError(f"unknown resolution_sim keys {sorted(unknown)}; known {sorted(DEFAULT_RESOLUTION_SIM)}")
            self.resolution_sim = dict(DEFAULT_RESOLUTION_SIM, **(resolution_sim or {}))
        self.public_split, self.strict_ref, self.labelled_ref = public_split, bool(strict_ref), bool(labelled_ref)
        self.xref_label = None if not xref_label else dict(xref_label)
        self.inplane_patch, self.p_fg_patch, self.validate = inplane_patch, p_fg_patch, validate
        self.aug = dict(DEFAULT_AUG, **(aug_params or {}))
        self.family_slots = bool(augment) if family_slots is None else bool(family_slots)
        is_test = isinstance(split, str) and (split in TEST_SPLITS or split in CALIB_SPLITS)
        self.policy = ("labelfree" if is_test else "labelqc") if aux_to_ref_policy == "auto" else aux_to_ref_policy
        self._spatial = RandInPlaneAffineDualD(self.aug)
        self._intensity = build_intensity_transform(["ref", "aux"], self.aug)
        want = None if case_ids is None else set(case_ids)
        self.items: List[Dict[str, Any]] = []
        for c in self.cohorts:
            idx = _read_index(c)
            ids = resolve_split(split, c, splits_root, public_split)
            by_case = {k: g for k, g in idx.groupby("case_id")}
            for cid in ids:
                if (want is not None and cid not in want) or cid not in by_case:
                    continue
                item = self._make_item(c, cid, by_case[cid])
                if item is not None:
                    self.items.append(item)
        if max_cases is not None:
            self.items = self.items[:max_cases]

    # ---------------------------------------------------------------------------------------------------------------
    def _resolve_seq(self, want: str, rows: Mapping[str, Dict[str, str]], require_mask: Optional[bool] = None
                     ) -> Optional[Dict[str, str]]:
        """First available member of a family (``T1``), an exact seq name, or a ``'|'``-separated priority list
        (``'T1c_IAC|T1c'``); with ``require_mask`` a labelled member is preferred."""
        members = SEQ_FAMILIES.get(want) or tuple(m for m in want.split("|") if m)
        if self.require_mask if require_mask is None else require_mask:  # prefer a labelled member (e.g. a segmented T1c_IAC over an unlabelled whole-brain T1c)
            for m in members:
                if m in rows and str(rows[m].get("has_mask")) == "True":
                    return rows[m]
        for m in members:
            if m in rows:
                return rows[m]
        return None

    def _make_item(self, cohort: str, case_id: str, g: "Any") -> Optional[Dict[str, Any]]:
        rows: Dict[str, Dict[str, str]] = {}
        for r in g.sort_values("seq_file").to_dict("records"):
            rows.setdefault(r["seq"], r)
        label = None
        if self.xref_label:  # cross-sequence: ref may be unlabelled; the label comes from another series
            ref = self._resolve_seq(self.sequences[0], rows, require_mask=False)
            for m in self.xref_label.get("label_seqs", ()):
                if m in rows and str(rows[m].get("has_mask")) == "True":
                    label = rows[m]
                    break
            if ref is None or label is None or label is ref:
                return None
        else:
            ref = self._resolve_seq(self.sequences[0], rows)
        aux = None
        if self.mode != "ref_only" and len(self.sequences) > 1:
            aux = self._resolve_seq(self.sequences[1], rows)
            if ref is None and not self.strict_ref:
                ref, aux = aux, None
        if ref is None:
            return None
        if self.strict_ref and ref["seq"] not in (SEQ_FAMILIES.get(self.sequences[0]) or self.sequences[0].split("|")):
            return None
        swap = False
        if (self.labelled_ref and self.require_mask and not self.strict_ref and label is None and not self.xref_label
                and aux is not None and str(ref.get("has_mask")) != "True" and str(aux.get("has_mask")) == "True"):
            # unlabelled first-family ref + labelled second-family member: the labelled series becomes the ref (its
            # own label), the first-family series stays as an UNLABELLED aux (mask dropped in __getitem__)
            ref, aux, swap = aux, ref, True
        if self.require_mask and label is None and str(ref.get("has_mask")) != "True":
            return None
        if self.require_aux and self.mode != "ref_only" and aux is None:
            return None
        item = {"cohort": cohort, "case_id": case_id, "ref": ref, "aux": aux, "label": label,
                "ref_slot": self._family_slot(ref["seq"])}
        if swap:
            item["labelled_ref_swap"] = True
        return item

    def _family_slot(self, seq: str) -> int:
        """Index of the ``sequences`` entry whose family/name list contains ``seq`` (0 when ambiguous/unknown).

        ``dual_resampled`` puts a single-sequence session into this channel, so a T2-family-only session lands in the
        T2 slot (channel 1) instead of the T1 slot after the ref fallback (e.g. hrT2-only sessions)."""
        for k, want in enumerate(self.sequences):
            if seq in (SEQ_FAMILIES.get(want) or tuple(m for m in want.split("|") if m)):
                return k
        return 0

    def __len__(self) -> int:
        return len(self.items)

    @property
    def case_ids(self) -> List[str]:
        return [it["case_id"] for it in self.items]

    # ---------------------------------------------------------------------------------------------------------------
    def _rng(self, i: int) -> np.random.Generator:
        if self.augment:
            return np.random.default_rng(int(torch.randint(0, 2 ** 62, (1,)).item()))
        return np.random.default_rng([2026, i])

    def _load_seq(self, row: Dict[str, str]) -> Dict[str, Any]:
        c = load_npz(row["path"], mmap=self.mmap)
        return {"image": torch.from_numpy(np.asarray(c["image"], dtype=np.float32)),
                "mask": torch.from_numpy(np.array(c["mask"], dtype=np.uint8)) if "mask" in c else None,
                "occ": None, "affine": np.asarray(c["affine"], np.float64), "z_mm": np.asarray(c["z_mm"], np.float64),
                "seq": str(c["seq"]), "seq_detail": str(c.get("seq_detail", c["seq"])),
                "orig_spacing": [float(v) for v in c["orig_spacing"]],
                "mask_vol_ml_orig": _orig_mask_volume(c.get("qc"))}

    def _aux_to_ref(self, item: Dict[str, Any], ref: Dict[str, Any], aux: Dict[str, Any]) -> Tuple[np.ndarray, str]:
        p = CACHE_ROOT / item["cohort"] / item["case_id"] / "aux_to_ref.json"
        if self.policy != "affine_only" and p.exists():
            rec = json.loads(p.read_text())
            same = rec.get("ref_seq_file") == item["ref"]["seq_file"] and rec.get("aux_seq_file") == item["aux"]["seq_file"]
            swapped = rec.get("ref_seq_file") == item["aux"]["seq_file"] and rec.get("aux_seq_file") == item["ref"]["seq_file"]
            if same or swapped:  # swapped roles (e.g. a T2-ref evaluation cohort with T1c as aux): use the inverse map
                fix = (lambda m: m) if same else np.linalg.inv
                if self.policy == "rigid" and rec.get("rigid") is not None:
                    return fix(np.asarray(rec["rigid"], np.float64)), "rigid"
                key = "matrix_labelqc" if self.policy == "labelqc" else "matrix_labelfree"
                sel = rec["selected_labelqc"] if self.policy == "labelqc" else rec["selected_labelfree"]
                if key in rec:
                    return fix(np.asarray(rec[key], np.float64)), sel + ("" if same else "_inverted")
        return affine_only_aux_to_ref(aux["affine"], ref["affine"]), "affine_only"

    # ---------------------------------------------------------------------------------------------------------------
    def _degrade(self, w: Dict[str, Any], rng: np.random.Generator) -> None:
        ref, aux = w["ref"], w["aux"]
        if self.force_degrade is not None:
            t, off = (float(v) for v in self.force_degrade)
            sim = {"thickness_mm": t, "offset_mm": off, "profile": self.force_degrade_profile,
                   "gap_frac": self.force_degrade_gap, "gap_mm": self.force_degrade_gap * t, "ramp": 0.4,
                   "blur_sigma_mm": 0.0, "noise_std": 0.0}
        else:
            sim = sample_resolution_sim(rng, self.resolution_sim)
            t, off = sim["thickness_mm"], sim["offset_mm"]
        start = float(slice_edges(ref["z_mm"])[0].min()) + off
        for name, s in (("ref", ref), ("aux", aux)):
            if s is None:
                continue
            if s is aux:
                # express the ref slab start along the aux normal (same physical slabs for both grids)
                n_r, n_a = slice_normal(ref["affine"]), slice_normal(aux["affine"])
                if float(n_r @ n_a) < 0.999:  # strongly different orientation: degrade aux on its own slabs
                    start_s = float(slice_edges(s["z_mm"])[0].min()) + off
                else:
                    start_s = start
            else:
                start_s = start
            try:
                d = simulate_thick_slices(s["image"].numpy(), None if s["mask"] is None else s["mask"].numpy(),
                                          s["z_mm"], t, start=start_s, gap=sim["gap_mm"], profile=sim["profile"],
                                          ramp=sim["ramp"])
            except ValueError:
                if s is aux:  # aux too short for these slabs: drop it rather than fail
                    w["aux"] = None
                    continue
                # ref too short for the sampled slabs (short series, e.g. 17.6 mm for 7.3 mm slabs):
                # skip the degradation for this sample instead of failing the whole run.
                # ref is processed first, so nothing has been modified yet.
                self._n_degrade_skipped = getattr(self, "_n_degrade_skipped", 0) + 1
                return
            new_aff, smap = thick_affine(s["affine"], s["z_mm"], d["z_mm"])
            img = d["image"]
            if sim["blur_sigma_mm"] > 0 or sim["noise_std"] > 0:  # independent draw per sequence
                img = apply_inplane_blur_noise(img, spacing_from_affine(new_aff)[:2], sim["blur_sigma_mm"],
                                               sim["noise_std"], rng)
            s.update(image=torch.from_numpy(np.ascontiguousarray(img)), affine=new_aff, z_mm=d["z_mm"],
                     mask=None if d["mask"] is None else torch.from_numpy(d["mask"]),
                     occ=None if d["occ"] is None else torch.from_numpy(np.ascontiguousarray(d["occ"])))
            s["_smap"] = smap
        if w["aux"] is not None:
            w["aux_to_ref"] = np.linalg.inv(ref["_smap"]) @ w["aux_to_ref"] @ w["aux"]["_smap"]
        w["degraded"] = dict(sim, pitch_mm=t + sim["gap_mm"], forced=self.force_degrade is not None)
        if ref.get("occ") is not None:  # exact thin-mask volume inside the covered cells (sum occ x voxel volume)
            w["degraded"]["ref_volume_ml"] = float(ref["occ"].sum()) * float(np.prod(spacing_from_affine(ref["affine"]))) / 1000.0

    def _crop_z(self, w: Dict[str, Any], rng: np.random.Generator) -> None:
        ref = w["ref"]
        Z = ref["image"].shape[0]
        lo, hi = self.z_crop  # type: ignore[misc]
        if Z <= hi:
            return
        L = int(rng.integers(lo, hi + 1))
        k0 = int(rng.integers(0, Z - L + 1))
        if ref["mask"] is not None and rng.random() < self.p_fg_patch:
            zs = torch.nonzero(ref["mask"].flatten(1).any(1)).flatten()
            if zs.numel():
                kc = int(zs[int(rng.integers(0, zs.numel()))])
                k0 = int(np.clip(kc - L // 2 + rng.integers(-L // 4, L // 4 + 1), 0, Z - L))
        self._crop(w, (0, 0, k0), (ref["image"].shape[2], ref["image"].shape[1], L))
        w["z_crop"] = [k0, k0 + L]

    def _crop_patch(self, w: Dict[str, Any], rng: np.random.Generator) -> None:
        ref = w["ref"]
        Z, H, W = ref["image"].shape
        ph, pw = self.inplane_patch  # type: ignore[misc]
        if self.augment:
            cy, cx = rng.uniform(ph / 2, max(ph / 2, H - ph / 2)), rng.uniform(pw / 2, max(pw / 2, W - pw / 2))
            if ref["mask"] is not None and ref["mask"].any() and rng.random() < self.p_fg_patch:
                nz = torch.nonzero(ref["mask"])
                z, y, x = nz[int(rng.integers(0, nz.shape[0]))].tolist()
                cy, cx = y + rng.uniform(-ph / 4, ph / 4), x + rng.uniform(-pw / 4, pw / 4)
        else:
            cy, cx = H / 2.0, W / 2.0
        y0, x0 = int(round(cy - ph / 2)), int(round(cx - pw / 2))
        if H >= ph:
            y0 = int(np.clip(y0, 0, H - ph))
        else:
            y0 = -((ph - H) // 2)
        if W >= pw:
            x0 = int(np.clip(x0, 0, W - pw))
        else:
            x0 = -((pw - W) // 2)
        self._crop(w, (x0, y0, 0), (pw, ph, Z))
        w["patch"] = [x0, y0, pw, ph]

    def _crop(self, w: Dict[str, Any], off_xyz: Tuple[int, int, int], size_xyz: Tuple[int, int, int]) -> None:
        """Crop/pad the ref grid to the box (offset, size) and the aux grid to the matching region (+margin)."""
        ref = w["ref"]
        _crop_seq(ref, off_xyz, size_xyz)
        aux = w.get("aux")
        if aux is None:
            return
        # ref box corners -> aux voxels
        x0, y0, z0 = off_xyz
        sx, sy, sz = size_xyz
        corners = np.array([[x, y, z, 1.0] for x in (x0, x0 + sx - 1) for y in (y0, y0 + sy - 1)
                            for z in (z0, z0 + sz - 1)]).T
        u = (np.linalg.inv(w["aux_to_ref"]) @ corners)[:3]
        Za, Ha, Wa = aux["image"].shape
        lo = np.floor(u.min(axis=1)).astype(int) - np.array([8, 8, 1])
        hi = np.ceil(u.max(axis=1)).astype(int) + np.array([8, 8, 1]) + 1
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, [Wa, Ha, Za])
        if np.any(hi <= lo):  # no overlap: keep a 1-slice aux to stay valid
            lo, hi = np.zeros(3, int), np.array([Wa, Ha, Za])
        a_off = (int(lo[0]), int(lo[1]), int(lo[2]))
        _crop_seq(aux, a_off, tuple(int(v) for v in (hi - lo)))
        w["aux_to_ref"] = np.linalg.inv(voxel_shift(*off_xyz)) @ w["aux_to_ref"] @ voxel_shift(*a_off)

    # ---------------------------------------------------------------------------------------------------------------
    def __getitem__(self, i: int) -> Dict[str, Any]:
        item = self.items[i]
        rng = self._rng(i)
        ref = self._load_seq(item["ref"])
        xref = None
        if item.get("label") is not None:
            from .eval_cohorts import get_xref

            xref = get_xref(item["cohort"], item["case_id"], item["ref"]["seq_file"], item["label"]["seq_file"],
                            str(self.xref_label.get("mode", "nearest")))
            ref["mask"] = torch.from_numpy(np.ascontiguousarray(xref["mask_cached"], dtype=np.uint8))
        aux = self._load_seq(item["aux"]) if item["aux"] is not None else None
        if aux is not None and item.get("labelled_ref_swap"):
            aux["mask"] = None  # labelled_ref: the first-family aux is unlabelled (never supervise it)
        w: Dict[str, Any] = {"ref": ref, "aux": aux, "aux_to_ref": None, "degraded": None, "z_crop": None,
                             "patch": None}
        src = None
        if aux is not None:
            w["aux_to_ref"], src = self._aux_to_ref(item, ref, aux)
        # side token
        lat_mask = item["ref"].get("laterality", "")
        lat_text = item["ref"].get("lat_text", "")
        side, side_source = 0, "none"
        if self.side_prompt:
            if self.augment:
                side = laterality_to_side(lat_mask) if rng.random() >= self.p_side_unknown else 0
                side_source = "mask" if side else "dropped"
            else:
                side = laterality_to_side(lat_text)
                side_source = "report" if side else "none"
        w["side"], w["side_source"] = side, side_source
        # resolution handling (thin volumes only)
        sz = float(spacing_from_affine(ref["affine"])[2])
        thin = sz <= self.thin_z_mm + 1e-6
        if thin and (self.force_degrade is not None or
                     (self.resolution_aug and self.augment and rng.random() < self.p_degrade)):
            self._degrade(w, rng)
        elif thin and self.augment and self.z_crop is not None:
            self._crop_z(w, rng)
        if self.inplane_patch is not None:
            self._crop_patch(w, rng)
        if self.augment:
            self._spatial.set_random_state(seed=int(rng.integers(0, 2 ** 31 - 1)))
            w = self._spatial(w)
            self._intensity.set_random_state(seed=int(rng.integers(0, 2 ** 31 - 1)))
            d = {"ref": w["ref"]["image"]}
            if w["aux"] is not None:
                d["aux"] = w["aux"]["image"]
            d = self._intensity(d)
            w["ref"]["image"] = _plain(d["ref"])
            if w["aux"] is not None:
                w["aux"]["image"] = _plain(d["aux"])
        return self._finalise(item, w, src, sz, xref)

    def _finalise(self, item: Dict[str, Any], w: Dict[str, Any], src: Optional[str], sz_native: float,
                  xref: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        ref, aux = w["ref"], w["aux"]
        sample: Dict[str, Any] = {"case_id": item["case_id"], "cohort": item["cohort"], "ref": _to_seqdict(ref),
                                  "aux": _to_seqdict(aux) if (aux is not None and self.mode != "ref_only") else None,
                                  "aux_to_ref": None, "side": int(w["side"]), "image": None, "aux_on_ref": None}
        if sample["aux"] is not None:
            sample["aux_to_ref"] = torch.as_tensor(w["aux_to_ref"], dtype=torch.float32)
        ref_img = sample["ref"]["image"]
        if self.mode == "ref_only":
            sample["image"] = ref_img
        elif self.mode == "dual_resampled":
            shp = ref_img.shape[1:]
            if aux is not None:
                # one trilinear pass for image and mask: image shifted so that outside-FOV = its minimum,
                # mask = trilinear interpolation thresholded at 0.5 (same rule as the cache)
                mn = float(aux["image"].min())
                chans = [aux["image"] - mn] + ([aux["mask"].float()] if aux["mask"] is not None else [])
                res = resample_to_ref(torch.stack(chans), w["aux_to_ref"], shp, "bilinear", "zeros")
                a_img = res[0] + mn
                a_msk = (res[1] > 0.5).to(torch.uint8)[None] if aux["mask"] is not None else None
                sample["aux_on_ref"] = {"image": a_img[None], "mask": a_msk}
                # family slots: a T2-family ref (labelled_ref swap) puts the resampled T1-family aux into ch0
                chans = [a_img[None], ref_img] if (self.family_slots and item.get("ref_slot", 0) == 1) else \
                    [ref_img, a_img[None]]
                sample["image"] = torch.cat(chans, dim=0)
            else:
                # missing family -> zero channel; the present series keeps its family slot (ch0 T1, ch1 T2)
                zeros = torch.zeros_like(ref_img)
                chans = [zeros, ref_img] if (self.family_slots and item.get("ref_slot", 0) == 1) else [ref_img, zeros]
                sample["image"] = torch.cat(chans, dim=0)
        sample["meta"] = {
            "patient_id": item["ref"].get("patient_id", item["case_id"]), "site": item["ref"].get("site", ""),
            "ref_seq_file": item["ref"]["seq_file"], "aux_seq_file": item["aux"]["seq_file"] if item["aux"] else None,
            "ref_seq_detail": ref["seq_detail"], "aux_seq_detail": aux["seq_detail"] if aux is not None else None,
            "aux_available": aux is not None, "aux_to_ref_source": src, "aux_to_ref_policy": self.policy,
            "laterality_mask": item["ref"].get("laterality", ""), "laterality_text": item["ref"].get("lat_text", ""),
            "side_source": w.get("side_source", "none"),  # 'report' = report text (allowed at test time)
            "lr_flipped": bool(w.get("lat_flipped", False)), "degraded": w["degraded"], "z_crop": w["z_crop"],
            "patch": w["patch"], "aug": w.get("aug"), "native_z_spacing": sz_native,
            "ref_orig_spacing": ref["orig_spacing"], "mask_vol_ml_ref_cache": _f(item["ref"].get("mask_vol_ml")),
            "ref_path": item["ref"]["path"], "aux_path": item["aux"]["path"] if item["aux"] else None,
            "ref_slice_thickness": _thickness_of(item["ref"], ref, w["degraded"]),
            "aux_slice_thickness": _thickness_of(item["aux"], aux, w["degraded"]) if aux is not None else None,
            "public_split": self.public_split,
            **({"labelled_ref_swap": True} if item.get("labelled_ref_swap") else {}),
            # reference volume (mL) for volumetry: degraded -> exact thin volume in the covered cells; cross-sequence ->
            # the label series' own volume on its original grid; else the cached-grid mask volume of the ref
            "ref_volume_ml": (w["degraded"] or {}).get("ref_volume_ml") if w["degraded"] else (
                xref["ref_volume_ml"] if xref is not None else (
                    ref.get("mask_vol_ml_orig") if ref.get("mask_vol_ml_orig") is not None
                    else _f(item["ref"].get("mask_vol_ml")))),
        }
        if xref is not None:
            sample["meta"].update(ref_label_seq_file=item["label"]["seq_file"], ref_label_seq=item["label"]["seq"],
                                  ref_label_xref=xref["path"], ref_label_mode=xref["mode"],
                                  ref_label_inside_fov_frac=xref["inside_fov_frac"],
                                  mask_vol_ml_ref_cache=float(xref["mask_cached"].sum()) * float(
                                      np.prod(spacing_from_affine(ref["affine"]))) / 1000.0)
        if self.validate:
            validate_sample(sample)
        return sample


def _thickness_of(row: Optional[Mapping[str, Any]], s: Mapping[str, Any], degraded: Optional[Mapping[str, Any]]
                  ) -> Optional[float]:
    """Slice thickness (mm): simulated thickness if degraded, else acquisition metadata, else the z spacing."""
    if row is None:
        return None
    if degraded is not None:
        return float(degraded["thickness_mm"])
    v = _f(row.get("slice_thickness"))
    if v is not None and np.isfinite(v) and v > 0:
        return v
    return float(spacing_from_affine(s["affine"])[2])


def _orig_mask_volume(qc: Any) -> Optional[float]:
    """Label volume (mL) on the ORIGINAL grid after the cache hygiene, from the npz qc json (None without a label)."""
    try:
        q = json.loads(str(qc))
    except (TypeError, ValueError):
        return None
    v = q.get("mask_vol_ml_after_hygiene_orig", q.get("mask_vol_ml_orig"))
    return None if v is None else float(v)


def _plain(x: Any) -> torch.Tensor:
    """MONAI MetaTensor / numpy -> plain float32 torch tensor."""
    if hasattr(x, "as_tensor"):
        x = x.as_tensor()
    return torch.as_tensor(x, dtype=torch.float32).contiguous()


def _f(v: Any) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _crop_seq(s: Dict[str, Any], off_xyz: Tuple[int, int, int], size_xyz: Tuple[int, int, int]) -> None:
    """Crop (or pad, for negative offsets / oversize) a working sequence; updates affine and z_mm."""
    x0, y0, z0 = off_xyz
    sx, sy, sz = size_xyz
    Z, H, W = s["image"].shape

    def cp(t: Optional[torch.Tensor], fill: float) -> Optional[torch.Tensor]:
        if t is None:
            return None
        out = torch.full((sz, sy, sx), fill, dtype=t.dtype)
        zs, ys, xs = max(z0, 0), max(y0, 0), max(x0, 0)
        ze, ye, xe = min(z0 + sz, Z), min(y0 + sy, H), min(x0 + sx, W)
        if ze > zs and ye > ys and xe > xs:
            out[zs - z0:ze - z0, ys - y0:ye - y0, xs - x0:xe - x0] = t[zs:ze, ys:ye, xs:xe]
        return out

    fill = float(s["image"].min())
    s["image"] = cp(s["image"], fill)
    s["mask"] = cp(s["mask"], 0)
    s["occ"] = cp(s["occ"], 0.0)
    s["affine"] = np.asarray(s["affine"], np.float64) @ voxel_shift(x0, y0, z0)
    n = slice_normal(s["affine"])
    s["z_mm"] = float(s["affine"][:3, 3] @ n) + np.arange(sz) * float(s["affine"][:3, 2] @ n)


def _to_seqdict(s: Dict[str, Any]) -> Dict[str, Any]:
    img = s["image"].float()
    return {"image": img[None].contiguous(),
            "mask": None if s["mask"] is None else s["mask"].to(torch.uint8)[None].contiguous(),
            "occ": None if s["occ"] is None else s["occ"].float()[None].contiguous(),
            "affine": torch.as_tensor(s["affine"], dtype=torch.float64),
            "spacing": torch.as_tensor(spacing_from_affine(s["affine"]), dtype=torch.float32),
            "z_mm": torch.as_tensor(np.asarray(s["z_mm"]), dtype=torch.float32), "seq": s["seq"]}


# ====================================================================================================================
# Engine factory (anvs.train.build_dataset prefers this when present)
# ====================================================================================================================
#: config sequence names -> VSDataset sequence families (``T1w_IR`` / ``T2w`` resolve to the family, so that every
#: member of the family -- T1c / hrT2 / ... -- is found).
SEQ_ALIASES: Dict[str, str] = {"T1w_IR": "T1", "T1w": "T1", "t1": "T1", "T2w": "T2", "t2": "T2"}

#: engine/config modes -> (VSDataset mode, which sequences to keep)
_MODE_ALIASES: Dict[str, Tuple[str, Optional[int]]] = {
    "t1": ("ref_only", 0), "ref": ("ref_only", 0), "t2": ("ref_only", 1), "aux": ("ref_only", 1),
    "ref_only": ("ref_only", None), "dual_native": ("dual_native", None), "dual_resampled": ("dual_resampled", None),
}

#: ``data:`` keys forwarded verbatim to :class:`VSDataset` (when present and not None)
_FORWARD_KEYS = ("side_prompt", "mmap", "require_mask", "require_aux", "aux_to_ref_policy", "thin_z_mm", "p_degrade",
                 "degrade_thickness", "force_degrade", "force_degrade_profile", "force_degrade_gap", "resolution_sim",
                 "public_split", "strict_ref", "xref_label", "p_side_unknown", "inplane_patch", "p_fg_patch",
                 "aug_params", "validate", "case_ids", "max_cases", "family_slots", "labelled_ref")


def build_dataset(data_cfg: Mapping[str, Any], split: Union[str, Sequence[str]], train: bool) -> VSDataset:
    """Build a :class:`VSDataset` from a config ``data:`` block (the factory ``anvs.train`` calls).

    * ``mode``: ``t1``/``t2`` -> ``ref_only`` with the first/second of ``sequences``; the VSDataset modes pass through.
    * ``sequences``: aliases ``T1w_IR``/``T2w`` map to the ``T1``/``T2`` families (:data:`SEQ_ALIASES`).
    * ``augment`` = ``train``; ``resolution_aug`` and ``z_crop`` only act in training.
    * ``data.patch`` is NOT forwarded: the engine crops tensor-model patches itself and runs sliding-window inference
      on whole volumes (use ``data.inplane_patch`` for a dataset-side in-plane crop).
    * Every key in :data:`_FORWARD_KEYS` that is set in ``data_cfg`` is forwarded (``side_prompt``, ``z_crop``, ...).
    """
    d = dict(data_cfg or {})
    cohorts = [str(c) for c in (d.get("cohorts") or ("vsseg",))]
    from .eval_cohorts import build_eval_dataset, is_eval_cohort

    if any(is_eval_cohort(c) for c in cohorts):  # evaluation cohort ids (anvs.data.eval_cohorts.EVAL_COHORTS)
        if len(cohorts) != 1:
            raise ValueError(f"evaluation cohort ids must be used alone, got {cohorts}")
        return build_eval_dataset(cohorts[0], d, split)
    # data.split names the public split file (e.g. public_v3)
    if d.get("public_split") is None and str(d.get("split") or "").startswith("public_"):
        d["public_split"] = str(d["split"])
    mode_in = str(d.get("mode") or "ref_only")
    if mode_in not in _MODE_ALIASES:
        raise ValueError(f"data.mode '{mode_in}' not in {sorted(_MODE_ALIASES)}")
    mode, keep = _MODE_ALIASES[mode_in]
    seqs = [SEQ_ALIASES.get(str(s), str(s)) for s in (d.get("sequences") or ("T1", "T2"))]
    if keep is not None:
        seqs = [seqs[min(keep, len(seqs) - 1)]]
    kw: Dict[str, Any] = {k: d[k] for k in _FORWARD_KEYS if d.get(k) is not None}
    for k in ("degrade_thickness", "force_degrade", "inplane_patch", "case_ids"):
        if k in kw and isinstance(kw[k], list):
            kw[k] = tuple(kw[k])
    if "z_crop" in d:  # explicit null disables the z-slab crop
        kw["z_crop"] = None if d["z_crop"] is None else tuple(int(v) for v in d["z_crop"])
    return VSDataset(split=split, mode=mode, sequences=tuple(seqs), cohorts=tuple(cohorts),
                     augment=bool(train), resolution_aug=bool(train and d.get("resolution_aug", False)), **kw)
