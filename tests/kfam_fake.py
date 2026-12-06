"""Synthetic K-source dataset for the model / engine tests (test-only; the real ``KFamDataset`` follows the same sample
contract, ``anvs.contracts.validate_kfam_sample``).

Each case: a world-space "tumour" (nested ellipsoids: WT > TC > ET for the four-source BraTS-like layout 'k4', one
lesion for the three-source layout 'k3'), a reference grid that carries the label, and every other family on its OWN grid (``grid='mixed'``:
shifted origin, other shape, other slice spacing, a small in-plane rotation for one family; ``'coreg'``: all families
on the reference grid, identity maps). Every family sees the regions with its own contrast, so subsets differ in what
they show (t1c shows ET, t2f shows WT, ...). Images are float32 with a z-scored-like range; outside a family's FOV the
resampled stack carries that family's minimum, an absent family is an all-zero channel.

``build_dataset(data_cfg, split, train)`` is the engine hook (``data.kfam_builder: tests/kfam_fake.py:build_dataset``);
``data_cfg['fake_kfam']`` holds the constructor arguments below.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch

LAYOUTS = {
    "k4": {"families": ("t1n", "t1c", "t2w", "t2f"), "ref_family": "t1c", "regions": ("WT", "TC", "ET"),
           # class map: 1 edema, 2 non-enhancing core, 3 enhancing ring
           "region_classes": {"WT": (1, 2, 3), "TC": (2, 3), "ET": (3,)},
           "contrast": {"t1n": {1: 0.3, 2: -0.6, 3: 0.2}, "t1c": {1: 0.1, 2: -0.4, 3: 2.2},
                        "t2w": {1: 1.0, 2: 1.6, 3: 0.7}, "t2f": {1: 2.0, 2: 0.4, 3: 0.9}}},
    "k3": {"families": ("dwi", "adc", "flair"), "ref_family": "dwi", "regions": ("lesion",),
           "region_classes": {"lesion": (1,)},
           "contrast": {"dwi": {1: 2.0}, "adc": {1: -1.6}, "flair": {1: 1.0}}},
}


def _rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    R = np.eye(4)
    R[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    return R


def _affine(spacing_xyz: Sequence[float], origin: Sequence[float], rot_deg: float = 0.0) -> np.ndarray:
    A = np.diag([float(spacing_xyz[0]), float(spacing_xyz[1]), float(spacing_xyz[2]), 1.0])
    A[:3, 3] = origin
    if rot_deg:
        A = _rot_z(rot_deg) @ A
    return A


def _world(shape_zyx: Sequence[int], A: np.ndarray) -> np.ndarray:
    z, y, x = np.meshgrid(*[np.arange(n) for n in shape_zyx], indexing="ij")
    vox = np.stack([x.ravel(), y.ravel(), z.ravel(), np.ones(x.size)], 0)
    return (A @ vox)[:3].T.reshape(*shape_zyx, 3)


def _class_map(w: np.ndarray, center: np.ndarray, radii: np.ndarray, layout: str, no_et: bool) -> np.ndarray:
    r = np.sqrt((((w - center) / radii) ** 2).sum(-1))
    cm = np.zeros(w.shape[:3], np.uint8)
    if layout == "k3":
        cm[r <= 1.0] = 1
        return cm
    cm[r <= 1.0] = 1          # edema
    cm[r <= 0.62] = 3         # enhancing ring
    cm[r <= 0.38] = 2         # non-enhancing core
    if no_et:
        cm[cm == 3] = 2
    return cm


def resample_to_ref(img: torch.Tensor, src_to_ref: torch.Tensor, ref_shape: Sequence[int]) -> torch.Tensor:
    """Two-source ``dual_resampled`` convention: trilinear on voxel centres, outside the FOV = the source minimum."""
    from anvs.train import resample_to_grid

    mn = img.min()
    out = resample_to_grid((img - mn)[None] if img.ndim == 3 else img - mn,
                           torch.linalg.inv(src_to_ref.double()).float(), ref_shape)
    return out[0] + mn


class FakeKFamDataset(torch.utils.data.Dataset):
    """Contract samples (design 2.3) for ``layout`` k4 (t1n, t1c, t2w, t2f; ref t1c; WT/TC/ET) or k3 (dwi, adc, flair;
    ref dwi; lesion).

    Args:
        n_cases, split, seed: deterministic per (seed, split, index).
        mode: ``kfam_native`` (list models) | ``kfam_resampled`` (adds ``image`` [K,Z,H,W] on the reference grid).
        grid: ``mixed`` (own grids, see module doc) | ``coreg`` (all on the reference grid).
        protocol: ``coreg`` / ``native`` (as generated) | ``thick5`` (non-reference families on 5 mm slices).
        shape: reference grid (Z, H, W); ``z_spacing`` its slice spacing (in-plane 1 mm).
        missing: {case index: [families]} absent on disk (real missingness; never the reference).
        no_et_cases: case indices without ET (empty ET region).
        regions: region order (default the layout's).
    """

    def __init__(self, layout: str = "k4", n_cases: int = 4, split: str = "train", seed: int = 2026,
                 mode: str = "kfam_native", grid: str = "mixed", protocol: str = "coreg",
                 shape: Sequence[int] = (10, 40, 40), z_spacing: float = 2.0,
                 missing: Optional[Dict[int, Sequence[str]]] = None, no_et_cases: Sequence[int] = (),
                 regions: Optional[Sequence[str]] = None, dataset: Optional[str] = None,
                 input_families: Optional[Sequence[str]] = None, withhold: Optional[Sequence[str]] = None,
                 **_: Any) -> None:
        lay = LAYOUTS[layout]
        self.layout, self.n, self.split, self.seed = layout, int(n_cases), split, int(seed)
        self.families: Tuple[str, ...] = tuple(lay["families"])
        self.ref_family: str = lay["ref_family"]
        self.regions: Tuple[str, ...] = tuple(regions or lay["regions"])
        self.region_classes = lay["region_classes"]
        self.contrast = lay["contrast"]
        self.mode, self.grid, self.protocol = mode, grid, protocol
        self.shape = tuple(int(v) for v in shape)
        self.zs = float(z_spacing)
        self.missing = {int(k): tuple(v) for k, v in (missing or {}).items()}
        self.no_et = {int(i) for i in no_et_cases}
        self.dataset = dataset or f"fake_{layout}"
        self.input_families = None if not input_families else tuple(f for f in self.families if f in set(input_families))
        self.withhold = tuple(f for f in self.families if f in set(withhold or ()))
        self.offset = {"train": 0, "calib": 5_000, "val": 10_000, "test": 20_000}.get(split, 30_000)

    def __len__(self) -> int:
        return self.n

    def _grid_of(self, f: str, rng: np.random.Generator, A_ref: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int], Dict]:
        Z, H, W = self.shape
        if f == self.ref_family or (self.grid == "coreg" and self.protocol in ("coreg", "native")):
            return A_ref, (Z, H, W), {"thickness_mm": self.zs, "orientation": "axial", "tilt_deg": 0.0, "gap_mm": 0.0,
                                      "profile": "native", "exact_reslice": True, "registration": "identity"}
        if self.layout == "k3" and f == "adc":  # ADC on the DWI grid
            return A_ref, (Z, H, W), {"thickness_mm": self.zs, "orientation": "axial", "tilt_deg": 0.0,
                                      "gap_mm": 0.0, "profile": "native", "exact_reslice": True,
                                      "registration": "identity"}
        k = self.families.index(f)
        zs = 5.0 if self.protocol == "thick5" else (self.zs if k % 2 == 0 else 1.5 * self.zs)
        Zf = int(math.ceil(Z * self.zs / zs)) + (1 if k % 2 else 0)
        Hf, Wf = H + 8 * (k % 2) - 4, W + 4 * ((k + 1) % 2)
        rot = 6.0 if (self.grid == "mixed" and k == len(self.families) - 1) else 0.0
        if self.grid == "coreg":  # thick5 on co-registered data: only the slice spacing changes
            rot, Hf, Wf = 0.0, H, W
        o = A_ref[:3, 3] + np.array([rng.uniform(-2.5, 2.5), rng.uniform(-2.5, 2.5), rng.uniform(-1.0, 1.0)])
        if self.grid == "coreg":
            o = A_ref[:3, 3].copy()
        A = _affine((1.0, 1.0, zs), o, rot)
        return A, (Zf, Hf, Wf), {"thickness_mm": zs, "orientation": "axial", "tilt_deg": rot, "gap_mm": 0.0,
                                 "profile": "box", "exact_reslice": rot == 0.0,
                                 "registration": "identity" if self.grid == "coreg" else "rigid"}

    def __getitem__(self, i: int) -> Dict[str, Any]:
        from anvs.contracts import validate_kfam_sample, validate_sample

        rng = np.random.default_rng(self.seed + self.offset + int(i))
        Z, H, W = self.shape
        A_ref = _affine((1.0, 1.0, self.zs), (-0.5 * W, -0.5 * H, -0.5 * self.zs * Z))
        center = np.array([rng.uniform(-4, 4), rng.uniform(-4, 4), rng.uniform(-2, 2)])
        radii = np.array([rng.uniform(7, 11), rng.uniform(7, 11), rng.uniform(5, 8)])
        no_et = int(i) in self.no_et
        absent = set(self.missing.get(int(i), ()))
        if self.ref_family in absent:
            raise ValueError("the fake dataset never drops the reference family")
        sources: Dict[str, Dict[str, Any]] = {}
        src_to_ref: Dict[str, torch.Tensor] = {}
        conditions: Dict[str, Dict[str, Any]] = {}
        cm_ref = None
        for f in self.families:
            A, shp, cond = self._grid_of(f, rng, A_ref)
            if f in absent:
                continue
            cm = _class_map(_world(shp, A), center, radii, self.layout, no_et)
            img = rng.normal(0.0, 0.5, size=shp).astype(np.float32)
            for c, w in self.contrast[f].items():
                img += np.float32(w) * (cm == c).astype(np.float32)
            sp = np.sqrt((A[:3, :3] ** 2).sum(0))
            d: Dict[str, Any] = {"image": torch.from_numpy(img[None].copy()), "mask": None, "occ": None,
                                 "affine": torch.from_numpy(A).float(),
                                 "spacing": torch.tensor(sp, dtype=torch.float32),
                                 "z_mm": torch.from_numpy((A[2, 3] + sp[2] * np.arange(shp[0])).astype(np.float32)),
                                 "seq": f}
            sources[f] = d
            src_to_ref[f] = torch.from_numpy(np.linalg.inv(A_ref) @ A)
            conditions[f] = dict(cond, spacing=[float(v) for v in sp])
            if f == self.ref_family:
                cm_ref = cm
        assert cm_ref is not None
        rm = np.stack([np.isin(cm_ref, self.region_classes[r]).astype(np.uint8) for r in self.regions], 0)
        ref = sources[self.ref_family]
        ref["mask"] = torch.from_numpy(rm[:1].copy())
        ref["region_masks"] = torch.from_numpy(rm)
        ref["class_map"] = torch.from_numpy(cm_ref[None].copy())
        src_to_ref[self.ref_family] = torch.eye(4, dtype=torch.float64)
        vv = float(np.prod(ref["spacing"].numpy().astype(np.float64))) / 1000.0
        cid = f"{self.dataset}_{self.offset + int(i):05d}"
        s: Dict[str, Any] = {
            "case_id": cid, "cohort": self.dataset, "ref": ref, "aux": None, "aux_to_ref": None, "side": 0,
            "families": self.families, "ref_family": self.ref_family, "sources": sources, "src_to_ref": src_to_ref,
            "avail": torch.tensor([f in sources for f in self.families], dtype=torch.bool),
            "image": None,
            "meta": {"dataset": self.dataset, "group_id": f"g{(self.offset + int(i)) // 2:05d}",
                     "protocol": self.protocol, "withhold": list(self.withhold),
                     "subset": tuple(f for f in self.families if f in sources and f not in self.withhold),
                     "input_families": list(self.input_families) if self.input_families else None,
                     "cond_key": "|".join(f"{f}:{c['orientation']}:{c['thickness_mm']:g}:{c['tilt_deg']:g}"
                                          for f, c in conditions.items()),
                     "conditions": conditions,
                     "targets_ml": {r: float(rm[k].sum()) * vv for k, r in enumerate(self.regions)},
                     "regions": self.regions, "z_crop": None, "patch": None, "aug": None, "split": self.split}}
        if self.mode == "kfam_resampled":
            chans = []
            for f in (self.input_families or self.families):
                if f in sources and f not in self.withhold:
                    chans.append(resample_to_ref(sources[f]["image"][0], src_to_ref[f], self.shape))
                else:
                    chans.append(torch.zeros(self.shape, dtype=torch.float32))
            s["image"] = torch.stack(chans, 0).float()
        validate_sample(s)
        validate_kfam_sample(s)
        return s


def build_dataset(data_cfg: Dict[str, Any], split: str, train: bool) -> FakeKFamDataset:
    """Engine hook (``data.kfam_builder``). ``data_cfg['fake_kfam']``: constructor arguments; ``n_cases`` may be a
    mapping per split. ``data_cfg['protocol']`` (evaluation) overrides the protocol; the test split needs
    ``data_cfg['allow_test']``."""
    p = dict(data_cfg.get("fake_kfam") or {})
    n = p.pop("n_cases", 4)
    if isinstance(n, dict):
        n = n.get(split, 4)
    if split == "test" and not data_cfg.get("allow_test"):
        raise PermissionError("test split is reporting-only (the fake dataset refuses it like the real one)")
    if data_cfg.get("protocol"):
        p["protocol"] = data_cfg["protocol"]
    return FakeKFamDataset(n_cases=int(n), split=split, mode=str(data_cfg.get("mode", "kfam_native")),
                           regions=data_cfg.get("regions"), **p)
