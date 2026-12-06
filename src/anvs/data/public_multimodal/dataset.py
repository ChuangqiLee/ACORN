"""``PublicMultiSourceDataset``: one case = every available source family on its own native grid + reference label.

Example::

    from anvs.data.public_multimodal import PublicMultiSourceDataset
    ds = PublicMultiSourceDataset("brats2024_gli", "$ACORN_WORK/.../brats2024_gli/extracted",
                                  manifest="data/splits/public_multimodal/brats2024_gli_v2.json", split="train")
    case = ds.load(0, subset=("t2f",))          # only FLAIR is read from disk
    case["sources"]["t2f"]["image"], case["sources"]["t2f"]["affine"], case["subset_mask"]  # [Z,H,W], 4x4, [K] bool
    case["targets"]                              # {'ET': mL, 'TC': mL, 'WT': mL}

Returned dict (``load`` / ``__getitem__``)::

    case_id, group_id, dataset
    all_families      canonical family order of the dataset (K entries; order of ``subset_mask``)
    available         families present on disk for this case
    subset            the requested families that are available (tuple, canonical order)
    subset_mask       [K] bool, True = family in ``subset``
    sources           {family: {'image' [Z,H,W] float32, 'affine' 4x4 float64, 'spacing' (sx,sy,sz), 'shape',
                                 'path', 'channel'}} -- only the families in ``subset`` (native grids, no resampling)
    label             {'array' [Z,H,W] uint8, 'affine' 4x4, 'spacing', 'shape', 'path', 'grid'} or None
    targets           region volumes in mL from the label on its own grid

Arrays are the NIfTI data transposed to ``[Z, H, W]`` (``arr[k, j, i]``); the affine is the NIfTI (sform/qform) affine
unchanged, mapping voxel ``(x = i, y = j, z = k)``. Image intensities are returned as stored (float32), with no
normalisation; ``normalise='zscore_nonzero'`` gives per-source z-scores over non-zero voxels.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np

from .specs import SPLIT_ROLES, DatasetSpec, discover_cases, get_spec, load_manifest, split_cases
from .subsets import enumerate_subsets, subset_mask, target_volumes


def _nib():
    try:
        import nibabel  # noqa: F401
    except ImportError:  # optional extra library directory for nibabel (no PYTHONPATH under -I)
        extra = os.environ.get("ANVS_PYLIBS", "")
        if extra and extra not in sys.path and Path(extra).is_dir():
            sys.path.append(extra)
    import nibabel

    return nibabel


def _zyx(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a).transpose(2, 1, 0))


def _spacing(aff: np.ndarray) -> tuple:
    return tuple(float(v) for v in np.sqrt((np.asarray(aff)[:3, :3] ** 2).sum(axis=0)))


def read_volume(path: Union[str, Path], channel: Optional[int] = None, dtype: Any = np.float32) -> Dict[str, Any]:
    """Read one NIfTI volume (``channel`` selects a 4-D channel) -> ``{'array' [Z,H,W], 'affine', 'header_codes'}``."""
    nib = _nib()
    img = nib.load(str(path))
    if channel is None:
        if len(img.shape) != 3:
            raise ValueError(f"{path}: expected a 3-D volume, got shape {img.shape}")
        arr = np.asarray(img.dataobj, dtype=dtype)
    else:
        if len(img.shape) != 4:
            raise ValueError(f"{path}: channel={channel} needs a 4-D volume, got shape {img.shape}")
        arr = np.asarray(img.dataobj[..., int(channel)], dtype=dtype)
    hdr = img.header
    return {"array": _zyx(arr), "affine": np.asarray(img.affine, np.float64),
            "header_codes": {"sform": int(hdr["sform_code"]), "qform": int(hdr["qform_code"])}}


def read_volume_4d(path: Union[str, Path], dtype: Any = np.float32) -> Dict[str, Any]:
    """Read a 4-D NIfTI once -> ``{'array' [C, Z, H, W], 'affine'}``."""
    nib = _nib()
    img = nib.load(str(path))
    arr = np.asarray(img.dataobj, dtype=dtype)
    if arr.ndim != 4:
        raise ValueError(f"{path}: expected 4-D, got {arr.shape}")
    return {"array": np.ascontiguousarray(arr.transpose(3, 2, 1, 0)), "affine": np.asarray(img.affine, np.float64)}


class PublicMultiSourceDataset:
    """Labelled cases of one public multi-source dataset, read lazily from the extracted archive.

    Parameters
    ----------
    name : a key of ``specs.DATASETS`` (e.g. ``brats2024_gli``)
    root : the extracted data directory (read-only)
    manifest : optional split manifest (``make_splits.py``); without it the cases are discovered under ``root``
    split : ``train`` | ``calib`` | ``val`` | ``test`` | None (all cases). ``calib`` (conformal calibration fold) needs a v2
        manifest. Reading ``test`` requires ``allow_test=True`` (the test split is for reporting only); ``split=None``
        with a manifest also includes test cases and therefore needs it too.
    subset : default families to load (None = all available); ``load(i, subset=...)`` overrides per call
    subset_sampler : optional ``f(available_families, rng) -> subset`` used by ``__getitem__`` (training-time
        modality dropout); ``seed`` seeds its per-index generator
    normalise : None | ``zscore_nonzero``
    with_label : read the reference label (default True)
    """

    def __init__(self, name: str, root: Union[str, Path], manifest: Union[None, str, Path, Mapping] = None,
                 split: Optional[str] = None, subset: Optional[Sequence[str]] = None,
                 subset_sampler: Optional[Callable[[Sequence[str], np.random.Generator], Sequence[str]]] = None,
                 seed: int = 0, normalise: Optional[str] = None, with_label: bool = True, allow_test: bool = False):
        self.spec: DatasetSpec = get_spec(name)
        self.name, self.root = name, Path(root)
        if split is not None and split not in SPLIT_ROLES:
            raise ValueError(f"unknown split {split!r}; roles are {SPLIT_ROLES}")
        if (split == "test" or (split is None and manifest is not None)) and not allow_test:
            raise PermissionError("test split is reporting-only: pass allow_test=True to read it")
        if manifest is not None:
            man = manifest if isinstance(manifest, Mapping) else load_manifest(manifest)
            if man.get("dataset") != name:
                raise ValueError(f"manifest is for {man.get('dataset')!r}, not {name!r}")
            self.cases: List[Dict[str, Any]] = split_cases(man, split)
        else:
            if split is not None:
                raise ValueError("split requires a manifest")
            self.cases = discover_cases(name, self.root)
        self.families = tuple(self.spec.families)
        self.default_subset = None if subset is None else tuple(subset)
        self.subset_sampler, self.seed = subset_sampler, int(seed)
        self.normalise, self.with_label = normalise, with_label
        self._index = {c["case_id"]: i for i, c in enumerate(self.cases)}

    # ------------------------------------------------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.cases)

    @property
    def case_ids(self) -> List[str]:
        return [c["case_id"] for c in self.cases]

    @property
    def subsets(self) -> List[tuple]:
        """All non-empty subsets of the dataset's families (15 for K = 4, 7 for K = 3)."""
        return enumerate_subsets(self.families)

    def index_of(self, case_id: str) -> int:
        return self._index[case_id]

    def __getitem__(self, i: int) -> Dict[str, Any]:
        subset = self.default_subset
        if self.subset_sampler is not None:
            rng = np.random.default_rng([self.seed, int(i)])
            subset = tuple(self.subset_sampler(self.available(i), rng))
        return self.load(i, subset=subset)

    def available(self, i: int) -> tuple:
        rec = self.cases[i]
        return tuple(f for f in self.families if f in rec["files"] and (self.root / rec["files"][f]).exists())

    # ------------------------------------------------------------------------------------------------------------
    def load(self, i: Union[int, str], subset: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        if isinstance(i, str):
            i = self.index_of(i)
        rec = self.cases[int(i)]
        avail = self.available(int(i))
        bad = set() if subset is None else set(subset) - set(self.families)
        want = avail if subset is None else tuple(f for f in self.families if f in set(subset))
        if bad:
            raise ValueError(f"unknown families {sorted(bad)} for {self.name}")
        missing = [f for f in want if f not in avail]
        if missing:
            raise FileNotFoundError(f"{rec['case_id']}: requested families {missing} are not available ({avail})")
        if not want:
            raise ValueError("empty subset requested")
        sources: Dict[str, Dict[str, Any]] = {}
        chans = rec.get("channel", {})
        shared: Dict[str, Dict[str, Any]] = {}  # 4-D files: decompress once when several channels are wanted
        for f in want:
            p = self.root / rec["files"][f]
            ch = chans.get(f)
            if ch is not None and sum(1 for g in want if rec["files"][g] == rec["files"][f]) > 1:
                if str(p) not in shared:
                    shared[str(p)] = read_volume_4d(p)
                full = shared[str(p)]
                v = {"array": np.ascontiguousarray(full["array"][int(ch)]), "affine": full["affine"]}
            else:
                v = read_volume(p, ch)
            img = v["array"]
            if self.normalise == "zscore_nonzero":
                nz = img != 0
                if nz.any():
                    m, s = float(img[nz].mean()), float(img[nz].std()) or 1.0
                    img = np.where(nz, (img - m) / s, 0.0).astype(np.float32)
            elif self.normalise is not None:
                raise ValueError(f"unknown normalise {self.normalise!r}")
            sources[f] = {"image": img, "affine": v["affine"], "spacing": _spacing(v["affine"]),
                          "shape": tuple(img.shape), "path": str(p), "channel": ch}
        label, targets = None, {}
        if self.with_label and rec.get("label"):
            lp = self.root / rec["label"]
            lv = read_volume(lp, None, dtype=np.float32)
            lab = np.rint(lv["array"]).astype(np.uint8)
            label = {"array": lab, "affine": lv["affine"], "spacing": _spacing(lv["affine"]), "shape": tuple(lab.shape),
                     "path": str(lp), "grid": self.spec.label_grid}
            targets = target_volumes(lab, lv["affine"], self.spec.regions)
        return {"case_id": rec["case_id"], "group_id": rec["group_id"], "dataset": self.name,
                "all_families": self.families, "available": avail, "subset": want,
                "subset_mask": subset_mask(want, self.families), "sources": sources, "label": label,
                "targets": targets}

    def iter_subsets(self, i: Union[int, str]):
        """Load every source once and yield ``(subset, case_view)`` for all non-empty subsets of the available ones."""
        full = self.load(i, subset=None)
        for sub in enumerate_subsets(full["available"]):
            view = dict(full, subset=sub, subset_mask=subset_mask(sub, self.families),
                        sources={f: full["sources"][f] for f in sub})
            yield sub, view


def random_subset_sampler(p_keep: float = 0.5) -> Callable[[Sequence[str], np.random.Generator], tuple]:
    """Uniform-ish modality dropout: keep each available family with ``p_keep``; never return an empty subset."""
    def f(avail: Sequence[str], rng: np.random.Generator) -> tuple:
        keep = tuple(a for a in avail if rng.random() < p_keep)
        return keep or (avail[int(rng.integers(len(avail)))],)
    return f
