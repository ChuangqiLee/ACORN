"""Unlabelled slab dataset of the self-supervised pretraining, by composition with ``VSDataset``.

One item = one series of the manifest (:mod:`anvs.ssl.manifest`). The cropping / augmentation machinery is the
segmentation dataset's own (``VSDataset.__getitem__``: z-slab crop, in-plane patch, consistent in-plane
flip/rotation/scale, per-sequence intensity augmentation, ``aux_to_ref`` handling, contract finalisation), fed with an
explicit item list built from the manifest -- so every series (not only the first member of a session) is reachable and
no split resolution happens inside ``VSDataset``. Differences, all set here:

* :class:`_UnlabelledVSDataset` overrides ``_load_seq`` only: it never reads a ``mask`` member (no label of any series,
  validation-role or not, is ever loaded); the slot ``mask`` carries the cached Otsu HEAD mask and the slot ``occ`` a
  field of ones (the FOV), so both follow every crop / pad / warp of the image exactly (pads and out-of-FOV become 0).
  ``p_fg_patch = 0`` (crops are never steered by anything label-like).
* ``thin_z_mm = 1e3``: every series with ``Z > z_crop[1]`` gets a random 24-40 slab (``resolution_aug`` is off, so
  nothing is degraded) -- VSDataset otherwise crops only thin volumes (a slice spacing such as
  ``sz = 1.5000076`` misses the 1.5 mm test).
* ``aux_to_ref_policy = 'labelfree'`` for task (b) pairs (registered label-free matrix of aux_to_ref.json when the cache
  has one, the scanner-frame affine map otherwise; ``meta['aux_to_ref_source']``).
* Intensity noise is off by default (``p_noise = 0``): the augmented image is both the input and the target, and
  white noise cannot be predicted.

Returned item: ``{'sample': <anvs.contracts sample without masks>, 'valid': BoolTensor[1,Z,H,W] (the FOV: inside the
image, i.e. not patch padding and not warped in from outside -- the loss domain), 'head': the FOV inside the cached Otsu
head mask (secondary val metric only: on T2-type series the Otsu mask covers only
a small part of the volume, bright CSF without the darker tissue, so it is not used to restrict the loss), 'task': 'a'|'b', 'family': 't1'|'t2', 'index', 'path',
'fallback': bool (b requested but the aux exceeded ``aux_max_voxels`` -> a)}``.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from ..data.common import load_npz
from ..data.datasets import DEFAULT_AUG, VSDataset

NO_AUG = {"p_flip_lr": 0.0, "p_rotate": 0.0, "p_scale": 0.0, "p_gamma": 0.0, "p_contrast": 0.0, "p_brightness": 0.0,
          "p_bezier": 0.0, "p_noise": 0.0}
MIM_AUG_DEFAULT = {"p_noise": 0.0}
_NPZ_KEYS = ("image", "head", "affine", "z_mm", "seq", "seq_detail", "orig_spacing")


class _UnlabelledVSDataset(VSDataset):
    """VSDataset whose loader never reads labels: ``mask`` = head mask, ``occ`` = FOV ones (see module doc)."""

    def _load_seq(self, row: Dict[str, str]) -> Dict[str, Any]:
        c = load_npz(row["path"], mmap=self.mmap, keys=_NPZ_KEYS)
        img = torch.from_numpy(np.asarray(c["image"], dtype=np.float32))
        head = c.get("head")
        head_t = (torch.from_numpy(np.array(head, dtype=np.uint8)) if head is not None
                  else torch.ones(img.shape, dtype=torch.uint8))
        return {"image": img, "mask": head_t, "occ": torch.ones((1, 1, 1), dtype=torch.float32).expand(img.shape),
                "affine": np.asarray(c["affine"], np.float64), "z_mm": np.asarray(c["z_mm"], np.float64),
                "seq": str(c["seq"]), "seq_detail": str(c.get("seq_detail", c["seq"])),
                "orig_spacing": [float(v) for v in c["orig_spacing"]], "mask_vol_ml_orig": None}


def _row(s: Mapping[str, Any]) -> Dict[str, Any]:
    """The index-row fields ``VSDataset.__getitem__`` / ``_finalise`` read (laterality blank: no side prompt)."""
    return {"path": s["path"], "seq_file": s["seq_file"], "seq": s["seq"], "patient_id": s.get("patient_id", ""),
            "site": s.get("site", ""), "slice_thickness": s.get("slice_thickness", ""), "has_mask": "False",
            "laterality": "", "lat_text": "", "mask_vol_ml": ""}


def _item(s: Mapping[str, Any], aux: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    return {"cohort": s["cohort"], "case_id": s["case_id"], "ref": _row(s), "aux": _row(aux) if aux else None,
            "label": None, "ref_slot": 0}


def split_val(series: Sequence[Mapping[str, Any]], frac: float = 0.02) -> Tuple[List[int], List[int]]:
    """Deterministic session-level hold-out: per cohort, sessions ordered by sha1('<cohort>/<case_id>') are taken until
    they hold >= ``frac`` of the cohort's series (>= 1 session). Returns (train indices, val indices)."""
    by_c: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
    for i, s in enumerate(series):
        by_c[s["cohort"]][s["case_id"]].append(i)
    val: List[int] = []
    for c, sess in sorted(by_c.items()):
        n = sum(len(v) for v in sess.values())
        need = max(1, int(np.ceil(frac * n)))
        order = sorted(sess, key=lambda k: hashlib.sha1(f"{c}/{k}".encode()).hexdigest())
        got = 0
        for k in order:
            if got >= need:
                break
            val += sess[k]
            got += len(sess[k])
    vs = set(val)
    return [i for i in range(len(series)) if i not in vs], sorted(val)


class SSLSlabDataset(Dataset):
    """Slab dataset over ``series`` (manifest entries); ``pairs`` = manifest cross-family pairs (task (b))."""

    def __init__(self, series: Sequence[Mapping[str, Any]], pairs: Sequence[Mapping[str, Any]] = (), *,
                 train: bool = True, inplane_patch: Sequence[int] = (224, 224), z_crop: Sequence[int] = (24, 40),
                 thin_z_mm: float = 1e3, p_cross: float = 0.5, aux_max_voxels: float = 3.0e6,
                 cross_pairs: str = "all", aug_params: Optional[Mapping[str, Any]] = None,
                 validate: bool = True, mmap: bool = True) -> None:
        if cross_pairs not in ("all", "registered", "none"):
            raise ValueError("cross_pairs must be 'all', 'registered' or 'none'")
        self.series = [dict(s) for s in series]
        self.train, self.p_cross = bool(train), float(p_cross)
        self.aux_max_voxels = float(aux_max_voxels)
        aug = dict(MIM_AUG_DEFAULT, **(aug_params or {})) if train else dict(NO_AUG)
        kw = dict(split=[], cohorts=(), augment=True, resolution_aug=False, side_prompt=False, mmap=mmap,
                  require_mask=False, aux_to_ref_policy="labelfree", z_crop=tuple(int(v) for v in z_crop),
                  thin_z_mm=float(thin_z_mm), inplane_patch=tuple(int(v) for v in inplane_patch), p_fg_patch=0.0,
                  aug_params=dict(DEFAULT_AUG, **aug), validate=validate)
        # augment=True in both: it switches on the z-slab crop and the random patch position; evaluation items are
        # made deterministic by seeding (``get(i, seed=...)``) and NO_AUG
        self._a = _UnlabelledVSDataset(mode="ref_only", sequences=("_|",), **kw)
        self._b = _UnlabelledVSDataset(mode="dual_native", sequences=("_|", "_|"), **kw)
        self._a.items = [_item(s) for s in self.series]
        by_path = {s["path"]: s for s in self.series}
        idx_of = {s["path"]: k for k, s in enumerate(self.series)}
        self.partner: Dict[int, Dict[str, Any]] = {}
        b_items: List[Dict[str, Any]] = []
        if cross_pairs != "none":
            for p in pairs:
                if cross_pairs == "registered" and not p.get("registered"):
                    continue
                a, b = by_path.get(p["t1_path"]), by_path.get(p["t2_path"])
                if a is None or b is None:
                    continue  # one member is not in this subset (e.g. the val hold-out is session level)
                for ref, aux in ((a, b), (b, a)):
                    b_items.append(_item(ref, aux))
                    self.partner[idx_of[ref["path"]]] = {"b_index": len(b_items) - 1,
                                                         "registered": bool(p.get("registered"))}
        self._b.items = b_items
        self.n_fallback = 0

    def __len__(self) -> int:
        return len(self.series)

    def has_partner(self, i: int) -> bool:
        return i in self.partner

    def __getitem__(self, i: int) -> Dict[str, Any]:
        task = "a"
        if self.train and i in self.partner and float(torch.rand(())) < self.p_cross:
            task = "b"
        return self.get(i, task)

    def get(self, i: int, task: str = "a", seed: Optional[int] = None) -> Dict[str, Any]:
        """Item ``i`` for ``task`` ('a' | 'b'; 'b' needs a partner); ``seed`` makes the crop/augmentation deterministic
        (evaluation)."""
        if seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed))
                return self.get(i, task)
        fallback = False
        if task == "b":
            if i not in self.partner:
                raise KeyError(f"series {i} has no cross-sequence partner")
            raw = self._b[self.partner[i]["b_index"]]
            if raw["aux"] is None or raw["aux"]["image"].numel() > self.aux_max_voxels:
                fallback, task = True, "a"
                self.n_fallback += 1
            else:
                return self._wrap(i, raw, "b", False)
        return self._wrap(i, self._a[i], task, fallback)

    def _wrap(self, i: int, raw: Dict[str, Any], task: str, fallback: bool) -> Dict[str, Any]:
        from ..models.tandem.tandem import seq_family

        ref = raw["ref"]
        fov = ref["occ"] > 0.5
        head = (ref["mask"] > 0) & fov

        def strip(d: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
            if d is None:
                return None
            return {"image": d["image"], "mask": None, "occ": None, "affine": d["affine"], "spacing": d["spacing"],
                    "z_mm": d["z_mm"], "seq": d["seq"]}

        meta = raw.get("meta") or {}
        sample = {"case_id": raw["case_id"], "cohort": raw["cohort"], "ref": strip(ref),
                  "aux": strip(raw["aux"]) if task == "b" else None,
                  "aux_to_ref": raw["aux_to_ref"] if task == "b" else None, "side": 0, "image": None,
                  "aux_on_ref": None,
                  "meta": {"ref_path": meta.get("ref_path"), "aux_path": meta.get("aux_path") if task == "b" else None,
                           "patch": meta.get("patch"), "z_crop": meta.get("z_crop"),
                           "aux_to_ref_source": meta.get("aux_to_ref_source") if task == "b" else None,
                           "native_z_spacing": meta.get("native_z_spacing"), "task": task}}
        return {"sample": sample, "valid": fov, "head": head, "task": task, "family": seq_family(ref["seq"], "ref"),
                "index": int(i), "path": self.series[i]["path"], "fallback": bool(fallback)}

