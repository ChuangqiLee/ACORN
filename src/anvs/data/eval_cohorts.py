"""Evaluation cohort ids of the two-series cohorts -- resolvable by ``build_dataset(data_cfg, split, train=False)`` and
``python -m anvs.evaluate --cohort <id> [--split pub_test]``.

    python -m anvs.data.eval_cohorts counts            # case counts per id (pub_test / pub_calib / pub_train / all) -> data/splits/eval_cohorts_counts.json
    python -m anvs.data.eval_cohorts build-xref        # precompute the cross-sequence reference masks, 12 workers
    python -m anvs.data.eval_cohorts list              # print the registry
    python -m anvs.data.eval_cohorts ladder-truth      # per-session volume truths of the thickness ladders

Every id (:data:`REGISTRY`) evaluates ONE labelled series per session (the ``ref`` of the sample) on split ``pub_test``
of the default public split public_v3 (``--split pub_calib`` = the calibration subset for the split-conformal
intervals; ``--split pub_train`` / ``all`` etc. also work); the split's case lists already exclude the excluded scans.
With a dual-input model config (``data.mode`` dual_native / dual_resampled) the other sequence family of the same
session is attached as ``aux`` input (its own label, if any, gives ``output = aux`` rows); single-input configs get the
evaluated series alone. The ref sequence never falls back to another series (``strict_ref``).

Registry keys: ``ref`` (evaluated series), ``aux`` (input-only partner, None = never), ``force_degrade`` (deterministic
thick-slice simulation ``(thickness_mm, offset_mm, profile, gap_frac)``: contiguous slabs from the first thin-slice
edge, ramp 0.4, no in-plane blur, no noise -- ``anvs.data.datasets.VSDataset._degrade`` with ``force_degrade``; the aux
series, when present, is re-sliced on the same slabs), ``xref`` (cross-sequence reference: the label of another series
of the same session mapped onto the ref grid; sessions whose reference lies < 95 % inside the ref field of view are
dropped, ``ds.dropped_outside_fov``), ``min_ref_z_mm`` (minimum z spacing of the ref series), ``thin_z_mm`` (raised to
1.55 where some 1.5 mm series are stored with a z spacing slightly above 1.5 mm, so that they are re-sliced too),
``checked`` (a dataset class that raises when a sample violates the definition, :func:`check_sample`).

Degraded samples are evaluated on the (degraded) cached grid; ``meta['ref_volume_ml']`` is the exact thin-mask volume of
the covered slabs (``sum(occ) x voxel``). Cross-sequence samples carry ``meta['ref_label_xref']`` (npz with the mapped
reference on the cached and on the original target grid); ``anvs.data.cache.load_original_mask`` returns the latter, so
evaluation is on the native grid of the INPUT series. ``meta['ref_volume_ml']`` is not one definition across the
thickness ladders; volume comparisons across ladder rungs use one per-session truth (:func:`ladder_truth_table`).

Mapping rule (cross-sequence): sub-voxel occupancy. Each target voxel is sampled on a regular sub-grid (step <= 0.5 mm per
axis); every sub-sample takes the nearest label voxel (world -> label voxel through the two NIfTI affines); the target
voxel is labelled when >= 50 % of its sub-samples are inside the label (``mode='occupancy'``; ``'nearest'`` = centre
sample only).
"""
from __future__ import annotations

from .common import single_thread_env

single_thread_env()

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple  # noqa: E402

import numpy as np  # noqa: E402

from .common import (CACHE_ROOT, SPLITS_ROOT, case_dir, load_npz, log_event, spacing_from_affine,  # noqa: E402
                     utc_now, worker_init_single_thread, write_json_atomic)

DEFAULT_SPLIT = "pub_test"
XREF_VERSION = 1
SUBSTEP_MM = 0.5
MIN_INSIDE_FOV = 0.95  # cross-sequence: >= 95 % of the reference label voxels must lie inside the input series' FOV

#: id -> spec. ref: evaluated series (family, exact name or 'a|b' priority list); aux: input-only partner for dual
#: configs (None = never); force_degrade: (t, offset, profile, gap_frac); xref: cross-sequence label source;
#: min_ref_z_mm: minimum z spacing of the ref series (real-pair: thick whole-brain T1c).
REGISTRY: Dict[str, Dict[str, Any]] = {
    "vsseg_T1c": {"cohort": "vsseg", "ref": "T1c", "aux": "hrT2"},
    "vsseg_hrT2": {"cohort": "vsseg", "ref": "hrT2", "aux": "T1c"},
    "mcrc_T1c": {"cohort": "mcrc", "ref": "T1c", "aux": "T2|hrT2"},
    "mcrc_T2": {"cohort": "mcrc", "ref": "T2|hrT2", "aux": "T1c"},
    "mcrc2_T1c": {"cohort": "mcrc2", "ref": "T1c", "aux": "T2"},
    "ucsd_T1c": {"cohort": "ucsd", "ref": "T1c_IAC|T1c", "aux": "T2_IAC|T2"},
    "vsseg_T1c_deg65box": {"cohort": "vsseg", "ref": "T1c", "aux": "hrT2", "force_degrade": (6.5, 0.0, "box", 0.0)},
    "vsseg_T1c_deg45gauss": {"cohort": "vsseg", "ref": "T1c", "aux": "hrT2", "force_degrade": (4.5, 0.0, "gauss", 0.1)},
    "vsseg_T1c_deg72gauss": {"cohort": "vsseg", "ref": "T1c", "aux": "hrT2", "force_degrade": (7.2, 0.0, "gauss", 0.1)},
    # thickness ladder: same conventions as deg65box, thickness 4.5 / 7.2 mm
    "vsseg_T1c_deg45box": {"cohort": "vsseg", "ref": "T1c", "aux": "hrT2", "force_degrade": (4.5, 0.0, "box", 0.0)},
    "vsseg_T1c_deg72box": {"cohort": "vsseg", "ref": "T1c", "aux": "hrT2", "force_degrade": (7.2, 0.0, "box", 0.0)},
    "ucsd_T2IAC_vs_T1c": {"cohort": "ucsd", "ref": "T2_IAC", "aux": None,
                          "xref": {"label_seqs": ("T1c_IAC", "T1c"), "mode": "occupancy"}},
    "ucsd_realpair": {"cohort": "ucsd", "ref": "T1c", "aux": "T2|T2_IAC", "min_ref_z_mm": 4.0,
                      "xref": {"label_seqs": ("T1c_IAC",), "mode": "occupancy"}},
    # ---- checked ids (no aux, cross-sequence reference, T2-only thickness ladder, both-thick T1c ladder)
    "vsseg_hrT2_xT1c": {"cohort": "vsseg", "ref": "hrT2", "aux": None, "checked": True,
                        "xref": {"label_seqs": ("T1c",), "mode": "occupancy"}},
    "vsseg_hrT2_deg45box": {"cohort": "vsseg", "ref": "hrT2", "aux": None, "force_degrade": (4.5, 0.0, "box", 0.0),
                            "thin_z_mm": 1.55, "checked": True, "xref": {"label_seqs": ("T1c",), "mode": "occupancy"}},
    "vsseg_hrT2_deg65box": {"cohort": "vsseg", "ref": "hrT2", "aux": None, "force_degrade": (6.5, 0.0, "box", 0.0),
                            "thin_z_mm": 1.55, "checked": True, "xref": {"label_seqs": ("T1c",), "mode": "occupancy"}},
    "vsseg_hrT2_deg72box": {"cohort": "vsseg", "ref": "hrT2", "aux": None, "force_degrade": (7.2, 0.0, "box", 0.0),
                            "thin_z_mm": 1.55, "checked": True, "xref": {"label_seqs": ("T1c",), "mode": "occupancy"}},
    "vsseg_T1c_deg65box_boththick": {"cohort": "vsseg", "ref": "T1c", "aux": "hrT2",
                                     "force_degrade": (6.5, 0.0, "box", 0.0), "degrade_aux": True, "checked": True},
}
COUNTS_JSON = SPLITS_ROOT / "eval_cohorts_counts.json"
#: data-config keys passed through to VSDataset for evaluation cohorts (everything else is set by the registry;
#: evaluation is always whole-volume, so in-plane patches / z-crops / augmentation are never forwarded)
_PASS_KEYS = ("mmap", "validate", "max_cases", "aux_to_ref_policy", "side_prompt", "thin_z_mm",
              "public_split")


def is_eval_cohort(name: Any) -> bool:
    return str(name) in REGISTRY


def default_split(name: Any) -> Optional[str]:
    """Split used when ``evaluate --cohort <id>`` gives none (``pub_test``, or the spec's ``default_split``); None for
    non-registry names."""
    if not is_eval_cohort(name):
        return None
    return str(REGISTRY[str(name)].get("default_split") or DEFAULT_SPLIT)


def _dual(mode: Optional[str]) -> bool:
    return str(mode or "") in ("dual_native", "dual_resampled")


def eligible_case_ids(eid: str, split: Any = DEFAULT_SPLIT, public_split: Optional[str] = None) -> Optional[List[str]]:
    """Extra case filter of an id (real-pair: thick whole-brain T1c); None = no extra filter."""
    spec = REGISTRY[eid]
    if not spec.get("min_ref_z_mm"):
        return None
    import pandas as pd

    idx = pd.read_csv(CACHE_ROOT / spec["cohort"] / "index.csv", dtype=str, keep_default_na=False)
    names = spec["ref"].split("|")
    ok = idx[idx.seq.isin(names) & (idx.status != "error")]
    ok = ok[pd.to_numeric(ok.sz, errors="coerce") >= float(spec["min_ref_z_mm"]) - 1e-6]
    return sorted(set(ok.case_id))


def build_eval_dataset(eid: str, data_cfg: Optional[Mapping[str, Any]] = None, split: Any = DEFAULT_SPLIT):
    """VSDataset for evaluation cohort ``eid`` (deterministic, no augmentation) given the model's ``data:`` block."""
    from .datasets import DEFAULT_PUBLIC_SPLIT, VSDataset

    if eid not in REGISTRY:
        raise KeyError(f"unknown evaluation cohort {eid!r}; known: {sorted(REGISTRY)}")
    spec = REGISTRY[eid]
    d = dict(data_cfg or {})
    kw: Dict[str, Any] = {k: d[k] for k in _PASS_KEYS if d.get(k) is not None}
    if "public_split" not in kw and str(d.get("split") or "").startswith("public_"):
        kw["public_split"] = str(d["split"])
    dual = _dual(d.get("mode")) and spec.get("aux")
    seqs = (spec["ref"], spec["aux"]) if dual else (spec["ref"],)
    mode = str(d.get("mode")) if dual else "ref_only"
    if spec.get("force_degrade"):
        t, off, prof, gap = spec["force_degrade"]
        kw.update(force_degrade=(float(t), float(off)), force_degrade_profile=prof, force_degrade_gap=float(gap))
    if spec.get("xref"):
        kw["xref_label"] = dict(spec["xref"])
    if spec.get("thin_z_mm") is not None:  # some 1.5 mm series stored at 1.500004 mm (module doc)
        kw["thin_z_mm"] = float(spec["thin_z_mm"])
    ids = eligible_case_ids(eid, split, kw.get("public_split", DEFAULT_PUBLIC_SPLIT))
    user_ids = d.get("case_ids")
    if user_ids is not None:
        ids = [c for c in user_ids if ids is None or c in set(ids)]
    if ids is not None:
        kw["case_ids"] = ids
    max_cases = kw.pop("max_cases", None)
    ds = VSDataset(split=split, mode=mode, sequences=seqs, cohorts=(spec["cohort"],), augment=False,
                   resolution_aug=False, require_mask=True, strict_ref=True, z_crop=None, **kw)
    if spec.get("xref"):  # drop sessions whose reference lies (partly) outside the input series' field of view
        mode_x = spec["xref"].get("mode", "occupancy")
        keep, dropped = [], []
        for it in ds.items:
            r = get_xref(spec["cohort"], it["case_id"], it["ref"]["seq_file"], it["label"]["seq_file"], mode_x)
            f = r.get("inside_fov_frac")
            (keep if (f is None or not np.isfinite(f) or f >= MIN_INSIDE_FOV) else dropped).append(it)
        ds.items, ds.dropped_outside_fov = keep, [it["case_id"] for it in dropped]
    if max_cases is not None:
        ds.items = ds.items[:int(max_cases)]
    ds.eval_cohort = eid
    if spec.get("checked"):  # per-sample guarantee of the cohort definition (raises on a violation)
        ds.__class__ = _checked_class()
    return ds


def check_sample(eid: str, s: Mapping[str, Any]) -> None:
    """Raise ``RuntimeError`` when sample ``s`` violates the definition of checked id ``eid``: no-aux ids must carry no
    aux and no aux_to_ref; force_degrade ids must be degraded to the spec thickness; ``degrade_aux`` ids must have the
    aux (when present) re-sliced to the same thickness."""
    spec = REGISTRY[eid]
    meta = s.get("meta") or {}
    cid = s.get("case_id")
    if spec.get("aux") is None:
        if s.get("aux") is not None or s.get("aux_to_ref") is not None or meta.get("aux_to_ref_source") is not None:
            raise RuntimeError(f"{eid}/{cid}: aux or aux_to_ref present in a no-aux cohort")
    fd = spec.get("force_degrade")
    if fd:
        deg = meta.get("degraded") or {}
        if not deg or abs(float(deg.get("thickness_mm", -1)) - float(fd[0])) > 1e-6:
            raise RuntimeError(f"{eid}/{cid}: ref not re-sliced to {fd[0]} mm (degraded={deg or None})")
        if spec.get("degrade_aux") and s.get("aux") is not None:
            at = meta.get("aux_slice_thickness")
            if at is None or abs(float(at) - float(fd[0])) > 1e-6:
                raise RuntimeError(f"{eid}/{cid}: aux not re-sliced to {fd[0]} mm (aux_slice_thickness={at})")
    elif meta.get("degraded"):
        raise RuntimeError(f"{eid}/{cid}: unexpected degradation {meta.get('degraded')}")


_CHECKED_CLS: List[Any] = []


def _checked_class() -> Any:
    """``VSDataset`` subclass whose ``__getitem__`` runs :func:`check_sample` (created lazily: eval_cohorts must not
    import torch at module import). Picklable through the module ``__getattr__`` below."""
    if not _CHECKED_CLS:
        from .datasets import VSDataset

        class _CheckedVSDataset(VSDataset):
            def __getitem__(self, i: int) -> Dict[str, Any]:
                s = super().__getitem__(i)
                check_sample(self.eval_cohort, s)
                return s

        _CheckedVSDataset.__module__ = __name__
        _CheckedVSDataset.__qualname__ = "_CheckedVSDataset"
        _CHECKED_CLS.append(_CheckedVSDataset)
    return _CHECKED_CLS[0]


def __getattr__(name: str) -> Any:  # PEP 562: pickle lookup of the lazily created checked class
    if name == "_CheckedVSDataset":
        return _checked_class()
    raise AttributeError(name)


# ====================================================================================================================
# Cross-sequence reference masks
# ====================================================================================================================
def xref_path(cohort: str, case_id: str, target_seq_file: str, label_seq_file: str, mode: str = "occupancy") -> Path:
    return case_dir(cohort, case_id) / f"xref__{target_seq_file}__from__{label_seq_file}__{mode}.npz"


def _raw_label(cohort: str, case_id: str, label_seq_file: str) -> Tuple[np.ndarray, np.ndarray]:
    import nibabel as nib

    from .cache import _orig_mask_lookup, apply_hygiene

    mp, hyg, hpar = _orig_mask_lookup(cohort).get((case_id, label_seq_file), ("", "", None))
    if not mp or not os.path.exists(mp):
        raise FileNotFoundError(f"no raw label for {cohort}/{case_id}/{label_seq_file}")
    nii = nib.load(mp)
    m = (np.asarray(nii.dataobj) > 0.5).astype(np.uint8)
    m = m[..., 0] if m.ndim == 4 else m
    aff = np.asarray(nii.affine, np.float64)
    if hyg and m.any():
        m = apply_hygiene(m, aff, hyg, hpar)[0]
    return m.astype(bool), aff


def occupancy_on_grid(label: np.ndarray, label_affine: np.ndarray, grid_affine: np.ndarray, grid_shape: Sequence[int],
                      mode: str = "occupancy", step_mm: float = SUBSTEP_MM, chunk: int = 2_000_000
                      ) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """Fraction of each voxel of a target grid (voxel index order = affine order, shape ``grid_shape``) covered by a
    binary ``label`` (its own index order / affine). Only the bounding box of the label (+2 voxels) is computed.

    Returns ``(frac_sub, lo)``: the fraction array over the box (same axis order as ``grid_shape``) and its lower corner.
    """
    gs = np.asarray(grid_shape, int)
    if not label.any():
        return np.zeros((0, 0, 0), np.float32), (0, 0, 0)
    nz = np.argwhere(label)
    lo_l, hi_l = nz.min(0) - 0.5, nz.max(0) + 0.5
    corners = np.array([[x, y, z, 1.0] for x in (lo_l[0], hi_l[0]) for y in (lo_l[1], hi_l[1])
                        for z in (lo_l[2], hi_l[2])]).T
    g = np.linalg.inv(grid_affine) @ label_affine @ corners
    lo = np.maximum(np.floor(g[:3].min(1)).astype(int) - 2, 0)
    hi = np.minimum(np.ceil(g[:3].max(1)).astype(int) + 3, gs)
    if np.any(hi <= lo):
        return np.zeros((0, 0, 0), np.float32), (0, 0, 0)
    sp = spacing_from_affine(grid_affine)
    nsub = np.ones(3, int) if mode == "nearest" else np.maximum(1, np.ceil(sp / step_mm).astype(int))
    offs = [((np.arange(n) + 0.5) / n - 0.5) for n in nsub]
    so = np.stack(np.meshgrid(*offs, indexing="ij"), -1).reshape(-1, 3)  # [Ns,3]
    box = hi - lo
    vox = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing="ij"), -1).reshape(-1, 3)
    M = np.linalg.inv(label_affine) @ grid_affine
    L = np.asarray(label.shape)
    acc = np.zeros(len(vox), np.float32)
    per = max(1, chunk // len(so))
    for i in range(0, len(vox), per):
        v = (vox[i:i + per, None, :] + so[None]).reshape(-1, 3)
        u = v @ M[:3, :3].T + M[:3, 3]
        q = np.floor(u + 0.5).astype(np.int64)
        ok = np.all((q >= 0) & (q < L), axis=1)
        val = np.zeros(len(q), bool)
        val[ok] = label[q[ok, 0], q[ok, 1], q[ok, 2]]
        acc[i:i + per] = val.reshape(-1, len(so)).mean(1)
    return acc.reshape(box), (int(lo[0]), int(lo[1]), int(lo[2]))


def compute_xref(cohort: str, case_id: str, target_seq_file: str, label_seq_file: str, mode: str = "occupancy"
                 ) -> Dict[str, Any]:
    """Map the raw label of ``label_seq_file`` onto the cached and the original grid of ``target_seq_file``."""
    t = load_npz(case_dir(cohort, case_id) / f"{target_seq_file}.npz",
                 keys=["affine", "orig_affine", "orig_shape", "image"])
    Z, H, W = t["image"].shape
    lab, laff = _raw_label(cohort, case_id, label_seq_file)
    vox_ml = float(np.prod(spacing_from_affine(laff))) / 1000.0
    out: Dict[str, Any] = {"version": XREF_VERSION, "mode": mode, "cohort": cohort, "case_id": case_id,
                           "target_seq_file": target_seq_file, "label_seq_file": label_seq_file,
                           "ref_volume_ml": float(lab.sum()) * vox_ml}
    # cached grid: voxel (x, y, z) order -> array [Z, H, W]
    frac, lo = occupancy_on_grid(lab, laff, t["affine"], (W, H, Z), mode)
    m = np.zeros((W, H, Z), np.uint8)
    if frac.size:
        sl = tuple(slice(a, a + n) for a, n in zip(lo, frac.shape))
        m[sl] = (frac >= 0.5).astype(np.uint8)
    out["mask_cached"] = np.ascontiguousarray(m.transpose(2, 1, 0))
    # original grid (i, j, k): stored as a box
    oshape = tuple(int(v) for v in t["orig_shape"])
    frac_o, lo_o = occupancy_on_grid(lab, laff, t["orig_affine"], oshape, mode)
    out["orig_box_lo"] = np.asarray(lo_o, np.int64)
    out["orig_box"] = (frac_o >= 0.5).astype(np.uint8)
    out["orig_shape"] = np.asarray(oshape, np.int64)
    out["orig_affine"] = np.asarray(t["orig_affine"], np.float64)
    # fraction of label voxels (centres) inside the target's original field of view
    if lab.any():
        nzv = np.argwhere(lab).astype(np.float64)
        q = (np.linalg.inv(t["orig_affine"]) @ laff @ np.c_[nzv, np.ones(len(nzv))].T)[:3].T
        inside = np.all((q > -0.5) & (q < np.asarray(oshape) - 0.5), axis=1)
        out["inside_fov_frac"] = float(inside.mean())
    else:
        out["inside_fov_frac"] = float("nan")
    sp_c = spacing_from_affine(t["affine"])
    out["vol_cached_ml"] = float(out["mask_cached"].sum()) * float(np.prod(sp_c)) / 1000.0
    out["vol_orig_ml"] = float(out["orig_box"].sum()) * float(np.prod(spacing_from_affine(t["orig_affine"]))) / 1000.0
    return out


_META_KEYS = ("version", "mode", "cohort", "case_id", "target_seq_file", "label_seq_file", "ref_volume_ml",
              "inside_fov_frac", "vol_cached_ml", "vol_orig_ml")


def _save(path: Path, rec: Mapping[str, Any]) -> None:
    arrays = {k: v for k, v in rec.items() if isinstance(v, np.ndarray)}
    arrays["meta"] = np.array(json.dumps({k: rec[k] for k in _META_KEYS if k in rec}))
    tmp = path.with_name(f"{path.stem}.tmp{os.getpid()}.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def get_xref(cohort: str, case_id: str, target_seq_file: str, label_seq_file: str, mode: str = "occupancy",
             save: bool = True) -> Dict[str, Any]:
    """Load (or compute and cache) the cross-sequence reference of one session. Keys: mask_cached [Z,H,W] uint8,
    ref_volume_ml, inside_fov_frac, mode, path, ..."""
    p = xref_path(cohort, case_id, target_seq_file, label_seq_file, mode)
    if p.exists():
        with np.load(p, allow_pickle=False) as z:
            rec = json.loads(str(z["meta"]))
            rec["mask_cached"] = z["mask_cached"]
    else:
        full = compute_xref(cohort, case_id, target_seq_file, label_seq_file, mode)
        if save:
            _save(p, full)
        rec = {k: full[k] for k in _META_KEYS}
        rec["mask_cached"] = full["mask_cached"]
    rec["path"] = str(p)
    return rec


def load_xref_original(path: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Reference mask on the target series' ORIGINAL grid ``(mask[i,j,k] bool, orig_affine)`` from an xref npz."""
    p = Path(path)
    if not p.exists():
        return None
    with np.load(p, allow_pickle=False) as z:
        shape = tuple(int(v) for v in z["orig_shape"])
        m = np.zeros(shape, bool)
        box, lo = z["orig_box"], [int(v) for v in z["orig_box_lo"]]
        if box.size:
            m[tuple(slice(a, a + n) for a, n in zip(lo, box.shape))] = box > 0
        return m, np.asarray(z["orig_affine"], np.float64)


# ====================================================================================================================
# CLI: counts and precompute
# ====================================================================================================================
def _xref_jobs(split: Any = "all") -> List[Tuple[str, str, str, str, str]]:
    jobs = []
    for eid, spec in REGISTRY.items():
        if not spec.get("xref"):
            continue
        ds = build_eval_dataset(eid, {"validate": False}, split)
        for it in ds.items:
            jobs.append((spec["cohort"], it["case_id"], it["ref"]["seq_file"], it["label"]["seq_file"],
                         spec["xref"].get("mode", "occupancy")))
    return sorted(set(jobs))


def _xref_one(job: Tuple[str, str, str, str, str]) -> Dict[str, Any]:
    cohort, case, tgt, lab, mode = job
    try:
        p = xref_path(cohort, case, tgt, lab, mode)
        if not p.exists():
            _save(p, compute_xref(cohort, case, tgt, lab, mode))
        r = get_xref(cohort, case, tgt, lab, mode)
        return {k: r.get(k) for k in _META_KEYS} | {"status": "ok"}
    except Exception as e:  # recorded, not fatal
        return {"cohort": cohort, "case_id": case, "target_seq_file": tgt, "label_seq_file": lab,
                "status": f"error: {type(e).__name__}: {e}"}


def build_xref(workers: int = 12) -> Dict[str, Any]:
    import pandas as pd

    jobs = _xref_jobs("all")
    t0 = time.time()
    with get_context("spawn").Pool(max(1, min(workers, 16)), initializer=worker_init_single_thread) as pool:
        rows = list(pool.imap_unordered(_xref_one, jobs, chunksize=2))
    df = pd.DataFrame(rows)
    out = CACHE_ROOT / "_qc" / "xref_index.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.sort_values(["case_id", "target_seq_file"]).to_csv(out, index=False)
    ok = df[df.status == "ok"]
    rel = (ok.vol_orig_ml - ok.ref_volume_ml) / ok.ref_volume_ml.where(ok.ref_volume_ml > 0)
    summ = {"ts": utc_now(), "n_jobs": len(jobs), "n_ok": int(len(ok)), "n_error": int((df.status != "ok").sum()),
            "seconds": round(time.time() - t0, 1),
            "per_target": {k: int(v) for k, v in ok.target_seq_file.value_counts().items()},
            "n_empty_reference": int((ok.ref_volume_ml == 0).sum()),
            "n_inside_fov_lt_0p95": int((ok.inside_fov_frac < 0.95).sum()),
            "orig_grid_volume_rel_err_median": float(rel.abs().median()) if rel.notna().any() else None,
            "orig_grid_volume_rel_err_p95": float(rel.abs().quantile(0.95)) if rel.notna().any() else None}
    write_json_atomic(CACHE_ROOT / "_qc" / "xref_summary.json", summ)
    return summ


def counts() -> Dict[str, Any]:
    from .datasets import DEFAULT_PUBLIC_SPLIT

    res: Dict[str, Any] = {"ts": utc_now(), "public_split": DEFAULT_PUBLIC_SPLIT, "ids": {}}
    for eid, spec in REGISTRY.items():
        row: Dict[str, Any] = {"cohort": spec["cohort"], "ref": spec["ref"]}
        for sp in ("pub_test", "pub_calib", "pub_train", "all"):
            ds = build_eval_dataset(eid, {"validate": False, "public_split": DEFAULT_PUBLIC_SPLIT}, sp)
            row[sp] = len(ds)
            if sp == "pub_test":
                row["pub_test_ref_seqs"] = dict(sorted({s: sum(1 for it in ds.items if it["ref"]["seq"] == s)
                                                        for s in {it["ref"]["seq"] for it in ds.items}}.items()))
                row["pub_test_patients"] = len({it["ref"].get("patient_id") for it in ds.items})
                if spec.get("xref"):
                    row["pub_test_label_seqs"] = dict(sorted({s: sum(1 for it in ds.items if it["label"]["seq"] == s)
                                                              for s in {it["label"]["seq"] for it in ds.items}}.items()))
                if spec.get("aux"):
                    dd = build_eval_dataset(eid, {"validate": False, "mode": "dual_native"}, sp)
                    row["pub_test_with_aux_when_dual"] = sum(1 for it in dd.items if it.get("aux") is not None)
        res["ids"][eid] = row
    write_json_atomic(COUNTS_JSON, res)
    return res


#: cohorts of the two slice-thickness ladders (T1c ladder with a both-thick aux; T2-only hrT2 ladder)
LADDER_TRUTH_IDS = ("vsseg_T1c", "vsseg_T1c_deg45box", "vsseg_T1c_deg65box", "vsseg_T1c_deg72box",
                    "vsseg_hrT2_xT1c", "vsseg_hrT2_deg45box", "vsseg_hrT2_deg65box", "vsseg_hrT2_deg72box")


def _ratio_stats(x: Any) -> Dict[str, Any]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not x.size:
        return {"n": 0}
    q = np.percentile(x, [25, 50, 75])
    return {"n": int(x.size), "median_pct": round(100 * float(q[1]), 3), "q25_pct": round(100 * float(q[0]), 3),
            "q75_pct": round(100 * float(q[2]), 3), "min_pct": round(100 * float(x.min()), 3),
            "max_pct": round(100 * float(x.max()), 3), "n_abs_gt5pct": int((np.abs(x) > 0.05).sum())}


def ladder_truth_table(split: str = "pub_test", out_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Per-session volume truths of the two thickness ladders (CPU only, reads caches).

    Writes ``cohorts_ladder_truth.csv`` (one row per session: the candidate truths and the truth each ladder cohort is
    scored against), ``cohorts_ladder_truth_long.csv`` (cohort x session: ``vol_ref_ml_as_scored`` = the evaluate.py
    ``vol_ref_ml`` of that row, ``truth_common_ml``, ``gt_mask_empty``) and ``cohorts_ladder_truth_summary.json`` to
    ``out_dir`` (default results/figures_data). Candidate truths: ``t1c_native_ml`` (T1c label on its own grid; the
    truth of vsseg_T1c and vsseg_hrT2_xT1c; recommended common truth ``truth_common_ml``), ``t1c_cached_ml`` (T1c label
    on the T1c cached grid; vsseg_T1c_deg*box rungs), ``hrT2grid_bin_ml`` (occupancy >= 0.5 on the thin hrT2 cached grid;
    vsseg_hrT2_deg*box rungs), ``hrT2grid_occ_ml`` (continuous occupancy on that grid; diagnostic). Downstream: join on
    (cohort, case_id) and score ``vol_pred_ml / truth_common_ml - 1`` for any volume contrast across rungs or ladders."""
    import pandas as pd

    from .common import PROJECT_ROOT
    from .datasets import DEFAULT_PUBLIC_SPLIT

    out = Path(out_dir) if out_dir is not None else PROJECT_ROOT / "results" / "figures_data"
    out.mkdir(parents=True, exist_ok=True)
    sess: Dict[str, Dict[str, Any]] = {}
    long_rows: List[Dict[str, Any]] = []
    for eid in LADDER_TRUTH_IDS:
        ds = build_eval_dataset(eid, {"validate": False, "public_split": DEFAULT_PUBLIC_SPLIT}, split)
        for i in range(len(ds)):
            s = ds[i]
            m, cid = s["meta"], s["case_id"]
            row = sess.setdefault(cid, {"case_id": cid, "patient_id": m.get("patient_id")})
            deg = m.get("degraded") or {}
            if deg:  # scored on the degraded cached grid: the binary slab mask
                empty = int(s["ref"]["mask"] is None or int(np.asarray(s["ref"]["mask"]).sum()) == 0)
            elif m.get("ref_label_xref"):  # cross-sequence anchor: scored on the hrT2 original grid
                xo = load_xref_original(m["ref_label_xref"])
                empty = int(xo is None or not xo[0].any())
            else:
                empty = int(not (m.get("ref_volume_ml") or 0) > 0)
            truth = m.get("ref_volume_ml")
            row[f"truth__{eid}"] = truth
            row[f"gt_empty__{eid}"] = empty
            if eid == "vsseg_T1c":
                row["t1c_native_ml"] = truth
                row["t1c_cached_ml"] = m.get("mask_vol_ml_ref_cache")
            if eid == "vsseg_hrT2_xT1c":
                row["t1c_native_ml_xref"] = truth
                row["hrT2grid_bin_ml"] = m.get("mask_vol_ml_ref_cache")
                it = next(x for x in ds.items if x["case_id"] == cid)
                lab, laff = _raw_label(it["cohort"], cid, it["label"]["seq_file"])
                aff = np.asarray(s["ref"]["affine"], np.float64)
                Z, H, W = np.asarray(s["ref"]["image"]).shape[-3:]
                frac, _ = occupancy_on_grid(lab, laff, aff, (W, H, Z), "occupancy")
                row["hrT2grid_occ_ml"] = float(frac.sum()) * float(np.prod(spacing_from_affine(aff))) / 1000.0
            long_rows.append({"cohort": eid, "split": split, "case_id": cid, "patient_id": m.get("patient_id"),
                              "thickness_mm": deg.get("thickness_mm"), "vol_ref_ml_as_scored": truth,
                              "gt_mask_empty": empty})
    wide = pd.DataFrame(list(sess.values())).sort_values("case_id")
    wide["truth_common_ml"] = wide["t1c_native_ml"].fillna(wide.get("t1c_native_ml_xref"))
    wide["truth_common_def"] = "t1c_native_ml (T1c label volume on its own grid)"
    lg = pd.DataFrame(long_rows).merge(wide[["case_id", "truth_common_ml"]], on="case_id", how="left")
    lg["scored_over_common_m1"] = lg["vol_ref_ml_as_scored"] / lg["truth_common_ml"].where(lg["truth_common_ml"] > 0) - 1
    wide.to_csv(out / "cohorts_ladder_truth.csv", index=False)
    lg.to_csv(out / "cohorts_ladder_truth_long.csv", index=False)
    small = wide["truth_common_ml"] <= 1.0
    summ: Dict[str, Any] = {"generated": utc_now(), "split": split, "public_split": DEFAULT_PUBLIC_SPLIT,
                            "n_sessions": int(len(wide)), "truth_common": "t1c_native_ml",
                            "note": "ratios are (truth as scored / truth_common) - 1 per session; use truth_common_ml "
                                    "for every volume contrast across rungs or between the T1c and the T2-only ladder",
                            "scored_vs_common": {}, "hrT2_rung_vs_t1c_rung": {}, "gt_empty_sessions": {},
                            "diagnostic": {}}
    for eid in LADDER_TRUTH_IDS:
        r = wide[f"truth__{eid}"] / wide["truth_common_ml"].where(wide["truth_common_ml"] > 0) - 1
        summ["scored_vs_common"][eid] = {"all": _ratio_stats(r), "le_1ml": _ratio_stats(r[small]),
                                         "gt_1ml": _ratio_stats(r[~small])}
        e = wide[wide[f"gt_empty__{eid}"] == 1]
        summ["gt_empty_sessions"][eid] = [{"case_id": c, "vol_ref_ml_as_scored": round(float(v), 4)}
                                          for c, v in zip(e.case_id, e[f"truth__{eid}"])]
    for t in ("45", "65", "72"):
        a, b = f"truth__vsseg_hrT2_deg{t}box", f"truth__vsseg_T1c_deg{t}box"
        summ["hrT2_rung_vs_t1c_rung"][f"deg{t}box"] = _ratio_stats(wide[a] / wide[b].where(wide[b] > 0) - 1)
    for a, b in (("hrT2grid_bin_ml", "t1c_native_ml"), ("hrT2grid_occ_ml", "t1c_native_ml"),
                 ("t1c_cached_ml", "t1c_native_ml"), ("t1c_native_ml_xref", "t1c_native_ml")):
        summ["diagnostic"][f"{a}/{b}-1"] = _ratio_stats(wide[a] / wide[b].where(wide[b] > 0) - 1)
    write_json_atomic(out / "cohorts_ladder_truth_summary.json", summ)
    return summ


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["counts", "build-xref", "list", "ladder-truth"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--split", default="pub_test", help="ladder-truth: public split (default pub_test)")
    ap.add_argument("--out-dir", default=None, help="ladder-truth: output folder (default results/figures_data)")
    a = ap.parse_args(argv)
    if a.what == "ladder-truth":
        print(json.dumps(ladder_truth_table(a.split, a.out_dir), indent=1, default=str))
    elif a.what == "list":
        print(json.dumps(REGISTRY, indent=1, default=str))
    elif a.what == "build-xref":
        s = build_xref(a.workers)
        print(json.dumps(s, indent=1))
        log_event("milestone" if s["n_error"] == 0 else "warn", "info" if s["n_error"] == 0 else "warn",
                  f"Cross-sequence reference masks precomputed: {s['n_ok']}/{s['n_jobs']}",
                  f"Cross-sequence reference masks precomputed: {s['n_ok']}/{s['n_jobs']} (mapped through the "
                  f"affines, sub-voxel occupancy >= 0.5)", actor="data")
    else:
        r = counts()
        print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
