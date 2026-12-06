"""Training engine.  ``python -m anvs.train --config configs/exp/<id>.yaml [--resume] [--smoke]``

What it does:

* loads ``configs/base.yaml`` deep-merged with the experiment YAML (the exp file may set ``base: <path>`` or
  ``base: null``), optionally imports extra modules listed in ``extra_imports`` (module names or ``.py`` paths, e.g.
  a test file that registers a dummy model);
* builds the datasets through ``anvs.data.datasets`` (``build_dataset(data_cfg, split=, train=)`` if provided, else
  ``VSDataset(**kwargs)`` with the keyword arguments its signature accepts). If the data package is missing and
  ``--smoke`` or ``data.fake: true`` is set, a :class:`FakeDataset` with contract-valid random samples is used;
* builds the model with ``anvs.models.build_model(cfg['model'])``. Models with ``expects_tensor = True`` get a stacked
  tensor ``[B,C,Z,H,W]`` (ref image; for ``data.mode: dual_resampled`` the 2-channel [ref, aux->ref] image), padded at
  the high end to ``model.size_divisor`` (default ``cfg.model.size_divisor`` or (1, 16, 16) in (Z, H, W)); all other
  models receive the list batch;
* AMP (bf16 by default, fp16 + GradScaler optional), AdamW (or SGD) + cosine/poly per-iteration LR with warm-up,
  gradient clipping, seeded RNGs, validation every ``val_every`` epochs (Dice/HD95 on ref and aux at the cached grid), early stopping,
  ``ckpt_last.pt`` every epoch and ``ckpt_best.pt`` on improvement (model, optimizer, scaler, scheduler, epoch, step,
  best, early-stop counter, RNG states) written atomically, ``--resume`` continues from ``ckpt_last.pt``;
* validation every ``train.val_every`` epochs (default 1; always at the last epoch) on ``train.val_max_cases`` cases
  (null = the whole val split; otherwise a fixed, evenly spread subset, :func:`val_subset`); early-stop patience
  ``train.early_stop_patience`` is counted in epochs; ``anvs.evaluate`` always uses the full split;
* training crops: tensor models get the engine's foreground-biased random crop to ``data.patch`` (p_fg
  ``data.p_fg`` = 0.67) and sliding-window inference over whole volumes; list-batch models get a
  dataset-side foreground-biased in-plane crop when ``train.inplane_patch`` (H, W) is set (forwarded to the training
  dataset as ``data_cfg['inplane_patch']``, p ``data.p_fg_patch`` = 0.67); validation/evaluation are whole-volume;
* ``--smoke``: 2 epochs, 8 training cases, 4 iterations per epoch, <=4 validation cases, run dir ``runs/<id>_smoke``.
* ``train.xinput_distill`` (optional, list-batch models; :mod:`anvs.distill`): after the normal (teacher) backward,
  with probability ``p`` a second, reduced-input student forward (``drop`` = a mode drawn from ``modes``) is trained on
  its own loss + ``weight`` x BCE/soft-Dice to the detached teacher probabilities; one optimizer step per iteration.
  With ``train.xinput_distill.latent`` both passes also return the fused level-3/4 features and the student adds
  ``latent.weight`` x ``L_lat`` (predictors ``h_l`` in the default optimizer group, gradient clipping and
  ``ckpt['latent_predictor']``; logged as ``xd_latent`` / ``xd_latent_l<l>``); absent = no latent term.
* ``train.cxd`` (optional, dual_resampled tensor models; :func:`cxd_config`): cross-input self-distillation for
  two-channel tensor models. The teacher pass is the normal forward on the full two-channel batch
  (``data.seq_dropout_p`` must be 0: the student pass replaces plain sequence dropout); after its backward, with
  probability ``p`` one mode is drawn (``'ref'`` = channel 0 zeroed, ``'aux'`` = channel 1 zeroed) and the SAME cropped
  batch (samples with both channels non-zero) runs again with that channel zeroed (student = the model itself) and
  back-propagates ``L_sup(student) + weight * D + vol_weight * L_vol`` (D = BCE + soft Dice to the detached teacher
  sigmoid, L_vol = the log soft-volume term in the teacher ROI, :mod:`anvs.distill`); the 0.05-margin hinge
  ``hinge_weight * relu(L_seg(dual) - sg(L_seg(student)) - margin)`` re-runs the dual pass on the labelled has-both
  samples when it fires (gradient into the dual path only). One optimizer step per iteration; absent = unchanged.
* ``data.fixed_drop`` (optional, dual_resampled tensor models; single-input networks; :func:`fixed_drop_config`):
  ``'ref'`` zeroes channel 0 and ``'aux'`` zeroes channel 1 in EVERY training batch (:func:`tensor_batch`, the channel
  the evaluator's ``--drop ref`` / ``--drop aux`` zeroes) and in the in-training validation
  (:func:`fixed_drop_eval_sample` = ``anvs.evaluate.prepare_inputs`` with that drop), so checkpoint selection uses the
  network's own input mode. Sampling never draws a training case without the kept channel: the training set keeps only
  items whose kept channel is present (:func:`fixed_drop_filter`) and :class:`FixedDropTrainView` redraws a sample
  whose kept channel came out constant at run time. Exclusive with ``data.seq_dropout_p`` / ``train.cxd`` /
  ``train.xinput_distill``; evaluation is unchanged (use ``--drop``). Absent / null = unchanged engine.
* ``train.param_groups`` (optional): ``[{match: <regex>, lr, weight_decay?, name?}]`` -- trainable parameters whose
  name matches a group's regex (first match wins) get that group's lr / weight decay, the rest keep ``train.lr``
  (:func:`build_param_groups`; groups are logged; absent = one group, unchanged behaviour).
* ``train.optimizer``: ``adamw`` (default; ``train.betas``), ``adam``, ``sgd`` (``train.momentum``, Nesterov) or
  ``mars`` (MARS-AdamW, :mod:`anvs.optim.mars`, options in ``train.optimizer_params``, :func:`build_mars`); the
  optimizer state (incl. MARS' ``exp_avg`` / ``exp_avg_sq`` / ``last_grad`` / ``step``) is part of ``ckpt_last.pt``.

* K-family datasets (every branch is entered only through ``data.dataset`` = a K-family dataset name):
  :func:`build_dataset` calls the K dataset builder (``data.kfam_builder`` = ``module:function`` /
  ``path.py:function``, default ``KFamDataset``'s ``build_dataset``); ``data.mode: kfam_resampled`` feeds tensor
  models the dataset's ``[K,Z,H,W]`` reference-grid stack (:func:`kfam_tensor_batch`: ``data.subset_dropout:
  uniform`` = uniform non-empty subset per sample, ``data.input_families`` = dedicated subset networks, crops
  ``[mask; region_masks; class_map]`` with the image; ``data.seq_dropout_p`` / ``data.fixed_drop`` are refused there);
  ``train.xinput_distill.modes: [subset]`` = the K-family cross-input distillation student (a uniform non-empty
  proper subset of the present families withheld per sample, :func:`anvs.distill.draw_withheld`);
  :func:`validate_epoch` delegates to :func:`anvs.evaluate_kfam.validate` (``val_dice`` = mean over all
  2^K - 1 subsets of the mean-region Dice).
* Acquisition student (optional; :mod:`anvs.acq_student`): with ``train.xinput_distill.acq_p`` > 0, a student pass
  is, with probability ``acq_p``, an acquisition student (the same examination with one or more available sources
  re-sliced -- thickness, orientation / tilt, slab offset -- on their own grids; the reference grid stays the label
  canvas) instead of the subset student; same distillation terms, teacher = the native pass. The variants are built in
  the loader workers (:class:`anvs.acq_student.AcqVariantView`, ``sample['_acq']``, popped before the batch moves to
  the GPU). Absent / ``acq_p: 0`` = unchanged engine (no extra RNG draw).
* Lattice distillation options (optional; :mod:`anvs.cpld`): ``train.xinput_distill.{divergence, student_sup,
  vol_term}`` (defaults bce_dice / full / log) change the terms of the list-batch student pass
  (:func:`anvs.cpld.cpld_student_step`, dispatched from :func:`_xd_student_step` after the same draws);
  ``train.lattice_distill`` (tensor K-family models with ``data.subset_dropout: uniform``) adds, with probability
  ``p`` per step, a full-source teacher pass of the same cropped batch for the samples whose input is a strict subset
  (:func:`anvs.cpld.kfam_tensor_batch_pair`, :func:`anvs.cpld.lattice_loss`). Absent / at their defaults /
  ``enabled: false`` = unchanged engine (no extra RNG draw, no extra op).

Geometry convention: a cached ``affine`` maps voxel indices in (x=W, y=H, z=Z) order to world mm, matching
``spacing = (x, y, z)``. Tensors are indexed ``[C, Z, H, W]``. ``aux_to_ref`` maps aux voxel (x, y, z) to ref voxel
(x, y, z) and already contains the classical rigid registration.
"""
from __future__ import annotations

import argparse
import copy
import importlib
import importlib.util
import inspect
import math
import os
import random
import signal
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .contracts import SIDE_UNKNOWN, validate_output, validate_sample
from .runlog import RunLogger, atomic_write_json, now_iso

PROJECT_ROOT = Path(os.environ.get("AN_ROOT", Path(__file__).resolve().parents[2]))
DEFAULT_DIVISOR = (1, 16, 16)


# ============================================================================ config
def deep_merge(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """Return ``a`` updated recursively by ``b`` (dicts merged, everything else replaced)."""
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def resolve_path(p: str | os.PathLike, rel_to: Optional[Path] = None) -> Path:
    q = Path(p)
    if q.is_absolute():
        return q
    for base in (rel_to, PROJECT_ROOT, Path.cwd()):
        if base is not None and (base / q).exists():
            return (base / q).resolve()
    return (PROJECT_ROOT / q).resolve()


def load_config(path: str | os.PathLike) -> Dict[str, Any]:
    """Load an experiment YAML merged on top of its base (default ``configs/base.yaml``)."""
    p = resolve_path(path)
    with open(p, encoding="utf-8") as fh:
        exp = yaml.safe_load(fh) or {}
    base_spec = exp.pop("base", "configs/base.yaml")
    cfg: Dict[str, Any] = {}
    if base_spec:
        bp = resolve_path(base_spec, p.parent)
        if bp.exists() and bp.resolve() != p.resolve():
            with open(bp, encoding="utf-8") as fh:
                cfg = yaml.safe_load(fh) or {}
            cfg.pop("base", None)
    cfg = deep_merge(cfg, exp)
    cfg.setdefault("exp_id", p.stem)
    cfg.setdefault("name", cfg["exp_id"])
    cfg["_config_path"] = str(p)
    for sec in ("model", "data", "train", "eval", "loss"):
        cfg.setdefault(sec, {})
        if cfg[sec] is None:
            cfg[sec] = {}
    return cfg


def import_extra(cfg: Dict[str, Any]) -> None:
    """Import ``cfg['extra_imports']`` (module names or .py file paths) so they can register models/losses."""
    for i, spec in enumerate(cfg.get("extra_imports") or []):
        spec = str(spec)
        if spec.endswith(".py"):
            fp = resolve_path(spec)
            name = f"_anvs_extra_{fp.stem}_{i}"
            if name in sys.modules:
                continue
            ms = importlib.util.spec_from_file_location(name, fp)
            if ms is None or ms.loader is None:
                raise ImportError(f"cannot import {fp}")
            mod = importlib.util.module_from_spec(ms)
            sys.modules[name] = mod
            ms.loader.exec_module(mod)
        else:
            importlib.import_module(spec)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _worker_init(worker_id: int) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    s = torch.initial_seed() % (2 ** 32)
    np.random.seed((s + worker_id) % (2 ** 32))
    random.seed(s + worker_id)


def list_collate(batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Collate that keeps the batch as a python list of sample dicts (variable shapes)."""
    return list(batch)


# ============================================================================ fake data
def _ellipsoid(shape_zyx: Sequence[int], affine_xyz: np.ndarray, center: np.ndarray, radii: np.ndarray) -> np.ndarray:
    z, y, x = np.meshgrid(*[np.arange(n) for n in shape_zyx], indexing="ij")
    vox = np.stack([x.ravel(), y.ravel(), z.ravel(), np.ones(x.size)], 0)
    w = (affine_xyz @ vox)[:3].T
    r = (((w - center) / radii) ** 2).sum(1)
    return (r <= 1.0).reshape(shape_zyx)


class FakeDataset(torch.utils.data.Dataset):
    """Contract-valid random samples for engine tests (no files touched).

    Each case: a cached ref grid (0.7 mm in-plane, ``z_spacing`` mm slices, shape ~[Z, 56|64, 56|64]), an aux grid of
    the same spacing shifted by a few voxels, an ellipsoid "tumour" defined in world mm (so the masks on all grids are
    geometrically consistent), and the ORIGINAL grids (0.5 mm in-plane, NIfTI (i, j, k) order, slice axis 2) with
    their masks in memory under the SeqDict extension keys ``orig_affine`` / ``orig_shape`` / ``orig_mask``.
    """

    def __init__(self, n_cases: int = 8, split: str = "train", seed: int = 2026, z: int = 12, z_spacing: float = 6.0,
                 cohort: str = "fake", with_aux: bool = True, mode: str = "dual_native", **_: Any) -> None:
        self.n, self.split, self.seed, self.z, self.zs = int(n_cases), split, int(seed), int(z), float(z_spacing)
        self.cohort, self.with_aux, self.mode = cohort, with_aux, mode
        self.offset = {"train": 0, "val": 10_000, "test": 20_000}.get(split, 30_000)

    def __len__(self) -> int:
        return self.n

    @staticmethod
    def _seq(rng: np.random.Generator, shape: Tuple[int, int, int], origin: np.ndarray, zs: float, center: np.ndarray,
             radii: np.ndarray, seq: str) -> Dict[str, Any]:
        Z, H, W = shape
        A = np.array([[0.7, 0, 0, origin[0]], [0, 0.7, 0, origin[1]], [0, 0, zs, origin[2]], [0, 0, 0, 1]], float)
        m = _ellipsoid(shape, A, center, radii)
        img = rng.normal(0, 1, size=shape).astype(np.float32) + 2.0 * m.astype(np.float32)
        # original grid: 0.5 mm in-plane, same slices, (i, j, k) array order, slightly larger FOV
        f = 0.7 / 0.5
        I, J, K = int(round(W * f)) + 4, int(round(H * f)) + 4, Z
        T = np.array([[1 / f, 0, 0, -2 / f], [0, 1 / f, 0, -2 / f], [0, 0, 1, 0], [0, 0, 0, 1]], float)  # orig->cache
        Ao = A @ T
        mo = _ellipsoid((K, J, I), Ao, center, radii).transpose(2, 1, 0)  # -> (i, j, k)
        return {"image": torch.from_numpy(img[None]), "mask": torch.from_numpy(m[None].astype(np.uint8)),
                "occ": None, "affine": torch.from_numpy(A).float(),
                "spacing": torch.tensor([0.7, 0.7, zs], dtype=torch.float32),
                "z_mm": torch.from_numpy((origin[2] + zs * np.arange(Z)).astype(np.float32)), "seq": seq,
                "orig_affine": Ao, "orig_shape": (I, J, K), "orig_mask": mo.astype(np.uint8)}

    def __getitem__(self, i: int) -> Dict[str, Any]:
        rng = np.random.default_rng(self.seed + self.offset + int(i))
        Z = self.z
        H, W = int(rng.choice([56, 64])), int(rng.choice([56, 64]))
        o_ref = np.array([-0.35 * W, -0.35 * H, -0.5 * self.zs * Z])
        center = np.array([rng.uniform(-6, 6), rng.uniform(-6, 6), rng.uniform(-6, 6)])
        radii = np.array([rng.uniform(5, 10), rng.uniform(5, 10), rng.uniform(7, 14)])
        ref = self._seq(rng, (Z, H, W), o_ref, self.zs, center, radii, "T1c")
        aux = None
        a2r = None
        if self.with_aux:
            Ha, Wa = int(rng.choice([56, 64])), int(rng.choice([56, 64]))
            o_aux = o_ref + np.array([0.7 * rng.integers(-3, 4), 0.7 * rng.integers(-3, 4), 0.0])
            aux = self._seq(rng, (Z, Ha, Wa), o_aux, self.zs, center, radii * 1.08, "T2")
            a2r = torch.from_numpy(np.linalg.inv(ref["affine"].numpy().astype(float))
                                   @ aux["affine"].numpy().astype(float)).float()
        s = {"case_id": f"fake{self.offset + int(i):05d}", "cohort": self.cohort, "ref": ref, "aux": aux,
             "aux_to_ref": a2r, "side": SIDE_UNKNOWN, "meta": {"fake": True, "split": self.split}}
        validate_sample(s)
        return s


# ============================================================================ datasets
def build_dataset(cfg: Dict[str, Any], split: str, train: bool, smoke: bool = False,
                  log: Optional[Callable[[str], None]] = None) -> torch.utils.data.Dataset:
    """Dataset for ``split`` via ``anvs.data.datasets`` (see module docstring) or :class:`FakeDataset`."""
    dcfg = dict(cfg.get("data") or {})
    tcfg = cfg.get("train") or {}
    # In-plane training crops done by the DATASET (list-batch models, which cannot use the engine's
    # tensor crop): ``train.inplane_patch`` (H, W) is forwarded as ``data_cfg['inplane_patch']`` for the training split
    # only. Validation / evaluation datasets always get whole volumes (VSDataset would centre-crop them otherwise).
    ip = tcfg.get("inplane_patch")
    if train and ip:
        ip = [int(v) for v in (ip if isinstance(ip, (list, tuple)) else (ip, ip))]
        if len(ip) != 2:
            raise ValueError(f"train.inplane_patch must be (H, W), got {tcfg.get('inplane_patch')!r}")
        dcfg["inplane_patch"] = tuple(ip)
        dcfg.setdefault("p_fg_patch", dcfg.get("p_fg", 0.67))
    elif not train and dcfg.get("inplane_patch") is not None:
        if log:
            log(f"{split}: data.inplane_patch={dcfg['inplane_patch']} ignored (whole-volume validation/evaluation)")
        dcfg.pop("inplane_patch", None)
    if kfam_enabled(dcfg):  # K-family datasets (selected by data.dataset)
        return kfam_build_dataset(dcfg, split, train, log)
    if dcfg.get("fake"):
        fp = dict(dcfg.get("fake_params") or {})
        n = fp.pop("n_cases", 8 if split == "train" else 4)
        return FakeDataset(n_cases=n, split=split, seed=int(cfg.get("train", {}).get("seed", 2026)),
                           mode=dcfg.get("mode", "dual_native"), **fp)
    try:
        dsmod = importlib.import_module("anvs.data.datasets")
    except ModuleNotFoundError as e:
        if smoke and ("anvs.data" in str(e) or "datasets" in str(e)):
            if log:
                log(f"anvs.data.datasets not available ({e}); --smoke falls back to FakeDataset")
            return FakeDataset(n_cases=8 if split == "train" else 4, split=split)
        raise
    if hasattr(dsmod, "build_dataset"):
        return dsmod.build_dataset(dcfg, split=split, train=train)
    cls = getattr(dsmod, "VSDataset")
    cands = {"data_cfg": dcfg, "cfg": dcfg, "config": dcfg, "split": split, "train": train, "augment": train,
             "cohorts": dcfg.get("cohorts"), "cohort": (dcfg.get("cohorts") or [None])[0],
             "split_file": dcfg.get("split"), "split_name": split, "mode": dcfg.get("mode"),
             "sequences": dcfg.get("sequences"), "resolution_aug": dcfg.get("resolution_aug") if train else False,
             "patch": dcfg.get("patch")}
    sig = inspect.signature(cls)
    if any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values()):
        kw = {k: v for k, v in cands.items() if k not in ("cfg", "config", "cohort", "augment", "split_name")}
    else:
        kw = {k: v for k, v in cands.items() if k in sig.parameters}
    return cls(**kw)


# ============================================================================ K-family datasets
def kfam_enabled(dcfg: Optional[Dict[str, Any]]) -> bool:
    """True when ``data.dataset`` names a K-family public dataset (``anvs.data.public_multimodal.DATASETS``) or a test
    dataset with an explicit ``data.kfam_builder``. Configs without a ``data.dataset`` key: always False, no import."""
    name = (dcfg or {}).get("dataset")
    if name is None:
        return False
    if (dcfg or {}).get("kfam_builder"):
        return True
    from .data.public_multimodal.specs import DATASETS

    if str(name) not in DATASETS:
        raise ValueError(f"data.dataset {name!r} is not a K-family dataset {sorted(DATASETS)} (and no data.kfam_builder)")
    return True


def _load_callable(spec: str) -> Callable[..., Any]:
    """``'pkg.module:function'`` or ``'path/to/file.py:function'`` -> the callable."""
    mod_s, _, fn = str(spec).rpartition(":")
    if not mod_s or not fn:
        raise ValueError(f"expected 'module:function' or 'file.py:function', got {spec!r}")
    if mod_s.endswith(".py"):
        fp = resolve_path(mod_s)
        name = f"_anvs_kfam_{fp.stem}"
        mod = sys.modules.get(name)
        if mod is None:
            ms = importlib.util.spec_from_file_location(name, fp)
            if ms is None or ms.loader is None:
                raise ImportError(f"cannot import {fp}")
            mod = importlib.util.module_from_spec(ms)
            sys.modules[name] = mod
            ms.loader.exec_module(mod)
    else:
        mod = importlib.import_module(mod_s)
    return getattr(mod, fn)


#: modules searched for ``build_dataset(data_cfg, split=, train=)`` when ``data.kfam_builder`` is not set
KFAM_DATASET_MODULES = ("anvs.data.public_multimodal.kfam_dataset", "anvs.data.kfam_dataset")
#: data keys read by the engine only (stripped before the K dataset builder, which refuses unknown keys)
KFAM_ENGINE_ONLY_KEYS = ("kfam_builder", "p_fg", "train_split", "val_split", "fake", "fake_params")


def kfam_build_dataset(dcfg: Dict[str, Any], split: str, train: bool,
                       log: Optional[Callable[[str], None]] = None) -> torch.utils.data.Dataset:
    spec = dcfg.get("kfam_builder")
    if spec:
        fn = _load_callable(str(spec))
    else:
        fn = None
        errs = []
        for m in KFAM_DATASET_MODULES:
            try:
                fn = getattr(importlib.import_module(m), "build_dataset")
                break
            except ModuleNotFoundError as e:
                errs.append(f"{m}: {e}")
        if fn is None:
            raise ModuleNotFoundError("no K-family dataset module (KFamDataset) found: " + "; ".join(errs))
    ds = fn({k: v for k, v in dcfg.items() if k not in KFAM_ENGINE_ONLY_KEYS}, split=split, train=train)
    if log:
        log(f"{split}: K-family dataset {dcfg.get('dataset')} via {spec or fn.__module__} ({len(ds)} cases)")
    return ds


KFAM_SUBSET_DROPOUT = ("none", "uniform")


def kfam_subset_dropout(cfg: Dict[str, Any]) -> str:
    """``data.subset_dropout`` (tensor models): ``none`` (default) | ``uniform`` (one uniform non-empty subset of the
    present families per training sample)."""
    v = (cfg.get("data") or {}).get("subset_dropout")
    v = "none" if v is None or v is False else str(v).lower()
    if v not in KFAM_SUBSET_DROPOUT:
        raise ValueError(f"data.subset_dropout must be one of {KFAM_SUBSET_DROPOUT}, got {v!r}")
    return v


def kfam_draw_subset(avail: Sequence[bool], rng: np.random.Generator) -> List[bool]:
    """Uniform draw over the 2^n - 1 non-empty subsets of the n available families (c ~ U{1..2^n - 1}, bits mapped to
    the available positions): the law of ``mmfusion_common.draw_training_subset``. n <= 1: the availability itself."""
    pos = [k for k, a in enumerate(avail) if a]
    if len(pos) <= 1:
        return [bool(a) for a in avail]
    c = int(rng.integers(1, 2 ** len(pos)))
    keep = [False] * len(avail)
    for j, k in enumerate(pos):
        if (c >> j) & 1:
            keep[k] = True
    return keep


def kfam_input_index(cfg: Dict[str, Any], families: Sequence[str]) -> Optional[List[int]]:
    """``data.input_families`` (dedicated subset networks): channel indices of those families (canonical order), or
    None (all K channels)."""
    sel = (cfg.get("data") or {}).get("input_families")
    if not sel:
        return None
    fams = list(families)
    bad = [f for f in sel if f not in fams]
    if bad:
        raise ValueError(f"data.input_families {bad} not in the dataset families {fams}")
    return [fams.index(f) for f in fams if f in set(sel)]


def kfam_present(s: Dict[str, Any], x: Optional[torch.Tensor] = None, chans: Optional[Sequence[str]] = None
                 ) -> List[bool]:
    """Per channel family ``chans`` (default the canonical families): available on disk (``avail``) and, for a stack
    ``x`` whose channels are ``chans``, a non-zero channel."""
    fams = list(s.get("families") or [])
    av = s.get("avail")
    a_f = [True] * len(fams) if av is None else [bool(v) for v in torch.as_tensor(av).reshape(-1).tolist()]
    chans = list(chans or fams)
    a = [a_f[fams.index(f)] if f in fams else False for f in chans]
    if x is not None:
        with torch.no_grad():
            nz = (x != 0).flatten(1).any(-1).tolist()
        a = [bool(u and v) for u, v in zip(a, nz)]
    return a


def kfam_tensor_batch(batch: List[Dict[str, Any]], cfg: Dict[str, Any], divisor: Sequence[int], train: bool,
                      rng: Optional[np.random.Generator] = None) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
    """:func:`tensor_batch` for ``data.mode: kfam_resampled``. Per sample: the
    dataset's ``image`` [K,Z,H,W]; ``meta['withhold']`` families zeroed; training with ``data.subset_dropout: uniform``
    zeroes the channels outside one uniform non-empty subset of the present families (never empties a sample);
    ``data.input_families`` keeps only those channels; training crops (``data.patch``) cut ``[mask; region_masks;
    class_map]`` together with the image (foreground bias on channel 0 = WT / lesion). The loss batch carries the cropped
    reference labels and drops ``sources`` / ``image`` / ``src_to_ref``."""
    dcfg = cfg.get("data") or {}
    if float(dcfg.get("seq_dropout_p") or 0.0) > 0.0:
        raise ValueError("data.seq_dropout_p is the two-channel dropout; K-family tensor models use "
                         "data.subset_dropout: uniform")
    if fixed_drop_config(cfg) is not None:
        raise ValueError("data.fixed_drop is for two-channel inputs only; dedicated K-family networks use data.input_families")
    sd = kfam_subset_dropout(cfg)
    patch = dcfg.get("patch")
    r = rng or np.random.default_rng()
    xs, lb = [], []
    for s in batch:
        x = sample_input(s, "kfam_resampled")
        fams = list(s.get("families") or [])
        meta = s.get("meta") or {}
        chans = list(meta.get("input_families") or fams)  # the dataset may already keep only data.input_families
        if x.ndim != 4 or x.shape[0] != len(chans):
            raise ValueError(f"{s.get('case_id')}: kfam_resampled image {tuple(x.shape)} for channels {chans}")
        wh = set(meta.get("withhold") or ())
        if wh & set(chans):
            x = x.clone()
            for k, f in enumerate(chans):
                if f in wh:
                    x[k].zero_()
        if train and sd == "uniform":
            keep = kfam_draw_subset(kfam_present(s, x, chans), r)
            if not all(keep):
                x = x.clone()
                for k, kp in enumerate(keep):
                    if not kp:
                        x[k].zero_()
        idx = kfam_input_index(cfg, fams)
        if idx is not None:
            want = [fams[i] for i in idx]
            if chans == fams and len(want) != len(fams):
                x = x[idx]
            elif chans != want:
                raise ValueError(f"{s.get('case_id')}: image channels {chans} vs data.input_families {want}")
        ref = dict(s["ref"])
        if train and patch:
            parts = [(k, ref.get(k)) for k in ("mask", "region_masks", "class_map") if ref.get(k) is not None]
            mm = torch.cat([t.to(device=x.device, dtype=torch.float32) for _, t in parts], 0) if parts else None
            x, mm = random_crop(x, mm, patch, float(dcfg.get("p_fg", 0.67)), r)
            c0 = 0
            for k, t in parts:
                n = int(t.shape[0])
                ref[k] = mm[c0:c0 + n].to(t.dtype)
                c0 += n
        ref["image"] = x[:1]
        s2 = {k: v for k, v in s.items() if k not in ("sources", "image", "src_to_ref")}
        s2["ref"], s2["aux"] = ref, None
        xs.append(x)
        lb.append(s2)
    pshape = list(patch) if (train and patch) else None
    return pad_stack(xs, divisor, pshape if pshape else None), lb


class EpochSampler(torch.utils.data.Sampler):
    """Seeded sampler yielding ``length`` indices per epoch (concatenated permutations); call ``set_epoch``."""

    def __init__(self, n: int, length: int, seed: int) -> None:
        self.n, self.length, self.seed, self.epoch = int(n), int(length), int(seed), 0

    def set_epoch(self, e: int) -> None:
        self.epoch = int(e)

    def __iter__(self) -> Iterator[int]:
        g = torch.Generator().manual_seed(self.seed * 1000 + self.epoch)
        out: List[int] = []
        while len(out) < self.length:
            out.extend(torch.randperm(self.n, generator=g).tolist())
        return iter(out[: self.length])

    def __len__(self) -> int:
        return self.length


# ============================================================================ geometry / tensors
def to_device(x: Any, device: torch.device) -> Any:
    if torch.is_tensor(x):
        return x.to(device, non_blocking=True)
    if isinstance(x, dict):
        return {k: to_device(v, device) for k, v in x.items()}
    if isinstance(x, list):
        return [to_device(v, device) for v in x]
    if isinstance(x, tuple):
        return tuple(to_device(v, device) for v in x)
    return x


def resample_to_grid(img: torch.Tensor, src_from_dst: torch.Tensor, dst_shape: Sequence[int],
                     mode: str = "bilinear") -> torch.Tensor:
    """Resample ``img[C,Z,H,W]`` (source grid) onto a destination grid of spatial ``dst_shape`` (Z, H, W).

    ``src_from_dst`` is the 4×4 voxel(dst, xyz) → voxel(src, xyz) affine. Outside the source FOV the result is 0.
    """
    Z, H, W = (int(s) for s in dst_shape[-3:])
    dev = img.device
    M = src_from_dst.to(dev, torch.float32)
    zz, yy, xx = torch.meshgrid(torch.arange(Z, device=dev, dtype=torch.float32),
                                torch.arange(H, device=dev, dtype=torch.float32),
                                torch.arange(W, device=dev, dtype=torch.float32), indexing="ij")
    v = torch.stack([xx, yy, zz, torch.ones_like(xx)], -1).reshape(-1, 4)
    c = (v @ M.T)[:, :3]
    sz = torch.tensor([img.shape[-1], img.shape[-2], img.shape[-3]], device=dev, dtype=torch.float32)
    n = 2.0 * c / torch.clamp(sz - 1.0, min=1.0) - 1.0
    grid = n.reshape(1, Z, H, W, 3)
    out = F.grid_sample(img[None].float(), grid, mode=mode, padding_mode="zeros", align_corners=True)
    return out[0]


def aux_on_ref(sample: Dict[str, Any]) -> Optional[torch.Tensor]:
    """The aux image resampled onto the ref grid (``[1,Z,H,W]``) using ``aux_to_ref``; ``None`` without aux."""
    aux, a2r = sample.get("aux"), sample.get("aux_to_ref")
    if aux is None:
        return None
    ref = sample["ref"]
    if a2r is None:
        a2r = torch.linalg.inv(ref["affine"].double()) @ aux["affine"].double()
    return resample_to_grid(aux["image"], torch.linalg.inv(a2r.double()).float(), ref["image"].shape[-3:])


def sample_input(sample: Dict[str, Any], mode: str) -> torch.Tensor:
    """Per-sample tensor input ``[C,Z,H,W]`` for ``expects_tensor`` models."""
    if mode == "kfam_resampled":  # K-family stack [K,Z,H,W] on the reference grid, built by the dataset
        return sample["image"].float()
    if mode == "dual_resampled":
        if sample.get("dual_image") is not None:
            return sample["dual_image"].float()
        st = sample.get("image")  # VSDataset: [ref, aux resampled onto the ref grid] (outside FOV = aux minimum)
        if torch.is_tensor(st) and st.ndim == 4 and st.shape[0] >= 2:
            return st.float()
        img = sample["ref"]["image"].float()
        if img.shape[0] >= 2:
            return img
        a = aux_on_ref(sample)
        return torch.cat([img, torch.zeros_like(img) if a is None else a.to(img)], 0)
    if mode in ("t2", "aux") and sample["ref"]["image"].shape[0] == 1:
        return sample["ref"]["image"].float()  # dataset already puts the selected sequence in 'ref'
    return sample["ref"]["image"][:1].float()


def _divisor(model: torch.nn.Module, cfg: Dict[str, Any]) -> Tuple[int, int, int]:
    d = getattr(model, "size_divisor", None) or (cfg.get("model") or {}).get("size_divisor") or DEFAULT_DIVISOR
    if isinstance(d, int):
        d = (1, d, d)
    return tuple(int(x) for x in d)  # type: ignore[return-value]


def pad_stack(tensors: List[torch.Tensor], divisor: Sequence[int] = (1, 1, 1), shape: Optional[Sequence[int]] = None
              ) -> torch.Tensor:
    """Zero-pad ``[C,Z,H,W]`` tensors at the high end to a common shape divisible by ``divisor`` and stack."""
    if shape is None:
        shape = [max(t.shape[-3 + i] for t in tensors) for i in range(3)]
    shape = [int(math.ceil(s / d) * d) for s, d in zip(shape, divisor)]
    out = []
    for t in tensors:
        pz, ph, pw = (shape[i] - t.shape[-3 + i] for i in range(3))
        out.append(F.pad(t, (0, pw, 0, ph, 0, pz)) if (pz or ph or pw) else t)
    return torch.stack(out, 0)


def random_crop(x: torch.Tensor, m: Optional[torch.Tensor], patch: Sequence[int], p_fg: float,
                rng: np.random.Generator) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Foreground-biased random crop of ``x[C,Z,H,W]`` / ``m[1,Z,H,W]`` to ``patch`` (padding when smaller)."""
    shp = x.shape[-3:]
    pt = [min(int(p), int(s)) for p, s in zip(patch, shp)]
    if m is not None and m.any() and rng.random() < p_fg:
        idx = torch.nonzero(m[0] > 0)
        c = idx[int(rng.integers(len(idx)))].tolist()
        st = [int(np.clip(c[i] - pt[i] // 2, 0, shp[i] - pt[i])) for i in range(3)]
    else:
        st = [int(rng.integers(0, shp[i] - pt[i] + 1)) for i in range(3)]
    sl = (slice(None),) + tuple(slice(st[i], st[i] + pt[i]) for i in range(3))
    return x[sl], (None if m is None else m[sl])


# ============================================================================ data.fixed_drop (single-input specialists)
#: ``data.fixed_drop`` value -> the family channel of the dual_resampled tensor that is ALWAYS zeroed (ch0 = T1-family
#: slot, ch1 = T2-family slot; the same convention as the ``train.cxd`` modes and as ``anvs.evaluate --drop`` on a
#: T1-family-ref cohort: 'ref' -> T2-only specialist, 'aux' -> T1-only specialist).
FIXED_DROP_CHANNEL: Dict[str, int] = {"ref": 0, "aux": 1}
#: ``data.fixed_drop`` value -> the sequence family that remains the only input (``anvs.evaluate.seq_family`` names)
FIXED_DROP_KEEP: Dict[str, str] = {"ref": "t2", "aux": "t1"}
#: main-process counters of the training batches of a fixed_drop run (reset and logged per epoch by :func:`train`)
FIXED_DROP_STATS: Dict[str, int] = {"samples": 0, "redraws": 0, "kept_constant": 0}


def fixed_drop_config(cfg: Dict[str, Any]) -> Optional[str]:
    """``data.fixed_drop`` validated: ``None`` (absent, null, false, '' or 'none') or ``'ref'`` | ``'aux'``."""
    raw = (cfg.get("data") or {}).get("fixed_drop")
    if raw is None or raw is False or str(raw).strip().lower() in ("", "none", "null"):
        return None
    v = str(raw).strip().lower()
    if v not in FIXED_DROP_CHANNEL:
        raise ValueError(f"data.fixed_drop must be 'ref' (T1-family channel zeroed -> T2-only specialist), 'aux' "
                         f"(T2-family channel zeroed -> T1-only specialist) or null, got {raw!r}")
    return v


def fixed_drop_check(cfg: Dict[str, Any], model: Optional[torch.nn.Module] = None) -> Optional[str]:
    """:func:`fixed_drop_config` plus the engine constraints of a specialist: ``data.mode`` dual_resampled, a tensor-batch
    model (when given), and none of ``data.seq_dropout_p`` > 0, ``train.cxd``, ``train.xinput_distill`` (a specialist
    always sees the same single family)."""
    fd = fixed_drop_config(cfg)
    if fd is None:
        return None
    dcfg, tcfg = cfg.get("data") or {}, cfg.get("train") or {}
    if str(dcfg.get("mode")) != "dual_resampled":
        raise ValueError("data.fixed_drop needs data.mode dual_resampled (family channels ch0 = T1, ch1 = T2)")
    if model is not None and not getattr(model, "expects_tensor", False):
        raise ValueError("data.fixed_drop is for tensor-batch models (list-batch models drop via meta)")
    if float(dcfg.get("seq_dropout_p") or 0.0) > 0.0:
        raise ValueError("data.fixed_drop and data.seq_dropout_p > 0 are exclusive")
    if tcfg.get("cxd") not in (None, False) or tcfg.get("xinput_distill") not in (None, False):
        raise ValueError("data.fixed_drop is incompatible with train.cxd / train.xinput_distill")
    return fd


def _item_family_slots(ds: Any, it: Dict[str, Any]) -> set:
    """Family slots (indices into ``ds.sequences``, e.g. 0 = T1 family, 1 = T2 family) of the series a VSDataset item
    carries as ref / aux; exact family membership (an unknown sequence name belongs to no slot)."""
    from .data.common import SEQ_FAMILIES

    out = set()
    for part in ("ref", "aux"):
        row = it.get(part)
        if not row:
            continue
        seq = str(row.get("seq", ""))
        for k, want in enumerate(getattr(ds, "sequences", ("T1", "T2"))):
            if seq in (SEQ_FAMILIES.get(want) or tuple(m for m in str(want).split("|") if m)):
                out.add(k)
    return out


def fixed_drop_filter(ds: Any, fixed_drop: str, log: Optional[Callable[[str], None]] = None, apply: bool = True,
                      name: str = "train") -> Dict[str, Any]:
    """Static part of the specialist sampling rule: the items of ``ds`` whose KEPT family (the channel that is not
    zeroed) is present, as ref or as aux. ``apply`` (default) keeps only those (in place on ``ds.items``): a T2-only
    specialist skips the T1-family-only sessions, a T1-only specialist the T2-family-only ones; ``apply=False`` only
    counts. Returns (and logs) the counts per cohort. Datasets without VSDataset item metadata (FakeDataset: both
    families by construction) are left unchanged."""
    keep = 1 - FIXED_DROP_CHANNEL[fixed_drop]
    items = getattr(ds, "items", None)
    if not isinstance(items, list) or not hasattr(ds, "sequences"):
        if log:
            log(f"fixed_drop={fixed_drop}: {name} {type(ds).__name__} has no item metadata; not filtered ({len(ds)} items)")
        return {"fixed_drop": fixed_drop, "filtered": False, "n_before": len(ds), "n_after": len(ds)}
    kept: List[Dict[str, Any]] = []
    kept_by: Dict[str, int] = {}
    removed_by: Dict[str, int] = {}
    for it in items:
        c = str(it.get("cohort"))
        if keep in _item_family_slots(ds, it):
            kept.append(it)
            kept_by[c] = kept_by.get(c, 0) + 1
        else:
            removed_by[c] = removed_by.get(c, 0) + 1
    info = {"fixed_drop": fixed_drop, "filtered": bool(apply), "kept_family": FIXED_DROP_KEEP[fixed_drop],
            "zeroed_channel": FIXED_DROP_CHANNEL[fixed_drop], "n_before": len(items), "n_after": len(kept),
            "kept_by_cohort": kept_by, "removed_by_cohort": removed_by}
    if apply:
        ds.items = kept
    if log:
        log(f"fixed_drop={fixed_drop} ({FIXED_DROP_KEEP[fixed_drop].upper()}-only specialist; channel "
            f"{FIXED_DROP_CHANNEL[fixed_drop]} always zeroed): {name} items with the kept family {len(kept)}/{len(items)}"
            f"{'' if apply else ' (count only)'}; kept by cohort {kept_by}; without it {removed_by}")
    return info


def kept_channel_ok(sample: Dict[str, Any], keep_channel: int) -> bool:
    """True when the sample's dual_resampled input has channel ``keep_channel`` non-constant (a missing family is an
    all-zero channel; an aux outside the sampled z-slab is a constant fill)."""
    x = sample_input(sample, "dual_resampled")
    if x.ndim != 4 or x.shape[0] != 2:
        return False
    k = x[int(keep_channel)]
    return bool(k.max() > k.min())


class FixedDropTrainView(torch.utils.data.Dataset):
    """Training view of a ``data.fixed_drop`` specialist (runtime part of the sampling rule, on top of
    :func:`fixed_drop_filter`): returns ``ds[i]`` unless its KEPT family channel is constant (e.g. the aux dropped by the
    thick-slice simulator, or an aux that does not overlap the sampled z-slab); such a draw is replaced by a random other
    item (torch RNG, up to ``max_tries`` draws), so a training batch never holds a sample without its single input.
    ``sample['meta']['fixed_drop_redraws']`` records the number of replacement draws (0 = the requested item)."""

    def __init__(self, ds: torch.utils.data.Dataset, fixed_drop: str, max_tries: int = 50) -> None:
        self.ds, self.fixed_drop, self.max_tries = ds, str(fixed_drop), max(int(max_tries), 1)
        self.keep_channel = 1 - FIXED_DROP_CHANNEL[self.fixed_drop]

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        j = int(i)
        for t in range(self.max_tries):
            s = self.ds[j]
            if kept_channel_ok(s, self.keep_channel):
                if not isinstance(s.get("meta"), dict):
                    s["meta"] = {}
                s["meta"]["fixed_drop_redraws"] = t
                return s
            j = int(torch.randint(len(self.ds), (1,)).item())
        raise RuntimeError(f"data.fixed_drop={self.fixed_drop}: no sample with a non-constant kept channel "
                           f"{self.keep_channel} in {self.max_tries} draws (first index {i})")


def fixed_drop_eval_sample(s: Dict[str, Any], fixed_drop: str) -> Optional[Dict[str, Any]]:
    """In-training validation input of a ``data.fixed_drop`` specialist, built by ``anvs.evaluate.prepare_inputs`` exactly
    as ``anvs.evaluate --drop`` builds it (family slots; the role that carries the dropped family is dropped, i.e.
    ``drop='ref'`` for fixed_drop 'ref' / ``drop='aux'`` for 'aux' on a T1-family-ref validation set). Returns a
    shallow copy of ``s`` whose 2-channel ``image`` holds only the kept family (the other channel all zero), or ``None`` when the kept family
    is absent or would not land in its own slot (the case is skipped, as ``anvs.evaluate`` skips it)."""
    from .evaluate import prepare_inputs, seq_family

    drop_fam = "t1" if fixed_drop == "ref" else "t2"
    keep_fam = FIXED_DROP_KEEP[fixed_drop]
    meta = dict(s.get("meta") or {})
    aux = s.get("aux")
    aux_avail = aux is not None and bool(meta.get("aux_available", True))
    fr = seq_family((s.get("ref") or {}).get("seq", ""))
    fa = seq_family(aux.get("seq", "")) if aux_avail else None
    if keep_fam not in (fr, fa):
        return None
    role = "ref" if fr == drop_fam else ("aux" if fa == drop_fam else None)
    s2 = dict(s, meta=meta)
    # the dual input predict_case would feed (legacy layout [ref, aux on the ref grid]; built from ref/aux when the
    # dataset gives no stacked image, e.g. FakeDataset), then the evaluator's own drop + family-slot logic
    s2["image"] = sample_input(s, "dual_resampled")
    s2.pop("dual_image", None)
    im = prepare_inputs(s2, True, "dual_resampled", role, slot_by_family=True)
    if im is None or im.get("input_mode") != f"{keep_fam}_only":
        return None
    img = s2.get("image")
    if not torch.is_tensor(img) or img.ndim != 4 or img.shape[0] != 2 or bool(torch.any(img[FIXED_DROP_CHANNEL[fixed_drop]] != 0)):
        return None
    return s2


def tensor_batch(batch: List[Dict[str, Any]], cfg: Dict[str, Any], divisor: Sequence[int], train: bool,
                 rng: Optional[np.random.Generator] = None) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
    """Stack inputs for ``expects_tensor`` models; returns ``(x[B,C,Z,H,W], batch_for_loss)``.

    ``data.seq_dropout_p`` (dual_resampled, training only): probability that one family channel of a sample is zeroed
    (sequence dropout, the standard missing-sequence training practice; the zeroed channel matches ``--drop`` at eval).
    ``data.fixed_drop`` (dual_resampled, training only; :func:`fixed_drop_config`): channel
    :data:`FIXED_DROP_CHANNEL` [fixed_drop] of EVERY sample is zeroed (single-input specialists)."""
    mode = (cfg.get("data") or {}).get("mode", "t1")
    if mode == "kfam_resampled":  # K-family branch; two-channel modes never reach it
        return kfam_tensor_batch(batch, cfg, divisor, train, rng)
    patch = (cfg.get("data") or {}).get("patch")
    xs, lb = [], []
    p_drop = float((cfg.get("data") or {}).get("seq_dropout_p") or 0.0)
    fd = fixed_drop_config(cfg) if train else None
    for s in batch:
        x = sample_input(s, mode)
        if fd is not None and mode == "dual_resampled" and x.shape[0] == 2:
            # data.fixed_drop (single-input specialists): the dropped family channel is ALWAYS zeroed, the
            # channel the evaluator's --drop zeroes; FixedDropTrainView guarantees a non-constant kept channel.
            c = FIXED_DROP_CHANNEL[fd]
            x = x.clone()
            x[c].zero_()
            k = x[1 - c]
            FIXED_DROP_STATS["samples"] += 1
            FIXED_DROP_STATS["redraws"] += int((s.get("meta") or {}).get("fixed_drop_redraws") or 0)
            FIXED_DROP_STATS["kept_constant"] += int(not bool(k.max() > k.min()))
        if train and p_drop > 0.0 and mode == "dual_resampled" and x.shape[0] == 2:
            # Sequence dropout for dual tensor baselines: with probability data.seq_dropout_p
            # one of the two family channels is zeroed, exactly like the evaluator's --drop (zeroed channel). Never drop
            # the only informative channel (single-sequence sessions already carry a zero channel).
            r = rng or np.random.default_rng()
            if r.random() < p_drop:
                c = int(r.integers(2))
                if bool(torch.any(x[1 - c] != 0)):
                    x = x.clone()
                    x[c].zero_()
        if train and patch:
            m = s["ref"].get("mask")
            x, m = random_crop(x, m, patch, float((cfg.get("data") or {}).get("p_fg", 0.67)),
                               rng or np.random.default_rng())
            s = dict(s)
            ref = dict(s["ref"])
            ref["image"], ref["mask"] = x[:1], m
            s["ref"], s["aux"] = ref, None
        xs.append(x)
        lb.append(s)
    pshape = list(patch) if (train and patch) else None
    return pad_stack(xs, divisor, pshape if pshape else None), lb


def model_forward(model: torch.nn.Module, batch: List[Dict[str, Any]], cfg: Dict[str, Any], train: bool,
                  rng: Optional[np.random.Generator] = None, drop: Optional[str] = None,
                  return_latent: Optional[Sequence[int]] = None
                  ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run the model on a (device-resident) list batch, handling tensor and list models.

    ``drop`` ('ref' | 'aux', list-batch models only) forces a sequence state (cross-input distillation student);
    ``return_latent`` (levels, list-batch models only) adds ``out['latent_feats']``."""
    if getattr(model, "expects_tensor", False):
        if drop is not None or return_latent:
            raise ValueError("drop= / return_latent= are only supported for list-batch models")
        x, lb = tensor_batch(batch, cfg, _divisor(model, cfg), train, rng)
        out = model(x)
    else:
        lb = batch
        kw: Dict[str, Any] = {}
        if drop is not None:
            kw["drop"] = drop
        if return_latent:
            kw["return_latent"] = list(return_latent)
        out = model(batch, **kw)
    validate_output(out)
    return out, lb


# ============================================================================ inference helpers
def _crop_like(t: Optional[torch.Tensor], shape: Sequence[int]) -> Optional[torch.Tensor]:
    if t is None:
        return None
    return t[..., : shape[-3], : shape[-2], : shape[-1]]


def _sigmoid_np(t: Optional[torch.Tensor]) -> Optional[np.ndarray]:
    return None if t is None else torch.sigmoid(t.float()).cpu().numpy()


def _occ_np(t: Optional[torch.Tensor]) -> Optional[np.ndarray]:
    if t is None:
        return None
    t = t.float()
    if float(t.min()) < 0.0 or float(t.max()) > 1.0:  # model returned logits
        t = torch.sigmoid(t)
    return t.cpu().numpy()


@torch.no_grad()
def predict_case(model: torch.nn.Module, sample: Dict[str, Any], cfg: Dict[str, Any], device: torch.device,
                 tta: bool = False, amp: bool = True) -> Tuple[Dict[str, Optional[np.ndarray]], Dict[str, Any]]:
    """Predict one (CPU or device) sample on its cached grids.

    Returns ``(probs, out)`` where ``probs`` has ``ref``/``aux``/``latent`` sigmoid probability maps ``[Z,H,W]`` (or
    None) and ``occ`` ``[Z,H,W]`` in [0, 1] (or None), all cropped to the sample's own grids; ``out`` is the raw model
    output of the un-flipped pass (on ``device``). Tensor models use MONAI sliding-window inference when
    ``data.patch`` is set and the volume is larger than the patch. ``tta`` averages probabilities over in-plane flips
    (tensor models only; ignored for list-batch models whose geometry would change).
    """
    s = to_device(sample, device)
    ref_shape = s["ref"]["image"].shape[-3:]
    aux_shape = None if s.get("aux") is None else s["aux"]["image"].shape[-3:]
    dtype = _amp_dtype(cfg)
    use_amp = amp and bool((cfg.get("train") or {}).get("amp", True)) and device.type == "cuda"
    is_tensor = getattr(model, "expects_tensor", False)
    flips: List[Tuple[int, ...]] = [()]
    if tta and is_tensor:
        flips += [(-1,), (-2,), (-1, -2)]
    acc: Dict[str, Any] = {}
    first_out: Dict[str, Any] = {}
    for fl in flips:
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
            if is_tensor:
                x = sample_input(s, (cfg.get("data") or {}).get("mode", "t1"))[None]
                x = pad_stack([x[0]], _divisor(model, cfg))
                if fl:
                    x = torch.flip(x, fl)
                patch = (cfg.get("data") or {}).get("patch")
                if patch and any(int(a) > int(b) for a, b in zip(x.shape[-3:], patch)):
                    from monai.inferers import sliding_window_inference

                    def _pred(t: torch.Tensor) -> Dict[str, torch.Tensor]:
                        o = model(t)
                        return {k: v for k, v in o.items() if torch.is_tensor(v) and v.ndim == 5}

                    out = sliding_window_inference(x, roi_size=list(patch), sw_batch_size=2, predictor=_pred,
                                                   overlap=float((cfg.get("data") or {}).get("sw_overlap", 0.5)),
                                                   mode="gaussian")
                    out = dict(out)
                else:
                    out = model(x)
                if fl:
                    out = {k: (torch.flip(v, fl) if torch.is_tensor(v) and v.ndim == 5 else v) for k, v in out.items()}
            else:
                out = model([s])
        validate_output(out)
        if not first_out:
            first_out = out
        cur = {"ref": _sigmoid_np(_crop_like(out["ref_logits"][0, 0], ref_shape)),
               "aux": None if (out.get("aux_logits") is None or aux_shape is None)
               else _sigmoid_np(_crop_like(out["aux_logits"][0, 0], aux_shape)),
               "latent": None if out.get("latent_logits") is None
               else _sigmoid_np(_crop_like(out["latent_logits"][0, 0], ref_shape)),
               "occ": None if out.get("occ") is None else _occ_np(_crop_like(out["occ"][0, 0], ref_shape))}
        for k, v in cur.items():
            if v is None:
                acc.setdefault(k, None)
            else:
                acc[k] = v if acc.get(k) is None else acc[k] + v
    n = float(len(flips))
    probs = {k: (None if v is None else (v / n).astype(np.float32)) for k, v in acc.items()}
    return probs, first_out


# ============================================================================ optim
def _amp_dtype(cfg: Dict[str, Any]) -> torch.dtype:
    return torch.float16 if str((cfg.get("train") or {}).get("amp_dtype", "bf16")).lower() in ("fp16", "float16",
                                                                                                 "half") else torch.bfloat16


PARAM_GROUP_KEYS = ("match", "lr", "weight_decay", "name")


def build_param_groups(model: torch.nn.Module, tcfg: Dict[str, Any],
                       log: Optional[Callable[[str], None]] = None) -> List[Dict[str, Any]]:
    """Optional ``train.param_groups``: list of ``{match: <regex>, lr: <float>, weight_decay?: <float>, name?: <str>}``.

    Every trainable parameter goes to the FIRST group whose regex ``re.search``-es its ``named_parameters`` name; the
    rest form the default group (``train.lr`` / ``train.weight_decay``, listed first, so ``opt.param_groups[0]`` is
    still the default group whenever it is non-empty). A configured group that matches no trainable parameter raises
    (typo guard); the scheduler's LR lambda scales every group's own base lr.
    """
    import re

    lr, wd = float(tcfg.get("lr", 3e-4)), float(tcfg.get("weight_decay", 1e-5))
    specs = tcfg.get("param_groups")
    if not isinstance(specs, (list, tuple)) or not specs:
        raise ValueError(f"train.param_groups must be a non-empty list, got {specs!r}")
    groups: List[Dict[str, Any]] = []
    for i, g in enumerate(specs):
        if not isinstance(g, dict) or "match" not in g or "lr" not in g:
            raise ValueError(f"train.param_groups[{i}] needs 'match' and 'lr', got {g!r}")
        bad = sorted(set(g) - set(PARAM_GROUP_KEYS))
        if bad:
            raise ValueError(f"train.param_groups[{i}]: unknown keys {bad}; allowed {list(PARAM_GROUP_KEYS)}")
        groups.append({"name": str(g.get("name", f"group{i}")), "match": str(g["match"]), "re": re.compile(str(g["match"])),
                       "lr": float(g["lr"]), "weight_decay": float(g.get("weight_decay", wd)), "params": [],
                       "names": []})
    default = {"name": "default", "match": None, "lr": lr, "weight_decay": wd, "params": [], "names": []}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        tgt = next((g for g in groups if g["re"].search(n)), default)
        tgt["params"].append(p)
        tgt["names"].append(n)
    empty = [g["name"] for g in groups if not g["params"]]
    if empty:
        raise ValueError(f"train.param_groups {empty} match no trainable parameter")
    out = []
    for g in ([default] if default["params"] else []) + groups:
        npar = sum(p.numel() for p in g["params"])
        if log is not None:
            log(f"param group '{g['name']}' match={g['match']!r}: {len(g['params'])} tensors, {npar / 1e6:.3f}M params, "
                f"lr={g['lr']:.2e} wd={g['weight_decay']:.2e} (e.g. {g['names'][0]})")
        out.append({"params": g["params"], "lr": g["lr"], "weight_decay": g["weight_decay"], "name": g["name"]})
    return out


def build_optimizer(model: torch.nn.Module, tcfg: Dict[str, Any],
                    log: Optional[Callable[[str], None]] = None,
                    extra_params: Optional[Sequence[torch.nn.Parameter]] = None) -> torch.optim.Optimizer:
    """``extra_params`` (e.g. the latent predictors, not part of ``model``) join the default group (``train.lr`` /
    ``train.weight_decay``), after the model's parameters; none = unchanged behaviour."""
    name = str(tcfg.get("optimizer", "adamw")).lower()
    lr, wd = float(tcfg.get("lr", 3e-4)), float(tcfg.get("weight_decay", 1e-5))
    extra = [p for p in (extra_params or []) if p.requires_grad]
    if tcfg.get("param_groups"):
        params: Any = build_param_groups(model, tcfg, log)
        if extra:
            if params[0]["name"] == "default":
                params[0]["params"] = list(params[0]["params"]) + extra
            else:
                params.insert(0, {"params": extra, "lr": lr, "weight_decay": wd, "name": "default"})
    else:
        params = [p for p in model.parameters() if p.requires_grad] + extra
    if extra and log is not None:
        log(f"extra trainable parameters in the default group: {len(extra)} tensors, "
            f"{sum(p.numel() for p in extra) / 1e6:.3f}M params")
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=tuple(tcfg.get("betas", (0.9, 0.999))))
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, weight_decay=wd, momentum=float(tcfg.get("momentum", 0.99)),
                               nesterov=True)
    if name == "mars":
        return build_mars(params, lr, wd, tcfg.get("optimizer_params"), log)
    raise ValueError(f"unknown optimizer {name}")


MARS_PARAM_KEYS = ("gamma", "betas", "eps", "amsgrad", "is_approx", "optimize_1d", "lr_1d_factor", "betas_1d",
                   "weight_decay_1d", "matrix_rule")


def build_mars(params: Any, lr: float, wd: float, op: Optional[Dict[str, Any]],
               log: Optional[Callable[[str], None]] = None) -> torch.optim.Optimizer:
    """``train.optimizer: mars`` -- MARS-AdamW (:class:`anvs.optim.MARS`, port of the official repository).

    ``train.optimizer_params`` (all optional): ``gamma`` 0.025, ``betas`` [0.95, 0.99], ``eps`` 1e-8, ``amsgrad``
    false, ``is_approx`` true (MARS-approx, one gradient per step; the exact form needs a second gradient evaluation
    per step and is refused), ``optimize_1d`` false (non-matrix tensors use the internal AdamW branch),
    ``lr_1d_factor`` 1.0 (that branch's lr relative to the group lr), ``betas_1d`` [0.9, 0.95], ``weight_decay_1d``
    null (= the group's weight decay), ``matrix_rule`` "ge2" (MARS for every tensor with ndim >= 2, i.e. conv kernels
    too; "eq2" = the reference's 2-D-only rule). lr / weight_decay come from ``train.lr`` / ``train.weight_decay`` (and
    from ``train.param_groups`` per group); the LR schedule, warm-up and gradient clipping are the engine's.
    """
    from .optim import MARS

    op = dict(op or {})
    bad = sorted(set(op) - set(MARS_PARAM_KEYS))
    if bad:
        raise ValueError(f"train.optimizer_params: unknown keys {bad}; allowed {list(MARS_PARAM_KEYS)}")
    if not bool(op.get("is_approx", True)):
        raise ValueError("train.optimizer_params.is_approx: false (exact MARS) needs a second gradient evaluation "
                         "per step, which the engine does not do; use the approximate form (true)")
    wd1 = op.get("weight_decay_1d")
    kw = dict(lr=lr, weight_decay=wd, betas=tuple(float(b) for b in op.get("betas", (0.95, 0.99))),
              eps=float(op.get("eps", 1e-8)), amsgrad=bool(op.get("amsgrad", False)),
              gamma=float(op.get("gamma", 0.025)), is_approx=True, mars_type="mars-adamw",
              optimize_1d=bool(op.get("optimize_1d", False)), lr_1d=lr * float(op.get("lr_1d_factor", 1.0)),
              betas_1d=tuple(float(b) for b in op.get("betas_1d", (0.9, 0.95))),
              weight_decay_1d=None if wd1 is None else float(wd1), matrix_rule=str(op.get("matrix_rule", "ge2")))
    opt = MARS(params, **kw)
    if log is not None:
        n_mat = n_oth = 0
        for g in opt.param_groups:
            for p in g["params"]:
                if g["optimize_1d"] or (p.dim() == 2 if g["matrix_rule"] == "eq2" else p.dim() >= 2):
                    n_mat += p.numel()
                else:
                    n_oth += p.numel()
        log(f"optimizer MARS-AdamW {kw}; MARS branch {n_mat / 1e6:.3f}M params, AdamW branch {n_oth / 1e6:.3f}M")
    return opt


def lr_lambda_factory(total_steps: int, warmup_steps: int, schedule: str, min_ratio: float, power: float = 0.9
                      ) -> Callable[[int], float]:
    def f(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        t = min(max(step - warmup_steps, 0) / max(total_steps - warmup_steps, 1), 1.0)
        if schedule == "poly":
            v = (1.0 - t) ** power
        elif schedule == "constant":
            v = 1.0
        else:
            v = 0.5 * (1.0 + math.cos(math.pi * t))
        return min_ratio + (1.0 - min_ratio) * v
    return f


def _rng_state() -> Dict[str, Any]:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _set_rng_state(st: Dict[str, Any]) -> None:
    try:
        random.setstate(st["python"])
        np.random.set_state(st["numpy"])
        torch.set_rng_state(st["torch"])
        if st.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["cuda"])
    except Exception as e:  # pragma: no cover - device count changed etc.
        print(f"[train] could not restore RNG state: {e!r}", flush=True)


def atomic_torch_save(obj: Any, path: str) -> None:
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def physical_gpu(cfg: Dict[str, Any]) -> Optional[int]:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    if cvd.isdigit():
        return int(cvd)
    g = cfg.get("gpu")
    if isinstance(g, int):
        return g
    return 0 if torch.cuda.is_available() else None


def load_model_from_run(run_dir: str | os.PathLike, which: str = "best", device: Optional[torch.device] = None
                        ) -> Tuple[torch.nn.Module, Dict[str, Any], Dict[str, Any]]:
    """Rebuild the model of a run from ``ckpt_<which>.pt`` (falls back to ckpt_last). Returns (model, cfg, ckpt)."""
    from .models import build_model

    rd = Path(run_dir)
    ck = rd / f"ckpt_{which}.pt"
    if not ck.exists():
        ck = rd / "ckpt_last.pt"
    state = torch.load(ck, map_location="cpu", weights_only=False)
    cfg = state["config"]
    import_extra(cfg)
    model = build_model(cfg["model"])
    model.load_state_dict(state["model"])
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev).eval()
    return model, cfg, state


# ============================================================================ trainer
class _Interrupted(Exception):
    pass


def _on_sigterm(signum: int, frame: Any) -> None:  # pragma: no cover - signal path
    raise _Interrupted(f"signal {signum}")


def val_subset(n: int, max_cases: Optional[int]) -> List[int]:
    """Indices of the validation cases used during training.

    ``max_cases`` null/<=0 or >= ``n`` -> every case. Otherwise a FIXED, deterministic subset that does not depend on
    the epoch or the seed: ``max_cases`` indices evenly spread over the split order (``linspace`` rounding), so that
    the same cases are scored at every validation and the subset covers the whole (sorted) split rather than its head.
    Only the in-training validation uses this; ``anvs.evaluate`` always scores the full split.
    """
    n = int(n)
    if max_cases is None or int(max_cases) <= 0 or int(max_cases) >= n:
        return list(range(n))
    k = int(max_cases)
    return sorted({int(round(v)) for v in np.linspace(0, n - 1, k)})


def validate_epoch(model: torch.nn.Module, ds: torch.utils.data.Dataset, cfg: Dict[str, Any], device: torch.device,
                   max_cases: Optional[int] = None, xinput: Optional[List[Dict[str, Any]]] = None
                   ) -> Tuple[Dict[str, float], Optional[Tuple]]:
    """Dice / HD95 on the cached grids for ref (and aux when the model returns aux_logits).

    ``xinput`` (``train.val_xinput``; None = unchanged): a list that receives one :func:`xinput_case` record per case
    with both sequences (the drop='ref' / drop='aux' passes reuse the loaded sample and the dual prediction). The
    returned dict never contains these numbers (it feeds checkpoint selection)."""
    if kfam_enabled(cfg.get("data") or {}):  # K-family hook (mean over all subsets of the mean-region Dice)
        from .evaluate_kfam import validate as _kfam_validate
        return _kfam_validate(model, ds, cfg, device, max_cases=max_cases)
    from . import metrics as M

    model.eval()
    acc: Dict[str, List[float]] = {}
    first = None
    fd = fixed_drop_config(cfg)  # data.fixed_drop specialists: validated on their own single input (= evaluate --drop)
    for i in val_subset(len(ds), max_cases):
        s = ds[i]
        if fd is not None:
            s = fixed_drop_eval_sample(s, fd)
            if s is None:  # kept family absent: skipped, as anvs.evaluate --drop skips it
                continue
        probs, _ = predict_case(model, s, cfg, device)
        for part, key in (("ref", "ref"), ("aux", "aux")):
            if probs.get(key) is None or s.get(part) is None or s[part].get("mask") is None:
                continue
            gt = s[part]["mask"][0].numpy() > 0
            pr = probs[key] > 0.5
            sp = s[part]["spacing"].tolist()
            sp_zyx = (sp[2], sp[1], sp[0])
            sfx = "" if part == "ref" else "_aux"
            acc.setdefault("dice" + sfx, []).append(M.dice(pr, gt))
            acc.setdefault("hd95" + sfx, []).append(M.hd95(pr, gt, sp_zyx))
        if first is None and probs.get("ref") is not None:
            m = s["ref"].get("mask")
            first = (s["ref"]["image"][0].numpy(), None if m is None else m[0].numpy(), probs["ref"] > 0.5,
                     s["case_id"], s["ref"]["spacing"].tolist())
        if xinput is not None:
            rec = xinput_case(model, s, probs, cfg, device)
            if rec is not None:
                xinput.append(rec)
    model.train()
    res = {k: float(np.mean(v)) for k, v in acc.items() if v}
    if "dice" in res:
        res["dice_mean"] = float(np.mean([res["dice"]] + ([res["dice_aux"]] if "dice_aux" in res else [])))
    return res, first


def xinput_case(model: torch.nn.Module, s: Dict[str, Any], probs: Dict[str, Any], cfg: Dict[str, Any],
                device: torch.device) -> Optional[Dict[str, Any]]:
    """Validation-time cross-input record of one case (log-only). Runs the single-input
    passes exactly as ``anvs.evaluate`` requests them (``meta['drop']`` = 'ref' | 'aux' on a shallow copy, read by
    TandemNet.forward) and returns the binarised ref-head volumes (mL; ``probs['ref'] > 0.5`` x the ref voxel volume) of
    the dual (``probs``, already computed), T1-only and T2-only states, their Dice vs the ref GT and the GT volume.
    The families come from the sequence names (for a T1-family ref, drop='ref' = T2-only). None for a case
    without both sequences or with two series of the same family."""
    from . import metrics as M
    from .distill import has_both
    from .models.tandem.tandem import seq_family

    if not has_both(s) or probs.get("ref") is None:
        return None
    fam_ref = seq_family(s["ref"].get("seq"), "ref")
    fam_aux = seq_family(s["aux"].get("seq"), "aux")
    if fam_ref == fam_aux:
        return None
    vv = float(np.prod(np.asarray(s["ref"]["spacing"].tolist(), dtype=np.float64)[:3])) / 1000.0
    m = s["ref"].get("mask")
    gt = None if m is None else m[0].numpy() > 0
    rec: Dict[str, Any] = {"case_id": s.get("case_id"), "fam_ref": fam_ref,
                           "v_dual": float((probs["ref"] > 0.5).sum()) * vv,
                           "v_gt": None if gt is None else float(gt.sum()) * vv}
    for mode in ("ref", "aux"):
        fam = fam_aux if mode == "ref" else fam_ref  # the family that remains after dropping `mode`
        s2 = dict(s)
        s2["meta"] = dict(s.get("meta") or {}, drop=mode)
        pm, _ = predict_case(model, s2, cfg, device)
        pr = pm["ref"] > 0.5
        rec[f"v_{fam}only"] = float(pr.sum()) * vv
        if gt is not None:
            rec[f"dice_{fam}only"] = float(M.dice(pr, gt))
    return rec


def xinput_summary(recs: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Cross-input metrics of :func:`xinput_case` records (definitions of scripts/screening_xinput.py): per-mode mean
    Dice (``dice_t2only`` / ``dice_t1only``); on GT-non-empty cases where both volumes are > 0: ``med_log_t2_t1`` =
    median log(V_T2only / V_T1only), ``rate_gt20`` = mean(|V_T2only / V_T1only - 1| > 0.2), ``med_log_t2only_dual`` /
    ``med_log_t1only_dual`` = median log(V_mode / V_dual) (each on its own eligible pair); ``rate_gt20_fail_incl`` over
    all GT-non-empty cases (an empty prediction in either member counts as a discrepancy); ``n`` / ``n_pos`` /
    ``n_ratio`` case counts."""
    res: Dict[str, float] = {"n": float(len(recs))}
    for fam in ("t2", "t1"):
        d = [r[f"dice_{fam}only"] for r in recs if r.get(f"dice_{fam}only") is not None]
        if d:
            res[f"dice_{fam}only"] = float(np.mean(d))
    pos = [r for r in recs if r.get("v_gt") is not None and r["v_gt"] > 0]
    res["n_pos"] = float(len(pos))
    ok = [r for r in pos if r["v_t2only"] > 0 and r["v_t1only"] > 0]
    res["n_ratio"] = float(len(ok))
    if ok:
        a = np.array([r["v_t2only"] for r in ok], float)
        b = np.array([r["v_t1only"] for r in ok], float)
        res["med_log_t2_t1"] = float(np.median(np.log(a / b)))
        res["rate_gt20"] = float((np.abs(a / b - 1.0) > 0.2).mean())
    if pos:
        res["rate_gt20_fail_incl"] = float((sum(1 for r in ok if abs(r["v_t2only"] / r["v_t1only"] - 1.0) > 0.2)
                                            + len(pos) - len(ok)) / len(pos))
    for fam in ("t2", "t1"):
        okd = [r for r in pos if r[f"v_{fam}only"] > 0 and r["v_dual"] > 0]
        if okd:
            res[f"med_log_{fam}only_dual"] = float(np.median([np.log(r[f"v_{fam}only"] / r["v_dual"]) for r in okd]))
    return res


def _xd_student_step(model: torch.nn.Module, lb: List[Dict[str, Any]], targets: Dict[str, Any], xd: Dict[str, Any],
                     rng: np.random.Generator, cfg: Dict[str, Any], device: torch.device, dtype: torch.dtype,
                     amp: bool, scaler: Any, parts: Dict[str, Any], rl: RunLogger, step: int, L: Any, XD: Any,
                     latent_targets: Optional[Dict[int, List[torch.Tensor]]] = None,
                     predictor: Optional[torch.nn.Module] = None, *, teacher_seg: Optional[float] = None,
                     acq_variants: Optional[List[Optional[Dict[str, Any]]]] = None,
                     teacher_seg_acq: Optional[float] = None) -> float:
    """Cross-input distillation student pass (``train.xinput_distill``): with probability ``xd['p']`` run the model
    with ``drop`` = a mode drawn uniformly from ``xd['modes']`` on the samples that have both sequences and
    back-propagate ``compute(out_s) + weight * D(out_s, teacher)`` (gradients accumulate on the teacher's). Updates
    ``parts`` (xd_applied, xd_mode, xd_loss, xd_seg) and returns the float student loss (0.0 when not applied).

    Latent term (``xd['latent']`` set): the student pass also returns the fused level features and
    ``latent.weight * L_lat(predictor(s_l), latent_targets[l])`` is added (:func:`anvs.distill.latent_loss`; parts
    ``xd_latent`` and ``xd_latent_l<l>``). ``latent_targets`` are :func:`anvs.distill.teacher_latents` of the teacher.

    Volume and hinge terms (both off by default, then no extra op runs): ``xd['vol_weight'] > 0`` adds
    ``vol_weight * L_vol`` (:func:`anvs.distill.soft_volume_loss`; parts ``xd_vol`` and ``xd_vol_<mode>``);
    ``xd['hinge_weight'] > 0`` with ``teacher_seg`` (the teacher's seg_ref-only loss on the has-both samples, computed
    by the loop from the dual logits before its backward) compares it with the student's seg_ref-only loss and, when the
    dual is worse, re-runs the dual pass (``drop='none'``: no RNG draw) on the labelled has-both samples and
    back-propagates ``hinge_weight * relu(L_seg(dual) - sg(L_seg(student)))`` (parts ``xd_hinge``, ``xd_hinge_on``).
    The teacher graph is already freed, so the peak memory is that of one dual pass.

    Acquisition student (``xd['acq_p']`` > 0; :mod:`anvs.acq_student`): after the ``p`` draw, a second draw makes the pass an
    acquisition student with probability ``acq_p`` (:func:`anvs.acq_student.acq_student_step` on ``acq_variants``, the
    per-sample variants built by the loader, with ``teacher_seg_acq`` = the teacher's seg_ref-only loss on the samples
    that have a variant); otherwise the subset student below, unchanged. Without ``acq_p`` no extra draw is made."""
    lat = xd.get("latent")
    if lat is not None and (latent_targets is None or predictor is None):
        raise ValueError("xinput_distill.latent needs latent_targets and predictor")
    vol_w = float(xd.get("vol_weight", 0.0))
    hinge_w = float(xd.get("hinge_weight", 0.0))
    hinge_m = float(xd.get("hinge_margin", 0.0))
    parts.update(xd_applied=0.0, xd_mode=0.0)
    if hinge_w > 0:
        parts.update(xd_hinge=0.0, xd_hinge_on=0.0)
    acq_p = float(xd.get("acq_p", 0.0))
    if acq_p > 0.0:
        parts["xd_acq_applied"] = 0.0
    if xd["p"] <= 0.0 or rng.random() >= xd["p"]:
        return 0.0
    if acq_p > 0.0 and rng.random() < acq_p:  # acquisition student
        from . import acq_student as AQ
        return AQ.acq_student_step(model, lb, targets, xd, cfg, device, dtype, amp, scaler, parts, rl, step, L,
                                   variants=acq_variants, latent_targets=latent_targets, predictor=predictor,
                                   teacher_seg=teacher_seg_acq, rng=rng)
    if xd.get("cpld") is not None:  # lattice-distillation student options (anvs.cpld): same draws from here on
        from . import cpld as CP
        return CP.cpld_student_step(model, lb, targets, xd, rng, cfg, device, dtype, amp, scaler, parts, rl, step, L, XD,
                                    latent_targets=latent_targets, predictor=predictor, teacher_seg=teacher_seg)
    mode = xd["modes"][int(rng.integers(len(xd["modes"])))]
    idx = [i for i, s in enumerate(lb) if XD.has_both(s)]
    if not idx:
        return 0.0
    sub = [lb[i] for i in idx]
    drop_arg: Any = mode
    if mode == "subset":  # K-family student: a uniform non-empty proper subset withheld
        drop_arg = [XD.draw_withheld(s, rng) for s in sub]
    lat_l: Optional[torch.Tensor] = None
    lat_parts: Dict[int, torch.Tensor] = {}
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=amp):
        out_s, _ = model_forward(model, sub, cfg, train=True, drop=drop_arg,
                                 return_latent=lat["levels"] if lat is not None else None)
        seg, _ = L.compute(out_s, sub, cfg)
        d = XD.distill_loss(out_s, XD.select(targets, idx))
        loss_s = seg if d is None else seg + xd["weight"] * d
        if lat is not None:
            lat_sel = XD.select_latents(latent_targets, idx)
            lat_diag: Dict[str, float] = {}
            fg_m = XD.latent_fg_masks(XD.select(targets, idx), lat_sel)  # diagnostic only
            lat_l, lat_parts = XD.latent_loss(out_s, lat_sel, predictor, lat["loss"], fg_masks=fg_m, diag=lat_diag)
            loss_s = loss_s + lat["weight"] * lat_l
    vol_l: Optional[torch.Tensor] = None
    if vol_w > 0:  # log soft-volume consistency (float32 inside)
        vol_l, _ = XD.soft_volume_loss(out_s, XD.select(targets, idx), sub, eps_ml=float(XD.xd_opt(xd, "vol_eps_ml")),
                                    dilate_zyx=XD.xd_opt(xd, "vol_roi_dilate"), thr=float(XD.xd_opt(xd, "vol_roi_thr")))
        if vol_l is not None:
            loss_s = loss_s + vol_w * vol_l
    if not torch.isfinite(loss_s):
        rl.log(f"non-finite student loss at step {step} (mode {mode}); student pass skipped")
        return 0.0
    ls_t: Optional[torch.Tensor] = None
    if hinge_w > 0 and teacher_seg is not None:
        with torch.no_grad():
            ls_t = XD.ref_seg_loss(out_s, sub, cfg)
    scaler.scale(loss_s).backward()
    parts.update(xd_applied=1.0, xd_mode=XD.MODE_CODE_K[mode], xd_seg=float(seg.detach()),
                 xd_loss=float(d.detach()) if d is not None else 0.0)
    if lat_l is not None:
        parts["xd_latent"] = float(lat_l.detach())
        for lv, v in lat_parts.items():
            parts[f"xd_latent_l{lv}"] = float(v.detach())
        for k, v in lat_diag.items():
            parts[f"xd_latent_{k}"] = float(v)
    total_s = float(loss_s.detach())
    if vol_l is not None:
        parts["xd_vol"] = float(vol_l.detach())
        parts[f"xd_vol_{mode}"] = float(vol_l.detach())
    if ls_t is not None and teacher_seg is not None and float(teacher_seg) > float(ls_t) + hinge_m:
        del out_s, loss_s  # student graph already freed by its backward
        lab = [s for s in sub if (s.get("ref") or {}).get("mask") is not None]
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=amp):
            out_d, _ = model_forward(model, lab, cfg, train=True, drop="none")
        ld = XD.ref_seg_loss(out_d, lab, cfg)
        if ld is not None and torch.isfinite(ld):
            lh = XD.fusion_hinge(ld, ls_t, hinge_m)
            parts.update(xd_hinge_on=1.0, xd_hinge=float(lh.detach()))
            if float(lh.detach()) > 0:
                scaler.scale(hinge_w * lh).backward()
                total_s += hinge_w * float(lh.detach())
    return total_s


# ============================================================================ cross-input distillation for tensor-batch models
#: default weights of ``train.cxd`` (the same values as the list-batch ``train.xinput_distill`` recipe);
#: ``vol_roi_thr`` is the anvs.distill default.
CXD_DEFAULTS: Dict[str, Any] = {"p": 0.75, "weight": 0.5, "modes": ["ref", "aux"], "loss": "bce_dice",
                                "vol_weight": 0.5, "vol_eps_ml": 0.1, "vol_roi_dilate": [1, 3, 3], "vol_roi_thr": 0.05,
                                "hinge_weight": 0.5, "hinge_margin": 0.05}
#: student mode -> the zeroed channel of the dual_resampled tensor (ch0 = T1-family slot, ch1 = T2-family slot)
CXD_CHANNEL: Dict[str, int] = {"ref": 0, "aux": 1}


def cxd_config(tcfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Validated ``train.cxd`` with the :data:`CXD_DEFAULTS` filled, or ``None`` when absent/null/false.
    ``train.cxd: true`` or ``{}`` = the defaults. Validation reuses :func:`anvs.distill.xd_config` (same keys and
    ranges as ``train.xinput_distill``; ``latent`` is not supported for tensor models)."""
    from . import distill as XD

    raw = (tcfg or {}).get("cxd")
    if raw is None or raw is False:
        return None
    if raw is True:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"train.cxd must be a mapping, true or null, got {raw!r}")
    if "latent" in raw:
        raise ValueError("train.cxd does not support 'latent' (tensor-batch models expose no fused level features)")
    unknown = sorted(set(raw) - set(CXD_DEFAULTS))
    if unknown:
        raise ValueError(f"unknown train.cxd keys {unknown}; known: {sorted(CXD_DEFAULTS)}")
    c = XD.xd_config({"xinput_distill": dict(CXD_DEFAULTS, **raw)})
    assert c is not None
    if any(m not in CXD_CHANNEL for m in c["modes"]):  # 'subset' is the K-family list-batch student
        raise ValueError(f"train.cxd.modes must be a subset of {sorted(CXD_CHANNEL)}, got {c['modes']}")
    return c


def _cxd_both(x: torch.Tensor) -> List[int]:
    """Indices of the samples of ``x[B,2,Z,H,W]`` whose two channels are both non-zero somewhere (single-sequence
    sessions carry an all-zero channel and get no student pass, like the has-both rule of the list-batch recipe)."""
    if x.ndim != 5 or x.shape[1] != 2:
        return []
    with torch.no_grad():
        nz = (x != 0).flatten(2).any(-1)  # [B, 2]
    return [i for i in range(x.shape[0]) if bool(nz[i, 0]) and bool(nz[i, 1])]


def _cxd_seg_loss(out: Dict[str, Any], lb: Sequence[Dict[str, Any]], cfg: Dict[str, Any], idx: Sequence[int],
                  L: Any) -> Optional[torch.Tensor]:
    """The configured supervised loss (``anvs.losses.compute``, e.g. dice_ce on ``ref_logits``) on the samples ``idx``
    of a tensor-model output; ``None`` when none of them carries a ref mask (the hinge's L_seg)."""
    sub = [lb[i] for i in idx]
    if not any((s.get("ref") or {}).get("mask") is not None for s in sub):
        return None
    sel = torch.as_tensor(list(idx), device=out["ref_logits"].device, dtype=torch.long)
    o = {k: (v.index_select(0, sel) if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == len(lb) else None)
         for k, v in out.items() if k in ("ref_logits", "aux_logits")}
    o.setdefault("aux_logits", None)
    loss, _ = L.compute(o, sub, cfg)
    return loss


def cxd_student_losses(model: torch.nn.Module, x: torch.Tensor, lb: Sequence[Dict[str, Any]],
                       targets: Dict[str, Any], idx: Sequence[int], mode: str, cxd: Dict[str, Any],
                       cfg: Dict[str, Any], L: Any, XD: Any, out_s: Optional[Dict[str, Any]] = None
                       ) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Student loss of one CXD step (no backward): the samples ``idx`` of the (cropped, padded) teacher input ``x`` with
    channel :data:`CXD_CHANNEL` [mode] zeroed run through ``model`` (``out_s`` may be passed instead, for tests), and
    ``loss_s = L_sup(out_s) + weight * D(out_s, sg(teacher)) + vol_weight * L_vol``. ``targets`` are
    :func:`anvs.distill.teacher_targets` of the teacher output (detached sigmoid, all samples). Returns
    ``(loss_s, info)`` with ``info`` = {seg, d, vol (tensors or None), out_s, sub}."""
    sub = [lb[i] for i in idx]
    if out_s is None:
        c = CXD_CHANNEL[mode]
        sel = torch.as_tensor(list(idx), device=x.device, dtype=torch.long)
        x_s = x.index_select(0, sel).clone()
        x_s[:, c].zero_()
        out_s = model(x_s)
        validate_output(out_s)
    tsel = XD.select(targets, list(idx))
    seg, _ = L.compute(out_s, sub, cfg)
    d = XD.distill_loss(out_s, tsel)
    loss_s = seg if d is None else seg + cxd["weight"] * d
    vol_l: Optional[torch.Tensor] = None
    if float(cxd.get("vol_weight", 0.0)) > 0:
        vol_l, _ = XD.soft_volume_loss(out_s, tsel, sub, eps_ml=float(XD.xd_opt(cxd, "vol_eps_ml")),
                                       dilate_zyx=XD.xd_opt(cxd, "vol_roi_dilate"),
                                       thr=float(XD.xd_opt(cxd, "vol_roi_thr")))
        if vol_l is not None:
            loss_s = loss_s + float(cxd["vol_weight"]) * vol_l
    return loss_s, {"seg": seg, "d": d, "vol": vol_l, "out_s": out_s, "sub": sub}


def _cxd_student_step(model: torch.nn.Module, x: torch.Tensor, lb: List[Dict[str, Any]], targets: Dict[str, Any],
                      both: Sequence[int], cxd: Dict[str, Any], rng: np.random.Generator, cfg: Dict[str, Any],
                      device: torch.device, dtype: torch.dtype, amp: bool, scaler: Any, parts: Dict[str, Any],
                      rl: Any, step: int, L: Any, XD: Any, *, teacher_seg: Optional[float] = None) -> float:
    """``train.cxd`` student pass for tensor-batch models (the analogue of :func:`_xd_student_step`): with probability
    ``cxd['p']`` (one draw of ``rng`` per step, then one draw for the mode) back-propagate :func:`cxd_student_losses`
    on the has-both samples ``both``; when ``hinge_weight > 0`` and the teacher's L_seg on the labelled has-both
    samples (``teacher_seg``, computed by the loop before the teacher backward) exceeds the student's by more than
    ``hinge_margin``, re-run the dual pass on those samples and back-propagate
    ``hinge_weight * relu(L_seg(dual) - sg(L_seg(student)) - margin)``. Updates ``parts`` with the same keys as the
    list-batch recipe (xd_applied, xd_mode, xd_seg, xd_loss, xd_vol, xd_vol_<mode>, xd_hinge, xd_hinge_on) and
    returns the float student (+ hinge) loss (0.0 when not applied)."""
    hinge_w = float(cxd.get("hinge_weight", 0.0))
    hinge_m = float(cxd.get("hinge_margin", 0.0))
    parts.update(xd_applied=0.0, xd_mode=0.0)
    if hinge_w > 0:
        parts.update(xd_hinge=0.0, xd_hinge_on=0.0)
    if cxd["p"] <= 0.0 or rng.random() >= cxd["p"]:
        return 0.0
    mode = cxd["modes"][int(rng.integers(len(cxd["modes"])))]
    idx = list(both)
    if not idx:
        return 0.0
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=amp):
        loss_s, info = cxd_student_losses(model, x, lb, targets, idx, mode, cxd, cfg, L, XD)
    if not torch.isfinite(loss_s):
        rl.log(f"non-finite CXD student loss at step {step} (mode {mode}); student pass skipped")
        return 0.0
    lab = [i for i in idx if (lb[i].get("ref") or {}).get("mask") is not None]
    ls_t: Optional[torch.Tensor] = None
    if hinge_w > 0 and teacher_seg is not None and lab:
        with torch.no_grad():
            pos = [idx.index(i) for i in lab]
            ls_t = _cxd_seg_loss(info["out_s"], info["sub"], cfg, pos, L)
    scaler.scale(loss_s).backward()
    d, vol_l = info["d"], info["vol"]
    parts.update(xd_applied=1.0, xd_mode=XD.MODE_CODE[mode], xd_seg=float(info["seg"].detach()),
                 xd_loss=float(d.detach()) if d is not None else 0.0)
    total_s = float(loss_s.detach())
    if vol_l is not None:
        parts["xd_vol"] = float(vol_l.detach())
        parts[f"xd_vol_{mode}"] = float(vol_l.detach())
    del info, loss_s  # student graph already freed by its backward
    if ls_t is not None and teacher_seg is not None and float(teacher_seg) > float(ls_t) + hinge_m:
        sel = torch.as_tensor(lab, device=x.device, dtype=torch.long)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=amp):
            out_d = model(x.index_select(0, sel))
        validate_output(out_d)
        ld = _cxd_seg_loss(out_d, [lb[i] for i in lab], cfg, list(range(len(lab))), L)
        if ld is not None and torch.isfinite(ld):
            lh = XD.fusion_hinge(ld, ls_t, hinge_m)
            parts.update(xd_hinge_on=1.0, xd_hinge=float(lh.detach()))
            if float(lh.detach()) > 0:
                scaler.scale(hinge_w * lh).backward()
                total_s += hinge_w * float(lh.detach())
    return total_s


def train(cfg: Dict[str, Any], run_dir: Path, resume: bool = False, smoke: bool = False) -> int:
    """Train according to ``cfg`` into ``run_dir``; returns a process exit code."""
    if (cfg.get("train") or {}).get("task") == "mim":  # self-supervised pretraining
        from .ssl.pretrain import run as _ssl_run
        return _ssl_run(cfg, run_dir, resume=resume, smoke=smoke)
    if (cfg.get("train") or {}).get("task") == "evidence_heads":  # auxiliary heads on a frozen backbone
        from .train_heads import run as _heads_run
        return _heads_run(cfg, run_dir, resume=resume, smoke=smoke)
    from . import distill as XD
    from . import losses as L
    from .models import build_model

    tcfg, dcfg = cfg["train"], cfg["data"]
    if smoke:
        tcfg.update(epochs=2, iters_per_epoch=4, val_max_cases=4)
        dcfg["num_workers"] = min(int(dcfg.get("num_workers", 2)), 2)
    total_epochs = int(tcfg.get("epochs", 150))
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_")}, fh, sort_keys=False,
                       allow_unicode=True)
    gpu = physical_gpu(cfg)
    rl = RunLogger(str(run_dir), exp_id=cfg["exp_id"], name=cfg.get("name", cfg["exp_id"]),
                   config={k: v for k, v in cfg.items() if not k.startswith("_")}, total_epochs=total_epochs, gpu=gpu)
    signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        torch.set_num_threads(int(tcfg.get("cpu_threads", 4)))
        seed = int(tcfg.get("seed", 2026))
        seed_everything(seed)
        if tcfg.get("deterministic", False):
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        else:
            torch.backends.cudnn.benchmark = bool(tcfg.get("cudnn_benchmark", False))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        import_extra(cfg)
        rl.log(f"exp {cfg['exp_id']} run_dir={run_dir} device={device} gpu={gpu} smoke={smoke} resume={resume}")
        ds_tr = build_dataset(cfg, dcfg.get("train_split", "train"), train=True, smoke=smoke, log=rl.log)
        ds_va = build_dataset(cfg, dcfg.get("val_split", "val"), train=False, smoke=smoke, log=rl.log)
        fd = fixed_drop_check(cfg)  # data.fixed_drop single-input specialists; None = unchanged
        if fd is not None:
            fd_info = fixed_drop_filter(ds_tr, fd, log=rl.log)
            fd_val = fixed_drop_filter(ds_va, fd, log=rl.log, apply=False, name="val")
            rl.status(fixed_drop=dict(fd_info, val_cases_with_kept_family=fd_val.get("n_after"),
                                      val_cases=fd_val.get("n_before")))
            ds_tr = FixedDropTrainView(ds_tr, fd)
        if smoke:
            ds_tr = torch.utils.data.Subset(ds_tr, list(range(min(8, len(ds_tr)))))
        rl.log(f"datasets: train={len(ds_tr)} val={len(ds_va)} ({type(ds_tr).__name__})")
        acq_on = False  # acquisition student (train.xinput_distill.acq_p > 0); False = unchanged engine
        if (tcfg.get("xinput_distill") or {}).get("acq_p"):
            from . import acq_student as AQ
            acq_on = AQ.acq_enabled(XD.xd_config(tcfg))
            if acq_on:
                ds_tr = AQ.AcqVariantView(ds_tr, XD.xd_config(tcfg))
        model = build_model(cfg["model"]).to(device)
        fixed_drop_check(cfg, model)  # raises for a list-batch model with data.fixed_drop
        init_names = None  # train.init_from (absent = unchanged); on --resume only the names are computed
        if tcfg.get("init_from"):
            from .ssl.init_from import apply_init_from
            init_info, init_names = apply_init_from(model, tcfg["init_from"], log=rl.log,
                                                    load_weights=not (resume and (run_dir / "ckpt_last.pt").exists()))
            rl.status(init_from=init_info)
        if getattr(model, "expects_tensor", False) and tcfg.get("inplane_patch"):
            raise ValueError("train.inplane_patch is for list-batch models (dataset-side crop); tensor models use "
                             "data.patch (engine crop + sliding-window inference)")
        n_par = sum(p.numel() for p in model.parameters())
        rl.log(f"model {cfg['model'].get('name')} params={n_par / 1e6:.2f}M expects_tensor="
               f"{bool(getattr(model, 'expects_tensor', False))}")
        bs = int(dcfg.get("batch_size", 2))
        ipe = int(tcfg.get("iters_per_epoch") or max(len(ds_tr) // bs, 1))
        nw = min(int(dcfg.get("num_workers", 6)), 8 if not kfam_enabled(dcfg) else 32)  # K: loader-bound stacks
        sampler = EpochSampler(len(ds_tr), ipe * bs, seed)
        loader = torch.utils.data.DataLoader(ds_tr, batch_size=bs, sampler=sampler, num_workers=nw,
                                             collate_fn=list_collate, drop_last=True, worker_init_fn=_worker_init,
                                             persistent_workers=nw > 0, pin_memory=False,
                                             prefetch_factor=2 if nw > 0 else None)
        xd = XD.xd_config(tcfg)
        cxd = cxd_config(tcfg)  # tensor models; None = unchanged
        lat = xd.get("latent") if xd is not None else None
        lat_pred: Optional[torch.nn.Module] = None
        if lat is not None:  # latent predictors: forked-RNG init, so the global RNG stream is unchanged
            lat_pred = XD.build_latent_predictor(model, lat, seed=seed + 4241).to(device).train()
            rl.log(f"latent predictors h_l: levels {lat['levels']} channels {model.latent_channels(lat['levels'])} "
                   f"params={sum(p.numel() for p in lat_pred.parameters()) / 1e6:.3f}M")
        opt = build_optimizer(model, tcfg, log=rl.log,
                              extra_params=list(lat_pred.parameters()) if lat_pred is not None else None)
        init_split = init_names is not None and tcfg.get("init_lr_mult") is not None
        if init_split:  # the initialised parameters get their own group (LR x init_lr_mult for init_lr_epochs)
            from .ssl.init_from import init_group_regex
            if tcfg.get("param_groups"):
                raise ValueError("train.init_lr_mult cannot be combined with train.param_groups")
            opt = build_optimizer(model, dict(tcfg, param_groups=[{"match": init_group_regex(init_names), "name": "init_from",
                                                                   "lr": float(tcfg.get("lr", 3e-4))}]), log=None,
                                  extra_params=list(lat_pred.parameters()) if lat_pred is not None else None)
            rl.log(f"init_lr_mult {tcfg['init_lr_mult']} for {tcfg.get('init_lr_epochs', 5)} epochs: groups "
                   + ", ".join(f"{g.get('name')}={sum(p.numel() for p in g['params']) / 1e6:.3f}M"
                               for g in opt.param_groups))
        # models with separate_clip_params get those parameters clipped on their own, apart from the backbone's;
        # models without separate_clip_params: sep_clip = [] and clip_params is every parameter
        sep_clip = list(model.separate_clip_params()) if hasattr(model, "separate_clip_params") else []
        sep_ids = {id(q) for q in sep_clip}
        clip_params = [q for q in model.parameters() if id(q) not in sep_ids] + (
            list(lat_pred.parameters()) if lat_pred is not None else [])
        multi_lr = bool(tcfg.get("param_groups"))
        if init_split:
            multi_lr = True
        total_steps = total_epochs * ipe
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(
            total_steps, int(float(tcfg.get("warmup_epochs", 0)) * ipe), str(tcfg.get("schedule", "cosine")),
            float(tcfg.get("min_lr_ratio", 0.01))))
        if init_split:  # per-group lambdas (LambdaLR applies one lambda per group)
            from .ssl.init_from import init_lr_lambdas
            f0 = lr_lambda_factory(total_steps, int(float(tcfg.get("warmup_epochs", 0)) * ipe),
                                   str(tcfg.get("schedule", "cosine")), float(tcfg.get("min_lr_ratio", 0.01)))
            n_init = int(float(tcfg.get("init_lr_epochs", 5)) * ipe)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, [
                init_lr_lambdas(f0, float(tcfg["init_lr_mult"]), n_init) if g.get("name") == "init_from" else f0
                for g in opt.param_groups])
        amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
        dtype = _amp_dtype(cfg)
        scaler = torch.amp.GradScaler("cuda", enabled=amp and dtype == torch.float16)
        monitor = str(tcfg.get("monitor", "val_dice"))
        mode_max = not any(t in monitor for t in ("loss", "hd", "assd", "err"))
        patience = int(tcfg.get("early_stop_patience") or 0)  # in EPOCHS (counted at validation epochs)
        val_every = max(int(tcfg.get("val_every") or 1), 1)
        val_max = tcfg.get("val_max_cases")
        val_ids = val_subset(len(ds_va), val_max)
        rl.log(f"validation: every {val_every} epoch(s) on {len(val_ids)}/{len(ds_va)} cases"
               f"{' (fixed evenly spread subset)' if len(val_ids) < len(ds_va) else ''}; early-stop patience "
               f"{patience} epochs on {monitor}")
        clip = float(tcfg.get("grad_clip", 1.0))
        if xd is not None:
            if getattr(model, "expects_tensor", False):
                raise ValueError("train.xinput_distill needs a list-batch model with a drop= argument")
            rl.log(f"cross-input self-distillation: {xd}")
            if acq_on:
                if not getattr(model, "supports_ref_native", False):
                    raise ValueError("train.xinput_distill.acq_p needs a model that reads a re-sliced reference on its "
                                     "own grid (supports_ref_native: tandem, tandem_k)")
                rl.log(f"acquisition student: P(student) {xd['p']} x P(acquisition | student) {xd['acq_p']}; "
                       f"variants built by the loader (AcqVariantView)")
        if kfam_enabled(dcfg):  # K-family engine constraints
            if tcfg.get("val_xinput"):
                raise ValueError("train.val_xinput is the two-family log; K-family validation logs every subset")
            if xd is not None and "subset" in xd["modes"] and not getattr(model, "supports_subset_drop", False):
                raise ValueError("train.xinput_distill mode 'subset' needs a K-family list-batch model (tandem_k)")
            if tcfg.get("val_case_ids"):  # fixed validation subset, recorded in the run directory
                from .evaluate_kfam import validation_indices
                vidx = validation_indices(ds_va, cfg, tcfg.get("val_max_cases"))
                vids = list(tcfg["val_case_ids"])[:len(vidx)]
                atomic_write_json(str(run_dir / "val_subset.json"),
                                  {"case_ids": vids, "indices": vidx, "n": len(vidx), "seed": tcfg.get("val_seed"),
                                   "source": tcfg.get("val_subset_source"), "val_split_cases": len(ds_va)})
                rl.status(val_subset={"n": len(vidx), "seed": tcfg.get("val_seed")})
                rl.log(f"K validation: fixed subset of {len(vidx)}/{len(ds_va)} val cases (train.val_case_ids, seed "
                       f"{tcfg.get('val_seed')}): {vids}")
        elif xd is not None and "subset" in xd["modes"]:
            raise ValueError("train.xinput_distill mode 'subset' is for K-family datasets (data.dataset)")
        if cxd is not None:
            if xd is not None:
                raise ValueError("train.cxd (tensor models) and train.xinput_distill (list-batch) are exclusive")
            if not getattr(model, "expects_tensor", False) or dcfg.get("mode") != "dual_resampled":
                raise ValueError("train.cxd needs a dual_resampled tensor-batch model (2 family channels)")
            if float(dcfg.get("seq_dropout_p") or 0.0) > 0.0:
                raise ValueError("train.cxd replaces data.seq_dropout_p (the teacher sees the full two-channel batch); "
                                 "set data.seq_dropout_p: 0")
            rl.log(f"cross-input self-distillation for tensor models (train.cxd): {cxd}; channel per mode "
                   f"{ {m: CXD_CHANNEL[m] for m in cxd['modes']} }")
        ld = None  # lattice distillation (tensor models, train.lattice_distill; anvs.cpld); None = unchanged loop
        if tcfg.get("lattice_distill") is not None:
            from . import cpld as CP
            ld = CP.lattice_config(tcfg)
            if ld is not None:
                CP.check_lattice(cfg, model, xd, cxd, ld)
                rl.log(f"lattice distillation (train.lattice_distill, anvs.cpld): {ld}")
        if xd is not None and xd.get("cpld") is not None:  # lattice-distillation student options (anvs.cpld)
            from . import cpld as CP
            CP.check_xd(cfg, xd)
            rl.log(f"lattice-distillation student options (anvs.cpld): {xd['cpld']}")
        start_epoch, step, best_val, bad_epochs, best = 1, 0, None, 0, {}
        last_val_epoch = 0
        ck_last = run_dir / "ckpt_last.pt"
        if resume and ck_last.exists():
            st = torch.load(ck_last, map_location="cpu", weights_only=False)
            model.load_state_dict(st["model"])
            if lat_pred is not None:
                if st.get("latent_predictor") is None:
                    raise ValueError(f"{ck_last} has no latent_predictor state (run started without "
                                     "train.xinput_distill.latent)")
                lat_pred.load_state_dict(st["latent_predictor"])
            opt.load_state_dict(st["optimizer"])
            sched.load_state_dict(st["scheduler"])
            if st.get("scaler"):
                scaler.load_state_dict(st["scaler"])
            _set_rng_state(st.get("rng") or {})
            gen_state = (st.get("rng") or {}).get("generators") or {}
            start_epoch, step = int(st["epoch"]) + 1, int(st["step"])
            best_val, bad_epochs, best = st.get("best_val"), int(st.get("bad_epochs", 0)), st.get("best") or {}
            last_val_epoch = int(st.get("last_val_epoch", st["epoch"]))
            rl.log(f"resumed from {ck_last} at epoch {st['epoch']} step {step} best={best}")
            if st.get("early_stopped") or int(st["epoch"]) >= total_epochs:
                rl.status(state="done", epoch=int(st["epoch"]), eta_s=0.0, best=best)
                rl.log("checkpoint marks the run as finished; nothing to do")
                return 0
        elif resume:
            rl.log("--resume given but no ckpt_last.pt; starting from scratch")
        if not (resume and ck_last.exists()):
            gen_state = {}
        rl.status(state="running", epoch=start_epoch - 1, best=best, eta_s=None, gpu=gpu)
        p_rng = np.random.default_rng(seed + start_epoch)
        xd_rng = np.random.default_rng(seed + 7919 + start_epoch)  # separate stream: p_rng / torch RNG untouched
        # checkpoints carry the two numpy generators' bit_generator state,
        # so a resumed run draws the same streams as an uninterrupted one; older checkpoints keep the re-seeding above.
        for g, key in ((p_rng, "p_rng"), (xd_rng, "xd_rng")):
            if gen_state.get(key) is not None:
                try:
                    g.bit_generator.state = gen_state[key]
                except Exception as e:  # pragma: no cover - generator type changed
                    rl.log(f"could not restore {key} state ({e!r}); using the epoch re-seed")
        model.train()
        ep_times: List[float] = []
        finished = False
        epoch = start_epoch - 1
        for epoch in range(start_epoch, total_epochs + 1):
            t0 = time.time()
            sampler.set_epoch(epoch)
            if fd is not None:
                FIXED_DROP_STATS.update(samples=0, redraws=0, kept_constant=0)
            run_loss: List[float] = []
            xd_flags: List[float] = []
            hinge_flags: List[float] = []
            acq_flags: List[float] = []
            ld_flags: List[float] = []
            for batch in loader:
                acq_var = [s.pop("_acq", None) for s in batch] if acq_on else None  # acquisition variants stay on the CPU
                batch = to_device(batch, device)
                if cxd is not None:  # keep the (cropped) teacher input for the student / hinge passes
                    with torch.autocast(device_type=device.type, dtype=dtype, enabled=amp):
                        x_in, lb = tensor_batch(batch, cfg, _divisor(model, cfg), True, p_rng)
                        out = model(x_in)
                        validate_output(out)
                        loss, parts = L.compute(out, lb, cfg)
                elif ld is not None:  # lattice distillation (anvs.cpld): student = this pass, teacher = full stack
                    with torch.autocast(device_type=device.type, dtype=dtype, enabled=amp):
                        x_in, lb, x_full, coarse = CP.kfam_tensor_batch_pair(batch, cfg, _divisor(model, cfg), p_rng)
                        out = model(x_in)
                        validate_output(out)
                        loss, parts = CP.lattice_loss(model, out, x_full, lb, coarse, ld, xd_rng, cfg, L, XD)
                    x_in = x_full = None
                    ld_flags.append(parts["ld_applied"])
                else:
                    with torch.autocast(device_type=device.type, dtype=dtype, enabled=amp):
                        out, lb = model_forward(model, batch, cfg, train=True, rng=p_rng,
                                                return_latent=lat["levels"] if lat is not None else None)
                        loss, parts = L.compute(out, lb, cfg)
                opt.zero_grad(set_to_none=True)
                if not torch.isfinite(loss):
                    rl.log(f"non-finite loss at step {step}; batch skipped ({parts})")
                    step += 1
                    sched.step()
                    continue
                t_seg: Optional[float] = None
                t_seg_acq: Optional[float] = None
                if xd is not None:
                    targets = XD.teacher_targets(out)
                    lat_t = XD.teacher_latents(out, lat["levels"]) if lat is not None else None
                    if float(xd.get("hinge_weight", 0.0)) > 0:  # hinge: teacher seg_ref-only value (no graph)
                        hb = [i for i, s in enumerate(lb) if XD.has_both(s)]
                        if hb:
                            with torch.no_grad():
                                ts = XD.ref_seg_loss(out, lb, cfg, idx=hb)
                            t_seg = None if ts is None else float(ts)
                        ai = [i for i, v in enumerate(acq_var) if v is not None] if acq_on else []
                        if ai:  # the same value on the samples that have an acquisition variant
                            with torch.no_grad():
                                ts = XD.ref_seg_loss(out, lb, cfg, idx=ai)
                            t_seg_acq = None if ts is None else float(ts)
                if cxd is not None:
                    targets = XD.teacher_targets(out)
                    both = _cxd_both(x_in)
                    if float(cxd.get("hinge_weight", 0.0)) > 0:  # teacher L_seg on the labelled has-both samples
                        hb = [i for i in both if (lb[i].get("ref") or {}).get("mask") is not None]
                        if hb:
                            with torch.no_grad():
                                ts = _cxd_seg_loss(out, lb, cfg, hb, L)
                            t_seg = None if ts is None else float(ts)
                scaler.scale(loss).backward()
                total = float(loss.detach())
                if xd is not None:
                    del out  # teacher graph already freed by backward
                    if acq_on:
                        total += _xd_student_step(model, lb, targets, xd, xd_rng, cfg, device, dtype, amp, scaler,
                                                  parts, rl, step, L, XD, latent_targets=lat_t, predictor=lat_pred,
                                                  teacher_seg=t_seg, acq_variants=acq_var, teacher_seg_acq=t_seg_acq)
                        acq_flags.append(parts.get("xd_acq_applied", 0.0))
                        acq_var = None
                    else:
                        total += _xd_student_step(model, lb, targets, xd, xd_rng, cfg, device, dtype, amp, scaler,
                                                  parts, rl, step, L, XD, latent_targets=lat_t, predictor=lat_pred,
                                                  teacher_seg=t_seg)
                    lat_t = None
                    xd_flags.append(parts["xd_applied"])
                    if "xd_hinge_on" in parts:
                        hinge_flags.append(parts["xd_hinge_on"])
                if cxd is not None:
                    del out  # teacher graph already freed by backward
                    total += _cxd_student_step(model, x_in, lb, targets, both, cxd, xd_rng, cfg, device, dtype, amp,
                                               scaler, parts, rl, step, L, XD, teacher_seg=t_seg)
                    x_in = None
                    xd_flags.append(parts["xd_applied"])
                    if "xd_hinge_on" in parts:
                        hinge_flags.append(parts["xd_hinge_on"])
                if clip > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(clip_params, clip)
                    if sep_clip:
                        torch.nn.utils.clip_grad_norm_(sep_clip, clip)
                scaler.step(opt)
                scaler.update()
                sched.step()
                step += 1
                run_loss.append(total)
                if step % int(tcfg.get("log_every", 10)) == 0 or smoke:
                    rl.scalar("loss", total, step, epoch, "train")
                    rl.scalar("lr", opt.param_groups[0]["lr"], step, epoch, "train")
                    if multi_lr:
                        for g in opt.param_groups:
                            rl.scalar(f"lr_{g.get('name', 'group')}", g["lr"], step, epoch, "train")
                    for k, v in parts.items():
                        if k != "loss":
                            rl.scalar(k, v, step, epoch, "train")
            tr_loss = float(np.mean(run_loss)) if run_loss else float("nan")
            rl.scalar("epoch_loss", tr_loss, step, epoch, "train")
            if fd is not None:  # specialist sampling diagnostics (redraws by FixedDropTrainView; kept_constant must stay 0)
                fs = dict(FIXED_DROP_STATS)
                rl.scalar("epoch_fixed_drop_redraws", float(fs["redraws"]), step, epoch, "train")
                if epoch == start_epoch or fs["redraws"] or fs["kept_constant"]:
                    rl.log(f"fixed_drop={fd} epoch {epoch}: {fs['samples']} training samples, {fs['redraws']} "
                           f"redraws, {fs['kept_constant']} with a constant kept channel")
            if xd_flags:
                rl.scalar("epoch_xd_applied", float(np.mean(xd_flags)), step, epoch, "train")
            if acq_flags:  # share of iterations with an acquisition-student pass
                rl.scalar("epoch_xd_acq_applied", float(np.mean(acq_flags)), step, epoch, "train")
            if ld_flags:  # lattice distillation: share of iterations with a teacher pass
                rl.scalar("epoch_ld_applied", float(np.mean(ld_flags)), step, epoch, "train")
            if hinge_flags:  # hinge activation rate per step and per student pass
                rl.scalar("epoch_xd_hinge_on", float(np.mean(hinge_flags)), step, epoch, "train")
                n_app = float(np.sum(xd_flags))
                if n_app > 0:
                    rl.scalar("epoch_xd_hinge_on_applied", float(np.sum(hinge_flags)) / n_app, step, epoch, "train")
            do_val = epoch % val_every == 0 or epoch == total_epochs
            val: Dict[str, float] = {}
            first = None
            improved = False
            if do_val:
                xin: Optional[List[Dict[str, Any]]] = [] if tcfg.get("val_xinput") else None
                val, first = validate_epoch(model, ds_va, cfg, device, val_max, xinput=xin)
                for k, v in val.items():
                    rl.scalar(k, v, step, epoch, "val")
                if xin is not None:  # log-only cross-input metrics (never in `val`: selection unchanged)
                    xres = xinput_summary(xin)
                    for k, v in xres.items():
                        rl.scalar(f"xin_{k}", v, step, epoch, "val")
                    rl.status(xinput=dict(xres, epoch=epoch))
                    rl.log(f"val_xinput epoch {epoch}: { {k: round(v, 4) for k, v in xres.items()} }")
                cur = val.get(monitor[4:] if monitor.startswith("val_") else monitor)
                improved = cur is not None and (best_val is None or (cur > best_val if mode_max else cur < best_val))
                if improved:
                    best_val, bad_epochs = cur, 0
                    best = {f"val_{k}": v for k, v in val.items()}
                    best["epoch"] = epoch
                else:
                    bad_epochs += epoch - last_val_epoch  # patience is in epochs, whatever val_every is
                last_val_epoch = epoch
            dt = time.time() - t0
            ep_times.append(dt)
            rl.scalar("epoch_time_s", dt, step, epoch, "train")
            stop = do_val and patience > 0 and bad_epochs >= patience
            finished = stop or epoch == total_epochs
            ckpt = {"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "step": step, "best_val": best_val, "best": best,
                    "bad_epochs": bad_epochs, "last_val_epoch": last_val_epoch, "rng": dict(_rng_state(), generators={"p_rng": p_rng.bit_generator.state,
                                                           "xd_rng": xd_rng.bit_generator.state}),
                    "config": cfg, "finished": finished, "early_stopped": stop,
                    "saved": now_iso()}
            if lat_pred is not None:
                ckpt["latent_predictor"] = lat_pred.state_dict()
            atomic_torch_save(ckpt, str(ck_last))
            if improved:
                atomic_torch_save(ckpt, str(run_dir / "ckpt_best.pt"))
            if first is not None and (epoch <= val_every or epoch % (5 * val_every) == 0 or finished):
                rl.sample_overlay(epoch, first[0], first[1], first[2], case_id=first[3], spacing=first[4])
            eta = float(np.mean(ep_times[-5:])) * (total_epochs - epoch)
            rl.status(state="running", epoch=epoch, eta_s=eta, best=best)
            vtxt = f"val={ {k: round(v, 4) for k, v in val.items()} }" if do_val else "val=skipped"
            rl.log(f"epoch {epoch}/{total_epochs} loss={tr_loss:.4f} {vtxt}"
                   f" {'*' if improved else ''} {dt:.1f}s lr={opt.param_groups[0]['lr']:.2e}")
            if stop:
                rl.log(f"early stopping: no improvement of {monitor} for {patience} epochs")
                break
        if not (run_dir / "ckpt_best.pt").exists() and ck_last.exists():  # e.g. no val labels: keep a usable best
            atomic_torch_save(torch.load(ck_last, map_location="cpu", weights_only=False), str(run_dir / "ckpt_best.pt"))
        rl.status(state="done", epoch=epoch, eta_s=0.0, best=best, early_stopped=bool(epoch < total_epochs))
        rl.log(f"training done. best={best}")
        return 0
    except (_Interrupted, KeyboardInterrupt) as e:
        rl.log(f"interrupted: {e!r}; resume with --resume")
        rl.status(state="failed", note="interrupted")
        return 143
    except Exception:
        rl.log("training failed:\n" + traceback.format_exc())
        rl.status(state="failed", note="exception")
        return 1
    finally:
        rl.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Train one experiment (anvs engine).")
    ap.add_argument("--config", required=True, help="configs/exp/<id>.yaml")
    ap.add_argument("--resume", action="store_true", help="continue from runs/<id>/ckpt_last.pt")
    ap.add_argument("--smoke", action="store_true", help="2 epochs x 4 iterations on 8 cases (run dir <id>_smoke)")
    ap.add_argument("--run-dir", default=None, help="override run directory (default runs/<exp_id>[_smoke])")
    ap.add_argument("--fake-data", action="store_true", help="force the FakeDataset")
    a = ap.parse_args(argv)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    cfg = load_config(a.config)
    if a.fake_data:
        cfg["data"]["fake"] = True
    rid = cfg.get("run_id") or cfg["exp_id"]
    if a.smoke and not str(cfg["exp_id"]).endswith("_smoke"):
        # smoke runs carry their own exp id/family so they are never mistaken for (or aggregated as) real runs
        cfg["exp_id"] = f"{cfg['exp_id']}_smoke"
        cfg["smoke_of"] = rid
    run_dir = Path(a.run_dir) if a.run_dir else PROJECT_ROOT / "runs" / (f"{rid}_smoke" if a.smoke else rid)
    return train(cfg, run_dir.resolve(), resume=a.resume, smoke=a.smoke)


if __name__ == "__main__":
    sys.exit(main())
