"""Throughput profiler of the self-supervised pretraining (not used by the training loop).

``python -m anvs.ssl.perf --config configs/exp/P7_ssl_mim_pretrain.yaml --iters 30 --samples 80 --out <json>``

1. Dataset CPU cost per sample (in the main process, 1 torch thread = what a dataloader worker gets), split by task
   ('a', 'b', 'b->a' fallback) and cohort, with per-stage timers wrapped around the ``VSDataset`` steps (load, aux_to_ref,
   z/patch crop, spatial warp, intensity, finalise incl. validate, SSL wrap).
2. ``--iters`` training iterations of the real loop (same model, optimizer, AMP, EMA, loader as
   :func:`anvs.ssl.pretrain.run`; nothing is saved) with CUDA-synchronised timers: data wait, H2D (+ mask draw),
   forward (+ loss), backward, step (unscale + clip + AdamW + schedule + EMA). The GPU is polled with ``nvidia-smi pmon``
   during the measurement to record the SM utilisation of other processes.
The memory cap comes from ``train.cuda_memory_fraction`` / env ``ANVS_CUDA_MEM_FRACTION``.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch


# ============================================================================ dataset
def _wrap_timer(obj: Any, name: str, acc: Dict[str, float], key: str) -> None:
    f = getattr(obj, name)

    def g(*a: Any, **k: Any) -> Any:
        t = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            acc[key] = acc.get(key, 0.0) + time.perf_counter() - t

    setattr(obj, name, g)


class _TimedTransform:
    """Proxy of a MONAI transform that times ``__call__`` (``set_random_state`` etc. pass through)."""

    def __init__(self, f: Any, acc: Dict[str, float], key: str) -> None:
        self._f, self._acc, self._key = f, acc, key

    def __getattr__(self, n: str) -> Any:
        return getattr(self._f, n)

    def __call__(self, *a: Any, **k: Any) -> Any:
        t = time.perf_counter()
        try:
            return self._f(*a, **k)
        finally:
            self._acc[self._key] = self._acc.get(self._key, 0.0) + time.perf_counter() - t


def profile_dataset(ds: Any, indices: List[int]) -> Dict[str, Any]:
    """Per-sample ``__getitem__`` cost of ``ds`` (an :class:`SSLSlabDataset`) on ``indices``."""
    from ..contracts import validate_sample  # noqa: F401  (imported for the module patch below)
    from ..data import datasets as dsm

    acc: Dict[str, float] = {}
    for sub in (ds._a, ds._b):
        for m, k in (("_load_seq", "load"), ("_aux_to_ref", "aux_to_ref"), ("_crop_z", "crop_z"),
                     ("_crop_patch", "crop_patch"), ("_finalise", "finalise")):
            _wrap_timer(sub, m, acc, k)
        sub._spatial = _TimedTransform(sub._spatial, acc, "spatial")
        sub._intensity = _TimedTransform(sub._intensity, acc, "intensity")
    orig_val = dsm.validate_sample
    _wrap_timer(dsm, "validate_sample", acc, "validate")
    rows = []
    try:
        for i in indices:
            acc.clear()
            t = time.perf_counter()
            it = ds[i]
            tot = time.perf_counter() - t
            s = it["sample"]
            rows.append({"i": int(i), "task": "b->a" if it["fallback"] else it["task"], "cohort": s["cohort"],
                         "total": tot, "ref_shape": list(s["ref"]["image"].shape[1:]),
                         "aux_shape": list(s["aux"]["image"].shape[1:]) if s["aux"] is not None else None,
                         **{k: v for k, v in acc.items()}})
    finally:
        dsm.validate_sample = orig_val
    return {"rows": rows, "summary": summarise_rows(rows)}


def summarise_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    keys = ("total", "load", "aux_to_ref", "crop_z", "crop_patch", "spatial", "intensity", "finalise", "validate")
    out: Dict[str, Any] = {}
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups["all"].append(r)
        groups[f"task={r['task']}"].append(r)
        groups[f"cohort={r['cohort']}"].append(r)
        groups[f"task={r['task']}|cohort={r['cohort']}"].append(r)
    for g, rs in sorted(groups.items()):
        out[g] = {"n": len(rs), **{f"mean_{k}": float(np.mean([r.get(k, 0.0) for r in rs])) for k in keys},
                  "median_total": float(np.median([r["total"] for r in rs]))}
    return out


# ============================================================================ GPU tenants
class SmiPoller:
    """Polls ``nvidia-smi pmon`` (per-process SM %) and the card's memory every ``dt`` s in a thread."""

    def __init__(self, gpu: int, dt: float = 1.0) -> None:
        self.gpu, self.dt, self.samples, self._stop = int(gpu), float(dt), [], threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                o = subprocess.run(["nvidia-smi", "pmon", "-i", str(self.gpu), "-c", "1", "-s", "um"],
                                   capture_output=True, text=True, timeout=10).stdout
                q = subprocess.run(["nvidia-smi", "-i", str(self.gpu), "--query-gpu=utilization.gpu,memory.used",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
                procs = {}
                for line in o.splitlines():
                    if line.startswith("#") or not line.strip():
                        continue
                    f = line.split()
                    try:
                        procs[int(f[1])] = {"sm": None if f[3] == "-" else float(f[3]),
                                            "fb_mb": None if f[-2] == "-" else float(f[-2])}
                    except (ValueError, IndexError):
                        continue
                u, m = (float(v) for v in q.strip().split(","))
                self.samples.append({"t": time.time(), "util": u, "mem_mb": m, "procs": procs})
            except Exception:
                pass
            self._stop.wait(self.dt)

    def start(self) -> "SmiPoller":
        self._t.start()
        return self

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        self._t.join(timeout=15)
        me = os.getpid()
        own, other, util, mem = [], [], [], []
        pids = set()
        for s in self.samples:
            util.append(s["util"])
            mem.append(s["mem_mb"])
            own.append(sum((p["sm"] or 0.0) for pid, p in s["procs"].items() if pid == me))
            other.append(sum((p["sm"] or 0.0) for pid, p in s["procs"].items() if pid != me))
            pids |= {pid for pid in s["procs"] if pid != me}
        f = (lambda v: float(np.mean(v)) if v else None)
        return {"n_samples": len(self.samples), "card_util_mean": f(util), "card_mem_mb_max": max(mem) if mem else None,
                "own_sm_mean": f(own), "other_sm_mean": f(other), "other_pids": sorted(pids)}


# ============================================================================ loop
def profile_loop(cfg: Dict[str, Any], n_iters: int, warmup: int, ds_tr: Any, gpu: int) -> Dict[str, Any]:
    from ..train import _amp_dtype, lr_lambda_factory
    from .masking import masked_l1
    from .pretrain import (DEFAULT_MIM, MIMPretrainNet, _ema_pairs, _masks_for, _param_groups, _to_device,
                           ema_update, make_loader, shutdown_loader)

    tcfg, dcfg = cfg["train"], cfg["data"]
    mcfg = dict(DEFAULT_MIM, **(tcfg.get("mim") or {}))
    dev = torch.device("cuda")
    seed = int(tcfg.get("seed", 2026))
    torch.backends.cudnn.benchmark = bool(tcfg.get("cudnn_benchmark", False))
    model = MIMPretrainNet(cfg["model"]["params"]).to(dev)
    ema = {k: v.detach().clone().float() if v.dtype.is_floating_point else v.detach().clone()
           for k, v in model.state_dict().items()}
    pairs = _ema_pairs(model, ema)
    opt = torch.optim.AdamW(_param_groups(model, float(tcfg.get("weight_decay", 0.05))), lr=float(tcfg.get("lr", 1e-3)),
                            betas=tuple(tcfg.get("betas", (0.9, 0.999))))
    iters = int(tcfg.get("iterations", 50000))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(iters, int(tcfg.get("warmup_iters", 1000)), str(
        tcfg.get("schedule", "cosine")), float(tcfg.get("min_lr_ratio", 0.01))))
    dtype = _amp_dtype(cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    mask_rng = np.random.default_rng(seed + 31337)
    total = warmup + n_iters
    loader = make_loader(ds_tr, dcfg, seed, 0, total)
    batches = iter(loader)
    model.train()
    rows = []
    poller = None
    torch.cuda.reset_peak_memory_stats(dev)
    sync = torch.cuda.synchronize
    decay, clip = float(tcfg.get("ema_decay", 0.999)), float(tcfg.get("grad_clip", 1.0))
    try:
        for k in range(total):
            if k == warmup:
                poller = SmiPoller(gpu).start()
                torch.cuda.reset_peak_memory_stats(dev)
            sync()
            t0 = time.perf_counter()
            batch = next(batches)
            t1 = time.perf_counter()
            items = [dict(b, sample=_to_device(b["sample"], dev), valid=b["valid"].to(dev, non_blocking=True))
                     for b in batch]
            masks = _masks_for(items, mcfg, mask_rng, dev)
            sync()
            t2 = time.perf_counter()
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=True):
                preds = model([b["sample"] for b in items], masks, [b["family"] for b in items])
            losses = [masked_l1(p[0], b["sample"]["ref"]["image"], m & b["valid"])[0]
                      for b, m, p in zip(items, masks, preds)]
            loss = torch.stack(losses).mean()
            opt.zero_grad(set_to_none=True)
            lv = float(loss.detach())  # the real loop's isfinite check also syncs here
            t3 = time.perf_counter()
            scaler.scale(loss).backward()
            sync()
            t4 = time.perf_counter()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema_update(pairs, decay)
            sync()
            t5 = time.perf_counter()
            rows.append({"k": k, "warmup": k < warmup, "data_wait": t1 - t0, "h2d_mask": t2 - t1,
                         "forward": t3 - t2, "backward": t4 - t3, "step": t5 - t4, "total": t5 - t0,
                         "compute": t5 - t1, "loss": lv, "mem_gb": torch.cuda.max_memory_allocated(dev) / 2 ** 30,
                         "tasks": [b["task"] + ("*" if b["fallback"] else "") for b in batch],
                         "shapes": [list(b["sample"]["ref"]["image"].shape[1:]) +
                                    ([list(b["sample"]["aux"]["image"].shape[1:])]
                                     if b["sample"]["aux"] is not None else []) for b in batch]})
            print(f"[perf] it {k} total {t5 - t0:.3f}s compute {t5 - t1:.3f}s tasks {rows[-1]['tasks']} "
                  f"peak {rows[-1]['mem_gb']:.2f}GB", flush=True)
    finally:
        tenants = poller.stop() if poller else {}
        shutdown_loader(batches)
    peak = torch.cuda.max_memory_allocated(dev) / 2 ** 30
    meas = [r for r in rows if not r["warmup"]]
    keys = ("data_wait", "h2d_mask", "forward", "backward", "step", "compute", "total")
    summ = {f"median_{k}": float(np.median([r[k] for r in meas])) for k in keys}
    summ.update({f"mean_{k}": float(np.mean([r[k] for r in meas])) for k in keys})
    tot = sum(r["total"] for r in meas)
    summ["share"] = {k: float(sum(r[k] for r in meas) / tot) for k in keys[:5]}
    by_task = defaultdict(list)
    for r in meas:
        by_task["".join(sorted(t[0] for t in r["tasks"]))].append(r["compute"])
    summ["compute_by_batch_tasks"] = {k: {"n": len(v), "median": float(np.median(v))} for k, v in by_task.items()}
    return {"rows": rows, "summary": summ, "peak_mem_gb": peak, "tenants": tenants}


def profile_val(cfg: Dict[str, Any], ds_va: Any) -> Dict[str, Any]:
    """Wall time of one full validation pass (:func:`anvs.ssl.pretrain.evaluate`, EMA-model path) on ``ds_va``."""
    from ..train import _amp_dtype
    from .pretrain import DEFAULT_MIM, MIMPretrainNet, evaluate

    tcfg = cfg["train"]
    dev = torch.device("cuda")
    model = MIMPretrainNet(cfg["model"]["params"]).to(dev).eval()
    mcfg = dict(DEFAULT_MIM, **(tcfg.get("mim") or {}))
    torch.cuda.synchronize()
    t = time.perf_counter()
    val, _ = evaluate(model, ds_va, list(range(len(ds_va))), mcfg, dev, True, _amp_dtype(cfg), int(tcfg.get("seed", 2026)))
    torch.cuda.synchronize()
    return {"wall_s": time.perf_counter() - t, "n_a": val.get("n_a"), "n_b": val.get("n_b"),
            "peak_mem_gb": torch.cuda.max_memory_allocated(dev) / 2 ** 30}


def profile_grouping(cfg: Dict[str, Any], ds: Any, reps: int = 6) -> Dict[str, Any]:
    """Information only: forward+backward of two same-shape task-(a) samples as two B=1 groups vs one B=2 group (the
    model groups samples by shape on its own; mixed-Z batches -- the normal case -- run as B=1 groups)."""
    from .masking import masked_l1
    from .pretrain import DEFAULT_MIM, MIMPretrainNet, _masks_for, _to_device

    dev = torch.device("cuda")
    mcfg = dict(DEFAULT_MIM, **(cfg["train"].get("mim") or {}))
    by_shape: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    pick = None
    for j in range(400):
        it = ds.get(j % len(ds), "a", seed=10_000 + j)
        key = (tuple(it["sample"]["ref"]["image"].shape), it["family"])
        by_shape[key].append(it)
        if len(by_shape[key]) == 2 and key[0][1] >= 24:
            pick = by_shape[key]
            break
    if pick is None:
        return {}
    model = MIMPretrainNet(cfg["model"]["params"]).to(dev).train()
    rng = np.random.default_rng(0)
    items = [dict(b, sample=_to_device(b["sample"], dev), valid=b["valid"].to(dev)) for b in pick]
    masks = _masks_for(items, mcfg, rng, dev)

    def fb(group: List[int]) -> None:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            preds = model([items[i]["sample"] for i in group], [masks[i] for i in group],
                          [items[i]["family"] for i in group])
        loss = torch.stack([masked_l1(p[0], items[i]["sample"]["ref"]["image"], masks[i] & items[i]["valid"])[0]
                            for i, p in zip(group, preds)]).mean()
        loss.backward()
        model.zero_grad(set_to_none=True)

    res: Dict[str, List[float]] = {"two_B1": [], "one_B2": []}
    for r in range(reps + 1):
        for name, groups in (("two_B1", [[0], [1]]), ("one_B2", [[0, 1]])):
            torch.cuda.synchronize()
            t = time.perf_counter()
            for g in groups:
                fb(g)
            torch.cuda.synchronize()
            if r:
                res[name].append(time.perf_counter() - t)
    return {"shape": list(pick[0]["sample"]["ref"]["image"].shape), **{k: float(np.median(v)) for k, v in res.items()}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp/P7_ssl_mim_pretrain.yaml")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--samples", type=int, default=80)
    ap.add_argument("--skip-loop", action="store_true")
    ap.add_argument("--skip-dataset", action="store_true")
    ap.add_argument("--val", action="store_true", help="also time one full validation pass")
    ap.add_argument("--grouping", action="store_true", help="also time B=1+B=1 vs B=2 (information)")
    ap.add_argument("--set", action="append", default=[], help="data.key=yaml-value overrides (A/B tests)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import yaml

    from ..train import load_config, seed_everything
    from .dataset import SSLSlabDataset, split_val
    from .manifest import build_manifest
    from .pretrain import IterSampler

    cfg = load_config(a.config)
    for s in a.set:
        k, v = s.split("=", 1)
        *path, key = k.split(".")
        d = cfg
        for q in path:
            d = d.setdefault(q, {})
        d[key] = yaml.safe_load(v)
    tcfg, dcfg = cfg["train"], cfg["data"]
    torch.set_num_threads(int(tcfg.get("cpu_threads", 4)))
    seed = int(tcfg.get("seed", 2026))
    seed_everything(seed)
    man = build_manifest()
    assert man["sha256"] == dcfg["manifest_sha256"], "manifest changed"
    series, pairs = man["series"], man["pairs"]
    tr_ids, va_ids = split_val(series, float(dcfg.get("val_frac", 0.02)))
    from .pretrain import dataset_kwargs, DEFAULT_MIM
    mcfg = dict(DEFAULT_MIM, **(tcfg.get("mim") or {}))
    ds_tr = SSLSlabDataset([series[i] for i in tr_ids], pairs, train=True, p_cross=float(mcfg["p_cross"]),
                           aug_params=dcfg.get("aug_params"), **dataset_kwargs(cfg))
    out: Dict[str, Any] = {"config": a.config, "overrides": a.set, "manifest_sha256": man["sha256"]}
    if not a.skip_dataset:
        nthr = torch.get_num_threads()
        torch.set_num_threads(1)  # = a dataloader worker
        idx = list(IterSampler(len(ds_tr), int(dcfg.get("batch_size", 2)), seed + 7, 0, 10 ** 6))[: a.samples]
        t = time.time()
        out["dataset"] = profile_dataset(ds_tr, idx)
        out["dataset"]["wall_s"] = time.time() - t
        torch.set_num_threads(nthr)
        print(json.dumps(out["dataset"]["summary"].get("all"), indent=1), flush=True)
        for k, v in out["dataset"]["summary"].items():
            if k.startswith("task=") and "|" not in k or k.startswith("cohort="):
                print(f"{k:24s} n={v['n']:3d} mean={v['mean_total']:.3f}s load={v['mean_load']:.3f} "
                      f"spatial={v['mean_spatial']:.3f} intens={v['mean_intensity']:.3f} "
                      f"fin={v['mean_finalise']:.3f} val={v['mean_validate']:.4f}", flush=True)
    if not a.skip_loop:
        frac = tcfg.get("cuda_memory_fraction") or os.environ.get("ANVS_CUDA_MEM_FRACTION")
        if frac:
            torch.cuda.set_per_process_memory_fraction(float(frac))
        gpu = int(os.environ.get("CUDA_VISIBLE_DEVICES", "1").split(",")[0])
        res = profile_loop(cfg, a.iters, a.warmup, ds_tr, gpu)
        out["loop"] = res
        print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1), flush=True)
        if a.val:
            ds_va = SSLSlabDataset([series[i] for i in va_ids], pairs, train=False, **dataset_kwargs(cfg))
            out["val"] = profile_val(cfg, ds_va)
            print("val", out["val"], flush=True)
        if a.grouping:
            out["grouping"] = profile_grouping(cfg, ds_tr)
            print("grouping", out["grouping"], flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
