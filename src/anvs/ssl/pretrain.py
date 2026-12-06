"""Self-supervised (masked-image) pretraining of the TandemNet body.

Entered from ``anvs.train.train`` when ``train.task == 'mim'`` (so ``python -m anvs.train --config
configs/exp/P7_ssl_mim_pretrain.yaml [--resume] [--smoke] [--run-dir ...]`` and the job runner work unchanged).

Model (:class:`MIMPretrainNet`): ``body`` = TandemNet with the segmentation body parameters and rater/sov/ssn/side/deep supervision
off (checked), ``recon_head`` = ``Conv3d(C0, 1, 1)`` on the full-resolution decoder features ``d_0``
(``TandemNet.forward_features``), ``mask_token`` = one learned scalar per family (FAMILIES order t1, t2) that replaces the
masked voxels of the ref image. Its ``state_dict`` keys are ``body.*``, ``recon_head.*``, ``mask_token``.

Objective per sample (task chosen by the dataset): (a) masked intensity modelling -- tube mask (32x32 blocks, 60 %, the
same on every slice) + 20 % whole slices, ref only; (b) cross-sequence inpainting -- the ref masked at 75 % (same scheme),
the FULL partner series of the other family as aux through the normal TandemNet path (aux encoder + WSA). Loss: L1 in
float32 on the masked voxels inside the FOV (padding / outside-FOV excluded) on the ref grid at full resolution; the
batch loss is the mean of the per-sample losses. The (augmented) image is both input and target.

Run contract (as ``anvs.train``): ``config.yaml``, ``status.json`` (state, epoch = it // iters_per_epoch, total_epochs,
eta_s, best = {val_loss, epoch}; extra: task 'mim', step, lr, elapsed, peak_mem_gb, manifest_sha256), ``metrics.jsonl``,
``log.txt``, ``ckpt_last.pt`` every ``iters_per_epoch`` iterations and on SIGTERM (exit 143), ``ckpt_best.pt`` on a lower
EMA val loss, ``samples/e<epoch>_mim_val.png`` every ``sample_every`` iterations. Checkpoint = the ``anvs.train`` keys
(model, optimizer, scheduler, scaler, epoch, step, best_val, best, bad_epochs, last_val_epoch, rng, config, finished,
early_stopped, saved) + ``ema`` (same keys as ``model``), ``it``, ``task``, ``manifest_sha256``, ``val_paths``;
``rng.generators.mask_rng`` is the numpy masking generator. Resume restores all of it; the training-batch indices are a
pure function of (seed, iteration), the val hold-out a pure function of the manifest.
"""
from __future__ import annotations

import copy
import math
import os
import signal
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml

from ..runlog import RunLogger, now_iso
from .masking import apply_mask, make_mask, masked_l1, masked_psnr

HEADS_OFF = {"rater": False, "sov": False, "ssn": False, "side": False, "deep_supervision": False}
DEFAULT_MIM = {"block": 32, "ratio_a": 0.6, "ratio_b": 0.75, "slice_ratio": 0.2, "p_cross": 0.5}


# ============================================================================ model
class MIMPretrainNet(nn.Module):
    """TandemNet body + 1x1x1 reconstruction head + learned per-family mask value."""

    def __init__(self, params: Mapping[str, Any]) -> None:
        super().__init__()
        from ..models.tandem.tandem import build_tandem
        from ..models.tandem.wsa import FAMILIES

        p = dict(params or {})
        bad = {k: p.get(k, True) for k, v in HEADS_OFF.items() if p.get(k, None) is not v}
        if bad:
            raise ValueError(f"pretraining model needs {HEADS_OFF} in model.params, got {bad}")
        self.families = tuple(FAMILIES)
        self.body = build_tandem(p)
        self.recon_head = nn.Conv3d(int(self.body.cfg.channels[0]), 1, 1)
        self.mask_token = nn.Parameter(torch.zeros(len(self.families)))

    def token(self, family: str) -> torch.Tensor:
        return self.mask_token[self.families.index(family)]

    def forward(self, samples: Sequence[Dict[str, Any]], masks: Sequence[torch.Tensor], families: Sequence[str]
                ) -> List[torch.Tensor]:
        """``samples``: model samples whose ref image is the TARGET ``[1,Z,H,W]``; ``masks``: bool ``[1,Z,H,W]`` on the
        same device. Returns per-sample float32 predictions ``[1,1,Z,H,W]`` cropped to the ref grid."""
        inputs = []
        for s, m, fam in zip(samples, masks, families):
            x = s["ref"]["image"]
            inputs.append(dict(s, ref=dict(s["ref"], image=apply_mask(x, m, self.token(fam)))))
        feats, preps = self.body.forward_features(inputs)
        with torch.autocast(device_type=feats.device.type, enabled=False):
            pred = self.recon_head(feats.float())
        return [pred[i:i + 1, :, :p["ref_shape"][0], :p["ref_shape"][1], :p["ref_shape"][2]]
                for i, p in enumerate(preps)]


# ============================================================================ helpers
class _Stop:
    flag = False


def _on_sigterm(signum: int, frame: Any) -> None:  # pragma: no cover - signal path
    _Stop.flag = True


class IterSampler(torch.utils.data.Sampler):
    """Indices for iterations ``start_it .. total_it-1``: iteration ``t`` draws ``batch`` distinct indices from
    ``default_rng([seed, t])`` -- a pure function of (seed, t), so a resumed run sees exactly the same batches."""

    def __init__(self, n: int, batch: int, seed: int, start_it: int, total_it: int) -> None:
        self.n, self.batch, self.seed, self.start, self.total = int(n), int(batch), int(seed), int(start_it), int(total_it)

    def __iter__(self) -> Iterator[int]:
        for t in range(self.start, self.total):
            g = np.random.default_rng([self.seed, t])
            yield from (int(v) for v in g.choice(self.n, size=min(self.batch, self.n), replace=False))

    def __len__(self) -> int:
        return max(self.total - self.start, 0) * min(self.batch, self.n)


def _worker_init_ignore_sigterm(worker_id: int) -> None:
    """``anvs.train._worker_init`` + SIGTERM ignored in the dataloader workers: the job runner stops a run
    with ``killpg(SIGTERM)``; torch's worker handler would let the workers die, and the main process would then get
    "DataLoader worker exited unexpectedly" (exit 1, no checkpoint) instead of saving ``ckpt_last.pt`` at the current
    iteration and exiting 143. The workers still exit when the main process shuts the loader down or dies."""
    from ..train import _worker_init

    _worker_init(worker_id)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)


def dataset_kwargs(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """:class:`anvs.ssl.dataset.SSLSlabDataset` keyword arguments from the config (train and val)."""
    dcfg, tcfg = cfg["data"], cfg["train"]
    return dict(inplane_patch=tuple(dcfg.get("inplane_patch") or tcfg.get("inplane_patch") or (224, 224)),
                z_crop=tuple(dcfg.get("z_crop") or (24, 40)), thin_z_mm=float(dcfg.get("thin_z_mm", 1e3)),
                aux_max_voxels=float(dcfg.get("aux_max_voxels", 3.0e6)),
                cross_pairs=str(dcfg.get("cross_pairs", "all")), validate=bool(dcfg.get("validate", True)))


def make_loader(ds: Any, dcfg: Mapping[str, Any], seed: int, start_it: int, total_it: int
                ) -> torch.utils.data.DataLoader:
    """Training loader: :class:`IterSampler` batches for iterations ``start_it .. total_it-1`` (<= 2 workers)."""
    from ..train import list_collate

    nw = min(int(dcfg.get("num_workers", 2)), 2)
    bs = int(dcfg.get("batch_size", 2))
    return torch.utils.data.DataLoader(
        ds, batch_size=bs, sampler=IterSampler(len(ds), bs, seed, start_it, total_it), num_workers=nw,
        collate_fn=list_collate, drop_last=True, worker_init_fn=_worker_init_ignore_sigterm, persistent_workers=False,
        pin_memory=False, prefetch_factor=2 if nw > 0 else None)


def shutdown_loader(batches: Any) -> None:
    """Stop the loader workers explicitly. The workers ignore SIGTERM (see :func:`_worker_init_ignore_sigterm`), so an
    exception that leaves a live iterator to interpreter exit would make ``multiprocessing``'s atexit hook (terminate =
    SIGTERM, then join) wait forever; the regular shutdown (sentinel + join) does not depend on SIGTERM."""
    f = getattr(batches, "_shutdown_workers", None)
    if f is not None:
        try:
            f()
        except Exception:  # pragma: no cover - best effort
            pass


def _to_device(x: Any, dev: torch.device) -> Any:
    if isinstance(x, torch.Tensor):
        return x.to(dev, non_blocking=True)
    if isinstance(x, dict):
        return {k: _to_device(v, dev) for k, v in x.items()}
    if isinstance(x, list):
        return [_to_device(v, dev) for v in x]
    return x


def _masks_for(items: Sequence[Dict[str, Any]], mcfg: Mapping[str, Any], rng: np.random.Generator,
               dev: torch.device) -> List[torch.Tensor]:
    out = []
    for it in items:
        Z, H, W = (int(v) for v in it["sample"]["ref"]["image"].shape[-3:])
        ratio = float(mcfg["ratio_b"] if it["task"] == "b" else mcfg["ratio_a"])
        m = make_mask((Z, H, W), ratio, float(mcfg["slice_ratio"]), int(mcfg["block"]), rng)
        out.append(torch.from_numpy(m)[None].to(dev))
    return out


def _ema_pairs(model: nn.Module, ema: Dict[str, torch.Tensor]) -> Tuple[List[torch.Tensor], List[torch.Tensor],
                                                                        List[Tuple[torch.Tensor, torch.Tensor]]]:
    msd = model.state_dict()  # detached views sharing storage with the live parameters/buffers
    fe, fm, other = [], [], []
    for k, v in msd.items():
        if v.dtype.is_floating_point:
            fe.append(ema[k])
            fm.append(v)
        else:
            other.append((ema[k], v))
    return fe, fm, other


@torch.no_grad()
def ema_update(pairs: Tuple[List[torch.Tensor], List[torch.Tensor], List[Tuple[torch.Tensor, torch.Tensor]]],
               decay: float) -> None:
    fe, fm, other = pairs
    if fe:
        torch._foreach_mul_(fe, decay)
        torch._foreach_add_(fe, [t.float() for t in fm], alpha=1.0 - decay)
    for e, v in other:
        e.copy_(v)


def _param_groups(model: nn.Module, wd: float) -> List[Dict[str, Any]]:
    """AdamW groups: weight decay on >= 2-D weights; none on biases, norm scales, gates and the mask token."""
    dec, nodec = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (dec if p.ndim >= 2 else nodec).append(p)
    return [{"params": dec, "weight_decay": wd, "name": "decay"}, {"params": nodec, "weight_decay": 0.0,
                                                                   "name": "no_decay"}]


def _rng_state() -> Dict[str, Any]:
    from ..train import _rng_state as f
    return f()


# ============================================================================ evaluation + pictures
@torch.no_grad()
def evaluate(model: MIMPretrainNet, ds: Any, ids: Sequence[int], mcfg: Mapping[str, Any], dev: torch.device,
             amp: bool, dtype: torch.dtype, seed: int, keep: int = 0, stop: Optional[type] = None
             ) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """Fixed val pass: task (a) on every id (+ task (b) where the series has a partner); per-item deterministic crop
    (seeded) and mask (``default_rng([seed, 999, i, task])``). Returns (metrics, first ``keep`` (a) results)."""
    model.eval()
    acc: Dict[str, List[float]] = {k: [] for k in ("l1", "psnr", "l1_head", "psnr_head", "l1_b", "psnr_b")}
    kept: List[Dict[str, Any]] = []
    for i in ids:
        if stop is not None and stop.flag:
            break
        for task in (("a", "b") if ds.has_partner(i) else ("a",)):
            it = ds.get(i, task, seed=seed * 1000 + i)
            if it["task"] != task:  # (b) fell back (aux too large): already counted under (a)
                continue
            rng = np.random.default_rng([seed, 999, i, 0 if task == "a" else 1])
            s = _to_device(it["sample"], dev)
            m = _masks_for([it], mcfg, rng, dev)[0]
            with torch.autocast(device_type=dev.type, dtype=dtype, enabled=amp):
                pred = model([s], [m], [it["family"]])[0][0]
            tgt = s["ref"]["image"]
            w = m & it["valid"].to(dev)
            l1 = float(masked_l1(pred, tgt, w)[0])
            ps = masked_psnr(pred, tgt, w)
            if task == "a":
                wh = m & it["head"].to(dev)
                acc["l1"].append(l1)
                acc["psnr"].append(ps)
                if bool(wh.any()):
                    acc["l1_head"].append(float(masked_l1(pred, tgt, wh)[0]))
                    acc["psnr_head"].append(masked_psnr(pred, tgt, wh))
                if len(kept) < keep:
                    kept.append({"target": tgt[0].float().cpu().numpy(), "mask": m[0].cpu().numpy(),
                                 "valid": it["valid"][0].numpy(), "pred": pred[0].float().cpu().numpy(),
                                 "token": float(model.token(it["family"])), "name": f"{it['sample']['cohort']}/"
                                 f"{it['sample']['case_id']}/{it['sample']['ref']['seq']}"})
            else:
                acc["l1_b"].append(l1)
                acc["psnr_b"].append(ps)
    out = {}
    for k, v in acc.items():
        v = [x for x in v if x is not None and math.isfinite(x)]
        if v:
            out[k] = float(np.mean(v))
    out["n_a"] = float(len(acc["l1"]))
    out["n_b"] = float(len(acc["l1_b"]))
    if "l1" in out:
        out["loss"] = out["l1"]
    return out, kept


def save_mim_png(path: Path, kept: Sequence[Dict[str, Any]], title: str = "") -> Optional[str]:
    """One row per val slab: target, masked input, prediction, |error| on masked FOV voxels (a slice that is not
    whole-slice masked). Never raises."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if not kept:
            return None
        fig, axes = plt.subplots(len(kept), 4, figsize=(9.6, 2.5 * len(kept)), dpi=100, squeeze=False)
        for r, k in enumerate(kept):
            t, m, p, v = k["target"], k["mask"], k["pred"], k["valid"]
            full = m.reshape(m.shape[0], -1).all(1)
            cands = [z for z in range(t.shape[0]) if not full[z]] or list(range(t.shape[0]))
            z = cands[len(cands) // 2]
            lo, hi = np.percentile(t[z][v[z]] if v[z].any() else t[z], [1, 99])
            hi = hi if hi > lo else lo + 1
            inp = np.where(m[z], k["token"], t[z])
            err = np.where(m[z] & v[z], np.abs(p[z] - t[z]), 0.0)
            for c, (img, ttl, kw) in enumerate((
                    (t[z], "target", dict(vmin=lo, vmax=hi)), (inp, "masked input", dict(vmin=lo, vmax=hi)),
                    (p[z], "prediction", dict(vmin=lo, vmax=hi)),
                    (err, "|error| (masked)", dict(vmin=0, vmax=max(float(np.percentile(err, 99.5)), 1e-3))))):
                ax = axes[r, c]
                ax.imshow(img, cmap="gray" if c < 3 else "magma", interpolation="nearest", **kw)
                ax.set_axis_off()
                ax.set_title(f"{ttl}" + (f"\n{k['name']} z={z}" if c == 0 else ""), fontsize=7)
        if title:
            fig.suptitle(title, fontsize=8)
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = str(path) + ".tmp.png"
        fig.savefig(tmp)
        plt.close(fig)
        os.replace(tmp, path)
        return str(path)
    except Exception as e:  # never kill training for a picture
        print(f"[pretrain] sample PNG failed: {e!r}", flush=True)
        return None


# ============================================================================ manifest
def _manifest(cfg: Dict[str, Any], run_dir: Path, log: Any) -> Dict[str, Any]:
    from .manifest import build_manifest, load_manifest, manifest_sha256, write_manifest

    dcfg = cfg["data"]
    if dcfg.get("manifest_path"):
        from ..train import resolve_path
        man = load_manifest(resolve_path(str(dcfg["manifest_path"])))
        src = str(dcfg["manifest_path"])
    else:
        man = build_manifest()
        src = "built from data/splits + data/cache"
    sha = man.get("sha256") or manifest_sha256(man)
    want = dcfg.get("manifest_sha256")
    if want and str(want) != sha:
        raise ValueError(f"pretraining manifest sha256 {sha} != data.manifest_sha256 {want}: the split files or cache "
                         f"changed; rebuild and review the manifest before pretraining")
    out = run_dir / "pretrain_manifest.json"
    if not out.exists() or load_manifest(out, verify=False).get("sha256") != sha:
        write_manifest(man, out)
    c = man["counts"]
    log(f"pretraining manifest ({src}) sha256={sha}: {c['included']} series "
        f"({', '.join(f'{k} {v['included']}' for k, v in c['by_cohort'].items())}); excluded test series "
        f"{c['excluded_test_series']}; validation-role series used unlabelled {c['validation_role_series']}; "
        f"cross-sequence pairs {c['dual_sessions']} ({c['dual_sessions_registered']} registered)")
    return man


# ============================================================================ loop
def run(cfg: Dict[str, Any], run_dir: Path, resume: bool = False, smoke: bool = False) -> int:
    """Pretraining into ``run_dir``; returns a process exit code (0 done, 143 interrupted, 1 failed)."""
    from ..models.tandem.tandem import count_parameters
    from ..train import (_amp_dtype, _set_rng_state, atomic_torch_save,
                         lr_lambda_factory, physical_gpu, seed_everything)
    from .dataset import SSLSlabDataset, split_val

    tcfg, dcfg = cfg["train"], cfg["data"]
    mcfg = dict(DEFAULT_MIM, **(tcfg.get("mim") or {}))
    iters = int(tcfg.get("iterations", 50000))
    ipe = int(tcfg.get("iters_per_epoch", 1000))
    val_every = int(tcfg.get("val_every_iters", ipe))
    ckpt_every = int(tcfg.get("ckpt_every_iters", ipe))
    sample_every = int(tcfg.get("sample_every_iters", 5000))
    val_max = tcfg.get("val_max_series")
    if smoke:
        sm = dict(tcfg.get("smoke") or {})
        iters = int(os.environ.get("ANVS_SMOKE_ITERATIONS") or sm.get("iterations", 60))  # e.g. 70 for a resume check
        ipe = val_every = ckpt_every = sample_every = iters
        val_max = int(sm.get("val_series", 8))
        dcfg["num_workers"] = min(int(dcfg.get("num_workers", 2)), 2)
    total_epochs = int(math.ceil(iters / ipe))
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_")}, fh, sort_keys=False, allow_unicode=True)
    gpu = physical_gpu(cfg)
    rl = RunLogger(str(run_dir), exp_id=cfg["exp_id"], name=cfg.get("name", cfg["exp_id"]),
                   config={k: v for k, v in cfg.items() if not k.startswith("_")}, total_epochs=total_epochs, gpu=gpu)
    _Stop.flag = False
    prev_handler = signal.signal(signal.SIGTERM, _on_sigterm)
    t_start = time.time()
    batches: Any = None
    try:
        torch.set_num_threads(int(tcfg.get("cpu_threads", 4)))
        seed = int(tcfg.get("seed", 2026))
        seed_everything(seed)
        torch.backends.cudnn.benchmark = bool(tcfg.get("cudnn_benchmark", False))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        frac = tcfg.get("cuda_memory_fraction") or os.environ.get("ANVS_CUDA_MEM_FRACTION")
        if frac and device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(float(frac))
        rl.log(f"MIM pretraining exp {cfg['exp_id']} run_dir={run_dir} device={device} gpu={gpu} smoke={smoke} "
               f"resume={resume} iterations={iters} ({ipe}/epoch) mim={mcfg}")
        man = _manifest(cfg, run_dir, rl.log)
        series, pairs = man["series"], man["pairs"]
        tr_ids, va_ids = split_val(series, float(dcfg.get("val_frac", 0.02)))
        if val_max:
            va_ids = va_ids[:: max(1, len(va_ids) // int(val_max))][: int(val_max)]
        dkw = dataset_kwargs(cfg)
        ds_tr = SSLSlabDataset([series[i] for i in tr_ids], pairs, train=True, p_cross=float(mcfg["p_cross"]),
                               aug_params=dcfg.get("aug_params"), **dkw)
        ds_va = SSLSlabDataset([series[i] for i in va_ids], pairs, train=False, **dkw)
        rl.log(f"series: train {len(ds_tr)} (with a cross-sequence partner {len(ds_tr.partner)}), val {len(ds_va)} "
               f"(session-level hold-out, {len(ds_va.partner)} with a partner)")
        model = MIMPretrainNet(cfg["model"]["params"]).to(device)
        rl.log(f"model: TandemNet body {count_parameters(model.body) / 1e6:.2f}M params + recon head + mask token "
               f"({count_parameters(model) / 1e6:.2f}M trainable)")
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)
        ema = {k: v.detach().clone().float() if v.dtype.is_floating_point else v.detach().clone()
               for k, v in model.state_dict().items()}
        decay = float(tcfg.get("ema_decay", 0.999))
        lr, wd = float(tcfg.get("lr", 1e-3)), float(tcfg.get("weight_decay", 0.05))
        opt = torch.optim.AdamW(_param_groups(model, wd), lr=lr, betas=tuple(tcfg.get("betas", (0.9, 0.999))))
        warm = int(tcfg.get("warmup_iters", 1000))
        if smoke:
            warm = min(warm, max(iters // 4, 1))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(
            iters, warm, str(tcfg.get("schedule", "cosine")), float(tcfg.get("min_lr_ratio", 0.01))))
        amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
        dtype = _amp_dtype(cfg)
        scaler = torch.amp.GradScaler("cuda", enabled=amp and dtype == torch.float16)
        clip = float(tcfg.get("grad_clip", 1.0))
        mask_rng = np.random.default_rng(seed + 31337)
        it, best_val, best = 0, None, {}
        rng_restore: Optional[Dict[str, Any]] = None
        ck_last, ck_best = run_dir / "ckpt_last.pt", run_dir / "ckpt_best.pt"
        if resume and ck_last.exists():
            st = torch.load(ck_last, map_location="cpu", weights_only=False)
            if st.get("task") != "mim":
                raise ValueError(f"{ck_last} is not a pretraining (task mim) checkpoint")
            model.load_state_dict(st["model"])
            for k, v in st["ema"].items():
                ema[k].copy_(v)
            opt.load_state_dict(st["optimizer"])
            sched.load_state_dict(st["scheduler"])
            if st.get("scaler"):
                scaler.load_state_dict(st["scaler"])
            rng_restore = st.get("rng") or {}
            g = (rng_restore.get("generators") or {}).get("mask_rng")
            if g is not None:
                mask_rng.bit_generator.state = g
            it, best_val, best = int(st["it"]), st.get("best_val"), st.get("best") or {}
            if st.get("val_paths") and list(st["val_paths"]) != [s["path"] for s in ds_va.series]:
                raise ValueError("the val hold-out differs from the checkpoint's (manifest changed?)")
            rl.log(f"resumed from {ck_last} at iteration {it} best={best}")
            if it >= iters:
                rl.status(state="done", epoch=it // ipe, eta_s=0.0, best=best, task="mim", step=it)
                rl.log("checkpoint marks the run as finished; nothing to do")
                return 0
        elif resume:
            rl.log("--resume given but no ckpt_last.pt; starting from scratch")
        pairs_ema = _ema_pairs(model, ema)
        loader = make_loader(ds_tr, dcfg, seed, it, iters)
        batches = iter(loader)  # created BEFORE the RNG restore: the iterator's seed draw does not shift the stream
        if rng_restore:
            _set_rng_state(rng_restore)
        sha = man["sha256"]
        val_paths = [s["path"] for s in ds_va.series]
        rl.status(state="running", epoch=it // ipe, best=best, eta_s=None, gpu=gpu, task="mim", step=it,
                  lr=opt.param_groups[0]["lr"], elapsed=0.0, manifest_sha256=sha)

        def ckpt_dict(finished: bool) -> Dict[str, Any]:
            return {"model": model.state_dict(), "ema": {k: v.clone() for k, v in ema.items()},
                    "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": it // ipe, "step": it, "it": it, "best_val": best_val, "best": best, "bad_epochs": 0,
                    "last_val_epoch": it // ipe,
                    "rng": dict(_rng_state(), generators={"mask_rng": mask_rng.bit_generator.state}),
                    "config": cfg, "finished": finished, "early_stopped": False, "saved": now_iso(), "task": "mim",
                    "manifest_sha256": sha, "val_paths": val_paths}

        model.train()
        it_times: List[float] = []
        ep: Dict[str, List[float]] = {"a": [], "b": [], "fallback": [], "is_b": []}
        n_bad = 0
        t_it = time.time()
        log_every = int(tcfg.get("log_every", 50))
        status_every = int(tcfg.get("status_every", 100))
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        interrupted = False
        for batch in batches:
            if it >= iters:
                break
            if _Stop.flag:
                interrupted = True
                break
            items = [dict(b, sample=_to_device(b["sample"], device), valid=b["valid"].to(device)) for b in batch]
            masks = _masks_for(items, mcfg, mask_rng, device)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=amp):
                preds = model([b["sample"] for b in items], masks, [b["family"] for b in items])
            losses = []
            for b, m, p in zip(items, masks, preds):
                losses.append(masked_l1(p[0], b["sample"]["ref"]["image"], m & b["valid"])[0])
            loss = torch.stack(losses).mean()
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                n_bad += 1
                rl.log(f"non-finite loss at iteration {it}; batch skipped ({n_bad} in a row)")
                if n_bad >= 20:
                    raise FloatingPointError("20 consecutive non-finite losses")
                it += 1
                sched.step()
                continue
            n_bad = 0
            scaler.scale(loss).backward()
            if clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema_update(pairs_ema, decay)
            it += 1
            now = time.time()
            it_times.append(now - t_it)
            t_it = now
            for b, l in zip(items, losses):
                ep[b["task"]].append(float(l.detach()))
                ep["is_b"].append(float(b["task"] == "b"))
                ep["fallback"].append(float(b["fallback"]))
            epoch = (it - 1) // ipe + 1
            if it % log_every == 0 or smoke:
                rl.scalar("loss", float(loss.detach()), it, epoch, "train")
                for t in ("a", "b"):
                    vals = [float(l.detach()) for b, l in zip(items, losses) if b["task"] == t]
                    if vals:
                        rl.scalar(f"loss_{t}", float(np.mean(vals)), it, epoch, "train")
                rl.scalar("lr", opt.param_groups[0]["lr"], it, epoch, "train")
                rl.scalar("s_per_it", float(np.median(it_times[-log_every:])), it, epoch, "train")
                if device.type == "cuda":
                    rl.scalar("peak_mem_gb", torch.cuda.max_memory_allocated(device) / 2 ** 30, it, epoch, "train")
            if it % status_every == 0:
                sp = float(np.median(it_times[-200:]))
                rl.status(state="running", epoch=it // ipe, step=it, lr=opt.param_groups[0]["lr"],
                          elapsed=time.time() - t_start, eta_s=sp * (iters - it), task="mim")
            end_epoch = it % ipe == 0 or it == iters
            if end_epoch or it % val_every == 0 or it % ckpt_every == 0:
                improved = False
                if end_epoch or it % val_every == 0:
                    for k in ("a", "b"):
                        if ep[k]:
                            rl.scalar(f"epoch_loss_{k}", float(np.mean(ep[k])), it, epoch, "train")
                    if ep["is_b"]:
                        rl.scalar("epoch_frac_b", float(np.mean(ep["is_b"])), it, epoch, "train")
                        rl.scalar("epoch_frac_b_fallback", float(np.mean(ep["fallback"])), it, epoch, "train")
                    ema_model.load_state_dict(ema)
                    want_png = it % sample_every == 0 or it == iters
                    t_v = time.time()
                    val, kept = evaluate(ema_model, ds_va, list(range(len(ds_va))), mcfg, device, amp, dtype, seed,
                                         keep=4 if want_png else 0, stop=_Stop)
                    if _Stop.flag:
                        interrupted = True
                    for k, v in (val.items() if not interrupted else ()):
                        rl.scalar(k, v, it, epoch, "val")
                    cur = val.get("loss")
                    if not interrupted and cur is not None and (best_val is None or cur < best_val):
                        best_val, improved = cur, True
                        best = {"val_loss": cur, "epoch": epoch}
                    if want_png and kept:
                        save_mim_png(run_dir / "samples" / f"e{epoch:04d}_mim_val.png", kept,
                                     f"iteration {it} (EMA) val L1 {cur:.4f}" if cur is not None else "")
                    peak = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == "cuda" else 0.0
                    rl.log(f"epoch {epoch}/{total_epochs} it {it}: train L1 a={np.mean(ep['a']) if ep['a'] else float('nan'):.4f} "
                           f"b={np.mean(ep['b']) if ep['b'] else float('nan'):.4f} (frac b {np.mean(ep['is_b']):.2f}, "
                           f"b->a fallback {np.mean(ep['fallback']):.3f}) val(EMA)={ {k: round(v, 4) for k, v in val.items()} }"
                           f"{' *' if improved else ''} val {time.time() - t_v:.0f}s; s/it median(last 20)="
                           f"{np.median(it_times[-20:]):.3f} peak_mem={peak:.2f}GB lr={opt.param_groups[0]['lr']:.2e}")
                    rl.status(peak_mem_gb=round(peak, 3), s_per_it=float(np.median(it_times[-20:])))
                    ep = {"a": [], "b": [], "fallback": [], "is_b": []}
                if not interrupted:  # (an interrupted run saves below)
                    ck = ckpt_dict(finished=it >= iters)
                    atomic_torch_save(ck, str(ck_last))
                    if improved:
                        atomic_torch_save(ck, str(ck_best))
                rl.status(state="running", epoch=it // ipe, step=it, lr=opt.param_groups[0]["lr"],
                          elapsed=time.time() - t_start,
                          eta_s=float(np.median(it_times[-200:])) * (iters - it), best=best, task="mim")
            if interrupted or _Stop.flag:
                interrupted = True
                break
        if interrupted:
            atomic_torch_save(ckpt_dict(finished=False), str(ck_last))
            rl.log(f"interrupted (SIGTERM) at iteration {it}; ckpt_last.pt saved; resume with --resume")
            rl.status(state="failed", note="interrupted", step=it, epoch=it // ipe)
            return 143
        if not ck_best.exists() and ck_last.exists():
            atomic_torch_save(torch.load(ck_last, map_location="cpu", weights_only=False), str(ck_best))
        rl.status(state="done", epoch=it // ipe, step=it, eta_s=0.0, best=best, elapsed=time.time() - t_start,
                  task="mim")
        rl.log(f"pretraining done at iteration {it}. best={best}")
        return 0
    except KeyboardInterrupt as e:
        rl.log(f"interrupted: {e!r}; resume with --resume")
        rl.status(state="failed", note="interrupted")
        return 143
    except Exception:
        rl.log("pretraining failed:\n" + traceback.format_exc())
        rl.status(state="failed", note="exception")
        return 1
    finally:
        shutdown_loader(batches)
        try:
            signal.signal(signal.SIGTERM, prev_handler)
        except (ValueError, TypeError):  # pragma: no cover - not main thread
            pass
        rl.close()
