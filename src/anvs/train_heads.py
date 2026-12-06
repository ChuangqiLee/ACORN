"""Frozen-backbone training of evidential (Dirichlet) observation heads (``train.task: evidence_heads``; dispatched
by :func:`anvs.train.train`, so ``python -m anvs.train --config <config>.yaml [--smoke] [--resume]`` runs it).

The model (``tandem_evidential`` with ``evid_fused_from: sources`` / ``evid_detach: true``, or the tensor wrapper
``tensor_evidential``) is built from the config, the backbone weights are loaded from ``train.backbone.ckpt``
(``weights``: state-dict key, default ``model``; every backbone key must load, only the evidence heads and
``evid_step`` may be missing), every non-head parameter is frozen (``requires_grad = False``) and the whole model runs in
eval mode (no sequence dropout, no activation checkpointing, eval-mode normalisation; the heads use InstanceNorm without
running statistics, so their train / eval behaviour is the same). Per iteration: the training batch of the original
recipe (same dataset, in-plane crop, z crop, resolution augmentation; tensor models: :func:`anvs.train.tensor_batch`,
with ``data.seq_dropout_p`` set to 0 in the config) -> one forward, which for a dual sample also runs the two
per-source passes (the other family withheld, as in the cross-input student pass) -> :func:`anvs.losses_evidential.
evidential_loss` (KL annealed through ``evid_step``, incremented once per iteration here) -> AdamW step on the heads
(``train.lr``, ``weight_decay``, ``schedule`` / ``warmup_epochs`` / ``min_lr_ratio``, ``grad_clip``) -> after every
``val_every`` epochs the validation split (whole volumes as anvs.train.predict_case does it) is scored by the balanced
expected NLL of the fused opinion (:func:`anvs.losses_evidential.fused_expected_nll`, mean over labelled cases);
``ckpt_best.pt`` = the lowest ``val_nll_fused``. Checkpoints have the anvs.train layout (full model state dict + config),
so :func:`anvs.train.load_model_from_run` / ``anvs.evaluate --run`` work unchanged. Before every save the backbone is
checked to be bit-identical to the loaded checkpoint.

Environment override ``ANVS_HEADS_AMP`` (``config`` default | ``fp16`` | ``off`` | ``bf16``; for GPUs without bf16): the
autocast of this training process (training forwards and the in-training validation) only; the saved config keeps the
backbone recipe's ``train.amp`` / ``amp_dtype``, so evaluations of the run use the same path as those of its backbone.
With fp16 a GradScaler scales the head gradients.

K-family datasets (``data.dataset`` set, :func:`anvs.train.kfam_enabled`): models ``tandem_k_evidential`` /
``tensor_evidential_k``; the loss is :func:`anvs.losses_evidential_k.evidential_loss_k` (the same terms per region);
the validation cases are the backbone's fixed subset ``train.val_case_ids``
(:func:`anvs.evaluate_kfam.validation_indices`, recorded in ``val_subset.json``) and the score is the balanced expected
NLL of the fused opinion of the FULL available set, mean over regions (:func:`anvs.evaluate_kfam.evidential_full_set`, :func:`anvs.losses_evidential_k.fused_expected_nll_k`);
loader workers up to 32 as in :func:`anvs.train.train` for K datasets. The two-source path is unchanged.
"""
from __future__ import annotations

import copy
import hashlib
import os
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import yaml

HEAD_PREFIX = "evid_heads."
BACKBONE_KEYS = ("ckpt", "weights")


def _resolve(p: str) -> Path:
    from .train import resolve_path
    return resolve_path(p)


def _backbone_digest(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        if k.startswith(HEAD_PREFIX) or k == "evid_step":
            continue
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes() if v.numel() else b"")
    return h.hexdigest()


def load_backbone(model: torch.nn.Module, spec: Dict[str, Any], log=print) -> Dict[str, Any]:
    """Load ``spec['ckpt'][spec['weights']]`` into the backbone of ``model`` (TandemENet: the model itself; tensor
    wrapper: ``model.base``), strictly except for the evidence heads; returns info."""
    bad = sorted(set(spec) - set(BACKBONE_KEYS))
    if bad:
        raise ValueError(f"train.backbone: unknown keys {bad}; allowed {list(BACKBONE_KEYS)}")
    path = _resolve(str(spec["ckpt"]))
    st = torch.load(path, map_location="cpu", weights_only=False)
    sd = st[str(spec.get("weights", "model"))]
    target = model.base if hasattr(model, "base") and hasattr(model, "feat_module_name") else model
    r = target.load_state_dict(sd, strict=False)
    bad_missing = [k for k in r.missing_keys if not (k.startswith(HEAD_PREFIX) or k == "evid_step")]
    if r.unexpected_keys or bad_missing:
        raise ValueError(f"backbone {path}: unexpected {r.unexpected_keys[:5]}, missing non-head keys {bad_missing[:5]}")
    info = {"ckpt": str(path), "weights": str(spec.get("weights", "model")), "epoch": st.get("epoch"),
            "exp_id": (st.get("config") or {}).get("exp_id"), "n_keys": len(sd), "missing_head_keys": len(r.missing_keys)}
    log(f"backbone loaded from {path} (exp {info['exp_id']}, epoch {info['epoch']}): {len(sd)} keys, "
        f"{len(r.missing_keys)} head keys left at their initialisation")
    return info


def freeze_backbone(model: torch.nn.Module) -> List[torch.nn.Parameter]:
    heads = []
    for n, q in model.named_parameters():
        q.requires_grad_(n.startswith(HEAD_PREFIX))
        if n.startswith(HEAD_PREFIX):
            heads.append(q)
    if not heads:
        raise ValueError("train.task evidence_heads: the model has no evid_heads.* parameters")
    return heads


@torch.no_grad()
def validate_heads(model: torch.nn.Module, ds: Any, cfg: Dict[str, Any], device: torch.device,
                   idx: List[int]) -> Dict[str, float]:
    from .losses_evidential import evid_params, fused_expected_nll
    from .models.tandem.evidential import evidence_maps
    from .train import predict_case

    p = evid_params(cfg)
    acc: Dict[str, List[float]] = {}
    for i in idx:
        s = ds[i]
        m = (s.get("ref") or {}).get("mask")
        if m is None:
            continue
        _, out = predict_case(model, s, cfg, device)
        maps = evidence_maps(out, 0, s)
        if maps is None:
            continue
        for k, v in fused_expected_nll(maps, m, p["evid_loss"], p["balance"]).items():
            acc.setdefault(k, []).append(v)
    return {k: float(np.mean(v)) for k, v in acc.items() if v}


@torch.no_grad()
def validate_heads_k(model: torch.nn.Module, ds: Any, cfg: Dict[str, Any], device: torch.device,
                     idx: List[int]) -> Dict[str, float]:
    """K-family version of :func:`validate_heads`: mean over the labelled cases ``idx`` of
    :func:`anvs.losses_evidential_k.fused_expected_nll_k` on the full available set (``nll_fused``, ``nll_<f>``)."""
    from .evaluate_kfam import evidential_full_set
    from .losses_evidential import evid_params
    from .losses_evidential_k import fused_expected_nll_k

    p = evid_params(cfg)
    acc: Dict[str, List[float]] = {}
    for i in idx:
        s = ds[i]
        ref = s.get("ref") or {}
        lab = ref.get("region_masks") if ref.get("region_masks") is not None else ref.get("mask")
        if lab is None:
            continue
        res = evidential_full_set(model, s, cfg, device)
        if res is None:
            continue
        maps, e = res
        for k, v in fused_expected_nll_k(maps, e, lab, p["evid_loss"], p["balance"]).items():
            acc.setdefault(k, []).append(v)
    return {k: float(np.mean(v)) for k, v in acc.items() if v}


def run(cfg: Dict[str, Any], run_dir: Path, resume: bool = False, smoke: bool = False) -> int:
    from . import losses_evidential as LE
    from .models import build_model
    from .runlog import RunLogger, now_iso
    from .train import (EpochSampler, _amp_dtype, _divisor, _worker_init, atomic_torch_save, build_dataset,
                        import_extra, list_collate, lr_lambda_factory, physical_gpu, seed_everything, tensor_batch,
                        to_device, val_subset)
    from .train import kfam_enabled

    tcfg, dcfg = cfg["train"], cfg["data"]
    kfam = kfam_enabled(dcfg)   # K-family dataset; two-source configs have no data.dataset -> False
    loss_fn = LE.evidential_loss
    if kfam:
        from . import losses_evidential_k as LEK
        loss_fn = LEK.evidential_loss_k
    if smoke:
        tcfg.update(epochs=2, iters_per_epoch=4, val_max_cases=4)
        dcfg["num_workers"] = min(int(dcfg.get("num_workers", 2)), 2)
    epochs = int(tcfg.get("epochs", 10))
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_")}, fh, sort_keys=False, allow_unicode=True)
    rl = RunLogger(str(run_dir), exp_id=cfg["exp_id"], name=cfg.get("name", cfg["exp_id"]),
                   config={k: v for k, v in cfg.items() if not k.startswith("_")}, total_epochs=epochs,
                   gpu=physical_gpu(cfg))
    try:
        torch.set_num_threads(int(tcfg.get("cpu_threads", 4)))
        seed = int(tcfg.get("seed", 2026))
        seed_everything(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        import_extra(cfg)
        rl.log(f"exp {cfg['exp_id']} (evidence heads on a frozen backbone) run_dir={run_dir} device={device} "
               f"smoke={smoke} resume={resume}")
        ds_tr = build_dataset(cfg, dcfg.get("train_split", "train"), train=True, smoke=smoke, log=rl.log)
        ds_va = build_dataset(cfg, dcfg.get("val_split", "val"), train=False, smoke=smoke, log=rl.log)
        if smoke:
            ds_tr = torch.utils.data.Subset(ds_tr, list(range(min(8, len(ds_tr)))))
        model = build_model(cfg["model"])
        binfo = load_backbone(model, tcfg["backbone"], log=rl.log)
        model.to(device)
        heads = freeze_backbone(model)
        model.eval()
        digest0 = _backbone_digest(model)
        is_tensor = bool(getattr(model, "expects_tensor", False))
        rl.status(backbone=dict(binfo, sha256=digest0))
        rl.log(f"model {cfg['model'].get('name')}: {sum(q.numel() for q in heads)} trainable head parameters, "
               f"{sum(q.numel() for q in model.parameters()) - sum(q.numel() for q in heads)} frozen; backbone sha256 "
               f"{digest0[:16]}")
        bs = int(dcfg.get("batch_size", 2))
        ipe = int(tcfg.get("iters_per_epoch") or 500)
        nw = min(int(dcfg.get("num_workers", 6)), 8 if not kfam else 32)   # K: loader-bound stacks (as anvs.train)
        sampler = EpochSampler(len(ds_tr), ipe * bs, seed)
        loader = torch.utils.data.DataLoader(ds_tr, batch_size=bs, sampler=sampler, num_workers=nw,
                                             collate_fn=list_collate, drop_last=True, worker_init_fn=_worker_init,
                                             persistent_workers=nw > 0, pin_memory=False,
                                             prefetch_factor=2 if nw > 0 else None)
        opt = torch.optim.AdamW(heads, lr=float(tcfg.get("lr", 1e-3)), weight_decay=float(tcfg.get("weight_decay", 1e-5)))
        total = epochs * ipe
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(
            total, int(float(tcfg.get("warmup_epochs", 0)) * ipe), str(tcfg.get("schedule", "cosine")),
            float(tcfg.get("min_lr_ratio", 0.01))))
        amp_over = os.environ.get("ANVS_HEADS_AMP", "config").strip().lower() or "config"
        if amp_over not in ("config", "fp16", "off", "bf16"):
            raise ValueError(f"ANVS_HEADS_AMP must be config|fp16|off|bf16, got {amp_over!r}")
        wcfg = copy.deepcopy(cfg)          # working copy for this process's autocast (the saved config is unchanged)
        if amp_over == "off":
            wcfg["train"]["amp"] = False
        elif amp_over in ("fp16", "bf16"):
            wcfg["train"].update(amp=True, amp_dtype=amp_over)
        amp = bool(wcfg["train"].get("amp", True)) and device.type == "cuda"
        dtype = _amp_dtype(wcfg)
        scaler = torch.amp.GradScaler("cuda", enabled=amp and dtype == torch.float16)
        rl.log(f"autocast: {'off' if not amp else dtype} (ANVS_HEADS_AMP={amp_over}; saved config keeps "
               f"amp={tcfg.get('amp', True)} amp_dtype={tcfg.get('amp_dtype', 'bf16')}); GradScaler {scaler.is_enabled()}")
        clip = float(tcfg.get("grad_clip", 1.0))
        val_every = max(int(tcfg.get("val_every") or 1), 1)
        val_ids = val_subset(len(ds_va), tcfg.get("val_max_cases"))
        validate = validate_heads
        if kfam:  # the backbone's fixed validation subset (train.val_case_ids), recorded as anvs.train does
            from .evaluate_kfam import validation_indices
            from .runlog import atomic_write_json
            val_ids = validation_indices(ds_va, cfg, tcfg.get("val_max_cases"))
            validate = validate_heads_k
            if tcfg.get("val_case_ids"):
                vids = list(tcfg["val_case_ids"])[:len(val_ids)]
                atomic_write_json(str(run_dir / "val_subset.json"),
                                  {"case_ids": vids, "indices": val_ids, "n": len(val_ids), "seed": tcfg.get("val_seed"),
                                   "source": tcfg.get("val_subset_source"), "val_split_cases": len(ds_va)})
                rl.log(f"K validation: fixed subset of {len(val_ids)}/{len(ds_va)} val cases (train.val_case_ids): "
                       f"{vids}")
        rl.log(f"head training: {epochs} epochs x {ipe} iterations, batch {bs}, AdamW lr {tcfg.get('lr', 1e-3)}; "
               f"validation every {val_every} epoch(s) on {len(val_ids)}/{len(ds_va)} cases (val_nll_fused, lower = better)")
        start, step, best_val, best = 1, 0, None, {}
        ck_last = run_dir / "ckpt_last.pt"
        if resume and ck_last.exists():
            st = torch.load(ck_last, map_location="cpu", weights_only=False)
            model.load_state_dict(st["model"])
            opt.load_state_dict(st["optimizer"])
            sched.load_state_dict(st["scheduler"])
            if st.get("scaler"):
                scaler.load_state_dict(st["scaler"])
            start, step, best_val, best = int(st["epoch"]) + 1, int(st["step"]), st.get("best_val"), st.get("best") or {}
            if _backbone_digest(model) != digest0:
                raise RuntimeError("resume: the checkpoint's backbone differs from train.backbone")
            rl.log(f"resumed from {ck_last} at epoch {st['epoch']} step {step} best={best}")
            if st.get("finished"):
                rl.status(state="done", epoch=int(st["epoch"]), eta_s=0.0, best=best)
                return 0
        p_rng = np.random.default_rng(seed + start)
        rl.status(state="running", epoch=start - 1, best=best, eta_s=None)
        ep_times: List[float] = []
        epoch = start - 1
        for epoch in range(start, epochs + 1):
            t0 = time.time()
            sampler.set_epoch(epoch)
            losses: List[float] = []
            it_times: List[float] = []
            for batch in loader:
                ti = time.time()
                batch = to_device(batch, device)
                with torch.no_grad():
                    model.evid_step.add_(1)          # KL annealing clock (the model is in eval mode)
                with torch.autocast(device_type=device.type, dtype=dtype, enabled=amp):
                    if is_tensor:
                        x, lb = tensor_batch(batch, cfg, _divisor(model, cfg), True, p_rng)
                        out = model(x)
                    else:
                        lb = batch
                        out = model(batch)
                loss, parts = loss_fn(out, lb, cfg)
                opt.zero_grad(set_to_none=True)
                if not torch.isfinite(loss):
                    rl.log(f"non-finite head loss at step {step}; batch skipped ({parts})")
                    step += 1
                    sched.step()
                    continue
                scaler.scale(loss).backward()
                if clip > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(heads, clip)
                scaler.step(opt)
                scaler.update()
                sched.step()
                step += 1
                losses.append(float(loss.detach()))
                if device.type == "cuda":
                    torch.cuda.synchronize()
                it_times.append(time.time() - ti)
                if step % int(tcfg.get("log_every", 10)) == 0 or smoke:
                    rl.scalar("loss", losses[-1], step, epoch, "train")
                    rl.scalar("lr", opt.param_groups[0]["lr"], step, epoch, "train")
                    for k, v in parts.items():
                        if k != "loss":
                            rl.scalar(k, v, step, epoch, "train")
            tr_loss = float(np.mean(losses)) if losses else float("nan")
            rl.scalar("epoch_loss", tr_loss, step, epoch, "train")
            s_it = float(np.median(it_times[min(5, len(it_times) - 1):])) if it_times else float("nan")
            rl.scalar("s_per_it", s_it, step, epoch, "train")
            if device.type == "cuda":
                rl.scalar("peak_alloc_GiB", torch.cuda.max_memory_allocated() / 2 ** 30, step, epoch, "train")
            val: Dict[str, float] = {}
            improved = False
            if epoch % val_every == 0 or epoch == epochs:
                val = validate(model, ds_va, wcfg, device, val_ids)
                for k, v in val.items():
                    rl.scalar(k, v, step, epoch, "val")
                cur = val.get("nll_fused")
                improved = cur is not None and (best_val is None or cur < best_val)
                if improved:
                    best_val = cur
                    best = {f"val_{k}": v for k, v in val.items()}
                    best["epoch"] = epoch
            if _backbone_digest(model) != digest0:
                raise RuntimeError("the frozen backbone changed during head training")
            finished = epoch == epochs
            ckpt = {"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "epoch": epoch, "step": step, "best_val": best_val, "best": best, "config": cfg,
                    "finished": finished, "early_stopped": False, "saved": now_iso(),
                    "backbone": dict(binfo, sha256=digest0), "task": "evidence_heads", "amp_override": amp_over,
                    "scaler": scaler.state_dict()}
            atomic_torch_save(ckpt, str(ck_last))
            if improved:
                atomic_torch_save(ckpt, str(run_dir / "ckpt_best.pt"))
            dt = time.time() - t0
            ep_times.append(dt)
            rl.scalar("epoch_time_s", dt, step, epoch, "train")
            rl.status(state="running", epoch=epoch, eta_s=float(np.mean(ep_times[-3:])) * (epochs - epoch), best=best)
            rl.log(f"epoch {epoch}/{epochs} loss={tr_loss:.4f} s/it={s_it:.3f} val={ {k: round(v, 4) for k, v in val.items()} }"
                   f" {'*' if improved else ''} {dt:.1f}s lr={opt.param_groups[0]['lr']:.2e}")
        if not (run_dir / "ckpt_best.pt").exists() and ck_last.exists():
            atomic_torch_save(torch.load(ck_last, map_location="cpu", weights_only=False), str(run_dir / "ckpt_best.pt"))
        rl.status(state="done", epoch=epoch, eta_s=0.0, best=best)
        rl.log(f"head training done. best={best}; backbone unchanged (sha256 {digest0[:16]})")
        return 0
    except KeyboardInterrupt as e:
        rl.log(f"interrupted: {e!r}; resume with --resume")
        rl.status(state="failed", note="interrupted")
        return 143
    except Exception:
        rl.log("head training failed:\n" + traceback.format_exc())
        rl.status(state="failed", note="exception")
        return 1
    finally:
        rl.close()
