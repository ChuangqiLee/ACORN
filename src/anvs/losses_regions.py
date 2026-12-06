"""Region losses of the K-family tensor baselines.

Multi-label sigmoid heads, one channel per target region in config order (BraTS [WT, TC, ET]; single-region data sets [lesion]);
every region is trained independently against ``ref['region_masks'][c]`` (``[R,Z,H,W]`` uint8 on the reference grid,
cropped with the image by ``anvs.train.kfam_tensor_batch``). With R = 1 and no ``region_masks`` the channel-0
``ref['mask']`` is used, so one code path serves single-region data sets as well.

``dice_ce_regions``    mean over regions (``region_weights``, normalised; default uniform) of
                       ``dice_weight * Dice + ce_weight * BCE`` of ``ref_logits[:, c]`` (batch Dice over the labelled
                       samples, :func:`anvs.losses_generic.dice_ce_term`); for R = 1 this equals the ref term of
                       ``dice_ce``.
``dice_ce_mmfusion_k`` ``dice_ce_regions`` on the fused ``ref_logits`` + ``sep_weight`` x sum_k dice_ce_regions(sep_k)
                       over the samples where modality k is really present (``mm_sep_valid``) + ``ds_weight`` x sum_l
                       dice_ce_regions(ds_l) (mmFormer deep supervision) + ``prm_weight`` x sum_l PRM_l (RFNet
                       ``prm_target: class_map``: softmax cross-entropy + soft Dice averaged over the classes, against the
                       class map ``ref['class_map']``).

Config (``cfg['loss']['params']``): dice_weight 1, ce_weight 1, smooth 1e-5, sep_weight 1, ds_weight 1,
prm_weight (default = ds_weight), region_weights null; ``aux_weight`` (merged in by configs/base.yaml) is accepted and
ignored (no aux grid). Unknown keys raise. ``parts`` holds floats (``dice_<region>``, ``ce_<region>``, ``seg``, ...).
Both losses are registered on import (configs list ``anvs.losses_regions`` in ``extra_imports``).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .losses import register_loss
from .losses_generic import crop_to, dice_ce_term

__all__ = ["dice_ce_regions", "dice_ce_mmfusion_k", "region_mask_lists", "regions_term", "prm_class_loss",
           "DEFAULTS"]

DEFAULTS: Dict[str, Any] = {"dice_weight": 1.0, "ce_weight": 1.0, "smooth": 1e-5, "sep_weight": 1.0, "ds_weight": 1.0,
                            "prm_weight": None, "region_weights": None}
_IGNORED = ("aux_weight",)


def params(cfg: Dict[str, Any]) -> Dict[str, Any]:
    user = dict(((cfg or {}).get("loss") or {}).get("params") or {})
    for k in _IGNORED:
        user.pop(k, None)
    unknown = sorted(set(user) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"unknown region-loss params {unknown}; known: {sorted(DEFAULTS)}")
    p = dict(DEFAULTS, **user)
    if p["prm_weight"] is None:
        p["prm_weight"] = p["ds_weight"]
    return p


def region_names(cfg: Dict[str, Any], R: int) -> List[str]:
    names = list(((cfg or {}).get("data") or {}).get("regions") or [])
    return names if len(names) == R else [f"r{c}" for c in range(R)]


def region_mask_lists(batch: Sequence[Dict[str, Any]], R: int) -> List[List[Optional[torch.Tensor]]]:
    """``[region][sample]`` masks ``[1,Z,H,W]`` (None for unlabelled samples): ``ref['region_masks'][c:c+1]``; with
    R = 1 and no ``region_masks`` the ``ref['mask']``."""
    out: List[List[Optional[torch.Tensor]]] = [[] for _ in range(R)]
    for s in batch:
        ref = (s.get("ref") or {}) if isinstance(s, dict) else {}
        rm = ref.get("region_masks")
        for c in range(R):
            if rm is not None:
                if int(rm.shape[0]) != R:
                    raise ValueError(f"{s.get('case_id')}: region_masks has {rm.shape[0]} channels, logits {R}")
                out[c].append(rm[c:c + 1])
            elif R == 1:
                out[c].append(ref.get("mask"))
            else:
                out[c].append(None)
    return out


def _weights(p: Dict[str, Any], R: int) -> List[float]:
    w = p.get("region_weights")
    if w is None:
        return [1.0 / R] * R
    w = [float(v) for v in w]
    if len(w) != R or min(w) < 0 or sum(w) <= 0:
        raise ValueError(f"region_weights must be {R} non-negative values with a positive sum, got {w}")
    s = sum(w)
    return [v / s for v in w]


def regions_term(logits: torch.Tensor, masks: List[List[Optional[torch.Tensor]]], p: Dict[str, Any],
                 names: Sequence[str], parts: Optional[Dict[str, float]] = None, prefix: str = ""
                 ) -> Optional[torch.Tensor]:
    """Weighted mean over regions of ``dice_weight * Dice + ce_weight * BCE`` (None when no sample is labelled)."""
    R = int(logits.shape[1])
    w = _weights(p, R)
    terms, ws = [], []
    for c in range(R):
        d, ce = dice_ce_term(logits[:, c:c + 1], masks[c], float(p["smooth"]))
        if d is None:
            continue
        terms.append(float(p["dice_weight"]) * d + float(p["ce_weight"]) * ce)
        ws.append(w[c])
        if parts is not None:
            parts[f"{prefix}dice_{names[c]}"] = float(d.detach())
            parts[f"{prefix}ce_{names[c]}"] = float(ce.detach())
    if not terms:
        return None
    if R == 1:
        return terms[0]
    tw = torch.tensor(ws, dtype=torch.float32, device=logits.device)
    return (torch.stack(terms) * tw).sum() / tw.sum()


def prm_class_loss(logits: torch.Tensor, batch: Sequence[Dict[str, Any]], smooth: float = 1e-5
                   ) -> Optional[torch.Tensor]:
    """RFNet PRM against the class map: per sample softmax cross-entropy (mean over voxels) + soft Dice of the class
    probabilities pooled over the samples, averaged over the C classes (incl. background)."""
    C = int(logits.shape[1])
    ce_sum = None
    nvox = 0
    inter = torch.zeros(C, dtype=torch.float32, device=logits.device)
    denom = torch.zeros(C, dtype=torch.float32, device=logits.device)
    for b, s in enumerate(batch):
        cm = ((s.get("ref") or {}).get("class_map")) if isinstance(s, dict) else None
        if cm is None:
            continue
        lg = crop_to(logits[b], cm.shape).float()  # [C,Z,H,W]
        t = cm.to(device=lg.device).long()[0]
        if int(t.max()) >= C:
            raise ValueError(f"class map value {int(t.max())} >= PRM classes {C} (set rfnet num_regions)")
        ce = F.cross_entropy(lg[None], t[None], reduction="sum")
        ce_sum = ce if ce_sum is None else ce_sum + ce
        nvox += t.numel()
        pr = torch.softmax(lg, 0)
        oh = F.one_hot(t, C).permute(3, 0, 1, 2).float()
        inter = inter + (pr * oh).flatten(1).sum(1)
        denom = denom + pr.flatten(1).sum(1) + oh.flatten(1).sum(1)
    if ce_sum is None:
        return None
    dice = 1.0 - (2.0 * inter + smooth) / (denom + smooth)
    return ce_sum / max(nvox, 1) + dice.mean()


@register_loss("dice_ce_regions")
def dice_ce_regions(out: Dict[str, Any], batch: List[Dict[str, Any]], cfg: Dict[str, Any]
                    ) -> Tuple[torch.Tensor, Dict[str, float]]:
    p = params(cfg)
    lg = out["ref_logits"]
    R = int(lg.shape[1])
    names = region_names(cfg, R)
    parts: Dict[str, float] = {}
    total = lg.new_zeros((), dtype=torch.float32)
    t = regions_term(lg, region_mask_lists(batch, R), p, names, parts)
    if t is not None:
        total = total + t
        parts["seg"] = float(t.detach())
    else:
        total = total + 0.0 * lg.float().sum()
    parts["loss"] = float(total.detach())
    return total, parts


@register_loss("dice_ce_mmfusion_k")
def dice_ce_mmfusion_k(out: Dict[str, Any], batch: List[Dict[str, Any]], cfg: Dict[str, Any]
                       ) -> Tuple[torch.Tensor, Dict[str, float]]:
    p = params(cfg)
    total, parts = dice_ce_regions(out, batch, cfg)
    R = int(out["ref_logits"].shape[1])
    names = region_names(cfg, R)
    masks = region_mask_lists(batch, R)
    sep, valid = out.get("mm_sep_logits"), out.get("mm_sep_valid")
    if sep is not None and float(p["sep_weight"]) > 0:
        acc = total.new_zeros(())
        for k, lg in enumerate(sep):
            mk = [[m if (m is not None and bool(valid[b, k])) else None for b, m in enumerate(mc)] for mc in masks]
            t = regions_term(lg, mk, p, names)
            if t is not None:
                acc = acc + t
                parts[f"sep{k}"] = float(t.detach())
        total = total + float(p["sep_weight"]) * acc
        parts["sep_loss"] = float(acc.detach())
    ds = out.get("mm_ds_logits")
    if ds is not None and float(p["ds_weight"]) > 0:
        acc = total.new_zeros(())
        for lg in ds:
            t = regions_term(lg, masks, p, names)
            if t is not None:
                acc = acc + t
        total = total + float(p["ds_weight"]) * acc
        parts["ds_loss"] = float(acc.detach())
    prm = out.get("mm_prm_logits")
    if prm is not None and float(p["prm_weight"]) > 0:
        acc = total.new_zeros(())
        for lg in prm:
            t = prm_class_loss(lg, batch, float(p["smooth"]))
            if t is not None:
                acc = acc + t
        total = total + float(p["prm_weight"]) * acc
        parts["prm_loss"] = float(acc.detach())
    parts["loss"] = float(total.detach())
    return total, parts
