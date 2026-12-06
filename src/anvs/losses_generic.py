"""Generic segmentation losses. Registered through :func:`anvs.losses.register_loss`.

``dice_ce``: soft Dice + binary cross-entropy of ``out['ref_logits']`` against each sample's ``ref['mask']`` and, when
both the model output ``aux_logits`` and the sample's ``aux['mask']`` exist, the same term for the auxiliary sequence on
its own grid. Logits may be padded beyond the sample's grid (variable shapes in a batch): every sample's logits are
cropped to its mask shape ``[:, :Z, :H, :W]`` (the engine always pads at the high end). Samples without a mask are
skipped. Dice is a *batch* Dice (intersections/denominators summed over the samples of the batch), which is well
defined when some masks are empty.

Config (``cfg['loss']``)::

    name: dice_ce
    params: {dice_weight: 1.0, ce_weight: 1.0, aux_weight: 1.0, smooth: 1.0e-5}
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .losses import register_loss

__all__ = ["dice_ce_term", "dice_ce_loss", "crop_to"]


def crop_to(t: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
    """Crop a ``[C,Z,H,W]`` tensor to spatial ``shape`` (high-end padding removed)."""
    z, h, w = (int(s) for s in shape[-3:])
    if t.shape[-3] < z or t.shape[-2] < h or t.shape[-1] < w:
        raise ValueError(f"logits {tuple(t.shape)} smaller than target {tuple(shape)}")
    return t[..., :z, :h, :w]


def dice_ce_term(logits: torch.Tensor, masks: List[Optional[torch.Tensor]], smooth: float = 1e-5
                 ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Batch soft Dice loss and mean BCE for ``logits[B,1,...]`` vs per-sample masks ``[1,Z,H,W]`` (or None).

    Returns ``(dice_loss, bce)`` or ``(None, None)`` when no sample has a mask.
    """
    inter = logits.new_zeros((), dtype=torch.float32)
    denom = logits.new_zeros((), dtype=torch.float32)
    bce_sum = logits.new_zeros((), dtype=torch.float32)
    n_vox = 0
    used = 0
    for b, m in enumerate(masks):
        if m is None:
            continue
        lg = crop_to(logits[b], m.shape).float()
        tg = m.to(device=lg.device, dtype=torch.float32)
        pr = torch.sigmoid(lg)
        inter = inter + (pr * tg).sum()
        denom = denom + pr.sum() + tg.sum()
        bce_sum = bce_sum + F.binary_cross_entropy_with_logits(lg, tg, reduction="sum")
        n_vox += tg.numel()
        used += 1
    if used == 0:
        return None, None
    dice_loss = 1.0 - (2.0 * inter + smooth) / (denom + smooth)
    return dice_loss, bce_sum / max(n_vox, 1)


def _masks(batch: List[Dict[str, Any]], part: str) -> List[Optional[torch.Tensor]]:
    out: List[Optional[torch.Tensor]] = []
    for s in batch:
        d = s.get(part) if isinstance(s, dict) else None
        out.append(None if d is None else d.get("mask"))
    return out


@register_loss("dice_ce")
def dice_ce_loss(out: Dict[str, Any], batch: List[Dict[str, Any]], cfg: Dict[str, Any]
                 ) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Soft Dice + BCE on ref (and aux) outputs; returns ``(loss, parts)`` with float parts for logging."""
    p = ((cfg.get("loss") or {}).get("params") or {})
    wd, wc = float(p.get("dice_weight", 1.0)), float(p.get("ce_weight", 1.0))
    wa, smooth = float(p.get("aux_weight", 1.0)), float(p.get("smooth", 1e-5))
    ref_logits = out["ref_logits"]
    total = ref_logits.new_zeros((), dtype=torch.float32)
    parts: Dict[str, float] = {}
    d, c = dice_ce_term(ref_logits, _masks(batch, "ref"), smooth)
    if d is not None:
        total = total + wd * d + wc * c
        parts["dice_ref"] = float(d.detach())
        parts["ce_ref"] = float(c.detach())
    aux_logits = out.get("aux_logits")
    if aux_logits is not None:
        d2, c2 = dice_ce_term(aux_logits, _masks(batch, "aux"), smooth)
        if d2 is not None:
            total = total + wa * (wd * d2 + wc * c2)
            parts["dice_aux"] = float(d2.detach())
            parts["ce_aux"] = float(c2.detach())
    if not parts:  # no labels at all in this batch: keep the graph valid with a zero loss
        total = total + 0.0 * ref_logits.float().sum()
    parts["loss"] = float(total.detach())
    return total, parts
