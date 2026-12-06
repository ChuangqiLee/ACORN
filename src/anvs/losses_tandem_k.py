"""``tandem_k`` loss of the K-family backbone (ACORN-K), registered in :mod:`anvs.losses`.

``total, parts = anvs.losses.compute(out, batch, cfg)`` with ``out`` from :class:`anvs.models.tandem.tandem_k.TandemKNet`
(``ref_logits [B,R,Z,H,W]`` on the reference grid) and the reference labels ``ref['region_masks'] [R,Z,H,W]`` (R = 1:
``ref['mask']`` when ``region_masks`` is absent). Float32, autocast disabled. Every term is per region and reuses the
two-source building blocks of :mod:`anvs.losses_tandem` (``_dice_ce``, ``pole_weights``, ``ds_targets``,
``occupancy_censored_loss``, ``_occ_mse``):

``seg``      per region c: ``dice_weight * Dice + ce_weight * BCE`` of ``ref_logits[:, c]`` vs ``region_masks[c]`` (batch
             Dice over the labelled samples; pole weights per region mask, z-crop edges skipped), weighted mean over
             regions (``region_weights``, normalised; default uniform), times ``w_ref``. Parts ``seg_ref``,
             ``dice_<region>``, ``ce_<region>``.
``seg_ds``   per region on the max-pooled region masks (``ds_weights`` 0.5, 0.25 for strides 2, 4), mean over regions,
             added as ``w_ref * w_k * seg_k`` (parts ``ds_seg``, ``ds_seg_s2``, ``ds_seg_s4``).
``occ``      per region: the exact balanced MSE on ``ref['occ'] [R,...]`` when given, else the interval-censored loss on
             each region mask; mean over regions, then over samples (``w_occ``).
``occ_gate`` optional (``occ_gate_weight`` > 0): occupancy outside the region logits, per region.
``ssn_nll``  ``ssn_samples`` antithetic samples of the R-channel logits (:func:`heads_k.ssn_sample_k`); the
             log-likelihood is summed over regions and voxels and normalised by V = R x voxels:
             ``-(logsumexp_k ll_k - log K) / V``.

Dropped from ``tandem`` (no aux grid, no raters on public data): ``seg_aux``, ``rater_D2``, ``consistency``. With R = 1
(rater off, no aux) every term equals the corresponding ``tandem`` term (tested). Parameters: the ``tandem`` keys that
remain meaningful plus ``region_weights``; ``aux_weight`` / ``w_aux`` (merged in by the base config) are accepted and
ignored; any other key raises.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from . import losses_tandem as LT
from .losses import register_loss
from .models.tandem.heads_k import ssn_sample_k

__all__ = ["tandem_k_loss", "ref_seg_loss", "region_masks_of", "DEFAULTS"]

DEFAULTS: Dict[str, Any] = {
    "w_ref": 1.0, "dice_weight": 1.0, "ce_weight": 1.0, "smooth": 1.0,
    "w_occ": 1.0, "occ_interior": 0.9, "occ_margin": 0.0, "occ_mid_weight": 0.0,
    "occ_gate_weight": 0.0, "occ_gate_margin": 2.0,
    "w_ssn": 1.0, "ssn_samples": 16, "ds_weights": (0.5, 0.25),
    "pole_weight": 1.0, "pole_slices": 1, "region_weights": None,
}
_IGNORED = ("aux_weight", "w_aux")


def params(cfg: Dict[str, Any]) -> Dict[str, Any]:
    user = dict(((cfg or {}).get("loss") or {}).get("params") or {})
    for k in _IGNORED:
        user.pop(k, None)
    unknown = sorted(set(user) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"unknown tandem_k loss params {unknown}; known: {sorted(DEFAULTS)}")
    p = dict(DEFAULTS)
    p.update(user)
    if not 0.0 <= float(p["occ_margin"]) < 0.4:
        raise ValueError("occ_margin must be in [0, 0.4)")
    return p


def region_masks_of(sample: Dict[str, Any], R: int) -> Optional[torch.Tensor]:
    """``[R,Z,H,W]`` reference region masks (None for an unlabelled sample)."""
    ref = sample.get("ref") or {}
    rm = ref.get("region_masks")
    if rm is not None:
        if int(rm.shape[0]) != R:
            raise ValueError(f"{sample.get('case_id')}: region_masks has {rm.shape[0]} channels, logits {R}")
        return rm
    m = ref.get("mask")
    if m is not None and R == 1:
        return m.reshape(1, *m.shape[-3:])
    return None


def _weights(p: Dict[str, Any], R: int) -> List[float]:
    w = p.get("region_weights")
    if w is None:
        return [1.0 / R] * R
    w = [float(v) for v in w]
    if len(w) != R or min(w) < 0 or sum(w) <= 0:
        raise ValueError(f"region_weights must be {R} non-negative values with a positive sum, got {w}")
    return [v / sum(w) for v in w]


def _wmean(vals: List[torch.Tensor], ws: List[float]) -> torch.Tensor:
    if len(vals) == 1:
        return vals[0]
    t = torch.tensor(ws, dtype=torch.float32, device=vals[0].device)
    return (torch.stack(vals) * t).sum() / t.sum()


def _pole_w(batch: Sequence[Dict[str, Any]], masks: Sequence[Optional[torch.Tensor]], p: Dict[str, Any]):
    """Per-sample pole weights of one region (``losses_tandem.ref_pole_weights`` on that region's masks)."""
    return LT.ref_pole_weights(batch, masks, p)


def _seg_terms(logits: List[torch.Tensor], rms: List[Optional[torch.Tensor]], batch: Sequence[Dict[str, Any]],
               p: Dict[str, Any], R: int, names: Sequence[str], parts: Optional[Dict[str, float]]
               ) -> Tuple[Optional[torch.Tensor], List[Optional[List[Optional[torch.Tensor]]]]]:
    w = _weights(p, R)
    vals, ws, poles = [], [], []
    for c in range(R):
        lc = [lg[c:c + 1] for lg in logits]
        mc = [None if m is None else m[c:c + 1] for m in rms]
        pw = _pole_w(batch, mc, p)
        poles.append(pw)
        r = LT._dice_ce(lc, mc, p["smooth"], pw)
        if r is None:
            continue
        seg = p["dice_weight"] * r[0] + p["ce_weight"] * r[1]
        vals.append(seg)
        ws.append(w[c])
        if parts is not None:
            parts[f"dice_{names[c]}"] = float(r[0].detach())
            parts[f"ce_{names[c]}"] = float(r[1].detach())
    return (_wmean(vals, ws) if vals else None), poles


def _names(out: Dict[str, Any], R: int) -> List[str]:
    reg = list(out.get("regions") or [])
    return reg if len(reg) == R else [f"r{c}" for c in range(R)]


@register_loss("tandem_k")
def tandem_k_loss(out: Dict[str, Any], batch: List[Dict[str, Any]], cfg: Dict[str, Any]
                  ) -> Tuple[torch.Tensor, Dict[str, float]]:
    dev_type = out["ref_logits"].device.type
    with torch.autocast(device_type=dev_type, enabled=False):
        return _tandem_k_loss(out, batch, cfg)


def _tandem_k_loss(out: Dict[str, Any], batch: List[Dict[str, Any]], cfg: Dict[str, Any]
                   ) -> Tuple[torch.Tensor, Dict[str, float]]:
    p = params(cfg)
    ref_logits: torch.Tensor = out["ref_logits"]
    dev = ref_logits.device
    B, R = len(batch), int(ref_logits.shape[1])
    names = _names(out, R)
    shapes = out.get("ref_shapes") or [tuple(ref_logits.shape[-3:])] * B
    total = ref_logits.new_zeros((), dtype=torch.float32)
    parts: Dict[str, float] = {}
    rms = [region_masks_of(s, R) for s in batch]
    lgs = [LT._crop(ref_logits[b], shapes[b]) for b in range(B)]

    seg, poles = _seg_terms(lgs, rms, batch, p, R, names, parts)
    if seg is not None:
        total = total + p["w_ref"] * seg
        parts["seg_ref"] = float(seg.detach())

    ds_logits = out.get("ds_logits")
    if ds_logits is not None:
        weights = [float(v) for v in p["ds_weights"]]
        if len(weights) != len(ds_logits):
            raise ValueError(f"ds_weights has {len(weights)} entries for {len(ds_logits)} deep-supervision levels")
        acc = None
        wr = _weights(p, R)
        for k, (lg, wk) in enumerate(zip(ds_logits, weights), start=1):
            if lg is None or wk == 0.0:
                continue
            s = 2 ** k
            vals, ws = [], []
            for c in range(R):
                lgs_k, gts = [], []
                for b, m in enumerate(rms):
                    if m is None:
                        lgs_k.append(None)
                        gts.append(None)
                        continue
                    z, h, w_ = (int(v) for v in shapes[b][-3:])
                    lgs_k.append(LT._crop(lg[b, c:c + 1], (z, -(-h // s), -(-w_ // s))))
                    gts.append(LT.ds_targets(m[c:c + 1].to(dev), (z, h, w_), k))
                r = LT._dice_ce(lgs_k, gts, p["smooth"], poles[c])
                if r is None:
                    continue
                vals.append(p["dice_weight"] * r[0] + p["ce_weight"] * r[1])
                ws.append(wr[c])
            if not vals:
                continue
            segk = _wmean(vals, ws)
            total = total + p["w_ref"] * wk * segk
            parts[f"ds_seg_s{s}"] = float(segk.detach())
            acc = wk * segk.detach() if acc is None else acc + wk * segk.detach()
        if acc is not None:
            parts["ds_seg"] = float(acc)

    occ_logits = out.get("occ_logits")
    if occ_logits is not None and p["w_occ"] > 0:
        occs: List[torch.Tensor] = []
        for b, s in enumerate(batch):
            x = LT._crop(occ_logits[b], shapes[b])  # [R,Z,H,W]
            tgt = (s.get("ref") or {}).get("occ")
            per = []
            if tgt is not None:
                t = tgt.reshape(R, *x.shape[-3:]) if tgt.numel() == x.numel() else None
                if t is None:
                    raise ValueError(f"ref['occ'] {tuple(tgt.shape)} does not match occupancy logits {tuple(x.shape)}")
                for c in range(R):
                    per.append(LT._occ_mse(torch.sigmoid(x[c].float()), t[c]))
            elif rms[b] is not None:
                for c in range(R):
                    m = rms[b][c].to(dev).reshape(x.shape[-3:]) > 0
                    per.append(LT.occupancy_censored_loss(x[c], m, p["occ_interior"], p["occ_margin"],
                                                          p["occ_mid_weight"]))
            if per:
                occs.append(torch.stack(per).mean())
        if occs:
            o = torch.stack(occs).mean()
            total = total + p["w_occ"] * o
            parts["occ"] = float(o.detach())

    if occ_logits is not None and float(p["occ_gate_weight"]) > 0:
        gates = [LT.occupancy_gate_penalty(LT._crop(occ_logits[b], shapes[b]), LT._crop(ref_logits[b], shapes[b]),
                                           float(p["occ_gate_margin"])) for b in range(B)]
        g = torch.stack(gates).mean()
        total = total + float(p["occ_gate_weight"]) * g
        parts["occ_gate"] = float(g.detach())

    ssn = out.get("ssn")
    if ssn is not None and p["w_ssn"] > 0:
        K = int(p["ssn_samples"])
        nlls: List[torch.Tensor] = []
        for b in range(B):
            if rms[b] is None:
                continue
            rs = tuple(shapes[b])
            eta = ssn_sample_k(ssn, K, index=b, out_shape=rs)  # [K,1,R,Z,H,W]
            y = rms[b].to(dev, torch.float32).reshape(1, 1, R, *rs).expand_as(eta)
            ll = -F.binary_cross_entropy_with_logits(eta, y, reduction="none").flatten(1).sum(1)  # [K]
            V = float(y[0].numel())
            nlls.append(-(torch.logsumexp(ll, dim=0) - math.log(K)) / V)
        if nlls:
            n = torch.stack(nlls).mean()
            total = total + p["w_ssn"] * n
            parts["ssn_nll"] = float(n.detach())

    if not parts:
        total = total + 0.0 * ref_logits.float().sum()
    parts["loss"] = float(total.detach())
    return total, parts


def ref_seg_loss(out: Dict[str, Any], batch: Sequence[Dict[str, Any]], cfg: Dict[str, Any],
                 idx: Optional[Sequence[int]] = None) -> Optional[torch.Tensor]:
    """The ``seg`` term alone (mean over regions, pole weights as in the loss) over the samples ``idx`` (all when
    None); the L_seg of the cross-input distillation hinge (``anvs.distill.ref_seg_loss`` dispatches here). None when none is labelled."""
    p = params(cfg)
    ref_logits: torch.Tensor = out["ref_logits"]
    R = int(ref_logits.shape[1])
    shapes = out.get("ref_shapes") or [tuple(ref_logits.shape[-3:])] * ref_logits.shape[0]
    sel = list(range(len(batch))) if idx is None else [int(i) for i in idx]
    with torch.autocast(device_type=ref_logits.device.type, enabled=False):
        lgs = [LT._crop(ref_logits[b], shapes[b]) for b in sel]
        sub = [batch[b] for b in sel]
        rms = [region_masks_of(s, R) for s in sub]
        seg, _ = _seg_terms(lgs, rms, sub, p, R, _names(out, R), None)
    return seg
