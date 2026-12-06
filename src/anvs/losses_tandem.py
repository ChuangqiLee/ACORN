"""TANDEM training loss, registered as ``'tandem'`` in :mod:`anvs.losses`.

``total, parts = anvs.losses.compute(out, batch, cfg)`` with ``cfg['loss'] = {'name': 'tandem', 'params': {...}}`` and
``out`` the output dict of :class:`anvs.models.tandem.TandemNet`. Terms (each skipped when its inputs are absent):

``seg_ref``      soft Dice + BCE of ``ref_logits`` vs ``ref.mask`` on the ref grid (batch Dice over the labelled samples)
``seg_aux``      the same for ``aux_logits`` vs ``aux.mask`` on the aux grid
``seg_ds``       (deep supervision; only when ``out['ds_logits']`` is not None) ``w_ref * sum_k ds_weights[k-1] *
                 (dice_weight * Dice + ce_weight * BCE)(ds_logits[k-1], GT_k)``, k = 1, 2 (in-plane strides 2, 4); ``GT_k`` =
                 the ref mask max-pooled ``(1, 2^k, 2^k)`` (``ceil_mode``: grid ``(Z, ceil(H/2^k), ceil(W/2^k))``). Same
                 masking as ``seg_ref`` (labelled ref samples only, batch Dice, no FOV / sequence-dropout mask); the main term
                 keeps weight 1 (the DS terms are added). Parts ``ds_seg`` (weighted sum), ``ds_seg_s2``, ``ds_seg_s4``.
``pole``         (default OFF: ``pole_weight: 1.0`` leaves the loss unchanged bit-for-bit) the BCE terms of
                 ``seg_ref`` and of the DS terms multiply the per-voxel weights by ``pole_weight`` on the pole slices of each
                 labelled ref mask (first and last z-slice containing GT, +- ``pole_slices`` neighbours; :func:`pole_weights`);
                 Dice unchanged. A pole on the boundary of a training z-slab crop (``meta['z_crop']`` set) is a crop edge,
                 not an anatomical pole, and is skipped. The DS targets keep the z index (in-plane pooling only), so the same
                 per-slice vector serves all three terms.
``rater_D2``     ``lambda_D * mean(D^2)`` over the rater offset maps (``lambda_D_region: all`` = every voxel; ``band`` =
                 union of the label dilated by ``band_px`` in-plane)
``consistency``  ``w_consistency * mean((sigmoid(ref_logits) - warp(sigmoid(aux_logits)))^2)`` on ref-grid voxels where the
                 ref label and the warped aux label agree and the aux field of view covers the voxel. The warp uses the
                 model's effective aux->ref map (detached). With ``consistency_unlabelled: true`` samples whose aux has no
                 mask use every in-FOV voxel (semi-supervised second-rater constraint).
``occ``          sub-slice occupancy on the ref grid. Exact fractional targets (``ref.occ``, thick-slab simulation): MSE,
                 balanced between voxels with target > 0 and the rest. Binary masks: interval-censored targets along z per
                 (x, y) column -- interior labelled slices (labelled above and below) ``o >= occ_interior`` (0.9),
                 terminal labelled slices ``o > 0.5``, the first unlabelled slice beyond a terminal slice ``o < 0.5``,
                 every other voxel ``o = 0`` (BCE). The hinges are *one-sided BCE* (``BCE(x, b) - H(b)`` where the bound is
                 violated, 0 otherwise): same feasible set as a hinge on ``o`` but with a gradient that does not vanish
                 when the sigmoid saturates. Out-of-volume neighbours count as equal to the slice itself. Censored and
                 BCE-to-0 voxels are averaged separately and summed (class balance).
``occ_gate``     (switch, default OFF: ``occ_gate_weight: 0``) ``occ_gate_weight * mean(o * (1 - sigmoid(L + occ_gate_margin)))``
                 with ``o`` = sigmoid(occ_logits) and ``L`` = ``latent_logits`` on the ref grid (mean over the ref voxels of each
                 sample, averaged over the batch): penalises occupancy outside the latent tumour (soft ``o <= sigmoid(L + margin)``;
                 targets background leakage of the whole-volume occupancy sum).
                 Gradient flows into both heads (``L`` is not detached).
``ssn_nll``      SSN Monte-Carlo NLL with ``ssn_samples`` (16, antithetic) samples of the ref-rater observation
                 ``eta_k + D_ref`` vs the ref mask: ``-(logsumexp_k sum_v log p(y_v | eta_kv) - log K) / V``.

``parts`` holds python floats for logging (same convention as ``anvs.losses_generic``), including ``loss``.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .losses import register_loss
from .models.tandem.heads import ssn_sample
from .models.tandem.wsa import inv_affine, theta_from_voxel_map, warp

__all__ = ["tandem_loss", "ds_targets", "pole_weights", "ref_pole_weights", "occupancy_targets", "occupancy_censored_loss", "one_sided_bce", "occupancy_gate_penalty",
           "DEFAULTS"]

DEFAULTS: Dict[str, Any] = {
    "w_ref": 1.0, "w_aux": 1.0, "dice_weight": 1.0, "ce_weight": 1.0, "smooth": 1.0,
    "lambda_D": 0.1, "lambda_D_region": "all", "band_px": 2,
    "w_consistency": 0.2, "consistency_unlabelled": False,
    "w_occ": 1.0, "occ_interior": 0.9, "occ_margin": 0.0, "occ_mid_weight": 0.0,
    "occ_gate_weight": 0.0, "occ_gate_margin": 2.0,  # switch (off by default)
    "w_ssn": 1.0, "ssn_samples": 16,
    "ds_weights": (0.5, 0.25),  # deep supervision (stride 2, 4); used only when the model outputs ds_logits
    "pole_weight": 1.0, "pole_slices": 1,  # pole-slice BCE weighting (1.0 = off)
}


#: keys of the generic ``dice_ce`` loss that configs/base.yaml deep-merges into every experiment; ``aux_weight`` is an
#: alias of ``w_aux`` (``w_aux`` wins when both are given)
_ALIASES = {"aux_weight": "w_aux"}


def _params(cfg: Dict[str, Any]) -> Dict[str, Any]:
    user = dict(((cfg or {}).get("loss") or {}).get("params") or {})
    for alias, key in _ALIASES.items():
        if alias in user:
            v = user.pop(alias)
            user.setdefault(key, v)
    unknown = sorted(set(user) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"unknown tandem loss params {unknown}; known: {sorted(DEFAULTS)}")
    p = dict(DEFAULTS)
    p.update(user)
    return p


def _crop(t: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
    z, h, w = (int(v) for v in shape[-3:])
    if t.shape[-3] < z or t.shape[-2] < h or t.shape[-1] < w:
        raise ValueError(f"tensor {tuple(t.shape)} smaller than target {tuple(shape)}")
    return t[..., :z, :h, :w]


def _mask(sample: Dict[str, Any], part: str) -> Optional[torch.Tensor]:
    d = sample.get(part)
    return None if d is None else d.get("mask")


def _dice_ce(logits: List[torch.Tensor], masks: List[Optional[torch.Tensor]], smooth: float,
             weights: Optional[List[Optional[torch.Tensor]]] = None) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Batch soft Dice loss and mean BCE over the samples that have a mask (logits/masks per sample, same shape).

    ``weights`` (pole weighting; None = unweighted): per-sample BCE weights broadcastable to the logits
    (``[1, Z, 1, 1]``) or None; the BCE stays normalised by the voxel count, Dice is unweighted."""
    inter = denom = bce = None
    nvox = 0
    for j, (lg, m) in enumerate(zip(logits, masks)):
        if m is None or lg is None:
            continue
        lg = lg.float()
        tg = m.to(device=lg.device, dtype=torch.float32).reshape(lg.shape)
        pr = torch.sigmoid(lg)
        i, d = (pr * tg).sum(), pr.sum() + tg.sum()
        wb = None if weights is None else weights[j]
        if wb is None:
            b = F.binary_cross_entropy_with_logits(lg, tg, reduction="sum")
        else:
            b = F.binary_cross_entropy_with_logits(lg, tg, weight=wb.to(device=lg.device, dtype=torch.float32),
                                                   reduction="sum")
        inter = i if inter is None else inter + i
        denom = d if denom is None else denom + d
        bce = b if bce is None else bce + b
        nvox += tg.numel()
    if inter is None:
        return None
    dice = 1.0 - (2.0 * inter + smooth) / (denom + smooth)
    return dice, bce / max(nvox, 1)


def pole_weights(mask: torch.Tensor, pole_slices: int = 1, pole_weight: float = 1.0, z_cropped: bool = False
                 ) -> Optional[torch.Tensor]:
    """Per-slice BCE weights ``[1, Z, 1, 1]`` (float32) of a ref mask ``[.., Z, H, W]``: ``pole_weight`` on the slices
    ``[z0 - k, z0 + k]`` and ``[z1 - k, z1 + k]`` (clipped; ``z0`` / ``z1`` = first / last slice with GT, ``k`` =
    ``pole_slices``), 1 elsewhere. ``z_cropped`` (training z-slab crop): a pole on slab index 0 or ``Z - 1`` is a crop
    edge and is skipped. ``None`` without GT or when no slice is weighted."""
    k = int(pole_slices)
    if k < 0:
        raise ValueError(f"pole_slices must be >= 0, got {pole_slices}")
    m = mask.reshape(-1, *mask.shape[-3:]) > 0
    Z = int(m.shape[-3])
    zs = torch.nonzero(m.any(dim=-1).any(dim=-1).any(dim=0)).flatten()
    if zs.numel() == 0:
        return None
    w = torch.ones(Z, dtype=torch.float32, device=mask.device)
    hit = False
    for z in sorted({int(zs.min()), int(zs.max())}):
        if z_cropped and z in (0, Z - 1):
            continue
        w[max(z - k, 0): min(z + k + 1, Z)] = float(pole_weight)
        hit = True
    return w.view(1, Z, 1, 1) if hit else None


def ref_pole_weights(batch: Sequence[Dict[str, Any]], ref_masks: Sequence[Optional[torch.Tensor]], p: Dict[str, Any]
                     ) -> Optional[List[Optional[torch.Tensor]]]:
    """Per-sample pole weights for ``seg_ref`` / DS (``None`` when ``pole_weight == 1``: unweighted)."""
    pw = float(p.get("pole_weight", 1.0))
    if pw == 1.0:
        return None
    if pw < 0:
        raise ValueError(f"pole_weight must be >= 0, got {pw}")
    res: List[Optional[torch.Tensor]] = []
    for s, m in zip(batch, ref_masks):
        if m is None:
            res.append(None)
            continue
        meta = s.get("meta") if isinstance(s, dict) else None
        zc = isinstance(meta, dict) and meta.get("z_crop") is not None
        res.append(pole_weights(m, int(p.get("pole_slices", 1)), pw, z_cropped=zc))
    return res


def _entropy(b: float) -> float:
    if b <= 0.0 or b >= 1.0:
        return 0.0
    return -(b * math.log(b) + (1.0 - b) * math.log(1.0 - b))


def one_sided_bce(x: torch.Tensor, bound: float, lower: bool) -> torch.Tensor:
    """Per-voxel censored loss on logits ``x``: ``BCE(x, bound) - H(bound)`` where ``sigmoid(x)`` violates the bound
    (``lower=True``: requires ``o >= bound``; ``False``: ``o <= bound``), else 0. Continuous, zero on the feasible set."""
    val = F.softplus(x) - bound * x - _entropy(bound)
    viol = (x < math.log(bound / (1.0 - bound))) if lower else (x > math.log(bound / (1.0 - bound)))
    return torch.where(viol, val.clamp_min(0.0), torch.zeros_like(val))


def occupancy_targets(mask: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Interval-censoring categories along z for a binary mask ``[Z,H,W]`` (bool tensors of the same shape).

    ``interior``: labelled with labelled neighbours above and below; ``terminal``: labelled, not interior;
    ``beyond``: unlabelled with a labelled z-neighbour in the same (x, y) column; ``other``: the rest.
    Out-of-volume neighbours replicate the edge slice.
    """
    m = mask.bool()
    prev = torch.cat([m[:1], m[:-1]], dim=0)
    nxt = torch.cat([m[1:], m[-1:]], dim=0)
    interior = m & prev & nxt
    terminal = m & ~interior
    beyond = ~m & (prev | nxt)
    other = ~m & ~beyond
    return {"interior": interior, "terminal": terminal, "beyond": beyond, "other": other}


def occupancy_censored_loss(x: torch.Tensor, mask: torch.Tensor, interior: float = 0.9, margin: float = 0.0,
                            mid_weight: float = 0.0) -> torch.Tensor:
    """Interval-censored occupancy loss for logits ``x`` ``[Z,H,W]`` and a binary mask ``[Z,H,W]`` (see module doc)."""
    x = x.float()
    cat = occupancy_targets(mask)
    lo_t, hi_b = 0.5 + margin, 0.5 - margin
    cens = (one_sided_bce(x, interior, True) * cat["interior"] + one_sided_bce(x, lo_t, True) * cat["terminal"]
            + one_sided_bce(x, hi_b, False) * cat["beyond"])
    n_c = (cat["interior"] | cat["terminal"] | cat["beyond"]).sum()
    n_o = cat["other"].sum()
    loss = x.new_zeros(())
    if n_c > 0:
        loss = loss + cens.sum() / n_c
        if mid_weight > 0:
            mids = ((0.5 * (interior + 1.0), cat["interior"]), (0.5 * (lo_t + 1.0), cat["terminal"]),
                    (0.5 * hi_b, cat["beyond"]))
            pull = sum(((F.softplus(x) - b * x - _entropy(b)) * c).sum() for b, c in mids)
            loss = loss + mid_weight * pull / n_c
    if n_o > 0:
        loss = loss + (F.softplus(x) * cat["other"]).sum() / n_o
    return loss


def _occ_mse(o: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    t = target.to(device=o.device, dtype=torch.float32).reshape(o.shape)
    err = (o.float() - t) ** 2
    pos = t > 0
    loss = o.new_zeros((), dtype=torch.float32)
    if pos.any():
        loss = loss + err[pos].mean()
    if (~pos).any():
        loss = loss + err[~pos].mean()
    return loss


def occupancy_gate_penalty(occ_logits: torch.Tensor, latent_logits: torch.Tensor, margin: float = 2.0
                           ) -> torch.Tensor:
    """``mean(o * (1 - sigmoid(L + margin)))`` with ``o = sigmoid(occ_logits)`` (same shapes; float32). Zero where the
    occupancy is zero; small inside the latent tumour (``L >> 0``), ~``o`` far outside it (``L << 0``)."""
    o = torch.sigmoid(occ_logits.float())
    return (o * torch.sigmoid(-(latent_logits.float() + float(margin)))).mean()


def _band(mask: torch.Tensor, px: int) -> torch.Tensor:
    m = mask.float().reshape(1, 1, *mask.shape[-3:])
    k = 2 * int(px) + 1
    return F.max_pool3d(m, kernel_size=(1, k, k), stride=1, padding=(0, px, px))[0, 0] > 0


def ds_targets(mask: torch.Tensor, shape: Sequence[int], k: int) -> torch.Tensor:
    """Deep-supervision target of stride ``2**k``: the binary ref mask ``[.., Z, H, W]`` max-pooled ``(1, 2^k, 2^k)``
    (in-plane only, ``ceil_mode``) -> ``[1, Z, ceil(H/2^k), ceil(W/2^k)]`` float32."""
    z, h, w = (int(v) for v in shape[-3:])
    s = 2 ** int(k)
    m = mask.to(torch.float32).reshape(1, 1, z, h, w)
    return F.max_pool3d(m, kernel_size=(1, s, s), stride=(1, s, s), ceil_mode=True)[0]


def _deep_supervision(total: torch.Tensor, parts: Dict[str, float], ds_logits: Sequence[Optional[torch.Tensor]],
                      ref_masks: List[Optional[torch.Tensor]], ref_shapes: Sequence[Sequence[int]],
                      p: Dict[str, Any], dev: torch.device,
                      pole_w: Optional[List[Optional[torch.Tensor]]] = None) -> torch.Tensor:
    weights = [float(w) for w in p["ds_weights"]]
    if len(weights) != len(ds_logits):
        raise ValueError(f"ds_weights has {len(weights)} entries for {len(ds_logits)} deep-supervision levels")
    acc = None
    for k, (lg, w) in enumerate(zip(ds_logits, weights), start=1):
        if lg is None or w == 0.0:
            continue
        s = 2 ** k
        lgs: List[Optional[torch.Tensor]] = []
        gts: List[Optional[torch.Tensor]] = []
        for b, m in enumerate(ref_masks):
            if m is None:
                lgs.append(None)
                gts.append(None)
                continue
            z, h, wd = (int(v) for v in ref_shapes[b][-3:])
            lgs.append(_crop(lg[b], (z, -(-h // s), -(-wd // s))))
            gts.append(ds_targets(m.to(dev), (z, h, wd), k))
        r = _dice_ce(lgs, gts, p["smooth"], pole_w)  # pole weights [1, Z, 1, 1]: same z index on the DS grids
        if r is None:
            continue
        seg = p["dice_weight"] * r[0] + p["ce_weight"] * r[1]
        total = total + p["w_ref"] * w * seg
        parts[f"ds_seg_s{s}"] = float(seg.detach())
        acc = w * seg.detach() if acc is None else acc + w * seg.detach()
    if acc is not None:
        parts["ds_seg"] = float(acc)
    return total


@register_loss("tandem")
def tandem_loss(out: Dict[str, Any], batch: List[Dict[str, Any]], cfg: Dict[str, Any]
                ) -> Tuple[torch.Tensor, Dict[str, float]]:
    """TANDEM loss; returns ``(total, parts)`` (see module docstring). Computed in float32 with autocast disabled."""
    dev_type = out["ref_logits"].device.type
    with torch.autocast(device_type=dev_type, enabled=False):
        return _tandem_loss(out, batch, cfg)


def _tandem_loss(out: Dict[str, Any], batch: List[Dict[str, Any]], cfg: Dict[str, Any]
                 ) -> Tuple[torch.Tensor, Dict[str, float]]:
    p = _params(cfg)
    if not 0.0 <= float(p["occ_margin"]) < 0.4:
        raise ValueError("occ_margin must be in [0, 0.4)")
    ref_logits: torch.Tensor = out["ref_logits"]
    dev = ref_logits.device
    B = len(batch)
    ref_shapes = out.get("ref_shapes") or [tuple(ref_logits.shape[-3:])] * B
    aux_shapes = out.get("aux_shapes") or [None] * B
    aux_logits: Optional[torch.Tensor] = out.get("aux_logits")
    total = ref_logits.new_zeros((), dtype=torch.float32)
    parts: Dict[str, float] = {}

    ref_masks = [_mask(s, "ref") for s in batch]
    aux_masks = [_mask(s, "aux") for s in batch]
    ref_l = [_crop(ref_logits[b], ref_shapes[b]) for b in range(B)]
    aux_l: List[Optional[torch.Tensor]] = [
        (_crop(aux_logits[b], aux_shapes[b]) if (aux_logits is not None and aux_shapes[b] is not None) else None)
        for b in range(B)]

    # 1-2. per-sequence segmentation on native grids
    pole_w = ref_pole_weights(batch, ref_masks, p)  # None when pole_weight == 1 (unweighted)
    r = _dice_ce(ref_l, ref_masks, p["smooth"], pole_w)
    if r is not None:
        seg = p["dice_weight"] * r[0] + p["ce_weight"] * r[1]
        total = total + p["w_ref"] * seg
        parts.update(seg_ref=float(seg.detach()), dice_ref=float(r[0].detach()), ce_ref=float(r[1].detach()))
    ds_logits = out.get("ds_logits")
    if ds_logits is not None:  # deep supervision (absent / None: this block is skipped)
        total = _deep_supervision(total, parts, ds_logits, ref_masks, ref_shapes, p, dev, pole_w)
    r = _dice_ce([a for a in aux_l], [m if aux_l[i] is not None else None for i, m in enumerate(aux_masks)],
                 p["smooth"])
    if r is not None:
        seg = p["dice_weight"] * r[0] + p["ce_weight"] * r[1]
        total = total + p["w_aux"] * seg
        parts.update(seg_aux=float(seg.detach()), dice_aux=float(r[0].detach()), ce_aux=float(r[1].detach()))

    # 3. rater offset penalty
    rater = out.get("rater")
    if rater is not None and p["lambda_D"] > 0:
        pens: List[torch.Tensor] = []
        for key, shapes, masks in (("D_ref", ref_shapes, ref_masks), ("D_aux", aux_shapes, aux_masks)):
            D = rater.get(key)
            if D is None:
                continue
            for b in range(B):
                if shapes[b] is None:
                    continue
                d2 = _crop(D[b], shapes[b]).float() ** 2
                if p["lambda_D_region"] == "band" and masks[b] is not None:
                    band = _band(masks[b].to(dev), p["band_px"]).reshape(d2.shape)
                    if band.any():
                        pens.append(d2[band].mean())
                        continue
                pens.append(d2.mean())
        if pens:
            pen = torch.stack(pens).mean()
            total = total + p["lambda_D"] * pen
            parts["rater_D2"] = float(pen.detach())

    # 4. mutual consistency on the ref grid
    if p["w_consistency"] > 0 and aux_logits is not None:
        T_all = out.get("aux_to_ref_eff")
        cons: List[torch.Tensor] = []
        for b in range(B):
            if aux_l[b] is None or ref_masks[b] is None or T_all is None:
                continue
            if aux_masks[b] is None and not p["consistency_unlabelled"]:
                continue
            rs, as_ = tuple(ref_shapes[b]), tuple(aux_shapes[b])
            T = torch.as_tensor(T_all[b], dtype=torch.float64).detach().cpu()
            th = theta_from_voxel_map(inv_affine(T), rs, as_, 1)
            pa = torch.sigmoid(aux_l[b].float()).reshape(1, 1, *as_)
            ones = torch.ones_like(pa)
            stack = [pa, ones]
            if aux_masks[b] is not None:
                stack.append(aux_masks[b].to(dev, torch.float32).reshape(1, 1, *as_))
            w, _ = warp(torch.cat(stack, dim=1), th, rs)
            pa_ref, valid = w[:, 0:1], w[:, 1:2] > 0.5
            pr = torch.sigmoid(ref_l[b].float()).reshape(1, 1, *rs)
            if aux_masks[b] is not None:
                ya = w[:, 2:3] > 0.5
                yr = ref_masks[b].to(dev).reshape(1, 1, *rs) > 0
                region = valid & (ya == yr)
            else:
                region = valid
            n = region.sum()
            if n > 0:
                cons.append((((pr - pa_ref) ** 2) * region).sum() / n)
        if cons:
            c = torch.stack(cons).mean()
            total = total + p["w_consistency"] * c
            parts["consistency"] = float(c.detach())

    # 5. occupancy
    occ_logits = out.get("occ_logits")
    if occ_logits is not None and p["w_occ"] > 0:
        occs: List[torch.Tensor] = []
        for b, s in enumerate(batch):
            x = _crop(occ_logits[b], ref_shapes[b])[0]
            tgt = (s.get("ref") or {}).get("occ")
            if tgt is not None:
                occs.append(_occ_mse(torch.sigmoid(x.float()), tgt))
            elif ref_masks[b] is not None:
                m = ref_masks[b].to(dev).reshape(x.shape) > 0
                occs.append(occupancy_censored_loss(x, m, p["occ_interior"], p["occ_margin"], p["occ_mid_weight"]))
        if occs:
            o = torch.stack(occs).mean()
            total = total + p["w_occ"] * o
            parts["occ"] = float(o.detach())

    # 5b. occupancy gate (switch; default off): occupancy outside the latent tumour
    lat = out.get("latent_logits")
    if occ_logits is not None and lat is not None and float(p["occ_gate_weight"]) > 0:
        gates: List[torch.Tensor] = []
        for b in range(B):
            gates.append(occupancy_gate_penalty(_crop(occ_logits[b], ref_shapes[b]),
                                                _crop(lat[b], ref_shapes[b]), float(p["occ_gate_margin"])))
        g = torch.stack(gates).mean()
        total = total + float(p["occ_gate_weight"]) * g
        parts["occ_gate"] = float(g.detach())

    # 6. SSN Monte-Carlo NLL
    ssn = out.get("ssn")
    if ssn is not None and p["w_ssn"] > 0:
        K = int(p["ssn_samples"])
        nlls: List[torch.Tensor] = []
        D_ref = rater.get("D_ref") if rater is not None else None
        for b in range(B):
            if ref_masks[b] is None:
                continue
            rs = tuple(ref_shapes[b])
            eta = ssn_sample(ssn, K, index=b, out_shape=rs)  # [K,1,1,Z,H,W]
            if D_ref is not None:
                eta = eta + _crop(D_ref[b:b + 1], rs).float().unsqueeze(0)
            y = ref_masks[b].to(dev, torch.float32).reshape(1, 1, 1, *rs).expand_as(eta)
            ll = -F.binary_cross_entropy_with_logits(eta, y, reduction="none").flatten(1).sum(1)  # [K]
            V = float(y[0].numel())
            nlls.append(-(torch.logsumexp(ll, dim=0) - math.log(K)) / V)
        if nlls:
            n = torch.stack(nlls).mean()
            total = total + p["w_ssn"] * n
            parts["ssn_nll"] = float(n.detach())

    if not parts:  # nothing supervisable in this batch: keep the graph valid
        total = total + 0.0 * ref_logits.float().sum()
    parts["loss"] = float(total.detach())
    return total, parts
