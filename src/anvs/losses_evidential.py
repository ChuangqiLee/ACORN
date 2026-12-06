"""Training loss of the evidential (Dirichlet) heads on TANDEM, registered as ``'tandem_evidential'`` (importing
:mod:`anvs.models.tandem.evidential` registers it).

``total = tandem_loss(out, batch, cfg)                                    (unchanged TANDEM terms, loss.params)
        + w_src      * mean_i sum_{f present in i} L_evid(alpha_f, y_ref)    (per-source opinions)
        + w_fused    * mean_i L_evid(alpha_fused, y_ref)                     (fused opinion, from out['evid'] b/d/u)
        + w_fused_seg * (Dice + BCE)(p_fused, y_ref)                         (batch soft Dice + mean BCE, p = alpha+/S)``

over the samples with a ref mask, on the ref grid (``y_ref`` = the reference label). ``L_evid`` (Sensoy et al., NeurIPS
2018) per voxel: ``'digamma'`` = ``psi(S) - psi(alpha_y)`` (Bayes risk of the cross-entropy) or ``'mse'`` =
``sum_j (y_j - p_j)^2 + p_j (1 - p_j) / (S + 1)``, plus ``lambda_t * KL(Dir(alpha~) || Dir(1))`` with
``alpha~ = y + (1 - y) * alpha`` (the true-class evidence removed); for two classes ``alpha~ = (1, a)`` with ``a`` the
wrong-class parameter and the KL is exactly ``ln a + 1/a - 1`` (computed in this closed form, stable for large ``a``).
``lambda_t = kl_weight * min(1, evid_step / (kl_anneal_epochs * train.iters_per_epoch))`` with ``evid_step`` the
model buffer counted on teacher passes (``out['evid']['step']``). Voxel averaging ``balance='pos_neg'``: mean over the
tumour voxels + mean over the background voxels (each when present; the convention of the occupancy MSE in
:mod:`anvs.losses_tandem`), ``'none'``: plain voxel mean. Everything in float32 with autocast disabled.

Keys live in the sibling block ``loss.evidential`` (never in ``loss.params``, which the TANDEM loss validates);
unknown keys raise. ``conflict_eps`` must equal the model's ``evid_conflict_eps`` (the clamp of ``1 - C`` used in the
model's combination). Logged parts (added to the TANDEM parts): ``evid_src_t1``, ``evid_src_t2``, ``evid_fused``
(L_evid values incl. the weighted KL), ``evid_kl`` (unweighted balanced KL, mean over the opinions evaluated),
``evid_lambda``, ``evid_fused_seg``, ``evid_u_fg`` / ``evid_conflict_fg`` (mean fused uncertainty mass / per-source
conflict on the tumour voxels; diagnostics, no gradient).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from . import losses_tandem as LT
from .losses import register_loss
from .models.tandem.evidential import opinion, opinion_to_alpha

__all__ = ["EVID_DEFAULTS", "evid_params", "kl_lambda", "evidential_terms", "tandem_evidential_loss", "evidential_loss",
           "fused_expected_nll"]

EVID_DEFAULTS: Dict[str, Any] = {"w_src": 1.0, "w_fused": 1.0, "w_fused_seg": 1.0, "evid_loss": "digamma",
                                 "kl_weight": 1.0, "kl_anneal_epochs": 10, "balance": "pos_neg", "conflict_eps": 1.0e-6}
EVID_LOSSES = ("digamma", "mse")
BALANCE = ("pos_neg", "none")


def evid_params(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Validated ``loss.evidential`` with defaults filled (unknown keys raise)."""
    raw = dict(((cfg or {}).get("loss") or {}).get("evidential") or {})
    unknown = sorted(set(raw) - set(EVID_DEFAULTS))
    if unknown:
        raise ValueError(f"unknown loss.evidential keys {unknown}; known: {sorted(EVID_DEFAULTS)}")
    p = dict(EVID_DEFAULTS, **raw)
    for k in ("w_src", "w_fused", "w_fused_seg", "kl_weight", "kl_anneal_epochs", "conflict_eps"):
        p[k] = float(p[k])
        if not p[k] >= 0.0:
            raise ValueError(f"loss.evidential.{k} must be >= 0, got {raw.get(k)!r}")
    if p["evid_loss"] not in EVID_LOSSES:
        raise ValueError(f"loss.evidential.evid_loss must be one of {EVID_LOSSES}, got {p['evid_loss']!r}")
    if p["balance"] not in BALANCE:
        raise ValueError(f"loss.evidential.balance must be one of {BALANCE}, got {p['balance']!r}")
    return p


def kl_lambda(step: int, p: Dict[str, Any], cfg: Dict[str, Any]) -> float:
    """Annealed KL weight ``kl_weight * min(1, step / (kl_anneal_epochs * iters_per_epoch))``."""
    ipe = int(((cfg or {}).get("train") or {}).get("iters_per_epoch") or 500)
    n = float(p["kl_anneal_epochs"]) * ipe
    if n <= 0:
        return float(p["kl_weight"])
    return float(p["kl_weight"]) * min(1.0, float(step) / n)


def _balanced(v: torch.Tensor, y: torch.Tensor, balance: str) -> torch.Tensor:
    if balance == "none":
        return v.mean()
    out = v.new_zeros(())
    if bool(y.any()):
        out = out + v[y].mean()
    if bool((~y).any()):
        out = out + v[~y].mean()
    return out


def evidential_terms(a_pos: torch.Tensor, a_neg: torch.Tensor, y: torch.Tensor, kind: str, balance: str
                     ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Balanced (risk, KL) of Dirichlet parameters ``(a_pos, a_neg)`` vs the boolean label ``y`` (same shapes)."""
    a_pos, a_neg = a_pos.float(), a_neg.float()
    S = a_pos + a_neg
    if kind == "digamma":
        risk = torch.digamma(S) - torch.where(y, torch.digamma(a_pos), torch.digamma(a_neg))
    else:  # 'mse' (Sensoy eq. 5, two classes: both class terms are equal)
        pp = a_pos / S
        yf = y.float()
        risk = 2.0 * (yf - pp) ** 2 + 2.0 * pp * (1.0 - pp) / (S + 1.0)
    a_w = torch.where(y, a_neg, a_pos)
    kl = torch.log(a_w) + 1.0 / a_w - 1.0
    return _balanced(risk, y, balance), _balanced(kl, y, balance)


def _crop5(t: torch.Tensor, b: int, shape: Sequence[int]) -> torch.Tensor:
    z, h, w = (int(v) for v in shape[-3:])
    return t[b:b + 1, :, :z, :h, :w].float()


@register_loss("tandem_evidential")
def tandem_evidential_loss(out: Dict[str, Any], batch: List[Dict[str, Any]], cfg: Dict[str, Any]
                           ) -> Tuple[torch.Tensor, Dict[str, float]]:
    """TANDEM loss + the evidential terms (see the module docstring); float32, autocast disabled."""
    total, parts = LT.tandem_loss(out, batch, cfg)
    with torch.autocast(device_type=out["ref_logits"].device.type, enabled=False):
        return _evidential(total, parts, out, batch, cfg)


def evidential_loss(out: Dict[str, Any], batch: List[Dict[str, Any]], cfg: Dict[str, Any]
                    ) -> Tuple[torch.Tensor, Dict[str, float]]:
    """The evidential terms alone (frozen-backbone head training, :mod:`anvs.train_heads`): ``(total, parts)`` with
    ``total = w_src * ... + w_fused * ... + w_fused_seg * ...`` as above (no TANDEM terms); float32, autocast disabled."""
    zero = out["ref_logits"].new_zeros((), dtype=torch.float32)
    with torch.autocast(device_type=out["ref_logits"].device.type, enabled=False):
        return _evidential(zero, {}, out, batch, cfg)


@torch.no_grad()
def fused_expected_nll(maps: Dict[str, Any], mask: torch.Tensor, kind: str = "digamma", balance: str = "pos_neg"
                       ) -> Dict[str, float]:
    """Validation score of one case (``maps`` = :func:`anvs.models.tandem.evidential.evidence_maps`, ``mask`` the ref
    label on the same grid): the balanced risk WITHOUT the KL term (``digamma``: the expected negative log-likelihood
    ``E_Dir[-log p_y] = psi(S) - psi(alpha_y)``) of the fused opinion (``nll_fused``) and of each present source
    (``nll_t1`` / ``nll_t2``)."""
    y = mask.to(maps["u"].device).reshape(maps["u"].shape) > 0
    a_p, a_n = opinion_to_alpha((maps["b"], maps["d"], maps["u"]))
    res = {"nll_fused": float(evidential_terms(a_p, a_n, y, kind, balance)[0])}
    for f in ("t1", "t2"):
        e = maps.get(f"e_{f}")
        if e is not None:
            res[f"nll_{f}"] = float(evidential_terms(e[:, 0:1] + 1.0, e[:, 1:2] + 1.0, y, kind, balance)[0])
    return res


def _evidential(total: torch.Tensor, parts: Dict[str, float], out: Dict[str, Any], batch: List[Dict[str, Any]],
                cfg: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, float]]:
    p = evid_params(cfg)
    ev = out.get("evid")
    if ev is None:
        raise ValueError("loss 'tandem_evidential' needs a model output with out['evid'] (model 'tandem_evidential')")
    if abs(float(ev.get("eps", p["conflict_eps"])) - p["conflict_eps"]) > 1e-12:
        raise ValueError(f"loss.evidential.conflict_eps {p['conflict_eps']} != model evid_conflict_eps {ev.get('eps')}")
    ref_logits: torch.Tensor = out["ref_logits"]
    dev = ref_logits.device
    B = len(batch)
    # list-batch models give per-sample ref_shapes; tensor models (padded batch) are cropped to each sample's mask, which
    # pad_stack places at the low corner (a crop smaller than data.patch keeps its own size)
    shapes = out.get("ref_shapes") or [
        tuple((LT._mask(s, "ref").shape if LT._mask(s, "ref") is not None else ref_logits.shape)[-3:]) for s in batch]
    lam = kl_lambda(int(ev.get("step", 0)), p, cfg)
    kind, bal = p["evid_loss"], p["balance"]
    src_terms: List[torch.Tensor] = []     # per sample: sum over present sources
    fused_terms: List[torch.Tensor] = []
    per_src: Dict[str, List[float]] = {"t1": [], "t2": []}
    kls: List[float] = []
    seg_logits: List[Optional[torch.Tensor]] = []
    seg_masks: List[Optional[torch.Tensor]] = []
    u_fg: List[float] = []
    c_fg: List[float] = []
    for b in range(B):
        m = LT._mask(batch[b], "ref")
        if m is None:
            continue
        rs = shapes[b]
        y = m.to(dev).reshape(1, 1, *(int(v) for v in rs[-3:])) > 0
        acc = None
        for i, f in enumerate(("t1", "t2")):
            e = ev.get(f"e_{f}")
            if not ev["present"][b][i] or e is None:
                continue
            ef = _crop5(e, b, rs)
            r, k = evidential_terms(ef[:, 0:1] + 1.0, ef[:, 1:2] + 1.0, y, kind, bal)
            lf = r + lam * k
            acc = lf if acc is None else acc + lf
            per_src[f].append(float(lf.detach()))
            kls.append(float(k.detach()))
        if acc is not None:
            src_terms.append(acc)
        o = (_crop5(ev["b"], b, rs), _crop5(ev["d"], b, rs), _crop5(ev["u"], b, rs))
        a_p, a_n = opinion_to_alpha(o)
        r, k = evidential_terms(a_p, a_n, y, kind, bal)
        fused_terms.append(r + lam * k)
        kls.append(float(k.detach()))
        seg_logits.append((torch.log(a_p) - torch.log(a_n))[0])     # sigmoid(.) = alpha+ / S = p_fused
        seg_masks.append(m)
        if bool(y.any()):
            u_fg.append(float(o[2].detach()[y].mean()))
            c_fg.append(float(_crop5(ev["conflict"], b, rs).detach()[y].mean()))
    if not fused_terms:  # nothing labelled: TANDEM total unchanged (it already keeps the graph valid)
        return total, parts
    total = total.float()
    if src_terms and p["w_src"] > 0:
        total = total + p["w_src"] * torch.stack(src_terms).mean()
    lf = torch.stack(fused_terms).mean()
    if p["w_fused"] > 0:
        total = total + p["w_fused"] * lf
    seg = None
    rd = LT._dice_ce(seg_logits, seg_masks, 1.0)
    if rd is not None:
        seg = rd[0] + rd[1]
        if p["w_fused_seg"] > 0:
            total = total + p["w_fused_seg"] * seg
    for f, v in per_src.items():
        if v:
            parts[f"evid_src_{f}"] = float(sum(v) / len(v))
    parts["evid_fused"] = float(lf.detach())
    parts["evid_kl"] = float(sum(kls) / len(kls)) if kls else 0.0
    parts["evid_lambda"] = float(lam)
    if seg is not None:
        parts["evid_fused_seg"] = float(seg.detach())
    if u_fg:
        parts["evid_u_fg"] = float(sum(u_fg) / len(u_fg))
        parts["evid_conflict_fg"] = float(sum(c_fg) / len(c_fg))
    parts["loss"] = float(total.detach())
    return total, parts
