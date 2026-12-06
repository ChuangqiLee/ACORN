"""Evidential losses for K families x R regions, registered by
importing :mod:`anvs.models.tandem.evidential_k` or :mod:`anvs.models.baselines.evidential_tensor_k`.

The evidential terms of :mod:`anvs.losses_evidential` (Sensoy et al., NeurIPS 2018; the two-source definitions, keys in the
sibling block ``loss.evidential`` validated by :func:`anvs.losses_evidential.evid_params`) applied per region and averaged
over the R regions:

``terms = w_src      * mean_i sum_{f used in i} mean_r L_evid(alpha_f,r, y_r)      (per-source opinions)
        + w_fused    * mean_i mean_r L_evid(alpha_fused,r, y_r)                     (fused opinion, from out['evid'] b/d/u)
        + w_fused_seg * mean_r (Dice + BCE)(p_fused,r, y_r)                         (batch soft Dice + mean BCE, p = alpha+/S)``

over the samples with reference labels (``ref['region_masks']`` [R,Z,H,W]; R = 1: ``ref['mask']``), on the reference
grid. ``L_evid`` = balanced (``balance``) risk (``digamma`` / ``mse``) + ``lambda_t`` x the closed-form KL; ``lambda_t``
annealed through the model's ``evid_step`` (``out['evid']['step']``). With R = 1 and K = 2 every term equals the two-source
``losses_evidential`` term on the same tensors (tested). Float32, autocast disabled.

Registered losses: ``'tandem_k_evidential'`` = ``losses_tandem_k.tandem_k_loss`` + the terms (a full retraining with the
layer; ``loss.params`` = the ``tandem_k`` keys) and ``'evidential_k'`` = the terms alone (tensor wrapper configs). The
frozen-head trainer (:mod:`anvs.train_heads`, K datasets) always optimises :func:`evidential_loss_k` = the terms alone.
Logged parts: ``evid_src_<f>`` (per used family), ``evid_fused``, ``evid_kl``, ``evid_lambda``, ``evid_fused_seg``,
``evid_u_fg`` / ``evid_conflict_fg`` (mean fused uncertainty / total conflict on the foreground voxels; diagnostics).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from . import losses_tandem as LT
from . import losses_tandem_k as LTK
from .losses import register_loss
from .losses_evidential import _crop5, evid_params, evidential_terms, kl_lambda
from .models.tandem.evidential import opinion_to_alpha

__all__ = ["tandem_k_evidential_loss", "evidential_k_loss", "evidential_loss_k", "fused_expected_nll_k"]


def _rmean(vals: Sequence[torch.Tensor]) -> torch.Tensor:
    return vals[0] if len(vals) == 1 else torch.stack(list(vals)).mean()


def _labels(sample: Dict[str, Any], R: int) -> Optional[torch.Tensor]:
    return LTK.region_masks_of(sample, R)


@register_loss("tandem_k_evidential")
def tandem_k_evidential_loss(out: Dict[str, Any], batch: List[Dict[str, Any]], cfg: Dict[str, Any]
                             ) -> Tuple[torch.Tensor, Dict[str, float]]:
    """``tandem_k`` loss + the K evidential terms; float32, autocast disabled."""
    total, parts = LTK.tandem_k_loss(out, batch, cfg)
    with torch.autocast(device_type=out["ref_logits"].device.type, enabled=False):
        return _evidential_k(total, parts, out, batch, cfg)


@register_loss("evidential_k")
def evidential_k_loss(out: Dict[str, Any], batch: List[Dict[str, Any]], cfg: Dict[str, Any]
                      ) -> Tuple[torch.Tensor, Dict[str, float]]:
    """The K evidential terms alone (registered name of :func:`evidential_loss_k`)."""
    return evidential_loss_k(out, batch, cfg)


def evidential_loss_k(out: Dict[str, Any], batch: List[Dict[str, Any]], cfg: Dict[str, Any]
                      ) -> Tuple[torch.Tensor, Dict[str, float]]:
    """The evidential terms alone (frozen-backbone head training, :mod:`anvs.train_heads`); float32."""
    zero = out["ref_logits"].new_zeros((), dtype=torch.float32)
    with torch.autocast(device_type=out["ref_logits"].device.type, enabled=False):
        return _evidential_k(zero, {}, out, batch, cfg)


def _terms(a_pos: torch.Tensor, a_neg: torch.Tensor, y: torch.Tensor, kind: str, bal: str, lam: float,
           kls: List[float]) -> torch.Tensor:
    """mean over regions r of (risk_r + lam * KL_r) of ``[1,R,...]`` Dirichlet parameters vs ``y`` ``[1,R,...]``."""
    vals = []
    for r in range(int(y.shape[1])):
        risk, kl = evidential_terms(a_pos[:, r:r + 1], a_neg[:, r:r + 1], y[:, r:r + 1], kind, bal)
        vals.append(risk + lam * kl)
        kls.append(float(kl.detach()))
    return _rmean(vals)


def _evidential_k(total: torch.Tensor, parts: Dict[str, float], out: Dict[str, Any], batch: List[Dict[str, Any]],
                  cfg: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, float]]:
    p = evid_params(cfg)
    ev = out.get("evid")
    if ev is None or "families" not in ev:
        raise ValueError("the K evidential losses need out['evid'] of a K evidential model (tandem_k_evidential / "
                         "tensor_evidential_k)")
    if abs(float(ev.get("eps", p["conflict_eps"])) - p["conflict_eps"]) > 1e-12:
        raise ValueError(f"loss.evidential.conflict_eps {p['conflict_eps']} != model evid_conflict_eps {ev.get('eps')}")
    ref_logits: torch.Tensor = out["ref_logits"]
    dev = ref_logits.device
    B = len(batch)
    fams: Sequence[str] = tuple(ev["families"])
    R = int(ev["b"].shape[1])
    # list models give per-sample ref_shapes; tensor models (padded batch) are cropped to each sample's labels, which
    # pad_stack places at the low corner (as anvs.losses_evidential)
    shapes = out.get("ref_shapes") or [
        tuple((_labels(s, R).shape if _labels(s, R) is not None else ref_logits.shape)[-3:]) for s in batch]
    lam = kl_lambda(int(ev.get("step", 0)), p, cfg)
    kind, bal = p["evid_loss"], p["balance"]
    src_terms: List[torch.Tensor] = []
    fused_terms: List[torch.Tensor] = []
    per_src: Dict[str, List[float]] = {f: [] for f in fams}
    kls: List[float] = []
    seg_logits: List[torch.Tensor] = []
    seg_masks: List[torch.Tensor] = []
    u_fg: List[float] = []
    c_fg: List[float] = []
    for b in range(B):
        m = _labels(batch[b], R)
        if m is None:
            continue
        rs = shapes[b]
        y = m.to(dev).reshape(1, R, *(int(v) for v in rs[-3:])) > 0
        acc = None
        for k, f in enumerate(fams):
            e = ev["e"].get(f)
            if e is None or not ev["present"][b][k]:
                continue
            ef = _crop5(e, b, rs)                                      # [1,2R,...]
            lf = _terms(ef[:, 0::2] + 1.0, ef[:, 1::2] + 1.0, y, kind, bal, lam, kls)
            acc = lf if acc is None else acc + lf
            per_src[f].append(float(lf.detach()))
        if acc is not None:
            src_terms.append(acc)
        o = (_crop5(ev["b"], b, rs), _crop5(ev["d"], b, rs), _crop5(ev["u"], b, rs))
        a_p, a_n = opinion_to_alpha(o)
        fused_terms.append(_terms(a_p, a_n, y, kind, bal, lam, kls))
        seg_logits.append((torch.log(a_p) - torch.log(a_n))[0])      # [R,...]; sigmoid = alpha+ / S = p_fused
        seg_masks.append(m)
        ct = _crop5(ev["conflict_total"], b, rs).detach()
        for r in range(R):
            yr = y[:, r:r + 1]
            if bool(yr.any()):
                u_fg.append(float(o[2][:, r:r + 1].detach()[yr].mean()))
                c_fg.append(float(ct[:, r:r + 1][yr].mean()))
    if not fused_terms:  # nothing labelled: the incoming total unchanged
        return total, parts
    total = total.float()
    if src_terms and p["w_src"] > 0:
        total = total + p["w_src"] * torch.stack(src_terms).mean()
    lf = torch.stack(fused_terms).mean()
    if p["w_fused"] > 0:
        total = total + p["w_fused"] * lf
    segs = []
    for r in range(R):
        rd = LT._dice_ce([sl[r:r + 1] for sl in seg_logits], [mm[r:r + 1] for mm in seg_masks], 1.0)
        if rd is not None:
            segs.append(rd[0] + rd[1])
    seg = _rmean(segs) if segs else None
    if seg is not None and p["w_fused_seg"] > 0:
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


@torch.no_grad()
def fused_expected_nll_k(maps: Dict[str, Any], e: Dict[str, torch.Tensor], labels: torch.Tensor,
                         kind: str = "digamma", balance: str = "pos_neg") -> Dict[str, float]:
    """Validation score of one case (the two-source selection criterion, per region): the balanced risk WITHOUT the KL term
    (``digamma``: the expected negative log-likelihood ``psi(S) - psi(alpha_y)``), mean over the R regions, of the fused
    opinion (``nll_fused``, from ``maps`` b / d / u ``[1,R,Z,H,W]``) and of each used family's opinion (``nll_<f>``,
    from ``e[f]`` ``[1,2R,Z,H,W]``); ``labels`` = the reference region masks ``[R,Z,H,W]`` on the same grid."""
    u = maps["u"]
    R = int(u.shape[1])
    y = labels.to(u.device).reshape(1, R, *u.shape[-3:]) > 0
    a_p, a_n = opinion_to_alpha((maps["b"].float(), maps["d"].float(), u.float()))

    def nll(ap: torch.Tensor, an: torch.Tensor) -> float:
        return float(_rmean([evidential_terms(ap[:, r:r + 1], an[:, r:r + 1], y[:, r:r + 1], kind, balance)[0]
                             for r in range(R)]))

    res = {"nll_fused": nll(a_p, a_n)}
    for f, t in e.items():
        if t is not None:
            t = t.float()
            res[f"nll_{f}"] = nll(t[:, 0::2] + 1.0, t[:, 1::2] + 1.0)
    return res
