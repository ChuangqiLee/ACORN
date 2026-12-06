"""Frozen evidential (Dirichlet) observation heads on top of a K-channel tensor model. Registered as
``'tensor_evidential_k'``: the K-family generalisation of :mod:`.evidential_tensor`, which is unchanged.

``model.params``: ``base`` = the wrapped model's ``{'name', 'params'}`` (a ``kfam_resampled`` tensor model, input
``[B,K,Z,H,W]`` with channel k = ``families[k]`` on the reference grid, zero channel = family absent or withheld, output
``ref_logits`` ``[B,R,...]``); ``families`` (canonical order, = the dataset's) and ``regions`` (the R output channels);
``feat_module`` = dotted name (inside the base model) of the module whose INPUT are the full-resolution decoder features
(``net.head`` for ``unet3d_aniso``); ``feat_channels``; ``evid_hidden`` / ``evid_bias_init`` / ``evid_max`` /
``evid_combine`` / ``evid_conflict_eps`` as in :class:`anvs.models.tandem.evidential_k.TandemKEConfig` (the fused
opinion is always the combination of the per-source opinions; every head input is detached).

Forward (training of the heads): the base model's own pass (its outputs are returned unchanged), then per family f
present in the batch one more pass with every OTHER channel zeroed (the single-source input the dropout model was
trained with under uniform subset dropout), under ``no_grad``; ``EvidenceHeadK_f`` (2R outputs) reads the captured
features. A family whose channel is zero in a sample is vacuous there (zero evidence). Fused opinion = sequential
Dempster's rule over the K families (vacuous = exact identity) or the mean of the present opinions (``'average'``);
conflicts as :mod:`anvs.models.tandem.evidential_k` (pairwise mean over the PRESENT pairs of each sample). Extra
outputs: ``out['evid']`` (the structure of ``TandemKENet``, for :mod:`anvs.losses_evidential_k`) and the 5-D keys
``evid_e_<f>`` / ``evid_b`` / ``evid_d`` / ``evid_u`` / ``evid_conflict_total`` / ``evid_conflict_pair_mean`` /
``evid_conflict_pair_max``.

Evaluation (``anvs.evaluate_kfam``): the fused logits of a subset are computed by :attr:`point_model` (= the base
model, the backbone's own sliding-window path, so masks and volumes are the backbone's by construction); the per-source
evidence of each available family is computed ONCE per case by :meth:`source_evidence` on the single-family input
(sliding window, the stitched evidence is a weighted mean of evidence) and combined per subset
(:meth:`summary_from_evidence`).
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

import torch
import torch.nn as nn

from ..registry import build_model, register_model
from ..tandem.evidential import COMBINE_RULES
from ..tandem.evidential_k import (EvidenceHeadK, combine_opinions_k, opinion_k, pairwise_conflicts,
                                   summarise_evidence_k, total_conflict)
from ._common import crop_volume, symmetric_pad_amounts

__all__ = ["TensorEvidWrapperK", "build_tensor_evidential_k", "PARAM_KEYS"]

PARAM_KEYS = ("base", "families", "regions", "feat_module", "feat_channels", "evid_hidden", "evid_bias_init",
              "evid_max", "evid_combine", "evid_conflict_eps")


class TensorEvidWrapperK(nn.Module):
    expects_tensor = True

    def __init__(self, base: nn.Module, families: Sequence[str], regions: Sequence[str], feat_module: str = "net.head",
                 feat_channels: int = 32, hidden: int = 16, bias_init: float = -2.0, e_max: float = 1.0e4,
                 combine: str = "ds", conflict_eps: float = 1.0e-6) -> None:
        super().__init__()
        if combine not in COMBINE_RULES:
            raise ValueError(f"evid_combine must be one of {COMBINE_RULES}, got {combine!r}")
        self.base = base
        self.feat_module_name = str(feat_module)
        fm = self._feat                                         # raises on a wrong name
        for k in ("size_divisor", "input_multiple", "min_size", "in_channels"):
            if hasattr(base, k):
                setattr(self, k, getattr(base, k))
        self.families = tuple(str(f) for f in families)
        self.regions = tuple(str(r) for r in regions)
        K, R = len(self.families), len(self.regions)
        if K < 2 or len(set(self.families)) != K:
            raise ValueError(f"tensor_evidential_k needs >= 2 unique families, got {self.families}")
        if int(getattr(base, "in_channels", K)) != K:
            raise ValueError(f"base model has {getattr(base, 'in_channels', None)} input channels for families "
                             f"{self.families}")
        if isinstance(fm, nn.Conv3d):
            if fm.in_channels != int(feat_channels) or fm.out_channels != R:
                raise ValueError(f"feat_module {feat_module}: Conv3d {fm.in_channels}->{fm.out_channels}, expected "
                                 f"{feat_channels}->{R} (feat_channels -> regions)")
        self.combine, self.eps = combine, float(conflict_eps)
        with torch.random.fork_rng(devices=[]):
            self.evid_heads = nn.ModuleDict({f: EvidenceHeadK(int(feat_channels), R, int(hidden), float(bias_init),
                                                              float(e_max)) for f in self.families})
        self.register_buffer("evid_step", torch.zeros((), dtype=torch.long))

    @property
    def _feat(self) -> nn.Module:
        return self.base.get_submodule(self.feat_module_name)

    @property
    def point_model(self) -> nn.Module:
        """The model whose logits are the reported masks and volumes (the frozen base model)."""
        return self.base

    def separate_clip_params(self) -> List[nn.Parameter]:
        return list(self.evid_heads.parameters())

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        cap: List[torch.Tensor] = []
        h = self._feat.register_forward_pre_hook(lambda _m, a: cap.append(a[0]))
        try:
            self.base(x)
        finally:
            h.remove()
        return cap[-1]

    def _pads(self, shape: Sequence[int]):
        return symmetric_pad_amounts(shape, getattr(self.base, "input_multiple", (1, 1, 1)),
                                     getattr(self.base, "min_size", (1, 1, 1)))

    def source_evidence(self, x: torch.Tensor, family: str) -> torch.Tensor:
        """Evidence ``[B,2R,...]`` (float32, cropped to ``x``) of ``family`` from the base pass on ``x``, which must be
        the single-family input (every other channel zero; the caller zeroes them). Features detached; call under
        ``no_grad`` for evaluation."""
        shape = tuple(x.shape[2:])
        with torch.no_grad():
            feat = self._features(x)
        return crop_volume(self.evid_heads[family](feat.detach()), self._pads(shape), shape)

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        if self.training:
            with torch.no_grad():
                self.evid_step.add_(1)
        cap: List[torch.Tensor] = []
        h = self._feat.register_forward_pre_hook(lambda _m, a: cap.append(a[0]))
        try:
            out = self.base(x)
        finally:
            h.remove()
        shape = tuple(x.shape[2:])
        pads = self._pads(shape)
        with torch.no_grad():
            nz = (x != 0).flatten(2).any(-1)                     # [B, K] family present per sample
        B, K = int(x.shape[0]), len(self.families)
        ev: Dict[str, Optional[torch.Tensor]] = {}
        for c, f in enumerate(self.families):
            if not bool(nz[:, c].any()):
                ev[f] = None
                continue
            others = [k for k in range(K) if k != c]
            with torch.no_grad():
                if bool(nz[:, others].any()):
                    xf = torch.zeros_like(x)
                    xf[:, c] = x[:, c]
                    feat = self._features(xf)
                else:
                    feat = cap[-1]
            e = crop_volume(self.evid_heads[f](feat.detach()), pads, shape)
            ev[f] = e * nz[:, c].view(B, 1, 1, 1, 1).to(e.dtype)   # absent in a sample -> zero evidence (vacuous)
        like = out["ref_logits"]
        R = len(self.regions)
        zeros = torch.zeros(B, 2 * R, *like.shape[2:], device=like.device, dtype=torch.float32)
        es = {f: (ev[f] if ev[f] is not None else zeros) for f in self.families}
        ops = [opinion_k(es[f]) for f in self.families]
        (b, d, u), cs = combine_opinions_k(ops, "ds", self.eps)          # vacuous opinions: exact identity
        if self.combine == "average":                                     # mean over the PRESENT opinions
            msk = [nz[:, k].view(B, 1, 1, 1, 1).float() for k in range(K)]
            n = sum(msk).clamp_min(1.0)
            b = sum(o[0] * mk for o, mk in zip(ops, msk)) / n
            d = sum(o[1] * mk for o, mk in zip(ops, msk)) / n
            u = torch.where(sum(msk) > 0, sum(o[2] * mk for o, mk in zip(ops, msk)) / n, torch.ones_like(ops[0][2]))
        C = total_conflict(cs, b)
        Cm, Cx = pairwise_conflicts(ops, b, present=nz)
        out = dict(out)
        for f in self.families:
            out[f"evid_e_{f}"] = es[f]
        out.update(evid_b=b, evid_d=d, evid_u=u, evid_conflict_total=C, evid_conflict_pair_mean=Cm,
                   evid_conflict_pair_max=Cx)
        out["evid"] = {"e": ev, "b": b, "d": d, "u": u, "conflict_total": C, "conflict_pair_mean": Cm,
                       "conflict_pair_max": Cx,
                       "present": [tuple(bool(nz[i, k]) for k in range(K)) for i in range(B)],
                       "families": self.families, "regions": self.regions, "step": int(self.evid_step.item()),
                       "combine": self.combine, "eps": self.eps, "fused_from": "sources"}
        return out

    @torch.no_grad()
    def summary_from_evidence(self, e: Mapping[str, torch.Tensor], sample: Dict[str, Any]) -> Dict[str, Any]:
        """Rows and per-region columns of one subset of one case from the per-source evidence ``e`` ``{f: [1,2R,Z,H,W]}``
        of the families of that subset (:func:`anvs.models.tandem.evidential_k.summarise_evidence_k`)."""
        used = [f for f in self.families if e.get(f) is not None]
        return summarise_evidence_k(e, used, self.families, self.regions, sample, self.combine, self.eps)


@register_model("tensor_evidential_k")
def build_tensor_evidential_k(params: Optional[Dict[str, Any]] = None) -> TensorEvidWrapperK:
    p = dict(params or {})
    bad = sorted(set(p) - set(PARAM_KEYS))
    if bad:
        raise ValueError(f"unknown tensor_evidential_k params {bad}; known: {list(PARAM_KEYS)}")
    for k in ("base", "families", "regions"):
        if not p.get(k):
            raise ValueError(f"tensor_evidential_k needs params.{k}")
    base = build_model(dict(p["base"]))
    if not getattr(base, "expects_tensor", False):
        raise ValueError("tensor_evidential_k wraps tensor models (expects_tensor = True)")
    return TensorEvidWrapperK(base, list(p["families"]), list(p["regions"]), p.get("feat_module", "net.head"),
                              int(p.get("feat_channels", 32)), int(p.get("evid_hidden", 16)),
                              float(p.get("evid_bias_init", -2.0)), float(p.get("evid_max", 1.0e4)),
                              str(p.get("evid_combine", "ds")), float(p.get("evid_conflict_eps", 1.0e-6)))


from ... import losses_evidential_k as _losses_evidential_k  # noqa: E402,F401  (registers the K evidential losses)
