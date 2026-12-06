"""Frozen evidential (Dirichlet) observation heads on top of a dual tensor model. Registered as
``'tensor_evidential'`` (configs list this module in ``extra_imports``).

``model.params``: ``base`` = the wrapped model's ``{'name', 'params'}`` (a ``dual_resampled`` tensor model, input
``[B,2,Z,H,W]`` with family slots ch0 = T1, ch1 = T2, zero channel = family absent); ``feat_module`` = dotted name (inside
the base model) of the module whose INPUT are the full-resolution decoder features (``net.head`` for ``unet3d_aniso``);
``feat_channels``; ``evid_hidden`` / ``evid_bias_init`` / ``evid_max`` / ``evid_combine`` / ``evid_conflict_eps`` as
in :class:`anvs.models.tandem.evidential.TandemEConfig` (the fused opinion is always the combination of the per-source
opinions, i.e. ``evid_fused_from='sources'``; every head input is detached).

Forward: the base model's own pass (its outputs are returned unchanged, so the point prediction is the base model's),
then per family f present in the batch one more pass with the OTHER family's channel zeroed (the channel-zeroed input the
model was trained with under sequence dropout), under ``no_grad``; ``EvidenceHead_f`` reads the captured features of
that pass. A family whose channel is zero in a sample gets the vacuous opinion there. Extra outputs: ``out['evid']``
(same structure as TandemENet's, for :mod:`anvs.losses_evidential`) and the 5-D tensors ``evid_e_t1``, ``evid_e_t2``
(``[B,2,...]``, zeros = absent), ``evid_b``, ``evid_d``, ``evid_u``, ``evid_conflict`` (``[B,1,...]``), which
sliding-window inference stitches (a weighted mean of opinions is an opinion). The base parameters are meant to be
frozen (anvs.train_heads loads the base checkpoint and trains the heads only).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from ..registry import build_model, register_model
from ..tandem.evidential import (COMBINE_RULES, EvidenceHead, evidence_maps, ds_combine, opinion, source_conflict,
                                 summarise_evidence)
from ..tandem.wsa import FAMILIES
from ._common import crop_volume, symmetric_pad_amounts

__all__ = ["TensorEvidWrapper", "build_tensor_evidential", "PARAM_KEYS"]

PARAM_KEYS = ("base", "feat_module", "feat_channels", "evid_hidden", "evid_bias_init", "evid_max", "evid_combine",
              "evid_conflict_eps")


class TensorEvidWrapper(nn.Module):
    expects_tensor = True

    def __init__(self, base: nn.Module, feat_module: str, feat_channels: int, hidden: int = 16, bias_init: float = -2.0,
                 e_max: float = 1.0e4, combine: str = "ds", conflict_eps: float = 1.0e-6) -> None:
        super().__init__()
        if combine not in COMBINE_RULES:
            raise ValueError(f"evid_combine must be one of {COMBINE_RULES}, got {combine!r}")
        self.base = base
        self.feat_module_name = str(feat_module)
        self._feat_mod = dict(base.named_modules())[self.feat_module_name]   # KeyError on a wrong name
        for k in ("size_divisor", "input_multiple", "min_size", "in_channels"):
            if hasattr(base, k):
                setattr(self, k, getattr(base, k))
        if int(getattr(base, "in_channels", 2)) != 2:
            raise ValueError("tensor_evidential needs a dual (2-channel family-slot) base model")
        self.combine, self.eps = combine, float(conflict_eps)
        with torch.random.fork_rng(devices=[]):
            self.evid_heads = nn.ModuleDict({f: EvidenceHead(int(feat_channels), int(hidden), float(bias_init),
                                                             float(e_max)) for f in FAMILIES})
        self.register_buffer("evid_step", torch.zeros((), dtype=torch.long))

    def separate_clip_params(self) -> List[nn.Parameter]:
        return list(self.evid_heads.parameters())

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        cap: List[torch.Tensor] = []
        h = self._feat_mod.register_forward_pre_hook(lambda _m, a: cap.append(a[0]))
        try:
            self.base(x)
        finally:
            h.remove()
        return cap[-1]

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        if self.training:
            with torch.no_grad():
                self.evid_step.add_(1)
        cap: List[torch.Tensor] = []
        h = self._feat_mod.register_forward_pre_hook(lambda _m, a: cap.append(a[0]))
        try:
            out = self.base(x)
        finally:
            h.remove()
        shape = tuple(x.shape[2:])
        pads = symmetric_pad_amounts(shape, getattr(self.base, "input_multiple", (1, 1, 1)),
                                     getattr(self.base, "min_size", (1, 1, 1)))
        with torch.no_grad():
            nz = (x != 0).flatten(2).any(-1)                     # [B, 2] family present per sample
        B = x.shape[0]
        ev: Dict[str, Optional[torch.Tensor]] = {}
        for c, f in enumerate(FAMILIES):
            if not bool(nz[:, c].any()):
                ev[f] = None
                continue
            with torch.no_grad():
                if bool(nz[:, 1 - c].any()):
                    xf = x.clone()
                    xf[:, 1 - c] = 0
                    feat = self._features(xf)
                else:
                    feat = cap[-1]
            e = crop_volume(self.evid_heads[f](feat.detach()), pads, shape)
            ev[f] = e * nz[:, c].view(B, 1, 1, 1, 1).to(e.dtype)   # absent in a sample -> zero evidence (vacuous)
        like = out["ref_logits"]
        zeros2 = torch.zeros(B, 2, *like.shape[2:], device=like.device, dtype=torch.float32)
        e1 = ev["t1"] if ev["t1"] is not None else zeros2
        e2 = ev["t2"] if ev["t2"] is not None else zeros2
        o1, o2 = opinion(e1), opinion(e2)
        C = source_conflict(o1, o2)
        if self.combine == "ds":
            (b, d, u), _ = ds_combine(o1, o2, self.eps)               # zero evidence = vacuous = identity
        else:                                                         # mean over the PRESENT opinions
            m1 = nz[:, 0].view(B, 1, 1, 1, 1).float()
            m2 = nz[:, 1].view(B, 1, 1, 1, 1).float()
            n = (m1 + m2).clamp_min(1.0)
            b = (o1[0] * m1 + o2[0] * m2) / n
            d = (o1[1] * m1 + o2[1] * m2) / n
            u = torch.where((m1 + m2) > 0, (o1[2] * m1 + o2[2] * m2) / n, torch.ones_like(o1[2]))
        out = dict(out)
        out.update(evid_e_t1=e1, evid_e_t2=e2, evid_b=b, evid_d=d, evid_u=u, evid_conflict=C)
        out["evid"] = {"e_t1": ev["t1"], "e_t2": ev["t2"], "e_m": None, "b": b, "d": d, "u": u, "conflict": C,
                       "present": [(bool(nz[i, 0]), bool(nz[i, 1])) for i in range(B)], "pseudo": [False] * B,
                       "step": int(self.evid_step.item()), "combine": self.combine, "eps": self.eps,
                       "fused_from": "sources"}
        return out

    @torch.no_grad()
    def evidential_summary(self, out: Dict[str, Any], sample: Dict[str, Any], index: int = 0
                           ) -> Optional[Dict[str, Any]]:
        maps = evidence_maps(out, index, sample)
        return None if maps is None else summarise_evidence(maps, sample)


@register_model("tensor_evidential")
def build_tensor_evidential(params: Optional[Dict[str, Any]] = None) -> TensorEvidWrapper:
    p = dict(params or {})
    bad = sorted(set(p) - set(PARAM_KEYS))
    if bad:
        raise ValueError(f"unknown tensor_evidential params {bad}; known: {list(PARAM_KEYS)}")
    base = build_model(dict(p["base"]))
    if not getattr(base, "expects_tensor", False):
        raise ValueError("tensor_evidential wraps tensor models (expects_tensor = True)")
    return TensorEvidWrapper(base, p.get("feat_module", "net.head"), int(p.get("feat_channels", 32)),
                             int(p.get("evid_hidden", 16)), float(p.get("evid_bias_init", -2.0)),
                             float(p.get("evid_max", 1.0e4)), str(p.get("evid_combine", "ds")),
                             float(p.get("evid_conflict_eps", 1.0e-6)))


from ... import losses_evidential as _losses_evidential  # noqa: E402,F401  (registers the 'tandem_evidential' loss)
