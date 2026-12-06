"""K-family fusion on the reference grid (ACORN-K) and torch subset helpers.

``FusionBlockK`` is the K-family generalisation of ``wsa.FusionBlock`` (which is left unchanged, so two-source checkpoints keep
their state-dict shapes):

    slot_f = valid_f * F_f + (1 - valid_f) * a_f            a_f: learned, zero-initialised absent embedding per family
                                                            (absent / withheld family: slot = a_f, valid = 0)
    [v, g] = Conv1x1([slot_1..slot_K, valid_1..valid_K, zoff_1..zoff_K (wsa_z nearest only), e(c)]) -> 2C
    e(c)   = Embedding(2^K - 1, 8)[c - 1]  (avail_embed_mode 'subset', c = subset code)
             or the sum of K learned presence vectors ('additive'; generalises to subsets never seen in training)
    gate 'reliability' (default): r_f = Conv1x1([slot_f, valid_f, e]) -> 1 (zero init), w = softmax over the
             PRESENT families (absent ones get no logit and no gradient), base = sum_f w_f slot_f; one present family
             -> base = slot_f exactly
    gate 'none': base = mean of the present slots
    out = base + sigmoid(g) * v                                (proj bias zero-initialised)

At initialisation both gates give the mean of the present slots. The 1x1 projection is evaluated per slot (the K x C
concatenation is never materialised; an absent slot contributes the constant ``W_f a_f``), which equals the
concatenated convolution up to the floating-point summation order. The weight layout of ``proj`` is that of the
concatenation, so weights can be mapped from a ``FusionBlock`` (tested for K = 2).

Subset codes: bit k = ``families[k]`` (canonical order), code c = sum 2^k over the subset, embedding index c - 1.
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["subset_code", "subset_from_code", "n_subsets", "FusionBlockK"]


def subset_code(families: Sequence[str], keep: Iterable[str]) -> int:
    """Code c = sum 2^k over the families of ``keep`` (k = canonical index); raises on unknown families."""
    fams = list(families)
    ks = set(keep)
    bad = ks - set(fams)
    if bad:
        raise ValueError(f"unknown families {sorted(bad)}; expected a subset of {tuple(fams)}")
    return int(sum(1 << k for k, f in enumerate(fams) if f in ks))


def subset_from_code(families: Sequence[str], code: int) -> Tuple[str, ...]:
    return tuple(f for k, f in enumerate(families) if (int(code) >> k) & 1)


def n_subsets(K: int) -> int:
    return 2 ** int(K) - 1


class FusionBlockK(nn.Module):
    """Fuse the K family slots of one pyramid level on the reference grid (see the module docstring)."""

    GATES = ("none", "reliability")
    EMBED_MODES = ("subset", "additive")

    def __init__(self, ch: int, families: Sequence[str], avail_dim: int = 8, use_avail_embed: bool = True,
                 avail_embed_mode: str = "subset", zoff_channel: bool = False, gate: str = "reliability") -> None:
        super().__init__()
        if gate not in self.GATES:
            raise ValueError(f"FusionBlockK gate must be one of {self.GATES}, got {gate!r}")
        if avail_embed_mode not in self.EMBED_MODES:
            raise ValueError(f"avail_embed_mode must be one of {self.EMBED_MODES}, got {avail_embed_mode!r}")
        self.families: Tuple[str, ...] = tuple(families)
        if len(set(self.families)) != len(self.families) or not self.families:
            raise ValueError(f"families must be unique and non-empty, got {self.families}")
        K = len(self.families)
        self.ch, self.gate, self.embed_mode = int(ch), gate, avail_embed_mode
        self.absent = nn.ParameterDict({f: nn.Parameter(torch.zeros(ch)) for f in self.families})
        self.avail_dim = int(avail_dim) if use_avail_embed else 0
        if use_avail_embed:
            self.avail = nn.Embedding(n_subsets(K) if avail_embed_mode == "subset" else K, avail_dim)
        else:
            self.avail = None
        self.zoff_channel = bool(zoff_channel)
        self.cin = K * ch + K + (K if zoff_channel else 0) + self.avail_dim
        self.proj = nn.Conv3d(self.cin, 2 * ch, 1)
        nn.init.zeros_(self.proj.bias)
        if gate == "reliability":
            cin_r = ch + 1 + self.avail_dim
            self.rel = nn.ModuleDict({f: nn.Conv3d(cin_r, 1, 1) for f in self.families})
            for conv in self.rel.values():
                nn.init.zeros_(conv.weight)
                nn.init.zeros_(conv.bias)

    # ------------------------------------------------------------------------------------------------ layout helpers
    def col_slot(self, k: int) -> slice:
        return slice(k * self.ch, (k + 1) * self.ch)

    def col_valid(self, k: int) -> int:
        return len(self.families) * self.ch + k

    def col_zoff(self, k: int) -> int:
        return len(self.families) * (self.ch + 1) + k

    def col_embed(self) -> slice:
        K = len(self.families)
        s0 = K * (self.ch + 1) + (K if self.zoff_channel else 0)
        return slice(s0, s0 + self.avail_dim)

    def embed(self, codes: torch.Tensor) -> Optional[torch.Tensor]:
        """Availability embedding ``[B, A]`` of subset codes ``[B]`` (None without ``avail_embed``)."""
        if self.avail is None:
            return None
        codes = codes.to(self.avail.weight.device).long()
        if int(codes.min()) < 1 or int(codes.max()) > n_subsets(len(self.families)):
            raise ValueError(f"subset codes must be in 1..{n_subsets(len(self.families))}, got {codes.tolist()}")
        if self.embed_mode == "subset":
            return self.avail(codes - 1)
        bits = ((codes[:, None] >> torch.arange(len(self.families), device=codes.device)) & 1).to(self.avail.weight.dtype)
        return bits @ self.avail.weight

    def _reliability(self, f: str, slot: torch.Tensor, val: torch.Tensor, e: Optional[torch.Tensor]) -> torch.Tensor:
        conv = self.rel[f]
        wt = conv.weight.to(slot.dtype)
        r = F.conv3d(slot, wt[:, : self.ch], conv.bias.to(slot.dtype))
        r = r + val * wt[:, self.ch: self.ch + 1].reshape(1, 1, 1, 1, 1)
        if e is not None:
            r = r + (e @ wt[0, self.ch + 1:, 0, 0, 0]).view(-1, 1, 1, 1, 1)
        return r

    def absent_like(self, fam: str, ref: torch.Tensor) -> torch.Tensor:
        return self.absent[fam].to(ref.dtype).view(1, -1, 1, 1, 1).expand_as(ref)

    # ------------------------------------------------------------------------------------------------------ forward
    def forward(self, feats: Dict[str, Optional[torch.Tensor]], valid: Dict[str, Optional[torch.Tensor]],
                codes: torch.Tensor, zoff: Optional[Dict[str, Optional[torch.Tensor]]] = None) -> torch.Tensor:
        present = [f for f in self.families if feats.get(f) is not None]
        if not present:
            raise ValueError("FusionBlockK needs at least one present family")
        like = feats[present[0]]
        B, _, Z, H, W = like.shape
        Wt = self.proj.weight  # [2C, cin, 1, 1, 1]
        e = self.embed(codes)
        slots: Dict[str, torch.Tensor] = {}
        vals: Dict[str, torch.Tensor] = {}
        vg: Optional[torch.Tensor] = None
        for k, f in enumerate(self.families):  # present slots: one 1x1 conv each (bias added once)
            x = feats.get(f)
            if x is None:
                continue
            v = valid.get(f)
            v = like.new_ones(B, 1, Z, H, W) if v is None else v.to(like.dtype)
            a = self.absent[f].to(like.dtype).view(1, -1, 1, 1, 1)
            slots[f] = x * v + a * (1.0 - v)
            vals[f] = v
            y = F.conv3d(slots[f], Wt[:, self.col_slot(k)], self.proj.bias if vg is None else None)
            vg = y if vg is None else vg + y
        assert vg is not None
        dt = vg.dtype
        const = None  # [2C] constant terms: absent slots
        for k, f in enumerate(self.families):
            if f in slots:
                continue
            c = Wt[:, self.col_slot(k), 0, 0, 0].float() @ self.absent[f].float()
            const = c if const is None else const + c
        if const is not None:
            vg = vg + const.to(dt).view(1, -1, 1, 1, 1)
        for k, f in enumerate(self.families):  # validity (absent: 0) and z-offset channels
            if f in vals:
                vg = vg + vals[f].to(dt) * Wt[:, self.col_valid(k)].reshape(1, -1, 1, 1, 1).to(dt)
            if self.zoff_channel and zoff is not None and zoff.get(f) is not None:
                vg = vg + zoff[f].to(dt) * Wt[:, self.col_zoff(k)].reshape(1, -1, 1, 1, 1).to(dt)
        if e is not None:
            ce = e.float() @ Wt[:, self.col_embed(), 0, 0, 0].float().t()  # [B, 2C]
            vg = vg + ce.to(dt).view(B, -1, 1, 1, 1)
        v_, g = vg.chunk(2, dim=1)
        if self.gate == "none" or len(present) == 1:
            if len(present) == 1:
                base = slots[present[0]]
            else:
                base = sum(slots[f] for f in present) / float(len(present))
            return base + torch.sigmoid(g) * v_
        ee = None if e is None else e.to(like.dtype)
        r = torch.cat([self._reliability(f, slots[f], vals[f], ee) for f in present], dim=1)
        w = torch.softmax(r.float(), dim=1).to(like.dtype)
        base = sum(w[:, j:j + 1] * slots[f] for j, f in enumerate(present))
        return base + torch.sigmoid(g) * v_
