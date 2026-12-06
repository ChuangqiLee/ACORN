"""World-space alignment (WSA) of native-grid feature pyramids.

Conventions (identical to ``anvs.data.common``):

* volumes/feature maps are ``[B, C, Z, H, W]``;
* a voxel index vector is ``(x, y, z) = (W index, H index, Z index)`` -- the ordering of ``grid_sample``'s last grid dim;
* ``aux_to_ref`` (4x4) maps an aux voxel ``(x, y, z, 1)`` to a ref voxel ``(x, y, z, 1)`` (stored affines composed with the
  cached classical rigid registration);
* ``grid_sample``/``affine_grid`` are always used with ``align_corners=False``: voxel ``v`` of an axis with ``N`` samples sits
  at normalised coordinate ``(2v + 1)/N - 1``;
* the centre of a level-``l`` feature voxel ``u`` (in-plane stride ``s``) is input voxel ``s*u + (s-1)/2`` (see
  ``encoder.py``), z is never strided.

``theta_from_voxel_map`` turns a full-resolution voxel map into the ``affine_grid`` matrix of any pyramid level and of any
pair of (possibly different) grid shapes -- including a different number of slices -- so the same function serves the
forward warp (aux -> ref grid, features), the inverse warp (ref -> aux grid, latent logits) and the losses (masks and
probabilities on unpadded native grids).

``FusionBlock`` implements the per-level fusion ``[F_T1-slot, F_T2-slot, validity, availability embedding] -> 1x1 conv ->
gated residual``; slots are sequence-family slots on the reference grid, so "T1 dropped, T2 warped onto the T1 grid" and
"T2-only case whose reference grid is the T2 grid" put the T2 information in the same place.
``DeltaHead`` is the optional learned residual rigid refinement (6 DoF, tanh-bounded, zero-initialised = identity).
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "FAMILIES", "to_xyz_order", "norm_matrix", "norm_matrix_inv", "stride_matrix", "stride_matrix_inv", "inv_affine", "theta_from_voxel_map", "warp", "warp_volume",
    "valid_map", "rigid_matrix", "delta_voxel_map", "DeltaHead", "FusionBlock", "translation", "AVAIL_BOTH",
    "AVAIL_T1_ONLY", "AVAIL_T2_ONLY",
]

FAMILIES: Tuple[str, str] = ("t1", "t2")
AVAIL_BOTH, AVAIL_T1_ONLY, AVAIL_T2_ONLY = 0, 1, 2

Shape3 = Tuple[int, int, int]


# --------------------------------------------------------------------------------------------------------------------
# Matrix helpers (float64 for the geometry; results cast to float32 at the grid stage)
# --------------------------------------------------------------------------------------------------------------------
def to_xyz_order(T: torch.Tensor, index_order: str = "xyz") -> torch.Tensor:
    """Convert a voxel->voxel (or voxel->world) matrix whose voxel vectors are ordered ``index_order`` to (x,y,z) order.

    ``'xyz'`` (the project convention) is returned unchanged; ``'zyx'`` (voxel vector = array index order of ``[Z,H,W]``)
    is conjugated by the axis-swap permutation.
    """
    if index_order == "xyz":
        return T
    if index_order != "zyx":
        raise ValueError(f"index_order must be 'xyz' or 'zyx', got {index_order!r}")
    P = torch.zeros(4, 4, dtype=T.dtype, device=T.device)
    P[0, 2] = P[1, 1] = P[2, 0] = P[3, 3] = 1.0
    return P @ T @ P


def inv_affine(T: torch.Tensor) -> torch.Tensor:
    """Inverse of (batched) 4x4 affine matrices ``[...,4,4]`` via the 3x3 block (no error-check device sync)."""
    R = T[..., :3, :3]
    t = T[..., :3, 3:]
    Ri = torch.linalg.inv_ex(R)[0]
    top = torch.cat([Ri, -Ri @ t], dim=-1)
    bottom = torch.zeros_like(T[..., 3:, :])
    bottom[..., 3] = 1.0
    return torch.cat([top, bottom], dim=-2)


def translation(t: Sequence[float], dtype=torch.float64, device=None) -> torch.Tensor:
    """4x4 translation by ``t`` = (tx, ty, tz)."""
    M = torch.eye(4, dtype=dtype, device=device)
    M[:3, 3] = torch.as_tensor(t, dtype=dtype, device=device)
    return M


def norm_matrix(shape: Shape3, dtype=torch.float64, device=None) -> torch.Tensor:
    """voxel (x,y,z) -> normalised grid coords (align_corners=False) for a grid of ``shape`` = (Z, H, W)."""
    z, h, w = (float(s) for s in shape)
    M = torch.zeros(4, 4, dtype=dtype, device=device)
    for i, n in enumerate((w, h, z)):
        M[i, i] = 2.0 / n
        M[i, 3] = 1.0 / n - 1.0
    M[3, 3] = 1.0
    return M


def stride_matrix(stride: int, dtype=torch.float64, device=None) -> torch.Tensor:
    """level voxel u -> full-resolution voxel ``s*u + (s-1)/2`` in x and y (z is never strided)."""
    s = float(stride)
    M = torch.eye(4, dtype=dtype, device=device)
    M[0, 0] = M[1, 1] = s
    M[0, 3] = M[1, 3] = (s - 1.0) / 2.0
    return M


def norm_matrix_inv(shape: Shape3, dtype=torch.float64, device=None) -> torch.Tensor:
    """Inverse of :func:`norm_matrix` (analytic): normalised coords -> voxel (x,y,z)."""
    z, h, w = (float(s) for s in shape)
    M = torch.zeros(4, 4, dtype=dtype, device=device)
    for i, n in enumerate((w, h, z)):
        M[i, i] = n / 2.0
        M[i, 3] = (n - 1.0) / 2.0
    M[3, 3] = 1.0
    return M


def stride_matrix_inv(stride: int, dtype=torch.float64, device=None) -> torch.Tensor:
    """Inverse of :func:`stride_matrix` (analytic)."""
    s = float(stride)
    M = torch.eye(4, dtype=dtype, device=device)
    M[0, 0] = M[1, 1] = 1.0 / s
    M[0, 3] = M[1, 3] = -(s - 1.0) / (2.0 * s)
    return M


def theta_from_voxel_map(out_to_in: torch.Tensor, out_shape: Shape3, in_shape: Shape3, stride: int = 1) -> torch.Tensor:
    """``affine_grid`` matrices ``[B,3,4]`` that sample an input grid at the positions of an output grid.

    Args:
        out_to_in: ``[B,4,4]`` (or ``[4,4]``) full-resolution voxel map output-grid voxel -> input-grid voxel, (x,y,z) order.
        out_shape, in_shape: (Z, H, W) of the *level* grids being sampled to / from.
        stride: in-plane stride of the level (1, 2, 4, ...), identical for both grids.

    Computed in float64 on ``out_to_in``'s device with analytic inverses (no device synchronisation); keep the voxel
    map on the CPU unless it carries gradients (learned delta).
    """
    T = out_to_in if out_to_in.ndim == 3 else out_to_in[None]
    T = T.to(torch.float64)
    dev = T.device
    left = norm_matrix(in_shape, device=dev) @ stride_matrix_inv(stride, device=dev)
    right = stride_matrix(stride, device=dev) @ norm_matrix_inv(out_shape, device=dev)
    return (left @ T @ right)[:, :3, :]


def warp(x: torch.Tensor, theta: torch.Tensor, out_shape: Shape3, mode: str = "bilinear", z_nearest: bool = False
         ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Sample ``x`` ``[B,C,Zi,Hi,Wi]`` on an output grid of ``out_shape`` given ``theta`` ``[B,3,4]``.

    Trilinear (``mode='bilinear'`` on 5D input), zeros padding, ``align_corners=False``; computed in float32 with autocast
    disabled (the grid and the interpolation weights need full precision), result cast back to ``x.dtype``.
    ``z_nearest=True`` snaps the z sampling coordinate to the nearest input slice (bilinear in-plane, nearest slab in z)
    and also returns the fractional z offset ``|dz|`` in slices ``[B,1,Zo,Ho,Wo]`` (else ``None``).
    """
    B = x.shape[0]
    zo, ho, wo = (int(s) for s in out_shape)
    dev_type = x.device.type
    with torch.autocast(device_type=dev_type, enabled=False):
        grid = F.affine_grid(theta.to(device=x.device, dtype=torch.float32), [B, 1, zo, ho, wo], align_corners=False)
        zoff = None
        if z_nearest:
            nz = float(x.shape[2])
            vz = ((grid[..., 2] + 1.0) * nz - 1.0) * 0.5
            vr = torch.round(vz)
            zoff = (vz - vr).abs().unsqueeze(1)
            grid = torch.cat([grid[..., :2], ((2.0 * vr + 1.0) / nz - 1.0).unsqueeze(-1)], dim=-1)
        y = F.grid_sample(x.float(), grid, mode=mode, padding_mode="zeros", align_corners=False)
    if x.dtype != torch.float32 and x.dtype.is_floating_point:
        y = y.to(x.dtype)
    return y, zoff


def warp_volume(vol: torch.Tensor, aux_to_ref: torch.Tensor, out_shape: Shape3, direction: str = "aux_to_ref",
                mode: str = "bilinear", stride: int = 1) -> torch.Tensor:
    """Convenience: warp a full-resolution aux-grid tensor onto the ref grid (``direction='aux_to_ref'``) or a ref-grid
    tensor onto the aux grid (``'ref_to_aux'``). ``vol`` is ``[B,C,Z,H,W]`` (or ``[C,Z,H,W]``); ``aux_to_ref`` ``[B,4,4]``
    or ``[4,4]`` in (x,y,z) order. Used by the unit tests and by ``losses_tandem``."""
    squeeze = vol.ndim == 4
    v = vol[None] if squeeze else vol
    T = aux_to_ref if aux_to_ref.ndim == 3 else aux_to_ref[None]
    T = T.to(torch.float64)
    if direction == "aux_to_ref":
        out_to_in = inv_affine(T)
    elif direction == "ref_to_aux":
        out_to_in = T
    else:
        raise ValueError(direction)
    theta = theta_from_voxel_map(out_to_in, out_shape, tuple(v.shape[-3:]), stride)
    y, _ = warp(v, theta, out_shape, mode=mode)
    return y[0] if squeeze else y


def valid_map(true_shape: Shape3, padded_shape: Shape3, stride: int, B: int, device, dtype=torch.float32) -> torch.Tensor:
    """Fraction of each level-``stride`` voxel of the padded grid that lies inside the unpadded image ``[B,1,Z,h,w]``."""
    z, h, w = true_shape
    zp, hp, wp = padded_shape
    m = torch.zeros(1, 1, zp, hp, wp, device=device, dtype=dtype)
    m[..., :z, :h, :w] = 1.0
    if stride > 1:
        m = F.avg_pool3d(m, kernel_size=(1, stride, stride), stride=(1, stride, stride))
    return m.expand(B, -1, -1, -1, -1)


# --------------------------------------------------------------------------------------------------------------------
# Learned residual rigid refinement
# --------------------------------------------------------------------------------------------------------------------
def rigid_matrix(p: torch.Tensor) -> torch.Tensor:
    """``p`` ``[B,6]`` = (rx, ry, rz [rad], tx, ty, tz [mm]) -> ``[B,4,4]`` rigid transform ``R = Rz Ry Rx``, then ``+t``."""
    p = p.to(torch.float64)
    rx, ry, rz = p[:, 0], p[:, 1], p[:, 2]
    cx, sx, cy, sy, cz, sz = rx.cos(), rx.sin(), ry.cos(), ry.sin(), rz.cos(), rz.sin()
    one, zero = torch.ones_like(rx), torch.zeros_like(rx)
    Rx = torch.stack([one, zero, zero, zero, cx, -sx, zero, sx, cx], -1).view(-1, 3, 3)
    Ry = torch.stack([cy, zero, sy, zero, one, zero, -sy, zero, cy], -1).view(-1, 3, 3)
    Rz = torch.stack([cz, -sz, zero, sz, cz, zero, zero, zero, one], -1).view(-1, 3, 3)
    R = Rz @ Ry @ Rx
    top = torch.cat([R, p[:, 3:6, None]], dim=2)
    bottom = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64, device=p.device).expand(p.shape[0], 1, 4)
    return torch.cat([top, bottom], dim=1)


def delta_voxel_map(p: torch.Tensor, spacing_xyz: torch.Tensor, ref_shape: Shape3) -> torch.Tensor:
    """Ref-voxel -> ref-voxel map of a rigid motion ``p`` applied in (scaled) physical space about the grid centre.

    ``spacing_xyz`` ``[B,3]`` mm. The motion is rigid in mm, which is not the same as rigid in anisotropic voxel units.
    """
    B = p.shape[0]
    dev = p.device
    sp = spacing_xyz.to(device=dev, dtype=torch.float64)
    S = torch.diag_embed(torch.cat([sp, torch.ones(B, 1, dtype=torch.float64, device=dev)], dim=1))
    z, h, w = ref_shape
    ctr = [(w - 1) / 2.0, (h - 1) / 2.0, (z - 1) / 2.0]
    C = translation([-v for v in ctr], device=dev).expand(B, 4, 4)
    C_inv = translation(ctr, device=dev).expand(B, 4, 4)
    S_inv = torch.diag_embed(torch.cat([1.0 / sp, torch.ones(B, 1, dtype=torch.float64, device=dev)], dim=1))
    return C_inv @ S_inv @ rigid_matrix(p) @ S @ C


class DeltaHead(nn.Module):
    """Tiny MLP: coarse-pooled deepest features of both streams -> 6-DoF rigid residual (tanh-bounded, init 0).

    Global average pooling alone discards position (a translation could not be estimated from it), so the features are
    pooled to a coarse ``pool`` = (2, 4, 4) grid after a 1x1 channel reduction; the aux features are first warped with the
    classical transform so the head estimates the *residual* misalignment.
    """

    def __init__(self, ch: int, red: int = 16, pool: Shape3 = (2, 4, 4), hidden: int = 64,
                 max_rot_deg: float = 5.0, max_trans_mm: float = 5.0) -> None:
        super().__init__()
        self.pool = tuple(int(v) for v in pool)
        self.reduce_ref = nn.Conv3d(ch, red, 1)
        self.reduce_aux = nn.Conv3d(ch, red, 1)
        n_in = 2 * red * self.pool[0] * self.pool[1] * self.pool[2]
        self.mlp = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 6))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        scale = [math.radians(max_rot_deg)] * 3 + [float(max_trans_mm)] * 3
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32), persistent=False)

    def forward(self, f_ref: torch.Tensor, f_aux_on_ref: torch.Tensor) -> torch.Tensor:
        a = F.adaptive_avg_pool3d(self.reduce_ref(f_ref).float(), self.pool).flatten(1)
        b = F.adaptive_avg_pool3d(self.reduce_aux(f_aux_on_ref).float(), self.pool).flatten(1)
        raw = self.mlp(torch.cat([a, b], dim=1).float())
        return torch.tanh(raw) * self.scale


# --------------------------------------------------------------------------------------------------------------------
# Per-level fusion
# --------------------------------------------------------------------------------------------------------------------
class FusionBlock(nn.Module):
    """Fuse the two sequence-family slots on the reference grid of one pyramid level.

    ``slot_f = valid_f * F_f + (1 - valid_f) * absent_f`` (``absent_f`` is a learned, zero-initialised embedding used when
    family f is absent / dropped, and outside its field of view); then
    ``out = (slot_t1 + slot_t2)/2 + sigmoid(g) * v`` with ``[v, g] = Conv1x1([slot_t1, slot_t2, valid_t1, valid_t2,
    (z-offset), availability embedding])``.

    ``gate='reliability'`` (default ``'none'`` = the formula above, no extra module):
    ``out = sum_f w_f * slot_f + sigmoid(g) * v`` with per-voxel ``w = softmax_f(r_f)`` (float32),
    ``r_f = Conv1x1([slot_f, valid_f, availability embedding]) -> 1`` (one zero-initialised conv per family,
    ``self.rel[f]``; at init ``w = 0.5 / 0.5`` and the block equals the default one). The mask is by family presence:
    when one family is absent (``feats[f] is None``) the present one gets ``w = 1`` and the absent one ``w = 0``.
    """

    GATES = ("none", "reliability")

    def __init__(self, ch: int, avail_dim: int = 8, use_avail_embed: bool = True, zoff_channel: bool = False,
                 gate: str = "none") -> None:
        super().__init__()
        if gate not in self.GATES:
            raise ValueError(f"FusionBlock gate must be one of {self.GATES}, got {gate!r}")
        self.ch = ch
        self.gate = gate
        self.absent = nn.ParameterDict({f: nn.Parameter(torch.zeros(ch)) for f in FAMILIES})
        self.avail = nn.Embedding(3, avail_dim) if use_avail_embed else None
        self.zoff_channel = zoff_channel
        cin = 2 * ch + 2 + (1 if zoff_channel else 0) + (avail_dim if use_avail_embed else 0)
        self.proj = nn.Conv3d(cin, 2 * ch, 1)
        nn.init.zeros_(self.proj.bias)
        if gate == "reliability":  # created only for the gate: the default state_dict is unchanged
            cin_r = ch + 1 + (avail_dim if use_avail_embed else 0)
            self.rel = nn.ModuleDict({f: nn.Conv3d(cin_r, 1, 1) for f in FAMILIES})
            for conv in self.rel.values():
                nn.init.zeros_(conv.weight)
                nn.init.zeros_(conv.bias)

    def _reliability(self, f: str, slot: torch.Tensor, val: torch.Tensor, e: Optional[torch.Tensor]) -> torch.Tensor:
        """``r_f`` ``[B,1,Z,H,W]`` = the 1x1 conv of ``[slot_f, valid_f, avail_embed]`` without materialising the concat
        (the conv is linear: slot part as a conv, valid and embedding parts as broadcast terms)."""
        conv = self.rel[f]
        wt = conv.weight.to(slot.dtype)  # [1, ch + 1 + A, 1, 1, 1]
        r = F.conv3d(slot, wt[:, : self.ch], conv.bias.to(slot.dtype))
        r = r + val * wt[:, self.ch: self.ch + 1].reshape(1, 1, 1, 1, 1)
        if e is not None:
            r = r + (e @ wt[0, self.ch + 1:, 0, 0, 0]).view(-1, 1, 1, 1, 1)
        return r

    def absent_like(self, fam: str, ref: torch.Tensor) -> torch.Tensor:
        """Absent embedding of ``fam`` broadcast to the shape of ``ref`` ``[B,C,Z,H,W]``."""
        return self.absent[fam].to(ref.dtype).view(1, -1, 1, 1, 1).expand_as(ref)

    def forward(self, feats: Dict[str, Optional[torch.Tensor]], valid: Dict[str, Optional[torch.Tensor]],
                avail_idx: torch.Tensor, zoff: Optional[torch.Tensor] = None) -> torch.Tensor:
        present = [f for f in FAMILIES if feats.get(f) is not None]
        if not present:
            raise ValueError("FusionBlock needs at least one present family")
        like = feats[present[0]]
        B, _, Z, H, W = like.shape
        slots, vals = [], []
        for f in FAMILIES:
            x = feats.get(f)
            a = self.absent[f].to(like.dtype).view(1, -1, 1, 1, 1)
            if x is None:
                slots.append(a.expand(B, self.ch, Z, H, W))
                vals.append(like.new_zeros(B, 1, Z, H, W))
            else:
                v = valid.get(f)
                v = like.new_ones(B, 1, Z, H, W) if v is None else v.to(like.dtype)
                slots.append(x * v + a * (1.0 - v))
                vals.append(v)
        parts = slots + vals
        if self.zoff_channel:
            parts.append(like.new_zeros(B, 1, Z, H, W) if zoff is None else zoff.to(like.dtype))
        if self.avail is not None:
            e = self.avail(avail_idx.to(like.device)).to(like.dtype)
            parts.append(e.view(B, -1, 1, 1, 1).expand(B, e.shape[1], Z, H, W))
        vg = self.proj(torch.cat(parts, dim=1))
        v, g = vg.chunk(2, dim=1)
        if self.gate == "none":
            return 0.5 * (slots[0] + slots[1]) + torch.sigmoid(g) * v
        if len(present) == 1:  # absent family: w_present = 1, w_absent = 0
            return slots[FAMILIES.index(present[0])] + torch.sigmoid(g) * v
        e = self.avail(avail_idx.to(like.device)).to(like.dtype) if self.avail is not None else None
        r = torch.cat([self._reliability(f, slots[j], vals[j], e) for j, f in enumerate(FAMILIES)], dim=1)
        w = torch.softmax(r.float(), dim=1).to(like.dtype)
        return w[:, 0:1] * slots[0] + w[:, 1:2] * slots[1] + torch.sigmoid(g) * v
