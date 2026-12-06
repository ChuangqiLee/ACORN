"""Spacing-aware slice state-space module (SAS).

Operates on fused reference-grid features ``[B, C, Z, h, w]`` at the 8x and 16x in-plane levels: every (x, y) token is an
independent sequence along z.  Variants (``params.sas``):

``ssm`` (default)
    Bidirectional diagonal selective SSM (Mamba-style, S6 parameterisation) along z::

        h_k = exp(dt_k * A) * h_{k-1} + Bbar_k * x_k,          y_k = C_k . h_k + D * x_k
        dt_k = softplus(W_dt x_k + b_dt) * (s_k / s_ref),       A = -exp(A_log)  (diagonal, N = 16 states per channel)
        Bbar_k = (exp(dt_k A) - 1) / A * B_k   (default, ``discretization='zoh'``)  or  dt_k * B_k  (``'euler'``)

    with ``s_k`` the physical distance (mm) to the previous slice *in scan order* (from ``z_mm``; the first slice uses the
    median spacing) and ``s_ref = 6.5 mm``.  Scaling dt by the physical spacing makes the recurrence a discretisation of
    one continuous system in z (mm), so 1.5 mm and 6.5 mm data are read by the same dynamics.  The reverse scan uses
    ``s_{k+1}``.  dt is clamped (<= ``dt_max_clamp``) after the spacing scale.  The scan is pure PyTorch, sequential over Z,
    run in float32 with autocast disabled, and wrapped in a custom autograd Function whose backward recomputes states
    chunk-wise from checkpoints (memory ~ (Z/chunk + chunk) states instead of ~2 Z states for autograd's saved tensors).
    Discretisation: Mamba's simplified Euler rule writes the input term as ``dt_k * B_k * x_k``. That rule
    is only consistent across sampling rates when ``dt*|A| << 1``; for the fast modes it gives a spacing-dependent gain
    ``dt / (1 - exp(dt A))``, so scaling dt by the spacing then *breaks* the "same continuous system" property (measured
    on the default-initialised block, smooth input sampled at 3.25 mm vs 1.625 mm: relative output error 0.42 spacing-aware
    vs 0.29 spacing-blind). The exact zero-order hold ``(exp(dt A) - 1)/A * B`` equals ``dt * B`` to first order, treats
    each slab as a piecewise-constant input over its extent (what a thick slice physically is) and restores the property
    (0.10 aware vs 0.62 blind; x4 sampling 0.16 vs 1.17), so it is the default; ``'euler'`` remains selectable.
    Block: LayerNorm -> (+ sinusoidal physical-z encoding, mm from the slab centre) -> in-proj -> [u, gate];
    u = SiLU(u) -> fwd scan + bwd scan -> * SiLU(gate) -> out-proj (zero-initialised: the block starts as identity) ->
    residual.  No short causal conv in front of the scan (it would be spacing-blind).
``attn``
    Same block with the scan replaced by through-plane multi-head attention with continuous relative position bias
    ``-|z_i - z_j| / tau_h`` (mm; tau_h learnable per head).
``gatedcnn``
    Same block with the scan replaced by a depthwise 3x1x1 conv along z (MambaOut-style control, spacing-blind).
``conv3d``
    Control: residual bottleneck with two 3x3x3 convs (width C/4, parameter-matched to the SSM block).
``none``
    Identity.

``spacing_aware=False`` makes ``ssm``/``attn`` spacing-blind (every slice gap treated as ``s_ref``) for a 2x2
(spacing-aware x spacing-blind) ablation.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["selective_scan", "selective_scan_ref", "slice_spacing", "SinusoidalZ", "SSMBlock", "AttnBlock",
           "GatedCNNBlock", "Conv3dBlock", "SASStage", "SAS_VARIANTS"]

SAS_VARIANTS = ("ssm", "attn", "conv3d", "gatedcnn", "none")


# --------------------------------------------------------------------------------------------------------------------
# Selective scan (diagonal, real) with a memory-lean custom backward
# --------------------------------------------------------------------------------------------------------------------
class _SelectiveScanFn(torch.autograd.Function):
    """Diagonal real selective scan, sequence-major shapes::

        u, delta: [L, T, E];  A: [G, E, N] (negative; token group g = t // (T/G) uses A[g]);  Bm, Cm: [L, T, N]
        h_k = exp(delta_k A) h_{k-1} + c_k u_k B_k,   y_k = C_k . h_k,   h_0 = 0   ->  y: [L, T, E]
        c_k = delta_k                         (zoh=False: the "simplified Euler" input term of Mamba)
        c_k = expm1(delta_k A) / A            (zoh=True: exact zero-order hold of a piecewise-constant slab input)

    Only the recurrence itself runs step by step (one fused ``addcmul`` per step); coefficients, outputs and all gradients
    are computed vectorised over chunks of ``chunk`` steps. Forward saves only one state per chunk; backward recomputes
    each chunk's states (memory ~ (L/chunk + 8*chunk) states instead of autograd's ~3 L states). ``G`` groups let the
    forward and reverse directions (different A) share one call.
    """

    @staticmethod
    def _coefs(dl: torch.Tensor, u: torch.Tensor, Bm: torch.Tensor, A: torch.Tensor, zoh: bool):
        """Chunk coefficients: a = exp(dA), b = c*u*B, plus (coef, ub) needed by the zoh backward. [c,T,E,N] each."""
        c, T, E = dl.shape
        G, _, N = A.shape
        Ag = A.view(1, G, 1, E, N)
        arg = (dl.view(c, G, T // G, E, 1) * Ag).view(c, T, E, N)
        a = torch.exp(arg)
        ub = u.unsqueeze(-1) * Bm.unsqueeze(2)
        if zoh:
            coef = (torch.expm1(arg).view(c, G, T // G, E, N) / Ag).view(c, T, E, N)
            return a, coef * ub, coef, ub
        return a, dl.unsqueeze(-1) * ub, None, ub

    @staticmethod
    def _chunk_len(T: int, E: int, N: int, chunk: int, budget: int = 1 << 26) -> int:
        return int(max(1, min(chunk, budget // max(1, T * E * N))))

    @staticmethod
    def forward(ctx, u: torch.Tensor, delta: torch.Tensor, A: torch.Tensor, Bm: torch.Tensor, Cm: torch.Tensor,
                chunk: int, zoh: bool) -> torch.Tensor:  # type: ignore[override]
        L, T, E = u.shape
        N = A.shape[-1]
        if T % A.shape[0]:
            raise ValueError("token count must be divisible by the number of A groups")
        c = _SelectiveScanFn._chunk_len(T, E, N, chunk)
        h = u.new_zeros(T, E, N)
        ys = u.new_empty(L, T, E)
        ckpts = []
        for k0 in range(0, L, c):
            k1 = min(L, k0 + c)
            ckpts.append(h)
            a, b, _, _ = _SelectiveScanFn._coefs(delta[k0:k1], u[k0:k1], Bm[k0:k1], A, zoh)
            for j in range(k1 - k0):
                torch.addcmul(b[j], a[j], h, out=b[j])  # b[j] <- a_j * h_{j-1} + b_j  (= h_j)
                h = b[j]
            n = k1 - k0
            ys[k0:k1] = torch.bmm(b.view(n * T, E, N), Cm[k0:k1].reshape(n * T, N, 1)).view(n, T, E)
            h = h.clone()  # detach from the chunk buffer
        ctx.save_for_backward(u, delta, A, Bm, Cm, torch.stack(ckpts))
        ctx.chunk_len, ctx.zoh = c, bool(zoh)
        return ys

    @staticmethod
    def backward(ctx, gy: torch.Tensor):  # type: ignore[override]
        u, delta, A, Bm, Cm, ckpts = ctx.saved_tensors
        c, zoh = ctx.chunk_len, ctx.zoh
        L, T, E = u.shape
        G, _, N = A.shape
        Tg = T // G
        gy = gy.contiguous()
        du = torch.empty_like(u)
        ddelta = torch.empty_like(delta)
        dA = torch.zeros_like(A)
        dB = torch.empty_like(Bm)
        dC = torch.empty_like(Cm)
        g = u.new_zeros(T, E, N)  # dLoss/dh_k accumulated from steps > k
        Ag = A.view(1, G, 1, E, N)
        for ci in reversed(range(ckpts.shape[0])):
            k0 = ci * c
            k1 = min(L, k0 + c)
            n = k1 - k0
            dl, uc, Bc, Cc, gyc = delta[k0:k1], u[k0:k1], Bm[k0:k1], Cm[k0:k1], gy[k0:k1]
            a, Hs, coef, ub = _SelectiveScanFn._coefs(dl, uc, Bc, A, zoh)
            h0 = ckpts[ci]
            h = h0
            for j in range(n):  # recompute states in place: Hs[j] = h_{k0+j}
                torch.addcmul(Hs[j], a[j], h, out=Hs[j])
                h = Hs[j]
            Gs = torch.empty_like(Hs)  # Gs[j] = dLoss/dh_{k0+j}
            for j in reversed(range(n)):
                if j == n - 1:
                    torch.addcmul(g, gyc[j].unsqueeze(-1), Cc[j].unsqueeze(1), out=Gs[j])
                else:
                    torch.mul(a[j + 1], Gs[j + 1], out=Gs[j])
                    Gs[j].addcmul_(gyc[j].unsqueeze(-1), Cc[j].unsqueeze(1))
            g = a[0] * Gs[0]  # carried into the previous chunk
            ga = torch.empty_like(Hs)  # dL/d(delta*A) through exp = G_j * h_{j-1} * a_j
            torch.mul(Gs[0], h0, out=ga[0])
            if n > 1:
                torch.mul(Gs[1:], Hs[:-1], out=ga[1:])
            ga.mul_(a)
            # vectorised gradients of the chunk
            dC[k0:k1] = torch.bmm(gyc.reshape(n * T, 1, E), Hs.view(n * T, E, N)).view(n, T, N)
            ga5 = ga.view(n, G, Tg, E, N)
            if not zoh:
                gdu = torch.bmm(Gs.view(n * T, E, N), Bc.reshape(n * T, N, 1)).view(n, T, E)   # sum_n G B
                dB[k0:k1] = torch.bmm((dl * uc).reshape(n * T, 1, E), Gs.view(n * T, E, N)).view(n, T, N)
                ddelta[k0:k1] = (ga5 * Ag).sum(-1).view(n, T, E) + gdu * uc
                dA += (ga5 * dl.view(n, G, Tg, E, 1)).sum((0, 2))
                du[k0:k1] = gdu * dl
            else:
                gc = Gs * coef
                du[k0:k1] = torch.bmm(gc.view(n * T, E, N), Bc.reshape(n * T, N, 1)).view(n, T, E)
                dB[k0:k1] = torch.bmm(uc.reshape(n * T, 1, E), gc.view(n * T, E, N)).view(n, T, N)
                dcoef = (Gs * ub).view(n, G, Tg, E, N)                 # dL/dc
                a5, coef5 = a.view(n, G, Tg, E, N), coef.view(n, G, Tg, E, N)
                ddelta[k0:k1] = (ga5 * Ag + dcoef * a5).sum(-1).view(n, T, E)
                dl5 = dl.view(n, G, Tg, E, 1)
                dA += (ga5 * dl5 + dcoef * (dl5 * a5 - coef5) / Ag).sum((0, 2))
        return du, ddelta, dA, dB, dC, None, None


def selective_scan(u: torch.Tensor, delta: torch.Tensor, A: torch.Tensor, Bm: torch.Tensor, Cm: torch.Tensor,
                   chunk: int = 16, zoh: bool = False, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Diagonal selective scan (see ``_SelectiveScanFn``); inputs are cast to ``dtype`` (float32; float64 in tests).

    ``A`` may be ``[E, N]`` or ``[G, E, N]`` (token groups of equal size, e.g. forward/reverse directions)."""
    A3 = A if A.ndim == 3 else A.unsqueeze(0)
    return _SelectiveScanFn.apply(u.to(dtype).contiguous(), delta.to(dtype).contiguous(), A3.to(dtype).contiguous(),
                                  Bm.to(dtype).contiguous(), Cm.to(dtype).contiguous(), max(1, int(chunk)), bool(zoh))


def selective_scan_ref(u: torch.Tensor, delta: torch.Tensor, A: torch.Tensor, Bm: torch.Tensor, Cm: torch.Tensor,
                       zoh: bool = False) -> torch.Tensor:
    """Plain-autograd reference implementation (tests only)."""
    L, T, E = u.shape
    if A.ndim == 3:  # per-token A from equal token groups
        A = A.repeat_interleave(T // A.shape[0], dim=0)  # [T,E,N]
    h = u.new_zeros(T, E, A.shape[-1])
    ys = []
    for k in range(L):
        arg = delta[k].unsqueeze(-1) * A
        c = torch.expm1(arg) / A if zoh else delta[k].unsqueeze(-1)
        h = torch.exp(arg) * h + c * (u[k].unsqueeze(-1) * Bm[k].unsqueeze(1))
        ys.append((h * Cm[k].unsqueeze(1)).sum(-1))
    return torch.stack(ys)


def slice_spacing(z_mm: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    """Physical distance to the previous slice in scan order. ``z_mm`` ``[B,Z]`` -> ``[B,Z]`` (mm, > 0).

    Forward order: ``s_k = |z_k - z_{k-1}|``; reverse order (returned in *original* slice order): ``s_k = |z_{k+1} - z_k|``.
    The first slice of the scan uses the median spacing of the volume.
    """
    z = z_mm.to(torch.float32)
    B, Z = z.shape
    if Z < 2:
        return torch.full_like(z, 6.5)
    d = (z[:, 1:] - z[:, :-1]).abs()
    med = d.median(dim=1, keepdim=True).values
    if reverse:
        s = torch.cat([d, med], dim=1)
    else:
        s = torch.cat([med, d], dim=1)
    return s.clamp_min(1e-3)


class SinusoidalZ(nn.Module):
    """Sinusoidal encoding of physical z (mm from the slab centre), wavelengths log-spaced in [lam_min, lam_max] mm."""

    def __init__(self, dim: int = 64, lam_min: float = 4.0, lam_max: float = 512.0) -> None:
        super().__init__()
        if dim % 2:
            raise ValueError("dim must be even")
        lam = torch.exp(torch.linspace(math.log(lam_min), math.log(lam_max), dim // 2))
        self.register_buffer("omega", 2.0 * math.pi / lam, persistent=False)
        self.dim = dim

    def forward(self, z_mm: torch.Tensor) -> torch.Tensor:
        z = z_mm.to(torch.float32)
        zc = z - 0.5 * (z.amin(dim=1, keepdim=True) + z.amax(dim=1, keepdim=True))
        ang = zc.unsqueeze(-1) * self.omega  # [B,Z,dim/2]
        return torch.cat([ang.sin(), ang.cos()], dim=-1)


# --------------------------------------------------------------------------------------------------------------------
# Token layout helpers
# --------------------------------------------------------------------------------------------------------------------
def _to_tokens(x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int, int, int, int]]:
    B, C, Z, h, w = x.shape
    return x.permute(2, 0, 3, 4, 1).reshape(Z, B * h * w, C), (B, C, Z, h, w)


def _from_tokens(t: torch.Tensor, shp: Tuple[int, int, int, int, int]) -> torch.Tensor:
    B, C, Z, h, w = shp
    return t.reshape(Z, B, h, w, -1).permute(1, 4, 0, 2, 3).contiguous()


def _per_token(v: torch.Tensor, shp: Tuple[int, int, int, int, int]) -> torch.Tensor:
    """Broadcast a per-(sample, slice) tensor ``[B, Z, ...]`` to tokens ``[Z, B*h*w, ...]``."""
    B, _, Z, h, w = shp
    v = v.transpose(0, 1)  # [Z,B,...]
    tail = v.shape[2:]
    return v.unsqueeze(2).expand(Z, B, h * w, *tail).reshape(Z, B * h * w, *tail)


class _GatedTokenBlock(nn.Module):
    """Shared skeleton of the ssm / attn / gatedcnn blocks: LN (+PE) -> in-proj -> mixer(u) * SiLU(gate) -> out-proj."""

    def __init__(self, ch: int, inner: int, pe: bool, pe_dim: int = 64, n_in: int = 2) -> None:
        super().__init__()
        self.ch, self.inner = ch, inner
        self.norm = nn.LayerNorm(ch)
        self.pe = SinusoidalZ(pe_dim) if pe else None
        self.pe_proj = nn.Linear(pe_dim, ch) if pe else None
        if self.pe_proj is not None:
            nn.init.normal_(self.pe_proj.weight, std=0.02)
            nn.init.zeros_(self.pe_proj.bias)
        self.in_proj = nn.Linear(ch, n_in * inner)
        self.out_proj = nn.Linear(inner, ch)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def _prenorm(self, tok: torch.Tensor, z_mm: torch.Tensor, shp) -> torch.Tensor:
        hn = self.norm(tok)
        if self.pe is not None:
            pe = self.pe_proj(self.pe(z_mm).to(hn.dtype))  # [B,Z,C]
            hn = hn + _per_token(pe, shp)
        return hn


class SSMBlock(_GatedTokenBlock):
    """Bidirectional spacing-aware diagonal selective SSM block (see module docstring)."""

    def __init__(self, ch: int, d_state: int = 16, expand: float = 1.0, dt_rank: Optional[int] = None,
                 dt_min: float = 0.02, dt_max: float = 0.5, s_ref: float = 6.5, spacing_aware: bool = True,
                 pe: bool = True, chunk: int = 16, dt_max_clamp: float = 4.0, discretization: str = "zoh") -> None:
        if discretization not in ("euler", "zoh"):
            raise ValueError("discretization must be 'euler' or 'zoh'")
        inner = int(round(expand * ch))
        super().__init__(ch, inner, pe)
        self.N = int(d_state)
        self.R = int(dt_rank or math.ceil(ch / 16))
        self.s_ref, self.spacing_aware, self.chunk = float(s_ref), bool(spacing_aware), int(chunk)
        self.dt_max_clamp, self.zoh = float(dt_max_clamp), discretization == "zoh"
        self.x_proj = nn.ModuleList([nn.Linear(inner, self.R + 2 * self.N, bias=False) for _ in range(2)])
        self.dt_proj = nn.ModuleList([nn.Linear(self.R, inner) for _ in range(2)])
        A = torch.arange(1, self.N + 1, dtype=torch.float32).repeat(inner, 1)  # S4D-real init
        self.A_log = nn.ParameterList([nn.Parameter(torch.log(A.clone())) for _ in range(2)])
        self.D = nn.ParameterList([nn.Parameter(torch.ones(inner)) for _ in range(2)])
        for lin in self.dt_proj:  # Mamba dt init: softplus(bias) log-uniform in [dt_min, dt_max]
            nn.init.uniform_(lin.weight, -self.R ** -0.5, self.R ** -0.5)
            dt = torch.exp(torch.rand(inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
            with torch.no_grad():
                lin.bias.copy_(dt + torch.log(-torch.expm1(-dt)))  # inverse softplus

    def _dir_inputs(self, u: torch.Tensor, scale: torch.Tensor, d: int, cd: torch.dtype):
        """Selective parameters of direction ``d`` for tokens ``u`` [L,T,E] in scan order; scale [L,T,1]."""
        dt_r, Bm, Cm = torch.split(self.x_proj[d](u), [self.R, self.N, self.N], dim=-1)
        with torch.autocast(device_type=u.device.type, enabled=False):
            lin = self.dt_proj[d]
            dt = F.softplus(F.linear(dt_r.to(cd), lin.weight.to(cd), lin.bias.to(cd))) * scale.to(cd)
            dt = dt.clamp(max=self.dt_max_clamp)
        return dt, Bm.to(cd), Cm.to(cd)

    def forward(self, x: torch.Tensor, z_mm: torch.Tensor) -> torch.Tensor:
        tok, shp = _to_tokens(x)
        hn = self._prenorm(tok, z_mm, shp)
        u, gate = self.in_proj(hn).chunk(2, dim=-1)
        u = F.silu(u)
        if self.spacing_aware:
            s_f = slice_spacing(z_mm, reverse=False) / self.s_ref        # [B,Z]
            s_b = slice_spacing(z_mm, reverse=True) / self.s_ref
        else:
            s_f = s_b = torch.ones_like(z_mm, dtype=torch.float32)
        sc_f = _per_token(s_f.to(u.device), shp).unsqueeze(-1)
        sc_b = torch.flip(_per_token(s_b.to(u.device), shp).unsqueeze(-1), dims=[0])
        cd = torch.float64 if u.dtype == torch.float64 else torch.float32  # scan precision: >= float32, never AMP
        u_b = torch.flip(u, dims=[0])
        dt_f, B_f, C_f = self._dir_inputs(u, sc_f, 0, cd)
        dt_b, B_b, C_b = self._dir_inputs(u_b, sc_b, 1, cd)
        T = u.shape[1]
        with torch.autocast(device_type=u.device.type, enabled=False):
            A = -torch.exp(torch.stack([self.A_log[0], self.A_log[1]]).to(cd)).clamp_min(1e-6)  # [2,E,N]
            uu = torch.cat([u, u_b], dim=1).to(cd)
            yy = selective_scan(uu, torch.cat([dt_f, dt_b], 1), A, torch.cat([B_f, B_b], 1),
                                torch.cat([C_f, C_b], 1), self.chunk, self.zoh, dtype=cd)
            y = yy[:, :T] + u.to(cd) * self.D[0].to(cd)
            y = y + torch.flip(yy[:, T:] + u_b.to(cd) * self.D[1].to(cd), dims=[0])
        y = y.to(gate.dtype) * F.silu(gate)
        return x + _from_tokens(self.out_proj(y), shp)


class AttnBlock(_GatedTokenBlock):
    """Through-plane MHA with continuous relative position bias ``-|z_i - z_j| / tau_h`` (mm)."""

    def __init__(self, ch: int, head_dim: int = 32, tau_init: Tuple[float, float] = (3.0, 30.0),
                 s_ref: float = 6.5, spacing_aware: bool = True, pe: bool = True) -> None:
        super().__init__(ch, ch, pe, n_in=4)
        if ch % head_dim:
            raise ValueError("ch must be divisible by head_dim")
        self.heads, self.hd = ch // head_dim, head_dim
        self.s_ref, self.spacing_aware = float(s_ref), bool(spacing_aware)
        self.log_tau = nn.Parameter(torch.linspace(math.log(tau_init[0]), math.log(tau_init[1]), self.heads))

    def forward(self, x: torch.Tensor, z_mm: torch.Tensor) -> torch.Tensor:
        tok, shp = _to_tokens(x)
        B, C, Z, h, w = shp
        hn = self._prenorm(tok, z_mm, shp)
        q, k, v, gate = self.in_proj(hn).chunk(4, dim=-1)

        def heads(t: torch.Tensor) -> torch.Tensor:  # [Z, B*hw, C] -> [B, hw, H, Z, d]
            return t.reshape(Z, B, h * w, self.heads, self.hd).permute(1, 2, 3, 0, 4)

        if self.spacing_aware:
            z = z_mm.to(device=x.device, dtype=torch.float32)
        else:
            z = torch.arange(Z, device=x.device, dtype=torch.float32).expand(B, Z) * self.s_ref
        dist = (z[:, :, None] - z[:, None, :]).abs()  # [B,Z,Z]
        tau = self.log_tau.float().exp().view(1, self.heads, 1, 1)
        bias = (-dist[:, None] / tau).unsqueeze(1)  # [B,1,H,Z,Z]
        qh, kh, vh = heads(q), heads(k), heads(v)
        bias = bias.to(qh.dtype).expand(B, h * w, self.heads, Z, Z)
        o = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=bias)  # [B,hw,H,Z,d]
        o = o.permute(3, 0, 1, 2, 4).reshape(Z, B * h * w, C)
        y = o * F.silu(gate)
        return x + _from_tokens(self.out_proj(y), shp)


class GatedCNNBlock(_GatedTokenBlock):
    """SSM block with the scan replaced by a depthwise (non-causal) 3-tap conv along z (MambaOut-style control)."""

    def __init__(self, ch: int, expand: float = 1.0, pe: bool = True, kernel: int = 3) -> None:
        inner = int(round(expand * ch))
        super().__init__(ch, inner, pe)
        self.dw = nn.Conv1d(inner, inner, kernel, padding=kernel // 2, groups=inner)

    def forward(self, x: torch.Tensor, z_mm: torch.Tensor) -> torch.Tensor:
        tok, shp = _to_tokens(x)
        hn = self._prenorm(tok, z_mm, shp)
        u, gate = self.in_proj(hn).chunk(2, dim=-1)
        u = F.silu(u)
        y = self.dw(u.permute(1, 2, 0)).permute(2, 0, 1)  # [T,E,L] conv over L
        y = y * F.silu(gate)
        return x + _from_tokens(self.out_proj(y), shp)


class Conv3dBlock(nn.Module):
    """Control: x + IN(conv3(LReLU(IN(conv3(reduce(x))))))->expand, width C/4 (parameter-matched to SSMBlock)."""

    def __init__(self, ch: int, reduction: int = 4) -> None:
        super().__init__()
        m = max(8, ch // reduction)
        self.body = nn.Sequential(
            nn.Conv3d(ch, m, 1, bias=False), nn.InstanceNorm3d(m, affine=True), nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(m, m, 3, padding=1, bias=False), nn.InstanceNorm3d(m, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(m, m, 3, padding=1, bias=False), nn.InstanceNorm3d(m, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(m, ch, 1),
        )
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, x: torch.Tensor, z_mm: torch.Tensor) -> torch.Tensor:  # z_mm unused (spacing-blind control)
        return x + self.body(x)


class SASStage(nn.Module):
    """``depth`` blocks of the chosen variant at one pyramid level; ``forward(x [B,C,Z,h,w], z_mm [B,Z])``."""

    def __init__(self, variant: str, ch: int, depth: int = 2, d_state: int = 16, s_ref: float = 6.5,
                 spacing_aware: bool = True, pe: bool = True, chunk: int = 16, dt_min: float = 0.02,
                 dt_max: float = 0.5, expand: float = 1.0, discretization: str = "zoh") -> None:
        super().__init__()
        if variant not in SAS_VARIANTS:
            raise ValueError(f"sas must be one of {SAS_VARIANTS}, got {variant!r}")
        self.variant = variant
        blocks = []
        for _ in range(int(depth) if variant != "none" else 0):
            if variant == "ssm":
                blocks.append(SSMBlock(ch, d_state=d_state, expand=expand, s_ref=s_ref, spacing_aware=spacing_aware,
                                       pe=pe, chunk=chunk, dt_min=dt_min, dt_max=dt_max,
                                       discretization=discretization))
            elif variant == "attn":
                blocks.append(AttnBlock(ch, s_ref=s_ref, spacing_aware=spacing_aware, pe=pe))
            elif variant == "gatedcnn":
                blocks.append(GatedCNNBlock(ch, expand=expand, pe=pe))
            elif variant == "conv3d":
                blocks.append(Conv3dBlock(ch))
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor, z_mm: torch.Tensor) -> torch.Tensor:
        for b in self.blocks:
            x = b(x, z_mm)
        return x
