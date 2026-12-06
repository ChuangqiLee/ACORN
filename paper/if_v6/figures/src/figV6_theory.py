"""Fig. v6-theory (Fig. 3 of the ACORN paper): the Gaussian model of Proposition app:PG drawn as closed forms (lines)
and checked by Monte Carlo (markers). Synthetic only: no analysis output, no measurement of the experiments.

Inputs: the folder of paper/if_v5/theory/check_v5 (model_g_check.py is imported for bayes_coef, closed_forms, Pi and
exact_moments; its archived output model_g_check_output.txt is checked: refused when labelled DRY RUN, and it must end
with 'failed: 0').

    python -I -B paper/if_v6/figures/src/figV6_theory.py --theory paper/if_v5/theory/check_v5 \
        --out paper/if_v6/figures [--captions paper/if_v6/captions] [--pairs 1000000]

Panels (full width 173.8 mm):
  (a) predicted Pi(beta) and realised Xi(beta) switch cost of ACORN against its weight, one setting, r = 0, 0.5, 0.9;
  (b) label-free weight beta* and realised optimum beta-circle against r, with the interval of weights at least as good
      as both estimates in realised cost;
  (c) realised / predicted cost against r for as-acquired, common-subset and ACORN at beta*;
  (d) the region r (MSE(c) + MSE(top)) <= Var(Y) of Proposition app:PG(e) over r and the summed relative errors, with
      random settings of the model simulated and classified by their Monte Carlo realised costs.
Every marker is asserted to lie within five Monte Carlo standard errors of its closed form; every closed form is
asserted against the exact Gaussian moments of model_g_check.exact_moments (1e-10). The script writes the figure
(PDF, PNG, SVG) and its legend (cap_theory.tex, macro \\capVsixTheory) with the design constants filled in.
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402
from matplotlib.ticker import FixedLocator  # noqa: E402

import v6style as S  # noqa: E402

NAME = "figV6_theory"
SEED = 20261115
Z_TOL = 5.0                      # Monte Carlo agreement: |mc - closed| <= Z_TOL standard errors
EXACT_TOL = 1e-10                # closed form against exact Gaussian moments

# setting of panels (a)-(c): Var(Y) = 1, two sources, the reduced visit keeps the second (weak) source only
V = 1.0
NU = 0.0
MSE_C = 0.80                     # MSE(c) / Var(Y)
KAPPA = 0.25                     # MSE(top) / Var(Y)
SIGMA = np.diag([1.0 / (1.0 / KAPPA - 1.0 / MSE_C), MSE_C / (1.0 - MSE_C)])   # 4/11 and 4
SUBSET = (1,)
R_CURVES = (0.0, 0.5, 0.9)       # panel (a)
BETA_GRID = (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875)                       # panel (a) interior markers
R_GRID = tuple(round(0.1 * i, 2) for i in range(11))                           # panels (b), (c)
R_GRID_OFF = tuple(round(0.05 + 0.1 * i, 2) for i in range(10))                # panel (c), ACORN markers
N_RANDOM = (26, 14)              # panel (d): numbers fixed in advance; drawing stops each class when its count is reached
MARGIN_D = 0.10                  # panel (d): distance in y from the boundary for a random setting to be kept
R_RANGE_D = (0.02, 0.98)         # panel (d): range of r drawn (design constant, stated in the legend)
Y_TOP_D = 2.25                   # panel (d): top of the y axis (data <= 2; the band above holds a label)

C_ACQ = S.EST_COL["as_acquired"]
C_COM = S.EST_COL["common_subset"]
C_ACN = S.EST_COL["acorn"]
R_COLS = {0.0: "#B4B4B4", 0.5: "#5E5E5E", 0.9: "#1A1A1A"}                        # neutral ramp over r (no estimator)
MS = 3.3                                                                        # marker size (pt) of the estimators
MS_SMALL = 2.0
MS_D = 2.6                                                                      # panel (d) markers
TOP_MM = 9.2                     # top of the plot areas (mm); room for the two-line title of (d)
PLOT_H = 47.0                    # height of the plot areas (mm)
H_MM = 77.4                      # figure height (mm)
SHADE_ACN = S.lighten(C_ACN, 0.86)
SHADE_COM = S.lighten(C_COM, 0.85)
TITLE_GAP_MIN = 4.0              # mm between consecutive panel titles
TITLE_RIGHT_MIN = 1.5            # mm from the last title to the right edge


# ----------------------------------------------------------------------------------------------- inputs
def load_model(folder: str):
    path = os.path.join(folder, "model_g_check.py")
    out = os.path.join(folder, "model_g_check_output.txt")
    if not os.path.isfile(path):
        raise SystemExit(f"not found: {path}")
    if not os.path.isfile(out):
        raise SystemExit(f"not found: {out}")
    txt = open(out).read()
    if S.DRY_PAT.search(txt):
        raise SystemExit(f"{out}: labelled DRY RUN; refusing")
    last = [ln for ln in txt.strip().splitlines() if ln.strip()][-1]
    m = re.match(r"checks:\s*(\d+),\s*failed:\s*(\d+)", last.strip())
    if not m or int(m.group(2)) != 0:
        raise SystemExit(f"{out}: last line {last!r} does not report 'failed: 0'")
    spec = importlib.util.spec_from_file_location("model_g_check", path)
    G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    print(f"model (G) module {path}; archived check: {last.strip()}")
    return G, int(m.group(1))


# ----------------------------------------------------------------------------------------------- closed forms
class Closed:
    """Closed forms of Proposition app:PG for one setting (v, r, Sigma, c), from model_g_check.closed_forms."""

    def __init__(self, G, v, r, Sigma, c):
        self.G, self.v, self.r, self.Sigma, self.c = G, v, r, Sigma, c
        self.cf = G.closed_forms(v, r, Sigma, c)
        self.M = self.cf["M_AA"]
        self.kap = self.cf["kappa_top"]
        self.bs = self.cf["beta_star"]
        self.bc = self.cf["beta_circ"]

    def Pi(self, b):
        cf = self.cf
        return self.G.Pi(b, cf["M_AA"], cf["M_AB"], cf["M_BB"])

    def Xi(self, b):                                  # Proposition app:PG(d)
        return self.Pi(b) - 2 * self.r * self.kap * self.M * (2 - b)

    def ratio(self, b):
        return self.Xi(b) / self.Pi(b)

    def gain(self, b):                                # Xi(b) - min(Xi(0), Xi(1)): <= 0 when b is at least as good as both
        return self.Xi(b) - min(self.Xi(0.0), self.Xi(1.0))

    def meet_condition(self):
        return self.r * (self.cf["mse_c"] + self.cf["mse_top"]) <= self.v

    def check_exact(self, betas, log):
        """Closed forms against the exact Gaussian moments (both directions)."""
        for A in (1, 2):
            ex = self.G.exact_moments(self.v, self.r, self.Sigma, self.c, A)
            for q in ("beta_star", "beta_circ"):
                assert abs(ex[q] - self.cf[q]) <= EXACT_TOL, (q, A, ex[q], self.cf[q])
            for b in betas:
                assert abs(ex["X"](b) - self.Xi(b)) <= EXACT_TOL, ("Xi", A, b)
                log["exact"] += 1
            log["exact"] += 2


# ----------------------------------------------------------------------------------------------- Monte Carlo
class MC:
    """n simulated visit pairs of model (G); per-pair quantities for direction A (1: complete visit first)."""

    def __init__(self, G, v, nu, r, Sigma, c, n, rng):
        K = Sigma.shape[0]
        a_top, _ = G.bayes_coef(v, Sigma, list(range(K)))
        a_c, _ = G.bayes_coef(v, Sigma, list(c))
        sv = math.sqrt(v)
        y1 = rng.standard_normal(n)
        y2 = r * y1 + math.sqrt(max(0.0, 1.0 - r * r)) * rng.standard_normal(n)
        Y = {1: nu + sv * y1, 2: nu + sv * y2}
        Lz = np.linalg.cholesky(Sigma)
        self.d = {}
        for t in (1, 2):
            St = Y[t][:, None] + rng.standard_normal((n, K)) @ Lz.T
            self.d[t] = dict(Y=Y[t], mt=nu + (St - nu) @ a_top, mc=nu + (St - nu) @ a_c)
        self.n = n

    def direction(self, A):
        B = 3 - A
        d = self.d
        sB = 1.0 if B == 2 else -1.0
        RA = d[A]["mt"] - d[A]["mc"]
        RB = d[B]["mt"] - d[B]["mc"]
        de = (d[A]["Y"] - d[A]["mt"]) - (d[B]["Y"] - d[B]["mt"])
        Dl = d[2]["Y"] - d[1]["Y"]
        F = d[2]["mt"] - d[1]["mt"]
        return dict(RA=RA, RB=RB, de=de, Dl=Dl, F=F, sB=sB, mcB=d[B]["mc"], mtA=d[A]["mt"], n=self.n)

    @staticmethod
    def xi_pp(D, b):                                  # per pair: (T - Delta)^2 - (F - Delta)^2
        T = D["sB"] * (D["mcB"] + (1 - b) * D["RA"] - D["mtA"])
        return (T - D["Dl"]) ** 2 - (D["F"] - D["Dl"]) ** 2

    @staticmethod
    def pi_pp(D, b):                                  # per pair: (R_B - (1 - b) R_A)^2, label-free
        return (D["RB"] - (1 - b) * D["RA"]) ** 2


def mean_se(x):
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x)))


def ratio_se(x, y):
    """Ratio of means and its delta-method standard error."""
    my = float(y.mean())
    q = float(x.mean()) / my
    return q, float((x - q * y).std(ddof=1) / (math.sqrt(len(x)) * abs(my)))


def weights_mc(D):
    """Label-free weight beta* = 1 - E[R_A R_B]/E[R_A^2] (readings only) and realised optimum
    beta-circle = 1 - E[R_A (R_B - (e_A - e_B))]/E[R_A^2] (uses the reference), with standard errors."""
    RA2 = D["RA"] ** 2
    q1, s1 = ratio_se(D["RA"] * D["RB"], RA2)
    q2, s2 = ratio_se(D["RA"] * (D["RB"] - D["de"]), RA2)
    return (1 - q1, s1), (1 - q2, s2)


def agree(log, what, mc, se, closed):
    z = abs(mc - closed) / se if se > 0 else (0.0 if abs(mc - closed) < 1e-12 else math.inf)
    log["mc"] += 1
    log["zmax"] = max(log["zmax"], z)
    if z > Z_TOL:
        raise SystemExit(f"Monte Carlo disagrees with the closed form: {what}: mc {mc:.6f} (se {se:.2e}), "
                         f"closed {closed:.6f}, z = {z:.2f}")


# ----------------------------------------------------------------------------------------------- computations
def compute(G, n, log):
    rng = np.random.default_rng(SEED)
    res = {"a": {}, "b": [], "c_off": [], "d": []}
    # one simulation per r of the grid (both directions checked, direction A = 1 drawn)
    sims = {}
    for r in sorted(set(R_CURVES) | set(R_GRID) | set(R_GRID_OFF)):
        cl = Closed(G, V, r, SIGMA, SUBSET)
        assert abs(cl.cf["mse_c"] / V - MSE_C) < 1e-12 and abs(cl.kap - KAPPA) < 1e-12
        cl.check_exact((0.0, 0.25, 0.5, 0.75, 1.0, cl.bs, cl.bc), log)
        mc = MC(G, V, NU, r, SIGMA, SUBSET, n, rng)
        out = {}
        for A in (1, 2):
            D = mc.direction(A)
            (bs, sbs), (bc, sbc) = weights_mc(D)
            agree(log, f"beta* r={r} A={A}", bs, sbs, cl.bs)
            agree(log, f"beta-circle r={r} A={A}", bc, sbc, cl.bc)
            pts = {}
            for key, b in (("acq", 1.0), ("com", 0.0), ("acorn", bs), ("opt", bc)) + tuple(
                    (f"g{b:.3f}", b) for b in BETA_GRID):
                xm, xs = mean_se(MC.xi_pp(D, b))
                pm, ps = mean_se(MC.pi_pp(D, b))
                agree(log, f"Xi({key}) r={r} A={A}", xm, xs, cl.Xi(b))
                agree(log, f"Pi({key}) r={r} A={A}", pm, ps, cl.Pi(b))
                q, qs = ratio_se(MC.xi_pp(D, b), MC.pi_pp(D, b))
                agree(log, f"ratio({key}) r={r} A={A}", q, qs, cl.ratio(b))
                pts[key] = dict(b=b, xi=xm, pi=pm, ratio=q)
            out[A] = dict(bs=bs, bc=bc, pts=pts)
        sims[r] = (cl, out[1])
    res["sims"] = sims
    # panel (d): random settings of the model (2-4 sources, independent or equicorrelated noise, any proper subset,
    # any variance and mean), kept when they lie at least MARGIN_D (in y) from the boundary
    rng_d = np.random.default_rng(SEED + 1)
    want = {True: N_RANDOM[0], False: N_RANDOM[1]}
    got = {True: 0, False: 0}
    tries = 0
    while (got[True] < want[True] or got[False] < want[False]) and tries < 200000:
        tries += 1
        K = int(rng_d.integers(2, 5))
        sd = rng_d.uniform(0.3, 3.0, K)
        rho = float(rng_d.uniform(0.0, 0.5)) if rng_d.random() < 0.5 else 0.0
        Sigma = (rho * np.ones((K, K)) + (1 - rho) * np.eye(K)) * np.outer(sd, sd)
        subs = [c for k in range(1, K) for c in itertools.combinations(range(K), k)]
        c = subs[int(rng_d.integers(len(subs)))]
        v = float(rng_d.uniform(0.5, 2.5))
        nu = float(rng_d.uniform(-2.0, 2.0))
        r = float(rng_d.uniform(*R_RANGE_D))
        cl = Closed(G, v, r, Sigma, c)
        y = (cl.cf["mse_c"] + cl.cf["mse_top"]) / v
        inside = cl.meet_condition()
        if got[inside] >= want[inside]:
            continue
        if abs(y - 1.0 / r) < MARGIN_D:
            log["d_margin"] += 1
            continue
        if not inside and r < 0.5 + 1e-9:
            raise AssertionError("outside the region at r <= 1/2 contradicts Proposition app:PG(e)")
        cl.check_exact((0.0, 1.0, cl.bs), log)
        mc = MC(G, v, nu, r, Sigma, c, n, rng_d)
        D = mc.direction(1)
        (bs, sbs), _ = weights_mc(D)
        agree(log, f"(d) beta* r={r:.3f}", bs, sbs, cl.bs)
        x_s = MC.xi_pp(D, bs)
        x_0, x_1 = MC.xi_pp(D, 0.0), MC.xi_pp(D, 1.0)
        best = x_0 if cl.Xi(0.0) <= cl.Xi(1.0) else x_1
        gm, gs = mean_se(x_s - best)
        gc = cl.Xi(bs) - min(cl.Xi(0.0), cl.Xi(1.0))
        agree(log, f"(d) Xi(beta*) - min r={r:.3f}", gm, gs, gc)
        if abs(gc) <= 2 * Z_TOL * gs:                 # a near-tie (e.g. beta* close to 1): not resolvable, not drawn
            log["d_tie"] += 1
            continue
        if not ((gm <= 0) == (gc <= 0) == inside):
            raise SystemExit(f"(d) setting r={r:.3f} y={y:.3f}: closed {gc:.5f}, mc {gm:.5f} (se {gs:.1e}), "
                             f"region {inside}: classification not resolved by the simulation")
        got[inside] += 1
        log["d"] += 1
        res["d"].append(dict(r=r, y=y, inside=bool(gm <= 0), K=K))
    if got[True] < want[True] or got[False] < want[False]:
        raise SystemExit(f"(d) could not draw the random settings ({got})")
    return res


# ----------------------------------------------------------------------------------------------- drawing helpers
def mk(ax, x, y, marker, color, filled=True, ms=MS, z=6, mew=0.6, ec=None):
    ax.plot([x], [y], ls="none", marker=marker, ms=ms * math.sqrt(S.AREA.get(marker, 1.0)),
            mfc=color if filled else S.WHITE, mec=ec or color, mew=mew, zorder=z, clip_on=False)


def tick_g(axis, locs):
    """Ticks with the shortest decimals ('{:g}': 0, 0.25, 0.5, 1), one convention on every axis of the figure."""
    axis.set_major_locator(FixedLocator(list(locs)))
    axis.set_major_formatter(lambda v, _: S.fmt_num(v, "{:g}"))


def r_ticks(ax, pad=0.03):
    ax.set_xlim(-pad, 1 + pad)
    tick_g(ax.xaxis, (0, 0.25, 0.5, 0.75, 1.0))
    ax.set_xlabel("Correlation $r$ between visits")


def rich(ax, x, y, parts, color=S.INK, ha="left", trans=None, gap=0.35, z=8):
    """One line of text made of pieces on a common baseline at (x, y): plain pieces at 7 pt, pieces with a script at
    the size that keeps the script at 6 pt (S.label_size). Returns the (x0, x1) extent in mm relative to the anchor."""
    fig = ax.figure
    sizes = [S.label_size(p) for p in parts]
    widths = [S.text_size_mm(fig, p, sz)[0] for p, sz in zip(parts, sizes)]
    total = sum(widths) + gap * (len(parts) - 1)
    T = S.local_mm(ax, x, y, trans)
    cx = {"left": 0.0, "right": -total, "center": -total / 2}[ha]
    x0 = cx
    for p, sz, w in zip(parts, sizes, widths):
        ax.text(cx, 0.0, p, transform=T, fontsize=sz, ha="left", va="baseline", color=color, clip_on=False, zorder=z)
        cx += w + gap
    return x0, cx - gap


def place_free(ax, texts, cands, pts, pad_mm=0.9, **kw):
    """Put a label (first wording in texts that fits) at the first candidate position (x, y, ha, va) whose box keeps
    pad_mm clear of every point in pts (data coordinates). Moves labels, never points: no setting is dropped for the
    layout."""
    fig = ax.figure
    rend = fig.canvas.get_renderer()
    pad = pad_mm * S.MM_IN * fig.dpi
    disp = ax.transData.transform(np.asarray(pts, float)) if len(pts) else np.zeros((0, 2))
    for text in ([texts] if isinstance(texts, str) else texts):
        for x, y, ha, va in cands:
            t = ax.text(x, y, text, ha=ha, va=va, **kw)
            bb = t.get_window_extent(rend)
            hit = ((disp[:, 0] > bb.x0 - pad) & (disp[:, 0] < bb.x1 + pad) &
                   (disp[:, 1] > bb.y0 - pad) & (disp[:, 1] < bb.y1 + pad)).any()
            if not hit:
                return t, (x, y)
            t.remove()
    raise SystemExit(f"panel (d): no free place for the label {texts!r}; add a candidate position")


def strip_row(F, x, y, items, gap=3.6):
    """A row of legend entries on the canvas: symbol (S.legend_strip with an empty label, or a shaded swatch) and a
    label set with rich(), so that beta* and beta-circle carry 6-pt scripts. Returns the x end (mm)."""
    cv = F.cv
    cx = x
    for it in items:
        kind = it["kind"]
        if kind == "shade":
            cv.add_patch(Rectangle((cx, y - 1.2), 3.6, 2.4, fc=it["fc"], ec="none", transform=cv.transData,
                                   clip_on=False))
            xe = cx + 3.6
        elif kind == "pair":                        # two markers side by side
            for k, (m, c) in enumerate(it["markers"]):
                cv.add_artist(Line2D([cx + 1.0 + 2.4 * k], [y], ls="none", marker=m,
                                     ms=it.get("ms", MS) * math.sqrt(S.AREA.get(m, 1.0)), mfc=c, mec=S.WHITE,
                                     mew=0.3, transform=cv.transData, clip_on=False))
            xe = cx + 4.4
        else:
            sym = {k: v for k, v in it.items() if k != "parts"}
            sym["label"] = ""
            xe, _ = S.legend_strip(cv, cx, y, [sym])
        _, x1 = rich(cv, xe + 0.9, y + 0.85, it["parts"], trans=cv.transData)
        cx = xe + 0.9 + x1 + gap
    return cx - gap


# ----------------------------------------------------------------------------------------------- figure
def draw(res, n):
    F = S.V6Figure(height_mm=H_MM)
    top, h = TOP_MM, PLOT_H
    xa, wa = 9.5, 40.0
    xb, wb = xa + wa + 11.5, 29.5
    xc, wc = xb + wb + 11.5, 29.5
    xd, wd = xc + wc + 11.5, S.W_FULL - (xc + wc + 11.5) - 1.0
    sims = res["sims"]
    cr = {r: sims[r][0] for r in sims}
    rr = np.linspace(0, 1, 401)
    bb = np.linspace(0, 1, 401)
    r_cross = 1.0 / (MSE_C + KAPPA)
    G = cr[R_GRID[0]].G
    title_ends = []

    # ---- (a) cost against the weight
    ax = F.ax(xa, top, wa, h, style="y")
    title_ends.append((1.0, S.panel_title_bold(F, 1.0, 1.0, "a", "Predicted and realised cost")))
    for r in R_CURVES:
        cl, o = sims[r]
        col = R_COLS[r]
        ax.plot(bb, [cl.Pi(b) for b in bb], color=col, lw=0.8, ls=(0, (3.2, 1.6)), zorder=3)
        ax.plot(bb, [cl.Xi(b) for b in bb], color=col, lw=0.9, zorder=3)
        p = o["pts"]
        for b in BETA_GRID:
            q = p[f"g{b:.3f}"]
            mk(ax, b, q["pi"], "o", col, filled=False, ms=MS_SMALL, z=4, mew=0.5)
            mk(ax, b, q["xi"], "o", col, filled=True, ms=MS_SMALL, z=4.5, mew=0.5)
        same = r == 0.0                     # Pi = Xi and beta* = beta-circle = 1: only the two end markers are drawn
        for key, m, c in (("acq", "o", C_ACQ), ("com", "s", C_COM), ("acorn", "D", C_ACN)):
            if same and key == "acorn":
                continue
            q = p[key]
            if not same:
                mk(ax, q["b"], q["pi"], m, c, filled=False, z=7)
            mk(ax, q["b"], q["xi"], m, c, filled=True, z=7.5)
        if not same:
            q = p["opt"]
            mk(ax, q["b"], q["xi"], "v", S.INK, filled=True, ms=MS, z=8)
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(0, 1.2)
    tick_g(ax.xaxis, (0, 0.25, 0.5, 0.75, 1.0))
    tick_g(ax.yaxis, (0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2))
    ax.set_xlabel(r"Weight $\beta$ of ACORN")
    ax.set_ylabel(r"Switch cost / Var($Y$)")
    for i, r in enumerate(R_CURVES):                 # key of the line shades, upper middle (free of curves)
        yk = 1.02 - 0.085 * i
        ax.plot([0.40, 0.50], [yk, yk], color=R_COLS[r], lw=0.9, zorder=5)
        ax.text(0.53, yk, f"$r$ = {r:g}", ha="left", va="center", fontsize=S.FS, color=S.INK)
    ax.text(0.045, 1.2, "common-\nsubset", ha="left", va="top", fontsize=S.FS, color=C_COM, linespacing=0.95)
    ax.text(1.0, 1.2, "as-\nacquired", ha="right", va="top", fontsize=S.FS, color=C_ACQ, linespacing=0.95)

    # ---- (b) weights against r
    ax = F.ax(xb, top, wb, h, style="y")
    title_ends.append((xb - 9.5, S.panel_title_bold(F, xb - 9.5, 1.0, "b", r"Weights against $\boldsymbol{r}$")))
    bc_line = np.array([G.closed_forms(V, r, SIGMA, SUBSET)["beta_circ"] for r in rr])
    bs_line = np.array([G.closed_forms(V, r, SIGMA, SUBSET)["beta_star"] for r in rr])
    lo = np.maximum(0, 2 * bc_line - 1)
    hi = np.minimum(1, 2 * bc_line)
    ax.fill_between(rr, lo, hi, color=SHADE_ACN, lw=0, zorder=1)
    ax.plot(rr, lo, color=S.lighten(C_ACN, 0.55), lw=0.4, zorder=1.5)
    ax.plot(rr, hi, color=S.lighten(C_ACN, 0.55), lw=0.4, zorder=1.5)
    ax.plot(rr, bs_line, color=C_ACN, lw=0.9, zorder=3)
    ax.plot(rr, bc_line, color=S.INK, lw=0.9, zorder=3)              # solid: dashed means label-free cost only
    for r in R_GRID:
        o = sims[r][1]
        mk(ax, r, o["bs"], "D", C_ACN, z=6)
        mk(ax, r, o["bc"], "v", S.INK, z=6)
    ax.axvline(r_cross, color=S.REFLINE, lw=0.5, ls=(0, (1, 1.4)), zorder=2)
    ax.set_ylim(-0.02, 1.04)
    tick_g(ax.yaxis, (0, 0.2, 0.4, 0.6, 0.8, 1.0))
    ax.set_ylabel(r"Weight $\beta$")
    r_ticks(ax)
    rich(ax, 0.535, 0.75, [r"$\beta^{*}$"], color=C_ACN)
    rich(ax, 0.27, 0.615, [r"$\beta^{\circ}$"], color=S.INK)
    ax.text(0.92, 0.03, "at least\nas good\nas both", ha="right", va="bottom", fontsize=S.FS,
            color=S.mix(C_ACN, S.INK, 0.2), linespacing=0.95)

    # ---- (c) ratio realised / predicted against r
    ax = F.ax(xc, top, wc, h, style="y")
    title_ends.append((xc - 9.5, S.panel_title_bold(F, xc - 9.5, 1.0, "c", "Realised / predicted cost")))
    ax.axhline(1.0, color=S.REFLINE, lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax.axhline(0.0, color=S.EDGE, lw=0.4, zorder=1)
    rat_acq = np.array([1 - 2 * r * KAPPA for r in rr])
    rat_com = np.array([1 - 2 * r * KAPPA / (1 - r * (MSE_C - KAPPA)) for r in rr])
    for r in (0.0, 0.5, 1.0):                       # the drawn lines are the module's closed forms
        cf = cr[r].cf
        i = int(round(r * 400))
        assert abs(cf["ratio_naive"] - rat_acq[i]) < 1e-12 and abs(cf["ratio_meet"] - rat_com[i]) < 1e-12
        assert abs(cf["ratio_W_star"] - rat_com[i]) < 1e-12
    cx_ = Closed(G, V, r_cross, SIGMA, SUBSET)      # the dotted line: common-subset realised cost 0 at r_cross
    assert abs(cx_.Xi(0.0)) < 1e-12 and abs(cx_.cf["ratio_meet"]) < 1e-12, "ratio of (c) does not reach 0 at r_cross"
    assert abs(r_cross * (cx_.cf["mse_c"] + cx_.cf["mse_top"]) - V) < 1e-12
    ax.plot(rr, rat_acq, color=C_ACQ, lw=0.9, zorder=3)
    ax.plot(rr, rat_com, color=C_COM, lw=0.9, zorder=3)
    ax.plot(rr, rat_com, color=C_ACN, lw=0.9, ls=(0, (2.4, 2.4)), zorder=3.5)
    ax.axvline(r_cross, color=S.REFLINE, lw=0.5, ls=(0, (1, 1.4)), zorder=2)
    for r in R_GRID:
        p = sims[r][1]["pts"]
        mk(ax, r, p["acq"]["ratio"], "o", C_ACQ, z=6)
        if r > 0.0:
            mk(ax, r, p["com"]["ratio"], "s", C_COM, z=6)
    for r in R_GRID_OFF:
        p = sims[r][1]["pts"]
        mk(ax, r, p["acorn"]["ratio"], "D", C_ACN, z=6)
    ax.set_ylim(-0.2, 1.16)
    tick_g(ax.yaxis, (-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0))
    ax.set_ylabel("Realised / predicted cost")
    r_ticks(ax)
    ax.text(0.5, 1.025, "realised = predicted", ha="center", va="bottom", fontsize=S.FS, color=S.GREY_TXT)
    ax.text(0.47, 0.815, "as-acquired", ha="left", va="bottom", fontsize=S.FS, color=C_ACQ)
    ax.text(0.02, 0.36, "common-subset", ha="left", va="bottom", fontsize=S.FS, color=C_COM)
    rich(ax, 0.02, 0.255, ["ACORN at", r"$\beta^{*}$"], color=C_ACN)

    # ---- (d) region where ACORN is at least as good as both
    ax = F.ax(xd, top, wd, h, style="none")
    # "at least as good as both" (the blue corner is where the common-subset change is better); the title runs over two
    # lines, the second aligned with the first's words
    t1, t2 = "Where ACORN is at least", "as good as both"
    title_ends.append((xd - 9.5, S.panel_title_bold(F, xd - 9.5, 1.0, "d", t1)))
    wl = S.text_size_mm(F.fig, "(d)", S.FS_TITLE, fontweight="bold")[0]
    F.cv.text(xd - 9.5 + wl + 1.2, 1.0 + 3.6, t2, fontsize=S.FS_TITLE, fontweight="bold", ha="left", va="top")
    # y <= 2 always (MSE(c) <= Var(Y), MSE(top) < Var(Y)): the band above 2 is free for the label of the blue corner
    assert all(p["y"] < 2.0 for p in res["d"])
    r_lo = 1.0 / Y_TOP_D
    rb = np.linspace(r_lo, 1.0, 300)
    ax.add_patch(Polygon(np.vstack([[0, 0], [0, Y_TOP_D], [r_lo, Y_TOP_D], np.c_[rb, 1 / rb], [1, 0]]), closed=True,
                         fc=SHADE_ACN, ec="none", zorder=0))
    ax.add_patch(Polygon(np.vstack([[r_lo, Y_TOP_D], np.c_[rb, 1 / rb], [1, Y_TOP_D]]), closed=True,
                         fc=SHADE_COM, ec="none", zorder=0))
    ax.plot(rb, 1 / rb, color=S.INK, lw=0.8, zorder=3)
    y_set = MSE_C + KAPPA
    ax.plot([0, 1], [y_set, y_set], color=S.EDGE, lw=0.6, ls=(0, (1, 1.4)), zorder=2)
    mk(ax, r_cross, y_set, "o", S.INK, filled=False, ms=3.0, z=5, mew=0.7)
    for p in res["d"]:
        if p["inside"]:
            mk(ax, p["r"], p["y"], "D", C_ACN, filled=True, ms=MS_D, z=6, ec=S.WHITE, mew=0.3)
        else:
            mk(ax, p["r"], p["y"], "s", C_COM, filled=True, ms=MS_D, z=6, ec=S.WHITE, mew=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, Y_TOP_D)
    tick_g(ax.xaxis, (0, 0.25, 0.5, 0.75, 1.0))
    tick_g(ax.yaxis, (0, 0.5, 1.0, 1.5, 2.0))
    S.style_axes(ax, grid="none")
    ax.set_ylabel(r"(MSE($c$) + MSE($\!\top\!$)) / Var($Y$)")
    ax.set_xlabel("Correlation $r$ between visits")
    rb_lab = np.linspace(1.0 / Y_TOP_D, 1.0, 120)     # labels keep clear of the markers and of the boundary curve
    pts = [(p["r"], p["y"]) for p in res["d"]] + [(r_cross, y_set)] + list(zip(rb_lab, 1 / rb_lab))
    lab_kw = dict(fontsize=S.FS, linespacing=0.95)
    place_free(ax, ("ACORN at least as\ngood as both", "ACORN at\nleast as good\nas both"),
               [(x, y, "left", "bottom") for y in (0.04, 0.22, 0.40) for x in (0.03, 0.15, 0.27)],
               pts, color=S.mix(C_ACN, S.INK, 0.2), **lab_kw)
    place_free(ax, "common-\nsubset better", [(0.985, Y_TOP_D - 0.02, "right", "top")], pts, color=C_COM, **lab_kw)
    place_free(ax, ("setting of (a)–(c)", "setting\nof (a)–(c)", "setting (a)–(c)"),
               [(x, y_set + dy, "left", va) for dy, va in ((0.04, "bottom"), (-0.04, "top"))
                for x in np.arange(0.02, 0.70, 0.02)], pts, pad_mm=0.6, color=S.EDGE, **lab_kw)

    # ---- title row: consecutive titles at least TITLE_GAP_MIN apart, the last one clear of the right edge
    for (x0, _), (x1, e0) in zip(title_ends[1:], title_ends[:-1]):
        gap = x0 - e0
        assert gap >= TITLE_GAP_MIN, f"panel titles {gap:.1f} mm apart (< {TITLE_GAP_MIN} mm)"
    assert S.W_FULL - title_ends[-1][1] >= TITLE_RIGHT_MIN, "last panel title too close to the right edge"
    print("title gaps (mm): " + ", ".join(f"{b[0] - a[1]:.1f}" for a, b in zip(title_ends[:-1], title_ends[1:]))
          + f"; right margin {S.W_FULL - title_ends[-1][1]:.1f}")

    # ---- legend strip (three rows)
    y0 = H_MM - 10.6
    rows = [
        [{"kind": "line", "color": S.INK, "lw": 0.9, "parts": [r"realised cost $\Xi$ (closed form)"]},
         {"kind": "line", "color": S.INK, "lw": 0.8, "ls": (0, (3.2, 1.6)),
          "parts": [r"predicted cost $\Pi$, label-free (closed form)"]},
         {"kind": "marker", "marker": "o", "color": S.INK, "ms": MS_SMALL, "parts": ["Monte Carlo, realised"]},
         {"kind": "marker", "marker": "o", "color": S.INK, "ms": MS_SMALL, "filled": False,
          "parts": ["Monte Carlo, predicted"]}],
        [{"kind": "marker", "marker": "o", "color": C_ACQ, "ms": MS, "parts": [r"as-acquired ($\beta$ = 1)"]},
         {"kind": "marker", "marker": "s", "color": C_COM, "ms": MS, "parts": [r"common-subset ($\beta$ = 0)"]},
         {"kind": "marker", "marker": "D", "color": C_ACN, "ms": MS,
          "parts": ["ACORN, label-free weight", r"$\beta^{*}$"]},
         {"kind": "marker", "marker": "v", "color": S.INK, "ms": MS, "parts": ["realised optimum", r"$\beta^{\circ}$"]}],
        [{"kind": "shade", "fc": SHADE_ACN, "parts": ["ACORN at least as good as both (realised)"]},
         {"kind": "shade", "fc": SHADE_COM, "parts": ["common-subset better (realised)"]},
         {"kind": "pair", "markers": (("D", C_ACN), ("s", C_COM)), "ms": MS_D,
          "parts": ["settings simulated in (d)"]}],
    ]
    for i, row in enumerate(rows):
        xe = strip_row(F, 2.0, y0 + 3.6 * i, row)
        assert xe <= S.W_FULL - 1.0, f"legend row {i + 1} too long ({xe:.1f} mm)"
    return F


def write_caption(path, n, log, res):
    n_in = sum(1 for p in res["d"] if p["inside"])
    n_out = len(res["d"]) - n_in
    assert (n_in, n_out) == N_RANDOM, (n_in, n_out)
    sig1 = SIGMA[0, 0]
    frac = "4/11" if abs(sig1 - 4 / 11) < 1e-12 else f"{sig1:.3f}"
    r_cross = 1 / (MSE_C + KAPPA)
    npairs = f"{n:,}".replace(",", "\\,")
    if n == 10 ** 6:
        npairs = "$10^6$"
    ties, marg = log["d_tie"], log["d_margin"]

    def n_set(k):
        return {0: "no setting", 1: "one setting"}.get(k, f"{k} settings")
    txt = rf"""%% cap_theory.tex -- legend of Fig. 3 (figV6_theory), WRITTEN BY paper/if_v6/figures/src/figV6_theory.py (do not edit by hand;
%% rerun the script). Synthetic: model (G) of Proposition app:PG; closed forms from paper/if_v5/theory/check_v5/model_g_check.py;
%% Monte Carlo {n} pairs per marker, seed {SEED}; {log['mc']} Monte Carlo values asserted within {Z_TOL:g} standard errors
%% of their closed forms (largest |z| = {log['zmax']:.2f}); {log['exact']} closed forms asserted against exact Gaussian moments.
%% Panel (d): drawing stopped at {N_RANDOM[0]} inside / {N_RANDOM[1]} outside (fixed in advance); {log['d_margin']} drawn settings within {MARGIN_D:g}
%% of the boundary and {ties} near-ties (|closed difference| <= {2 * Z_TOL:g} SE, ACORN's weight close to 1) were skipped; no layout filter.
\newcommand{{\capVsixTheory}}{{\textbf{{In the Gaussian model, the predicted switch cost bounds the realised cost from above, and ACORN at its label-free weight is at least as good as both estimates when $r\,(\operatorname{{MSE}}(c)+\operatorname{{MSE}}(\top))\le\operatorname{{Var}}(Y)$.}}
Model of Proposition~\ref{{app:PG}}; lines, closed forms; markers, Monte Carlo estimates ({npairs} pairs per marker). \panel{{a}}--\panel{{c}}~One setting: $\operatorname{{MSE}}(c)={MSE_C:.2f}$, $\operatorname{{MSE}}(\top)={KAPPA:.2f}$, $\operatorname{{Var}}(Y)=1$.
\panel{{a}}~Switch cost of ACORN against its weight; open square and diamond, predicted costs of the common-subset change and of ACORN at $\beta^*$.
\panel{{b}}~Label-free weight $\beta^*$ and realised optimum $\beta^\circ$ against $r$; shaded, weights at least as good as both.
\panel{{c}}~Realised over predicted cost; below 0, the estimate beats the complete-source change.
\panel{{d}}~Red, where ACORN at $\beta^*$ is at least as good as both; markers, {N_RANDOM[0] + N_RANDOM[1]} random settings (two to four sources, any proper subset, $r$ from {R_RANGE_D[0]:g} to {R_RANGE_D[1]:g}), marked by their simulated outcome; circle, the setting of \panel{{a}}--\panel{{c}} at its crossing, $r={r_cross:.3f}$ (dotted in \panel{{b}}, \panel{{c}}).}}
"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(txt)
    print(f"wrote {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--theory", required=True, help="folder with model_g_check.py and model_g_check_output.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--captions", default=None, help="folder of the legend (default: <out>/../captions)")
    ap.add_argument("--draft", action="store_true", help="write even when the layout check fails (development only)")
    ap.add_argument("--pairs", type=int, default=10 ** 6, help="simulated visit pairs per Monte Carlo marker")
    ap.add_argument("--allow-dry-run", action="store_true", help="accepted for the common interface; this figure "
                    "reads no analysis output and its only archived input must not be a DRY RUN")
    a = ap.parse_args(argv)
    S.setup()
    G, n_archived = load_model(a.theory)
    log = {"mc": 0, "exact": 0, "zmax": 0.0, "d": 0, "d_tie": 0, "d_margin": 0}
    res = compute(G, a.pairs, log)
    print(f"checks: {log['mc']} Monte Carlo values within {Z_TOL:g} SE (max |z| {log['zmax']:.2f}); "
          f"{log['exact']} closed forms against exact moments; {log['d']} random settings in (d) "
          f"(archived study: {n_archived} checks)")
    F = draw(res, a.pairs)
    F.save(a.out, NAME, strict=not a.draft)
    cap_dir = a.captions or os.path.join(os.path.dirname(os.path.abspath(a.out)), "captions")
    write_caption(os.path.join(cap_dir, "cap_theory.tex"), a.pairs, log, res)


if __name__ == "__main__":
    main()
