"""Fig. v6-cost: predicting the cost of a switch without labels.

Full width (173.8 mm), four panels, BraTS 2024 GLI test pairs unless stated:
  (a) as-acquired change, (b) common-subset change: predicted switch cost (x; plf_naive, plf_meet) against realised
      switch cost (y; mse_naive - mse_ff, mse_meet - mse_ff) for the 504 settings of the six any-subset systems; log
      axes, identity, region by marker and colour, filled = settings without the defining source (family KEY); realised
      cost <= 0 as open triangles in a strip below an axis break; small markers with alpha over a light-grey density
      underlay (hexbin); marginal histograms as unfilled steps, one line per region (the right one with a bin for the
      strip).
  (c) cost of ACORN as a function of the weight beta, per region (columns) and direction (rows), six systems and the 14
      subsets pooled (84 settings per small panel): predicted Pi(beta) and realised Xi(beta), rebuilt exactly from the
      per-setting errors (the realised quadratic through beta = 0, 1 and beta_W; the predicted one through beta = 0, 1
      with the same curvature); thin lines, realised cost of each system (14 settings each); the
      weight used (beta_W), the site's own weight (fold mean, J.primary.hypotheses.C6.fold_betas) and the interval of
      weights at least as good as both estimates in predicted cost. Descriptive, no intervals. First cohort only.
  (d) weights per region and direction: the weight used (beta_W, from the validation and calibration pairs), the site's
      own weight on BraTS 2024 GLI (J.primary.hypotheses.C6.fold_betas) and on LUMIERE (L.L5.CL6.fold_betas): mean with
      the smallest and largest over the fold fits; behind each row the BraTS interval of weights at least as good as both
      estimates (the band of (c)). The legend of (c) and (d) sits under (d) ("Lines and bands", "Markers").

Nothing from LUMIERE enters this figure except L.L5.CL6.fold_betas (the site's own weights, as reported).

    python -I -B paper/if_v6/figures/src/figV6_cost.py --brats <folder of the BraTS analysis outputs> \
        --lumiere <folder of the LUMIERE analysis outputs> --out paper/if_v6/figures
"""
from __future__ import annotations

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter, NullLocator  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

import v6style as S  # noqa: E402

NAME = "figV6_cost"
H_MM = 130.0
TOL = 1e-12                 # reconstruction identities and pooled sums against the JSON
LO, HI = 5e-5, 3.0          # common limits of the two scatter panels (cost in mL^(2/3))
REG_FULL = {"WT": "Whole tumour (WT)", "TC": "Tumour core (TC)", "ET": "Enhancing tumour (ET)"}
DIR_SHORT = {"full_first": "first", "full_second": "second"}
C_ACQ, C_COM = S.EST_COL["as_acquired"], S.EST_COL["common_subset"]
C_ACORN, C_SITE = S.EST_COL["acorn"], S.EST_COL["acorn_site"]
C_BAND = "#E8E8E8"            # weights at least as good as both estimates (predicted): (c) band, (d) bars
C_DENS = __import__("matplotlib").colors.LinearSegmentedColormap.from_list("v6dens", ["#EDEDED", "#ABABAB"])
C_SYS = "#ABABAB"           # thin realised-cost curves of the single systems in (c)
LS_PRED = (0, (3.2, 1.6))
LS_SITE = (0, (2.2, 1.2))


def need(cond: bool, msg: str) -> None:
    if not cond:
        raise SystemExit(f"{NAME}: assertion failed: {msg}")


def close(a: float, b: float, what: str, tol: float = TOL) -> float:
    d = abs(float(a) - float(b))
    need(d <= tol * max(1.0, abs(float(b))), f"{what}: {a!r} against {b!r} (difference {d:.3g})")
    return d


# ---------------------------------------------------------------------------------------------------- data
def load(a):
    df, dry1 = S.load_cells(os.path.join(a.brats, "cells_coreg_cube.csv"), a.allow_dry_run)
    J, dry2 = S.read_json_checked(os.path.join(a.brats, "results_rule_C_test.json"), a.allow_dry_run)
    L, dry3 = S.read_json_checked(os.path.join(a.lumiere, "results_rule_C_lumiere.json"), a.allow_dry_run)
    dry = dry1 or dry2 or dry3
    need(str(J.get("role")) == "test" and J["primary"]["protocol"] == "coreg", "BraTS JSON is the coreg test-set result")
    six = df[df["method"].isin(S.MULTI)].copy()
    need(len(six) == 504 == int(J["primary"]["hypotheses"]["n_cells"]), f"504 settings of the six systems ({len(six)})")
    need(set(six["n_pairs"].astype(int)) == {int(J["meta"]["n_pairs"]["coreg_cube"])}, "equal pair count per setting")
    fam = np.array([S.lacks_key(r, s) for r, s in zip(six["region"], six["subset"])])
    need(((six["family"] == "KEY").to_numpy() == fam).all(), "family KEY = settings without the defining source")
    need(int(fam.sum()) == 252, "252 settings without the defining source")
    need(set(six["subset"]) == set(S.SUBSETS) and set(six["direction"]) == set(S.DIRS), "subsets and directions")
    return six, J, L, dry


def reconstruct(six):
    """Per setting: M_AA, M_AB, M_BB of the cost quadratics, with the identities asserted."""
    b = six["beta_W"].to_numpy(float)
    need(((b > 0) & (b < 1)).all(), "weight used strictly inside (0, 1)")
    mn, mm, mw, mf = (six[c].to_numpy(float) for c in ("mse_naive", "mse_meet", "mse_W", "mse_ff"))
    pn, pm = six["plf_naive"].to_numpy(float), six["plf_meet"].to_numpy(float)
    maa = (mw - mm + b * (mm - mn)) / (b * (b - 1))
    mbb = pn
    mab = (maa + mbb - pm) / 2
    need((maa > 0).all(), "E[R_A^2] > 0 in every setting")

    def mse(x):
        return mm - x * (mm + maa - mn) + x * x * maa

    def pi(x):
        return (1 - x) ** 2 * maa - 2 * (1 - x) * mab + mbb

    worst = 0.0
    for got, ref, what in ((pi(1.0), pn, "Pi(1) = plf_naive"), (pi(0.0), pm, "Pi(0) = plf_meet"),
                           (mse(1.0), mn, "MSE(1) = mse_naive"), (mse(0.0), mm, "MSE(0) = mse_meet"),
                           (mse(b), mw, "MSE(beta_W) = mse_W")):
        for g, r in zip(got, ref):
            worst = max(worst, close(g, r, what))
    six = six.assign(MAA=maa, MAB=mab, MBB=mbb)
    return six, worst


def direction_free(six):
    """The common-subset change reads both visits with the same subset: plf_meet, mse_meet and mse_ff do not depend on
    the direction. Asserted exactly; returns the number of distinct positions in panel (b)."""
    idx = ["method", "region", "subset"]
    for c in ("plf_meet", "mse_meet", "mse_ff"):
        p = six.pivot_table(index=idx, columns="direction", values=c, aggfunc="first")
        need(len(p) == 252 and float((p["full_first"] - p["full_second"]).abs().max()) == 0.0,
             f"{c} identical for both directions")
    return len(six.drop_duplicates(idx))


def pooled_checks(six, J):
    """Pooled values the legend states, against the JSON (ratio of sums and rank correlation of C4; C1, C2 points)."""
    from scipy import stats
    H = J["primary"]["hypotheses"]
    BI = J["exploratory_beyond_rule_C"]["primary"]["C4_bootstrap_intervals"]
    key = (six["family"] == "KEY").to_numpy()
    out = {}
    for est, px, my in (("naive", "plf_naive", "mse_naive"), ("meet", "plf_meet", "mse_meet")):
        x = six[px].to_numpy(float)
        y = (six[my] - six["mse_ff"]).to_numpy(float)
        ratio = y.sum() / x.sum()
        rho = float(stats.spearmanr(x, y)[0])
        close(ratio, H["C4"][est]["ratio_of_sums"], f"C4 {est} ratio of sums")
        close(rho, H["C4"][est]["spearman"], f"C4 {est} Spearman")
        need(int(H["C4"][est]["n_cells"]) == len(x), f"C4 {est} n_cells")
        bi = BI[est]
        need(bi["ratio_lo95"] < bi["ratio_hi95"] and bi["spearman_lo95"] < bi["spearman_hi95"], f"C4 {est} intervals")
        need(not key[y <= 0].any(), f"{est}: every setting with realised cost <= 0 keeps the defining source (open)")
        out[est] = {"ratio": ratio, "spearman": rho, "n_nonpos": int((y <= 0).sum()), "x": x, "y": y, "bi": bi}
    sw, sn, sm = (six[c].sum() for c in ("mse_W", "mse_naive", "mse_meet"))
    close(sw / sn - 1, H["C1"]["point"], "C1 point (ACORN against as-acquired)")
    close(sw / sm - 1, H["C2"]["point"], "C2 point (ACORN against common-subset)")
    return out


def quad(g):
    """Mean per setting of Pi(beta) and Xi(beta) over the settings in g (sums of exact per-setting quadratics)."""
    n = len(g)
    A, B, C = g["MAA"].sum(), g["MAB"].sum(), g["MBB"].sum()
    sm, sn, sf = g["mse_meet"].sum(), g["mse_naive"].sum(), g["mse_ff"].sum()

    def Pi(x):
        return ((1 - x) ** 2 * A - 2 * (1 - x) * B + C) / n

    def Xi(x):
        return (sm - x * (sm + A - sn) + x * x * A - sf) / n

    return Pi, Xi, A, B


def curves(six, J):
    """Pooled cost quadratics per region x direction (84 settings each), and the realised curve of each system."""
    fb = J["primary"]["hypotheses"]["C6"]["fold_betas"]
    grid = np.linspace(0, 1, 20001)
    res = {}
    for r in S.REGIONS:
        for d in S.DIRS:
            g = six[(six["region"] == r) & (six["direction"] == d)]
            need(len(g) == 84, f"{r} {d}: 84 settings")
            bw = g["beta_W"].unique()
            need(len(bw) == 1, f"{r} {d}: one weight used")
            bw = float(bw[0])
            n = len(g)
            Pi, Xi, A, B = quad(g)
            # the pooled quadratic equals the sum of the per-setting ones (checked at the fixing points)
            close(Pi(1.0) * n, g["plf_naive"].sum(), f"{r} {d} pooled Pi(1)")
            close(Pi(0.0) * n, g["plf_meet"].sum(), f"{r} {d} pooled Pi(0)")
            close(Xi(1.0) * n, (g["mse_naive"] - g["mse_ff"]).sum(), f"{r} {d} pooled Xi(1)")
            close(Xi(0.0) * n, (g["mse_meet"] - g["mse_ff"]).sum(), f"{r} {d} pooled Xi(0)")
            close(Xi(bw) * n, (g["mse_W"] - g["mse_ff"]).sum(), f"{r} {d} pooled Xi(beta_W)")
            # each system: 14 settings; the pooled mean is the mean of the six system curves
            sys_xi = []
            for m in S.MULTI:
                h = g[g["method"] == m]
                need(len(h) == 14, f"{r} {d} {m}: 14 subsets")
                _, Xs, _, _ = quad(h)
                close(Xs(bw) * 14, (h["mse_W"] - h["mse_ff"]).sum(), f"{r} {d} {m} Xi(beta_W)")
                sys_xi.append(Xs)
            close(np.mean([X(0.37) for X in sys_xi]), Xi(0.37), f"{r} {d} pooled = mean of the six systems")
            bstar = 1 - B / A
            need(0 < bstar < 1, f"{r} {d}: predicted minimiser inside (0, 1)")
            lo, hi = max(0.0, 2 * bstar - 1), min(1.0, 2 * bstar)
            ok = Pi(grid) <= min(Pi(0.0), Pi(1.0)) + 1e-15
            need(abs(grid[ok].min() - lo) < 1e-4 and abs(grid[ok].max() - hi) < 1e-4,
                 f"{r} {d}: interval of weights at least as good as both")
            need(lo <= bw <= hi, f"{r} {d}: weight used inside the band")
            site = fb[f"{r}|{d}"]
            res[(r, d)] = dict(Pi=Pi, Xi=Xi, sys=sys_xi, bw=bw, bstar=bstar, lo=lo, hi=hi, site=float(site["mean"]),
                               xmin=float(grid[np.argmin(Xi(grid))]), n=n,
                               xi_le_pi=bool((Xi(grid) <= Pi(grid)).all()))
    return res


# ---------------------------------------------------------------------------------------------------- text helpers
_MEASURE = {}
ALLOW = []                  # (pre, exponent) and (exponent, ')') of the composed unit labels: one word, touching by design


def width_mm(s, fs):
    """Text width (mm) measured at 600 dpi: the figure's own 100 dpi renderer rounds hinted advances and overstates
    long labels by up to 1 mm, which opened a visible gap before the exponent."""
    import matplotlib.pyplot as plt
    if "fig" not in _MEASURE:
        _MEASURE["fig"] = plt.figure(figsize=(2, 1), dpi=600)
    return S.text_size_mm(_MEASURE["fig"], s, fs)[0]


def unit_label(F, x, y, pre, rotate=False, post=")", color=S.INK):
    """'<pre>$^{2/3}$)' centred on (x, y) mm: pre and post at 7 pt, the exponent as mathtext at FS_MATH so that the
    script is 6.02 pt (a mathtext exponent inside a 7 pt label would fall to 4.9 pt). The parts share one baseline
    (rotation_mode 'anchor'); mathtext raises an exponent of 8.6 pt text by 1.31 mm, so it is lowered by 0.45 mm to
    the raise of a 7 pt line, and the 0.34 mm right bearing of the mathtext box is taken back before ')'."""
    sup = r"$^{2/3}$"
    w1, w2, w3 = width_mm(pre, S.FS), width_mm(sup, S.FS_MATH), width_mm(post, S.FS)
    g, back, drop = 0.06, 0.16, 0.45
    tot = w1 + g + w2 - back + w3
    cv = F.cv
    ALLOW.extend([(pre, sup), (sup, post)])
    kw = dict(ha="left", va="baseline", rotation_mode="anchor", color=color)
    parts = ((0.0, 0.0, pre, S.FS), (w1 + g, drop, sup, S.FS_MATH), (w1 + g + w2 - back, 0.0, post, S.FS))
    if not rotate:
        s0, yb = x - tot / 2, y + 0.85              # baseline below the visual centre
        for dx, dd, txt, fs in parts:
            cv.text(s0 + dx, yb + dd, txt, fontsize=fs, **kw)
    else:                                          # reads bottom to top; canvas y grows downwards
        s0, xb = y + tot / 2, x + 0.85
        for dy, dd, txt, fs in parts:
            cv.text(xb + dd, s0 - dy, txt, fontsize=fs, rotation=90, **kw)
    return tot


def log_axis(axis):
    axis.set_major_locator(LogLocator(base=10, numticks=30))
    axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 1.0, numticks=30))


def break_marks(F, x, ys):
    for y in ys:
        F.top.add_artist(Line2D([x - 0.9, x + 0.9], [y + 0.45, y - 0.45], color=S.INK, lw=S.LW_SPINE))


# ---------------------------------------------------------------------------------------------------- panels
def step_marginals(F, ax, groups, bins=26, size=5.6, pad=0.7):
    """Histograms above and right of a log-log scatter: one unfilled step line per region, same log bins as the axes."""
    fig = F.fig
    pos = ax.get_position()
    Wmm, Hmm = fig.get_figwidth() / S.MM_IN, fig.get_figheight() / S.MM_IN
    at = fig.add_axes([pos.x0, pos.y1 + pad / Hmm, pos.width, size / Hmm])
    ar = fig.add_axes([pos.x1 + pad / Wmm, pos.y0, size / Wmm, pos.height])
    ex = np.logspace(math.log10(LO), math.log10(HI), bins + 1)
    for gx, gy, c in groups:
        hx, _ = np.histogram(np.asarray(gx, float), bins=ex)
        hy, _ = np.histogram(np.asarray(gy, float), bins=ex)
        at.stairs(hx, ex, color=c, lw=0.7, baseline=0)
        ar.stairs(hy, ex, color=c, lw=0.7, baseline=0, orientation="horizontal")
    at.set_xscale("log")
    ar.set_yscale("log")
    at.set_xlim(LO, HI)
    ar.set_ylim(LO, HI)
    at.set_ylim(0, None)
    ar.set_xlim(0, None)
    for a, keep in ((at, "bottom"), (ar, "left")):
        for sp in ("top", "right", "left", "bottom"):
            a.spines[sp].set_visible(sp == keep)
            a.spines[sp].set_linewidth(0.4)
        a.set_xticks([])
        a.set_yticks([])
        a.minorticks_off()
        a.patch.set_visible(False)
    return at, ar


def scatter_panel(F, x0, y0, w, letter, title, data, six, strip_h=6.2, strip_gap=1.3, letter_x=None, ylabel=True):
    """Log-log scatter with an axis break: positive realised costs above, realised costs <= 0 in a strip below."""
    ax = F.ax(x0, y0, w, w, style=None)
    S.style_axes(ax, grid="none")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(LO, HI)
    ax.set_ylim(LO, HI)
    log_axis(ax.xaxis)
    log_axis(ax.yaxis)
    S.plain_log_ticks(ax)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax.tick_params(which="both", top=False, right=False)
    for v in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        ax.axhline(v, color=S.GRID, lw=0.4, zorder=0)
        ax.axvline(v, color=S.GRID, lw=0.4, zorder=0)
    ax.plot([LO, HI], [LO, HI], color=S.REFLINE, lw=0.6, ls=(0, (3, 2)), zorder=1)
    x, y = data["x"], data["y"]
    reg = six["region"].to_numpy()
    key = (six["family"] == "KEY").to_numpy()
    ypos_ = y > 0
    # density underlay: counts of settings per hexagon (log axes), light greys only
    ax.hexbin(x[ypos_], y[ypos_], xscale="log", yscale="log", gridsize=(17, 15), mincnt=1, bins="log", cmap=C_DENS,
              extent=(math.log10(LO), math.log10(HI), math.log10(LO), math.log10(HI)), linewidths=0.0, zorder=1)
    ax.set_xlim(LO, HI)                           # hexbin re-sets the log scales: limits, locators, plain labels again
    ax.set_ylim(LO, HI)
    log_axis(ax.xaxis)
    log_axis(ax.yaxis)
    S.plain_log_ticks(ax)
    ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    for fam_key in (False, True):
        for r in S.REGIONS:
            m = (reg == r) & (key == fam_key) & ypos_
            mk, col = S.REGION_MARKER[r], S.REGION_COL[r]
            ax.scatter(x[m], y[m], s=S.region_s(r, 5.5), marker=mk, lw=0.4, facecolors=col if fam_key else "white",
                       edgecolors=col, alpha=0.6 if fam_key else 0.75, zorder=3 if fam_key else 2)

    # strip of realised costs <= 0 (below the break); triangles packed into three levels so that none hides another
    ys = y0 + w + strip_gap
    st = F.ax(x0, ys, w, strip_h, style=None)
    S.style_axes(st, grid="none")
    st.set_xscale("log")
    st.set_xlim(LO, HI)
    st.set_ylim(0, 1)
    log_axis(st.xaxis)
    S.plain_log_ticks(st, axis="x")
    st.yaxis.set_major_locator(FixedLocator([0.5]))
    st.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "≤ 0"))
    st.yaxis.set_minor_locator(NullLocator())
    st.tick_params(axis="y", length=0)
    st.tick_params(which="both", top=False, right=False)
    for v in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        st.axvline(v, color=S.GRID, lw=0.4, zorder=0)
    npos = ~(y > 0)
    mm_per_dec = w / (math.log10(HI) - math.log10(LO))
    levels = tuple(0.21 + 0.148 * k for k in range(6))     # stacked upwards from the base, as a dot plot
    last = [-1e9] * len(levels)
    placed = {}
    order = np.argsort(x[npos], kind="stable")
    xs, rs = x[npos][order], reg[npos][order]
    lev_of = []
    for xv, r in zip(xs, rs):
        k = (float(xv), r)
        if k in placed:                         # same setting in both directions: same position (legend says so)
            lev_of.append(placed[k])
            continue
        pos = math.log10(xv) * mm_per_dec
        for li in range(len(levels)):
            if pos - last[li] >= 1.2:
                break
        else:
            need(False, f"{letter}: more than {len(levels)} levels needed for the triangles of the strip")
        last[li] = pos
        placed[k] = li
        lev_of.append(li)
    for r in S.REGIONS:
        m = rs == r
        if m.any():
            st.scatter(xs[m], [levels[i] for i, mm in zip(lev_of, m) if mm], s=10, marker="^", lw=0.5,
                       facecolors="white", edgecolors=S.REGION_COL[r], zorder=4, clip_on=False)
    break_marks(F, x0, (y0 + w, ys))

    # marginal histograms: unfilled steps, one line per region (not stacked); the right one gets a bin beside the strip
    groups = [(x[reg == r], y[(reg == r) & ypos_], S.REGION_COL[r]) for r in S.REGIONS]
    at, ar = step_marginals(F, ax, groups, bins=26, size=5.6, pad=0.7)
    hs = F.ax(x0 + w + 0.7, ys, 5.6, strip_h, style=None)
    total = 0
    for r in S.REGIONS:
        c = int(((reg == r) & npos).sum())
        total += c
        if c:
            hs.stairs([c], [0.15, 0.85], orientation="horizontal", color=S.REGION_COL[r], lw=0.7, baseline=0)
    need(total == data["n_nonpos"], f"{letter}: strip histogram counts every realised cost <= 0")
    hs.set_xlim(ar.get_xlim())
    hs.set_ylim(0, 1)
    for sp in ("top", "right", "bottom"):
        hs.spines[sp].set_visible(False)
    hs.spines["left"].set_linewidth(0.4)
    hs.set_xticks([])
    hs.set_yticks([])
    hs.patch.set_visible(False)

    # axis labels with their unit
    yb = ys + strip_h
    unit_label(F, x0 + w / 2, yb + 5.4, "Predicted switch cost Π (mL")
    if ylabel:
        unit_label(F, 3.6, y0 + (w + strip_gap + strip_h) / 2, "Realised switch cost Ξ (mL", rotate=True)
    S.panel_title_bold(F, letter_x if letter_x is not None else x0 - 4.0, 1.5, letter, title)
    return ax, st


def cost_panel(F, x0, y0, wpan, hpan, gapx, gapy, cur):
    """(c): 2 x 3 small multiples, columns = regions, rows = directions."""
    axes = {}
    bb = np.linspace(0, 1, 401)
    ylim = {}
    step = {"WT": 0.02, "TC": 0.1, "ET": 0.1}
    tfmt = {"WT": "{:.2f}", "TC": "{:.1f}", "ET": "{:.1f}"}
    for r in S.REGIONS:            # one value range per column (region), shared by both directions
        vals = np.concatenate([f(bb) for d in S.DIRS for f in [cur[(r, d)]["Pi"], cur[(r, d)]["Xi"]]
                               + cur[(r, d)]["sys"]])
        lo, hi = float(vals.min()), float(vals.max())
        ylim[r] = (math.floor((lo - 0.04 * (hi - lo)) / step[r]) * step[r], hi + 0.05 * (hi - lo))
        need(ylim[r][0] < lo and ylim[r][1] > hi, f"(c) {r}: every curve inside the axes")
    for j, r in enumerate(S.REGIONS):
        xa = x0 + j * (wpan + gapx)
        F.cv.add_artist(Line2D([xa + 1.6], [y0 - 2.6], ls="none", marker=S.REGION_MARKER[r],
                               ms=S.region_ms(r, 3.4), mfc=S.REGION_COL[r], mec=S.REGION_COL[r]))
        F.cv.text(xa + 3.4, y0 - 2.6, REG_FULL[r], ha="left", va="center", fontsize=S.FS, color=S.REGION_COL[r])
        for i, d in enumerate(S.DIRS):
            c = cur[(r, d)]
            ya = y0 + i * (hpan + gapy)
            ax = F.ax(xa, ya, wpan, hpan, style="y")
            axes[(r, d)] = ax
            ax.set_xlim(-0.03, 1.03)
            ax.set_ylim(*ylim[r])
            ax.axvspan(c["lo"], c["hi"], color=C_BAND, lw=0, zorder=0)
            for Xs in c["sys"]:
                ax.plot(bb, Xs(bb), color=C_SYS, lw=0.4, zorder=1)
            ax.axvline(c["site"], color=C_SITE, lw=0.9, ls=LS_SITE, zorder=2)
            ax.plot(bb, c["Pi"](bb), color=C_ACORN, lw=0.9, ls=LS_PRED, zorder=3)
            ax.plot(bb, c["Xi"](bb), color=C_ACORN, lw=0.9, zorder=3)
            for xb, col, mk in ((1.0, C_ACQ, "o"), (0.0, C_COM, "s"), (c["bw"], C_ACORN, "D")):
                ms = 3.3 * math.sqrt(S.AREA[mk])
                ax.plot([xb], [c["Pi"](xb)], ls="none", marker=mk, ms=ms, mfc="white", mec=col, mew=0.7, zorder=4,
                        clip_on=False)
                ax.plot([xb], [c["Xi"](xb)], ls="none", marker=mk, ms=ms, mfc=col, mec=col, mew=0.7, zorder=5,
                        clip_on=False)
            ax.xaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: {0: "0", 0.5: "0.5", 1: "1"}.get(v, "")))
            ax.yaxis.set_major_locator(FixedLocator(np.arange(ylim[r][0], ylim[r][1], step[r])))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _, f=tfmt[r]: S.fmt_num(v, f)))
            if i == 0:
                ax.tick_params(axis="x", labelbottom=False)
            else:
                ax.set_xlabel(r"Weight $\beta$")
    # row headers right of the block: the direction (as in (d): 'complete visit' + first / second)
    xr = x0 + 3 * wpan + 2 * gapx + 3.6
    for i, d in enumerate(S.DIRS):
        yc = y0 + i * (hpan + gapy) + hpan / 2
        F.cv.text(xr, yc, f"complete visit\n{DIR_SHORT[d]}", rotation=270, ha="center", va="center",
                  fontsize=S.FS, linespacing=1.15, multialignment="center")
    return axes


def weights_panel(F, x0, y0, w, h, cur, J, L):
    """(d): rows = region x direction; behind each row the interval of weights at least as good as both estimates in
    predicted cost on BraTS 2024 GLI (the grey band of (c)); the weight used; the site's own weight on both cohorts
    (mean, min-max over folds). The vertical lines at 0 and 1 (common-subset, as-acquired) are labelled in place."""
    fbB = J["primary"]["hypotheses"]["C6"]["fold_betas"]
    fbL = L["L5"]["CL6"]["fold_betas"]
    ax = F.ax(x0, y0, w, h, style="x")
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])
    rows = [(r, d) for r in S.REGIONS for d in S.DIRS]
    ypos = {}
    yy = 0.0
    for k, (r, d) in enumerate(rows):
        ypos[(r, d)] = yy
        yy -= 1.0 if d == "full_first" else 1.3
    ax.set_ylim(min(ypos.values()) - 0.55, 0.55)
    ax.set_xlim(-0.04, 1.04)
    ax.axvline(0.0, color=C_COM, lw=0.8, zorder=1)
    ax.axvline(1.0, color=C_ACQ, lw=0.8, zorder=1)
    ax.xaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: {0: "0", 0.5: "0.5", 1: "1"}.get(v, "")))
    ax.set_xlabel(r"Weight $\beta$")
    off = 0.29
    bl = blended_transform_factory(ax.transAxes, ax.transData)
    for (r, d), yc in ypos.items():
        c = cur[(r, d)]
        bw = c["bw"]
        b, l_ = fbB[f"{r}|{d}"], fbL[f"{r}|{d}"]
        for key, rec in (("bra", b), ("lum", l_)):
            for kk in ("mean", "min", "max"):
                need(0 < float(rec[kk]) < 1, f"(d) {key} {r} {d} {kk} inside (0, 1)")
            need(float(rec["min"]) <= float(rec["mean"]) <= float(rec["max"]), f"(d) {key} {r} {d} min <= mean <= max")
        need(c["lo"] <= bw <= c["hi"], f"(d) {r} {d}: weight used inside the interval drawn behind its row")
        ax.add_patch(Rectangle((c["lo"], yc - off - 0.13), c["hi"] - c["lo"], 2 * off + 0.26, fc=C_BAND, ec="none",
                               zorder=0.5))
        S.dot_ci(ax, bw, yc + off, color=C_ACORN, marker="D", ms=3.0, horizontal=True)
        S.dot_ci(ax, b["mean"], yc, b["min"], b["max"], color=C_SITE, marker="D", ms=3.0, horizontal=True, lw=0.9)
        S.dot_ci(ax, l_["mean"], yc - off, l_["min"], l_["max"], color=C_SITE, marker="D", filled=False, ms=3.0,
                 horizontal=True, lw=0.9)
        ax.text(-0.03, yc, DIR_SHORT[d], transform=bl, ha="right", va="center", fontsize=S.FS)
    for r in S.REGIONS:
        ym = (ypos[(r, "full_first")] + ypos[(r, "full_second")]) / 2
        T = S.local_mm(ax, 0, ym, bl)
        ax.add_artist(Line2D([-12.6], [0], ls="none", marker=S.REGION_MARKER[r], ms=S.region_ms(r, 3.4),
                             mfc=S.REGION_COL[r], mec=S.REGION_COL[r], transform=T, clip_on=False))
        ax.text(-11.4, 0, r, transform=T, ha="left", va="center", fontsize=S.FS, color=S.REGION_COL[r])
    T = S.local_mm(ax, 0, 0.55, bl)
    ax.text(-0.6, -3.9, "complete visit", transform=T, ha="right", va="bottom", fontsize=S.FS, style="italic",
            color=S.GREY_TXT)
    # direct labels of the two reference lines, above the axes
    for xv, lab, col, ha in ((0.0, "common-subset", C_COM, "left"), (1.0, "as-acquired", C_ACQ, "right")):
        Tl = S.local_mm(ax, xv, 1.0, blended_transform_factory(ax.transData, ax.transAxes))
        ax.text(0, -0.6, lab, transform=Tl, ha=ha, va="bottom", fontsize=S.FS, color=col, clip_on=False)
    return ax


def shared_legend(F, lx, ly, avail):
    """Legend of (c) and (d) under (d): two plain groups, 'Lines and bands' and 'Markers', one symbol column."""
    cv = F.cv
    xa, xt = lx + 1.9, lx + 5.0

    def hline(y, **kw):
        cv.add_artist(Line2D([xa - 1.8, xa + 1.8], [y, y], **kw))

    def vline(y, **kw):
        cv.add_artist(Line2D([xa, xa], [y - 1.3, y + 1.3], **kw))

    def mark(y, mk, col, filled=True, ci=False):
        if ci:
            hline(y, color=col, lw=0.9)
        cv.add_artist(Line2D([xa], [y], ls="none", marker=mk, ms=3.0 * math.sqrt(S.AREA[mk]), mec=col,
                             mfc=col if filled else "white", mew=0.7))

    rows = [
        ("head", "Lines and bands"),
        (lambda y: hline(y, color=C_ACORN, lw=0.9, ls=LS_PRED), r"predicted cost $\Pi(\beta)$ (c)"),
        (lambda y: hline(y, color=C_ACORN, lw=0.9), r"realised cost $\Xi(\beta)$ (c)"),
        (lambda y: hline(y, color=C_SYS, lw=0.4), "realised cost, each system (c)"),
        (lambda y: vline(y, color=C_SITE, lw=0.9, ls=LS_SITE), "site’s own weight, BraTS (c)"),
        (lambda y: cv.add_patch(Rectangle((xa - 1.8, y - 1.1), 3.6, 2.2, fc=C_BAND, ec="none")),
         "weights at least as good as both\nestimates, predicted (c, d)"),
        ("head", "Markers"),
        (lambda y: mark(y, "o", C_ACQ), r"as-acquired, $\beta$ = 1 (c)"),
        (lambda y: mark(y, "s", C_COM), r"common-subset, $\beta$ = 0 (c)"),
        (lambda y: mark(y, "D", C_ACORN), "ACORN, weight used (c, d)"),
        (lambda y: mark(y, "D", C_SITE, ci=True), "site’s own weight, BraTS 2024\nGLI, mean and range (d)"),
        (lambda y: mark(y, "D", C_SITE, filled=False, ci=True), "site’s own weight, LUMIERE,\nmean and range (d)"),
        ("note", "(c): open, predicted; filled, realised"),
    ]
    y = ly
    for sym, lab in rows:
        if sym == "head":
            if y > ly:
                y += 1.0
            cv.text(lx, y, lab, ha="left", va="center", fontsize=S.FS, fontweight="bold")
            y += 3.9
            continue
        nl = lab.count("\n")
        yc = y + nl * 1.5
        italic = sym == "note"
        if italic:
            y += 0.6
            yc = y
        else:
            sym(yc)
        x_text = lx if italic else xt
        wt = max(S.text_size_mm(F.fig, part, S.label_size(lab), style="italic" if italic else "normal")[0]
                 for part in lab.split("\n"))
        need(x_text + wt <= lx + avail, f"legend entry '{lab}' fits ({wt:.1f} mm)")
        cv.text(x_text, yc, lab, ha="left", va="center", fontsize=S.label_size(lab),
                style="italic" if italic else "normal", linespacing=1.15)
        y += 3.9 + nl * 3.0
    return y


# ---------------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--brats", required=True, help="folder with cells_coreg_cube.csv and results_rule_C_test.json")
    ap.add_argument("--lumiere", required=True, help="folder with results_rule_C_lumiere.json (fold weights only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-dry-run", action="store_true")
    a = ap.parse_args(argv)
    S.setup()
    six, J, L, dry = load(a)
    S.refuse_repo_out(a.out, dry)
    six, worst = reconstruct(six)
    n_distinct_b = direction_free(six)
    pc = pooled_checks(six, J)
    cur = curves(six, J)

    F = S.V6Figure(height_mm=H_MM)
    XL = 2.0                                     # x of the panel letters of the left column
    # ---- row 1: (a), (b) scatters with marginals and strips, (d) weights
    SW, SY, STH, STG = 39.5, 13.0, 6.2, 1.3
    axa, sta = scatter_panel(F, 14.0, SY, SW, "a", "As-acquired change", pc["naive"], six, STH, STG, letter_x=XL)
    axb, stb = scatter_panel(F, 71.0, SY, SW, "b", "Common-subset change", pc["meet"], six, STH, STG, ylabel=False)
    for ax in (axa, axb):
        need(abs(ax.get_xlim()[0] - LO) < 1e-15 and abs(ax.get_ylim()[1] - HI) < 1e-15, "scatter limits")
    for k in pc:
        xv, yv = pc[k]["x"], pc[k]["y"]
        need(float(xv.min()) >= 1.5 * LO, f"{k}: no predicted cost near the left edge")
        need(float(max(xv.max(), yv.max())) <= HI / 1.2, f"{k}: no cost near the upper edge")
        need(float(yv[yv > 0].min()) >= 1.5 * LO, f"{k}: no positive realised cost touches the break")
    y_bot = SY + SW + STG + STH                  # bottom of the strips = bottom of (d)
    dx = 141.0
    yd0, hd = 14.0, 32.0                          # (d) about 60 % of its former height; legend of (c), (d) below it
    weights_panel(F, dx, yd0, 172.6 - dx, hd, cur, J, L)
    S.panel_title_bold(F, 123.5, 1.5, "d", "Weights per region and direction")
    # legend of (a), (b)
    yl = 70.4
    items = [{"kind": "region", "region": r, "label": r} for r in S.REGIONS]
    items += [{"kind": "marker", "marker": "o", "color": S.INK, "label": "defining source withheld"},
              {"kind": "marker", "marker": "o", "color": S.INK, "filled": False, "label": "defining source present"},
              {"kind": "marker", "marker": "^", "color": S.INK, "filled": False, "label": "realised cost ≤ 0"}]
    xe, _ = S.legend_strip(F.cv, XL + 0.2, yl, items, gap=2.4)
    need(xe < 125.0, f"legend of (a), (b) ends at {xe:.1f} mm, into the legend of (c), (d)")

    # ---- row 2: (c) cost curves; shared legend of (c) and (d) at the right
    y2 = 74.6
    S.panel_title_bold(F, XL, y2, "c", "Switch cost of ACORN against the weight, six any-subset systems pooled")
    hp, gy, wp, gx = 17.6, 3.0, 31.0, 7.5
    y0c = y2 + 8.6
    cost_panel(F, 14.0, y0c, wp, hp, gx, gy, cur)
    unit_label(F, 3.6, y0c + hp + gy / 2, "Switch cost per setting (mL", rotate=True)
    lx = 128.5
    yend = shared_legend(F, lx, yd0 + hd + 13.0, 173.6 - lx)
    need(yend < H_MM, f"shared legend ends at {yend:.1f} mm")

    if dry:
        S.stamp_dry_run(F)
    F.save(a.out, NAME, allow_overlap=ALLOW)

    # ---- report; every value from the analysis outputs
    print(f"identities: worst relative difference {worst:.3g} (tolerance {TOL})")
    print(f"(b): 504 settings at {n_distinct_b} distinct positions (plf_meet, mse_meet, mse_ff do not depend on the "
          f"direction)")
    for k in ("naive", "meet"):
        p = pc[k]
        bi = p["bi"]
        print(f"C4 {k}: ratio {p['ratio']:.6f} ({bi['ratio_lo95']:.6f}-{bi['ratio_hi95']:.6f}), Spearman "
              f"{p['spearman']:.6f} ({bi['spearman_lo95']:.6f}-{bi['spearman_hi95']:.6f}), realised cost <= 0 in "
              f"{p['n_nonpos']} settings at {len(set(zip(p['x'][p['y'] <= 0].round(15))))} distinct predicted costs")
    for (r, d), c in cur.items():
        print(f"(c) {r} {d}: weight used {c['bw']:.3f}, predicted minimiser {c['bstar']:.3f}, realised minimiser "
              f"{c['xmin']:.3f}, site {c['site']:.3f}, interval [{c['lo']:.3f}, {c['hi']:.3f}], Xi <= Pi on [0, 1]: "
              f"{c['xi_le_pi']}; Pi(0) {c['Pi'](0.0):.4f} Pi(1) {c['Pi'](1.0):.4f} Pi(bw) {c['Pi'](c['bw']):.4f}; "
              f"Xi(0) {c['Xi'](0.0):.4f} Xi(1) {c['Xi'](1.0):.4f} Xi(bw) {c['Xi'](c['bw']):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
