"""Fig. 1 of the ACORN paper (fig:v6-problem): the problem and the idea of ACORN change fusion. Schematic.

Full width (173.8 mm), three framed panels:
  (a) one patient, two visits: visit 1 (= A, the complete visit) carries t1n, t1c, t2w and t2f; at the follow-up
      (visit 2 = B, the reduced visit) t1c is not acquired (dashed ghost); the lesion has grown. Slab scenes in
      perspective, input volumes with thumbnails, and the measurements each visit gives (bars);
  (b) three ways to measure the change, on one measurement axis: the four measurements, the revision R_A observed at
      the complete visit and the missing revision R_B; then as-acquired, common-subset and ACORN, each drawn as
      eq:v6-change writes it: a line from m_top(A) to visit 2 completed with the imputed revision R^_B (vertical arrow
      at B: none, R_A, (1 - beta) R_A), against the complete-source change F (dashed); the bracket at B is the error
      about F, D - F = R^_B - R_B (asserted while drawing);
  (c) two identities, each one display formula: the extra error of any change estimate = imputation error (label-free)
      minus one cross term (Theorem 1(i)), each term explained by a small flat icon and a label of a few words
      (bars F and Delta^ beside 'MSE', the excess tinted and bracketed; complete visit pairs of four-source chips
      with a struck label map; two arrows at a right angle tagged 'imputation error' and 'error of F'); plain labels 7.5 pt; ACORN = (1 - beta) common-subset + beta as-acquired, its weight from
      complete visit pairs without labels (icon and label; the weight formula is in Fig. 2(e) and Section 3), with a
      schematic cost parabola Pi(beta) (Theorem 1(ii)).
Notation: Section 3 of the paper (eqs. eq:v6-revision, eq:v6-change, eq:v6-acorn, eq:v6-decomp, eq:v6-cost,
eq:v6-weight). Every value below is illustrative (no result of the paper, no data file is read); the script asserts that
the drawn values obey the identities it illustrates.

Thumbnails: v6glyphs.thumb() (v1_* = visit 1, v2_* = visit 2). Without real thumbnails they are synthetic placeholders
and the output is written as figV6_problem_placeholder.*; pass --thumbs DIR (real thumbnails of one BraTS 2024 GLI
training-set pair, written by figures/examples/brats_thumbs_v6.py) to write figV6_problem.*.

    python -I -B paper/if_v6/figures/src/figV6_problem.py --out paper/if_v6/figures [--thumbs DIR] [--require-thumbs]
"""
from __future__ import annotations

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import v6style as S  # noqa: E402
import v6glyphs as G  # noqa: E402

H_MM = 105.4
LEFT_W = 87.0                        # width of the left box of panel (c)
TOP_H = 63.4                         # height of panels (a) and (b)
C_Y, C_H = 67.4, 36.0                # panel (c); bottom margin 2.0 mm as at the top and the sides
A_W = 76.0                           # width of panel (a); panel (b) takes the rest
FS_C = 7.5                           # plain labels of panel (c) (pt): icon labels, names, axis title, ticks
STEP_C = 3.0                         # line step of those labels (mm)

# ---------------------------------------------------------------------------------------------- illustrative values
# measurements of one region (cube root of the volume, arbitrary units); A = visit 1 (complete), B = visit 2 (reduced),
# so s_B = +1 and every change is visit 2 minus visit 1.
M_TOP_A, M_C_A = 1.60, 0.70          # visit 1: every source / t1c withheld
M_C_B, M_TOP_B = 2.00, 2.40          # visit 2: as acquired (subset c) / every source (never acquired)
BETA = 0.30                          # weight of the illustration (label-free optimum of the parabola below)
R_A = M_TOP_A - M_C_A                # observed revision
R_B = M_TOP_B - M_C_B                # missing revision
F_CHG = M_TOP_B - M_TOP_A            # complete-source change F (F alone names the figure below)
D_ACQ = M_C_B - M_TOP_A              # as-acquired change
D_COM = M_C_B - M_C_A                # common-subset change
M_IMP = M_C_B + (1 - BETA) * R_A     # visit 2 completed with the imputed revision
D_ACORN = M_IMP - M_TOP_A            # ACORN change
# moments of the schematic parabola Pi(beta) = (1-beta)^2 M_AA - 2 (1-beta) M_AB + M_BB
M_AA, M_BB = 1.0, 0.66
M_AB = (1 - BETA) * M_AA             # so that beta* = 1 - M_AB / M_AA = BETA


def pi_of(b):
    g = 1 - b
    return g * g * M_AA - 2 * g * M_AB + M_BB


def check_values():
    """The drawn values obey the identities of 03_method_v6.tex (eqs. eq:v6-change, eq:v6-acorn, eq:v6-cost,
    eq:v6-weight and Theorem 1(ii)); stops otherwise."""
    tol = 1e-12
    assert abs(D_ACQ - (M_C_B + 0.0 - M_TOP_A)) < tol                       # R^_B = 0
    assert abs(D_COM - (M_C_B + R_A - M_TOP_A)) < tol                       # R^_B = R_A
    assert abs(D_ACORN - ((1 - BETA) * D_COM + BETA * D_ACQ)) < tol         # unit-sum combination
    assert abs((D_ACQ - F_CHG) - (-R_B)) < tol                                  # errors about F = imputation errors
    assert abs((D_COM - F_CHG) - (R_A - R_B)) < tol
    assert abs((D_ACORN - F_CHG) - ((1 - BETA) * R_A - R_B)) < tol
    assert R_A > 0 and R_B > 0 and 0 < BETA < 1
    assert abs(D_ACORN - F_CHG) < min(abs(D_ACQ - F_CHG), abs(D_COM - F_CHG))           # the illustration shows the idea
    bstar = 1 - M_AB / M_AA
    assert abs(bstar - BETA) < tol
    assert M_BB - M_AB ** 2 / M_AA >= 0                                     # Pi(beta*) >= 0: moments of real pairs
    bs = np.linspace(-0.5, 1.5, 20001)
    assert abs(bs[np.argmin(pi_of(bs))] - bstar) < 1e-3                     # minimum of the parabola at beta*
    assert abs(pi_of(1.0) - M_BB) < tol                                     # as-acquired: E[R_B^2]
    assert abs(pi_of(0.0) - (M_AA - 2 * M_AB + M_BB)) < tol                 # common-subset: E[(R_A - R_B)^2]
    lo, hi = max(0.0, 2 * bstar - 1), min(1.0, 2 * bstar)                    # weights at least as good as both
    ok = bs[(bs >= 0) & (bs <= 1) & (pi_of(bs) <= min(pi_of(0.0), pi_of(1.0)) + 1e-12)]
    assert abs(ok.min() - lo) < 1e-3 and abs(ok.max() - hi) < 1e-3
    print(f"values: R_A {R_A:.2f}, R_B {R_B:.2f}, F {F_CHG:.2f}; errors about F: as-acquired {D_ACQ - F_CHG:+.2f}, "
          f"common-subset {D_COM - F_CHG:+.2f}, ACORN {D_ACORN - F_CHG:+.2f}; beta* {bstar:.2f}, interval [{lo:.2f}, {hi:.2f}]"
          " (all illustrative)")
    return lo, hi


# ---------------------------------------------------------------------------------------------- small helpers
C_ACQ, C_COM, C_ACORN = S.EST_COL["as_acquired"], S.EST_COL["common_subset"], S.EST_COL["acorn"]
C_FULL = S.EST_COL["complete"]
MEAS_FILL = C_FULL                    # bar of a measurement with every source (filled black = every source)
FADE = "#C8C8C8"
LESION_EC = "#8C7A3A"                 # lesion outline (slab_scene default)
F_DASH = (0, (2.2, 1.4))              # complete-source change F
GHOST_DOT = (0, (1.2, 0.9))           # a measurement that was not acquired


def mark(cv, x, y, kind, r=0.85, z=8):
    """Measurement mark: 'top' every source (filled), 'sub' subset c (hollow), 'ghost' not acquired (dotted outline,
    no fill, so that what is drawn through it stays visible), 'fade_*' a measurement the estimate does not use."""
    if kind == "top":
        G.ellipse(cv, x, y, r, r, fc=C_FULL, ec=C_FULL, lw=0.5, z=z)
    elif kind == "sub":
        G.ellipse(cv, x, y, r, r, fc=S.WHITE, ec=C_FULL, lw=0.7, z=z)
    elif kind == "ghost":
        G.ellipse(cv, x, y, r, r, fc="none", ec=S.GHOST, lw=0.6, ls=GHOST_DOT, z=z)
    elif kind == "fade_top":
        G.ellipse(cv, x, y, r, r, fc=FADE, ec=FADE, lw=0.5, z=z)
    elif kind == "fade_sub":
        G.ellipse(cv, x, y, r, r, fc=S.WHITE, ec=FADE, lw=0.7, z=z)


def diamond(cv, x, y, color, r=1.05, z=9, filled=True):
    G.poly(cv, [(x, y - r), (x + r, y), (x, y + r), (x - r, y)], fc=color if filled else S.WHITE, ec=color, lw=0.6,
           z=z)


def square(cv, x, y, color, half=0.75, z=9):
    G.rect(cv, x - half, y - half, 2 * half, 2 * half, fc=color, ec=color, lw=0.4, z=z)


def varrow(cv, x, y0, y1, color, dashed=False, lw=S.LW_ARROW, head_len=1.2, head_w=0.95, z=6):
    """Vertical arrow from y0 to y1 (mm), solid or dashed."""
    if dashed:
        G.line(cv, [(x, y0), (x, y1 + (head_len * 0.8 if y1 < y0 else -head_len * 0.8))], color=color, lw=lw,
               ls=(0, (2.0, 1.3)), z=z)
        G.arrow(cv, [(x, y1 + (head_len if y1 < y0 else -head_len) * 1.01), (x, y1)], kind="plain", color=color,
                lw=lw, head_len=head_len, head_w=head_w, z=z)
    else:
        G.arrow(cv, [(x, y0), (x, y1)], kind="plain", color=color, lw=lw, head_len=head_len, head_w=head_w, z=z)


def bracket_v(cv, x, y0, y1, color, cap=0.7, lw=0.7, z=6):
    """Vertical error bracket with caps pointing left."""
    G.line(cv, [(x - cap, y0), (x, y0), (x, y1), (x - cap, y1)], color=color, lw=lw, z=z)


def underbrace(cv, x0, x1, y, color=S.EDGE, depth=1.0, lw=0.5, z=5):
    """A brace under a term, from x0 to x1 at height y (mm, y down), pointing down at its middle."""
    xm = (x0 + x1) / 2
    d = depth
    G.line(cv, [(x0, y), (x0 + d * 0.6, y + d * 0.6), (xm - d * 0.6, y + d * 0.6), (xm, y + d * 1.2),
                (xm + d * 0.6, y + d * 0.6), (x1 - d * 0.6, y + d * 0.6), (x1, y)], color=color, lw=lw, z=z)


def lines(cv, x, y, texts, step=2.9, ha="center", color=S.INK, style="normal", weight="normal", size=None):
    for i, t in enumerate(texts):
        G.label(cv, x, y + i * step, t, ha=ha, va="top", color=color, style=style, weight=weight, size=size)


def legend_row(cv, x, y, items, gap=2.6, sym_w=3.0):
    """One legend row in mm: items are (draw(cx, cy) or None, label, style); returns the x after the last item."""
    cx = x
    for draw, lab, style in items:
        if draw is not None:
            draw(cx, y)
            cx += sym_w + 0.9
        G.label(cv, cx, y + 0.85, lab, ha="left", va="baseline", style=style)   # one baseline for the row
        cx += S.text_size_mm(cv.figure, lab, S.label_size(lab), style=style)[0] + gap
    return cx - gap


# ---------------------------------------------------------------------------------------------- panel (a)
def lesion_hull(cam, radii):
    """Outline (mm) of the lesion ellipsoid as slab_scene projects it."""
    u, v = np.meshgrid(np.linspace(0, np.pi, 18), np.linspace(0, 2 * np.pi, 36))
    P = np.stack([radii[0] * np.sin(u) * np.cos(v), radii[1] * np.sin(u) * np.sin(v), radii[2] * np.cos(u)],
                 -1).reshape(-1, 3)
    return G._hull(np.array([cam(*p) for p in P]))


def panel_a(F, thumbs_dir):
    cv = F.cv
    x0, y0, w, h = S.framed_panel(F, 2.0, 2.0, A_W, TOP_H, "a", "One patient, two visits: the follow-up lacks t1c")
    bw = 33.6
    gap = w - 2 * bw
    lesion = {1: (3.7, 3.4, 3.2), 2: (4.9, 4.5, 4.2)}
    meas = {1: [("every source", M_TOP_A, "top", r"$m^{(A)}_{\top}$"),
                ("t1c withheld", M_C_A, "sub", r"$m^{(A)}_{c}$")],
            2: [("not acquired", M_TOP_B, "ghost", r"$m^{(B)}_{\top}$"),
                ("as acquired", M_C_B, "sub", r"$m^{(B)}_{c}$")]}
    for vis in (1, 2):
        bx = x0 + (vis - 1) * (bw + gap)
        head = "Visit 1 = A: complete" if vis == 1 else "Visit 2 = B: reduced"
        top = G.subbox(cv, bx, y0, bw, h, head)
        # slab scene: t1c on its axial grid (blue), t2w on its own tilted grid (orange); lesion grows at visit 2
        cam = G.Cam(bx + bw / 2 + 0.6, top + 12.6, scale=0.80)
        srcs = [dict(color=S.SOURCE_STRONG["t1c"], offsets=(-6.6, -2.2, 2.2, 6.6), thick=2.0, orient="axial",
                     present=(vis == 1)),
                dict(color=S.T2_FAMILY, offsets=(-6.0, 0.0, 6.0), thick=2.6, orient="axial", tilt=24.0, shift=1.6)]
        G.slab_scene(cv, cam, srcs, lesion=lesion[vis], world=10.0)
        # the lesion's outline over the slabs, so that its size reads at both visits
        hull = lesion_hull(cam, lesion[vis])
        G.poly(cv, hull, fc="none", ec=LESION_EC, lw=0.7, z=3.5)
        halo = dict(fc=S.WHITE, ec="none", pad=0.4)    # the scene's labels sit on a white ground over its frame
        G.label(cv, bx + 1.2, top + 0.6, "t1c grid" if vis == 1 else "t1c: not acquired", ha="left", va="top",
                color=S.SOURCE_EDGE["t1c"] if vis == 1 else S.GHOST).set_bbox(halo)
        G.label(cv, bx + bw - 1.0, top + 21.8, "t2w grid", ha="right", va="top", color=S.T2_FAMILY).set_bbox(halo)
        lab = "lesion" if vis == 1 else "lesion grew"
        lx, ly = bx + 1.2, top + 21.8
        G.label(cv, lx, ly, lab, ha="left", va="top", color=LESION_EC).set_bbox(halo)
        # leader from the label to the lowest-left point of the outline
        hp = np.asarray(hull)
        tgt = hp[np.argmin(hp[:, 0] - 0.6 * hp[:, 1])]
        wl = S.text_size_mm(cv.figure, lab, S.FS)[0]
        G.line(cv, [(lx + wl * 0.55, ly - 0.2), (tgt[0], tgt[1])], color=LESION_EC, lw=0.45, z=3.6)
        # the four input volumes with thumbnails (visit 2: t1c a dashed ghost)
        vy = top + 26.6
        s, dx, dy, pitch = 5.4, 1.9, 1.45, 8.0
        for j, src in enumerate(S.SOURCES):
            vx = bx + 1.5 + j * pitch
            if vis == 2 and src == "t1c":
                G.ghost(cv, G.cuboid, vx, vy, s, s, dx, dy, S.SOURCE_STRONG[src])
                G.strike(cv, vx, vy, vx + s, vy + s)
                G.label(cv, vx + s / 2 + 0.6, vy + s + 0.9, "t1c", va="top", color=S.GHOST)
            else:
                nm = f"v{vis}_{src}"
                G.volume(cv, vx, vy, s, dx, dy, S.SOURCE_STRONG[src], img=G.thumb(nm, thumbs_dir), n_slices=5,
                         name=nm)
                G.label(cv, vx + s / 2 + 0.6, vy + s + 0.9, src, va="top", color=S.SOURCE_EDGE[src])
        # the measurements this visit gives (one region; bar length = measurement)
        my = vy + s + 5.2
        G.label(cv, bx + 1.2, my, "measurements of one region", ha="left", va="top", style="italic",
                color=S.GREY_TXT)
        scale = 11.0 / max(M_TOP_A, M_C_A, M_C_B, M_TOP_B)
        xb0 = bx + 8.2
        for i, (lab, v, kind, sym) in enumerate(meas[vis]):
            yy = my + 6.0 + i * 4.8
            ghost = kind == "ghost"
            G.label(cv, bx + 1.0, yy, sym, ha="left", color=S.GHOST if ghost else S.INK)
            fc = {"top": MEAS_FILL, "sub": S.WHITE, "ghost": "none"}[kind]
            G.rect(cv, xb0, yy - 1.1, v * scale, 2.2, fc=fc, ec=S.GHOST if ghost else C_FULL,
                   lw=0.5, ls=(0, (2.0, 1.2)) if ghost else "-", z=4)
            G.label(cv, xb0 + v * scale + 1.0, yy, lab, ha="left", color=S.GHOST if ghost else S.INK)
    # time arrow between the visits
    ax_ = x0 + bw + 0.9
    G.arrow(cv, [(ax_, y0 + 18.0), (ax_ + gap - 1.8, y0 + 18.0)], kind="data")
    G.label(cv, ax_ + (gap - 1.8) / 2, y0 + 16.4, "time", va="bottom")


# ---------------------------------------------------------------------------------------------- panel (b)
def panel_b(F):
    cv = F.cv
    px0 = 2.0 + A_W + 2.0
    x0, y0, w, h = S.framed_panel(F, px0, 2.0, S.W_FULL - 2.0 - px0, TOP_H, "b", "Three ways to measure the change")
    # vertical layout (mm)
    yh = y0 + 0.4                        # column headers
    yp0, yp1 = y0 + 14.2, y0 + 39.4      # plot band (top, bottom)
    vlo, vhi = 0.58, 3.00

    def Y(v):
        return yp1 - (v - vlo) / (vhi - vlo) * (yp1 - yp0)
    yv = yp1 + 0.8                       # visit labels
    ysep = yp1 + 3.6                     # rule above the footer
    yr1, yr2 = yp1 + 5.8, yp1 + 9.6      # footer rows: imputed revision, error about F
    yl1, yl2 = yp1 + 13.1, yp1 + 16.0    # legend rows
    assert yl2 + 1.3 <= y0 + h + 0.6, "legend below the panel"
    # horizontal layout: measurement axis with symbol labels, the measurements plot, three estimator columns
    xax = x0 + 8.4                       # measurement axis
    xm1, xm2 = x0 + 11.4, x0 + 18.6      # visit columns of the measurements plot
    xc0 = x0 + 25.2                      # first estimator column
    widths = [19.4, 19.4, x0 + w - xc0 - 38.8]   # ACORN's column is wider: its imputed share carries a label
    levels = [(M_C_A, r"$m^{(A)}_{c}$"), (M_TOP_A, r"$m^{(A)}_{\top}$"), (M_C_B, r"$m^{(B)}_{c}$"),
              (M_TOP_B, r"$m^{(B)}_{\top}$")]
    # axis and guide lines
    G.arrow(cv, [(xax, yp1 + 0.6), (xax, yp0 - 1.6)], kind="plain", color=S.EDGE, lw=0.5, head_len=1.2, head_w=0.9)
    G.label(cv, xax - 0.9, yp0 - 1.2, "$m$", ha="right")
    for v, sym in levels:
        G.line(cv, [(xax, Y(v)), (x0 + w, Y(v))], color=S.GRID, lw=0.45, ls=(0, (1.0, 1.0)), z=1)
        G.label(cv, xax - 0.8, Y(v), sym, ha="right", color=S.GHOST if v == M_TOP_B else S.INK)
    # --- measurements and revisions
    xmc = (xm1 + xm2) / 2 + 0.6
    lines(cv, xmc, yh, ["Measurements", "and revisions"], weight="bold", size=S.FS, step=2.8)
    G.label(cv, xmc, yh + 7.0, r"$R=m_{\top}-m_{c}$", va="top")
    mark(cv, xm1, Y(M_TOP_A), "top")
    mark(cv, xm1, Y(M_C_A), "sub")
    mark(cv, xm2, Y(M_C_B), "sub")
    mark(cv, xm2, Y(M_TOP_B), "ghost")
    varrow(cv, xm1 + 2.0, Y(M_C_A), Y(M_TOP_A) + 0.2, C_FULL)
    G.label(cv, xm1 + 2.9, (Y(M_C_A) + Y(M_TOP_A)) / 2 - 1.6, r"$R_A$", ha="left")
    G.label(cv, xm1 + 2.9, (Y(M_C_A) + Y(M_TOP_A)) / 2 + 1.9, "observed", ha="left", color=S.GREY_TXT)
    varrow(cv, xm2 + 2.0, Y(M_C_B), Y(M_TOP_B) + 0.2, S.GHOST, dashed=True)
    G.label(cv, xm2 + 2.9, (Y(M_C_B) + Y(M_TOP_B)) / 2 - 0.2, r"$R_B$", ha="left", color=S.GHOST)
    G.label(cv, xm2 + 1.2, Y(M_TOP_B) - 2.6, "missing", ha="center", color=S.GHOST)
    for xx, t in ((xm1, "A"), (xm2, "B")):
        G.label(cv, xx, yv, t, va="top")
    # footer row labels and rule
    G.label(cv, xc0 - 1.2, yr1, r"imputed $\widehat{R}_{B}$", ha="right")
    G.label(cv, xc0 - 1.2, yr2, r"error about $F$", ha="right", size=S.FS_MATH)
    G.line(cv, [(x0 + 0.4, ysep), (x0 + w, ysep)], color=S.SUBBOX, lw=0.45)
    # --- the three estimates, each drawn as eq:v6-change writes it: a line from m_top(A) to visit B completed with
    # the imputed revision R^_B (vertical arrow at B); the bracket at B is the error about F, D - F = R^_B - R_B.
    ests = [
        ("as-acquired", C_ACQ, ["each visit with", "its own sources"], "unlike with unlike", 0.0, D_ACQ,
         r"$0$", r"$-R_B$", None),
        ("common-subset", C_COM, ["both visits with", "shared sources"], "drops t1c at A", R_A, D_COM,
         r"$R_A$", r"$R_A-R_B$", "s"),
        ("ACORN", C_ACORN, ["credits B with part", "of the revision at A"], "label-free weight", (1 - BETA) * R_A,
         D_ACORN, r"$(1-\beta)R_A$", r"$(1-\beta)R_A-R_B$", "D"),
    ]
    tol = 1e-12
    cx = xc0
    for k, (name, col, desc, prop, rhat, D, imp, err, tip_mk) in enumerate(ests):
        cw = widths[k]
        cm = cx + cw / 2
        v1, v2 = cx + 2.6, cx + 11.6
        tip = M_C_B + rhat                # visit B completed with the imputed revision
        # the drawn line is the estimate and the drawn bracket is its error about F (stops otherwise)
        assert abs((tip - M_TOP_A) - D) < tol, f"{name}: line length differs from the estimate"
        assert abs((tip - M_TOP_B) - (D - F_CHG)) < tol, f"{name}: bracket differs from the error about F"
        assert abs((tip - M_TOP_B) - (rhat - R_B)) < tol, f"{name}: bracket differs from the imputation error"
        G.line(cv, [(cx, yh), (cx, yr2 + 2.0)], color=S.GRID, lw=0.45)
        G.label(cv, cm, yh, name, va="top", weight="bold", color=col, size=S.FS_TITLE)
        lines(cv, cm, yh + 3.3, desc, color=S.INK, step=2.8)
        G.label(cv, cm, yh + 9.1, prop, va="top", style="italic", color=col)
        # marks: those the estimate uses in black, the others faded; the never-acquired m_top(B) dotted, unfilled
        mark(cv, v1, Y(M_TOP_A), "top")
        mark(cv, v1, Y(M_C_A), "fade_sub" if name == "as-acquired" else "sub")
        mark(cv, v2, Y(M_C_B), "sub")
        mark(cv, v2, Y(M_TOP_B), "ghost", z=5)
        if name == "common-subset":
            # the same change read on the shared sources at both visits: m_c(A) -> m_c(B), thin and light
            G.line(cv, [(v1, Y(M_C_A)), (v2, Y(M_C_B))], color=S.lighten(col, 0.55), lw=0.6, z=4)
        # the estimate (solid, estimator colour) under the complete-source change F (dashed black)
        G.line(cv, [(v1, Y(M_TOP_A)), (v2, Y(tip))], color=col, lw=1.1, z=6)
        G.line(cv, [(v1 + 0.9, Y(M_TOP_A)), (v2 - 0.9, Y(M_TOP_B))], color=C_FULL, lw=0.6, ls=F_DASH, z=6.5)
        if rhat > 0:
            r_tip = 0.75 if tip_mk == "s" else 0.85
            varrow(cv, v2, Y(M_C_B) - 0.85, Y(tip) + r_tip, col, lw=0.7, head_len=1.0, head_w=0.8, z=7)
            if tip_mk == "s":
                square(cv, v2, Y(tip), col)
            else:
                diamond(cv, v2, Y(tip), col, r=r_tip)
            G.label(cv, v2 + 1.4, Y((M_C_B + M_TOP_B) / 2), imp, ha="left", color=col)
        # error about F at visit B
        bracket_v(cv, v2 + 2.4, Y(tip), Y(M_TOP_B), col)
        G.label(cv, v1, yv, "A", va="top")
        G.label(cv, v2, yv, "B", va="top")
        # footer
        G.label(cv, cm, yr1, imp, color=col, size=S.FS_MATH)
        G.label(cv, cm, yr2, err, color=col, size=S.FS_MATH)
        cx += cw
    assert abs(cx - (x0 + w)) < 1e-9
    # legend: two rows
    legend_row(cv, x0 + 0.6, yl1, [
        (None, "measured with:", "italic"),
        (lambda x, y: mark(cv, x + 1.5, y, "top", r=0.75), "every source", "normal"),
        (lambda x, y: mark(cv, x + 1.5, y, "sub", r=0.75), "subset $c$", "normal"),
        (lambda x, y: mark(cv, x + 1.5, y, "ghost", r=0.75), "not acquired", "normal")])
    legend_row(cv, x0 + 0.6, yl2, [
        (lambda x, y: varrow(cv, x + 1.5, y + 1.15, y - 1.15, S.INK, lw=0.7, head_len=0.9, head_w=0.75),
         "imputed revision", "normal"),
        (lambda x, y: G.line(cv, [(x, y), (x + 3.0, y)], color=C_FULL, lw=0.6, ls=F_DASH),
         "complete-source change $F$", "normal"),
        (lambda x, y: bracket_v(cv, x + 2.0, y - 1.1, y + 1.1, S.INK), "error about $F$", "normal")])


# ---------------------------------------------------------------------------------------------- panel (c)
def term_row(cv, x, y, parts, size=9.0):
    """Draw a formula as consecutive text pieces; returns [(x_left, x_right)] of each piece (mm)."""
    out = []
    cx = x
    for t, col in parts:
        wmm, _ = S.text_size_mm(cv.figure, t, size)
        G.label(cv, cx, y, t, ha="left", color=col, size=size)
        out.append((cx, cx + wmm))
        cx += wmm
    return out


# small flat icons of panel (c) (icons in place of explanation text; drawn here, not in a shared library)
def icon_extra_error(cv, cx, cy, h=7.6):
    """Two schematic error bars, MSE of F and of an estimate Delta^, the estimate's excess over F tinted and
    bracketed: 'the extra error over the complete-source change F'. 'MSE' at the left says what the bars are (they
    are errors, not the changes of panel (b)). No values (schematic)."""
    bw, gap = 4.2, 2.8
    hf, he = h * 0.52, h * 1.00                    # schematic heights only
    xb = cx - bw - gap / 2
    ybase = cy + h / 2
    G.rect(cv, xb, ybase - hf, bw, hf, fc=S.lighten(C_FULL, 0.80), ec=C_FULL, lw=0.5, z=4)
    xe = cx + gap / 2
    G.rect(cv, xe, ybase - hf, bw, hf, fc=S.lighten(C_FULL, 0.80), ec=C_FULL, lw=0.5, z=4)
    G.rect(cv, xe, ybase - he, bw, he - hf, fc=S.lighten(C_ACORN, 0.80), ec=C_ACORN, lw=0.5, z=4)
    G.line(cv, [(xb - 1.0, ybase), (xe + bw + 1.0, ybase)], color=S.EDGE, lw=0.5, z=5)
    G.line(cv, [(xb, ybase - hf), (xe, ybase - hf)], color=C_FULL, lw=0.5, ls=F_DASH, z=5)
    bracket_v(cv, xe + bw + 1.5, ybase - he, ybase - hf, C_ACORN, cap=0.6)
    G.label(cv, xb + bw / 2, ybase - hf / 2, "$F$", size=FS_C, z=6)
    G.label(cv, xe + bw / 2, ybase - hf / 2, r"$\widehat{\Delta}$", size=FS_C, z=6)
    G.label(cv, xb - 1.5, ybase - h / 2, "MSE", ha="right", size=FS_C)


def icon_pairs(cv, x, cy, rows=3, sq=1.25, step=2.55, color=C_ACORN, tag=True):
    """Complete visit pairs without labels: rows of 'visit 1 -> visit 2', each visit the four-source chip with every
    source present (the source colours of panel (a)); at the right a label map struck out (no labels).
    x is the left edge; returns the right edge (mm)."""
    gw = S.glyph_width(sq, 0.28)
    ag = 3.0
    y0 = cy - (rows - 1) * step / 2
    for r_ in range(rows):
        yy = y0 + r_ * step
        G.source_glyph(cv, x, yy, S.FULL, sq=sq, gap=0.28, style="source")
        G.arrow(cv, [(x + gw + 0.5, yy), (x + gw + ag - 0.5, yy)], kind="plain", color=S.EDGE, lw=0.5,
                head_len=0.8, head_w=0.7)
        G.source_glyph(cv, x + gw + ag, yy, S.FULL, sq=sq, gap=0.28, style="source")
    xr = x + 2 * gw + ag
    if tag:
        # a reference segmentation (label map) struck out
        tx, ts = xr + 1.8, 4.6
        ty = cy - ts / 2
        G.rect(cv, tx, ty, ts, ts, fc="#1A1A1A", ec=S.EDGE, lw=0.4, z=4)
        G.ellipse(cv, tx + ts * 0.52, ty + ts * 0.50, ts * 0.30, ts * 0.26, fc=S.SEG_FILL["WT"], ec=S.WHITE,
                  lw=0.35, z=5)
        G.ellipse(cv, tx + ts * 0.56, ty + ts * 0.50, ts * 0.15, ts * 0.13, fc=S.SEG_FILL["TC"], ec=S.WHITE,
                  lw=0.3, z=5.1)
        G.line(cv, [(tx - 0.6, ty + ts + 0.6), (tx + ts + 0.6, ty - 0.6)], color=color, lw=0.9, z=6)
        xr = tx + ts
    return xr


def icon_orthogonal(cv, ox, oy, Lh=18.5, Lv=6.8):
    """Two arrows at a right angle with the right-angle mark: the cross term vanishes under orthogonality. The
    horizontal arrow in ACORN's colour is the imputation error R_B - R^_B, the vertical one in black the error of F
    (e_A - e_B = s_B (F - Delta), 03_method_v6.tex); each arrow is tagged so that the icon says what is orthogonal to
    what. (ox, oy) is the common origin (mm); returns the left edge of the tag of the vertical arrow."""
    G.arrow(cv, [(ox, oy), (ox + Lh, oy)], kind="plain", color=C_ACORN, lw=1.0, head_len=1.3, head_w=1.1)
    G.arrow(cv, [(ox, oy), (ox, oy - Lv)], kind="plain", color=S.INK, lw=1.0, head_len=1.3, head_w=1.1)
    q = 1.5
    G.line(cv, [(ox + q, oy), (ox + q, oy - q), (ox, oy - q)], color=S.INK, lw=0.5, z=5)
    G.ellipse(cv, ox, oy, 0.45, 0.45, fc=S.INK, ec=S.INK, lw=0.3, z=6)
    G.label(cv, ox + Lh - 0.2, oy - 0.7, "imputation error", ha="right", va="bottom", color=C_ACORN, size=FS_C)
    tag = "error of $F$"
    G.label(cv, ox - 0.9, oy - Lv + 1.3, tag, ha="right", va="center", color=S.INK, size=FS_C)
    return ox - 0.9 - S.text_size_mm(cv.figure, tag, FS_C)[0]


def panel_c(F, lo, hi):
    cv = F.cv
    x0, y0, w, h = S.framed_panel(F, 2.0, C_Y, S.W_FULL - 4.0, C_H, "c",
                                  "Two identities: what a switch costs any change estimate, and how ACORN fuses")
    fs = S.FS_MATH
    # left box: the decomposition (Theorem 1(i)); under each term an icon and a label of a few words
    lw_ = LEFT_W
    top = G.subbox(cv, x0, y0, lw_, h, "The extra error of any change estimate")
    fy = top + 3.2
    parts = [(r"$\mathrm{MSE}(\widehat{\Delta})-\mathrm{MSE}(F)$", S.INK), (r"$\;=\;$", S.INK),
             (r"$\mathbb{E}\,[(R_B-\widehat{R}_B)^{2}]$", C_ACORN), (r"$\;-\;2\,$", S.INK),
             (r"$\mathbb{E}\,[(e_A-e_B)(R_B-\widehat{R}_B)]$", S.INK)]
    wtot = sum(S.text_size_mm(cv.figure, t, fs)[0] for t, _ in parts)
    spans = term_row(cv, x0 + (lw_ - wtot) / 2, fy, parts, size=fs)
    yb = fy + 2.7
    for i, col in ((0, S.INK), (2, C_ACORN), (4, S.INK)):
        a, b = spans[i]
        underbrace(cv, a + 0.4, b - 0.4, yb, color=col)
    yt = y0 + h - 9.5                  # first of the three label lines
    yi = (yb + 1.6 + yt - 0.9) / 2     # centre line of the icons, between the braces and the labels
    mid = [(a + b) / 2 for a, b in spans]
    icon_extra_error(cv, mid[0], yi)
    pw_ = 2 * S.glyph_width(1.25, 0.28) + 3.0 + 1.8 + 4.6
    pairs_r = icon_pairs(cv, mid[2] - pw_ / 2, yi)
    # (iii): origin placed so that tag + arrows sit under the third brace, between icon (ii) and the box edge
    tag_w = S.text_size_mm(cv.figure, "error of $F$", FS_C)[0] + 0.9
    Lh = 19.5                           # long enough that its tag clears the right-angle mark
    ox = (pairs_r + 2.2 + x0 + lw_ - 2.6 - Lh - tag_w) / 2 + tag_w
    tag_l = icon_orthogonal(cv, ox, yi + 3.3, Lh=Lh, Lv=6.8)
    assert tag_l > pairs_r + 1.5 and ox + Lh < x0 + lw_ - 1.0, "icon (iii) collides"
    labels = {0: (["extra error over", "the complete-source", "change $F$"], S.INK),
              2: (["imputation error,", "label-free, from", "complete visit pairs"], C_ACORN),
              4: (["cross term:", "zero under", "orthogonality"], S.INK)}
    for i, (txt, col) in labels.items():
        lines(cv, mid[i], yt, txt, color=col, step=STEP_C, size=FS_C)
    # right box: ACORN as a combination (Theorem 1(ii)) and the cost parabola
    rx = x0 + lw_ + 1.8
    rw = x0 + w - rx
    top = G.subbox(cv, rx, y0, rw, h, "ACORN: one weight fuses the two estimates at hand")
    parts = [(r"$\widehat{\Delta}_{\beta}$", C_ACORN), (r"$\;=\;(1-\beta)\,$", S.INK),
             (r"$\widehat{\Delta}_{\mathrm{com}}$", C_COM), (r"$\;+\;\beta\,$", S.INK),
             (r"$\widehat{\Delta}_{\mathrm{acq}}$", C_ACQ)]
    fx = rx + 3.6
    spans = term_row(cv, fx, fy, parts, size=fs)
    # names on one line each; as-acquired one row lower (with a leader to its brace) so that it clears common-subset
    yn = yb + 1.9
    for i, name, col, row in ((0, "ACORN", C_ACORN, 0), (2, "common-subset", C_COM, 0),
                              (4, "as-acquired", C_ACQ, 1)):
        a, b = spans[i]
        underbrace(cv, a + 0.2, b - 0.2, yb, color=col, depth=0.8)
        G.label(cv, (a + b) / 2, yn + row * STEP_C, name, ha="center", va="top", color=col, size=FS_C)
        if row:
            G.line(cv, [((a + b) / 2, yb + 1.3), ((a + b) / 2, yn + row * STEP_C - 0.3)], color=col, lw=0.5, z=5)
    na, nb = spans[2]
    nw2 = S.text_size_mm(cv.figure, "common-subset", FS_C)[0]
    nw4 = S.text_size_mm(cv.figure, "as-acquired", FS_C)[0]
    assert (na + nb) / 2 + nw2 / 2 + 0.8 < (spans[4][0] + spans[4][1]) / 2, "leader of as-acquired crosses common-subset"
    # the weight: from complete visit pairs, no labels (icon at the size of the left box's icon, and a short label)
    fend = max(spans[-1][1], (spans[4][0] + spans[4][1]) / 2 + nw4 / 2)
    wl = ["weight from", "complete visit", "pairs, no labels"]
    wy = (yn + S.text_size_mm(cv.figure, "ACORN", FS_C)[1] + y0 + h) / 2 + 0.3     # centred between names and box bottom
    pr = icon_pairs(cv, fx + 0.2, wy, tag=False)
    G.arrow(cv, [(pr + 0.6, wy), (pr + 3.0, wy)], kind="plain", color=C_ACORN, lw=0.6, head_len=0.9, head_w=0.8)
    pr += 3.6
    lines(cv, pr, wy - STEP_C * 1.5 + 0.2, wl, ha="left", color=C_ACORN, step=STEP_C, size=FS_C)
    pr += max(S.text_size_mm(cv.figure, t, FS_C)[0] for t in wl)
    # schematic parabola Pi(beta): common-subset at 0, as-acquired at 1, ACORN at beta*
    px = max(fend, pr) + 3.0
    pw = rx + rw - px - 4.4
    py = top + 4.4
    ph = y0 + h - 4.6 - py              # leaves room for the tick labels above the box's lower edge
    top_v = max(pi_of(0.0), pi_of(1.0)) * 1.08

    def P(b, v):
        return (px + b * pw, py + ph - v / top_v * ph)
    G.rect(cv, P(lo, 0)[0], py, P(hi, 0)[0] - P(lo, 0)[0], ph, fc=S.lighten(C_ACORN, 0.88), ec=None, z=2)
    G.line(cv, [(px, py - 1.0), (px, py + ph), (px + pw + 1.0, py + ph)], color=S.EDGE, lw=0.5, z=3)
    bs = np.linspace(0, 1, 80)
    G.line(cv, [P(b, pi_of(b)) for b in bs], color=S.INK, lw=0.9, z=4)
    G.line(cv, [P(BETA, 0), P(BETA, pi_of(BETA))], color=C_ACORN, lw=0.5, ls=(0, (1.2, 1.0)), z=3)
    for b, col, mk in ((0.0, C_COM, "s"), (1.0, C_ACQ, "o"), (BETA, C_ACORN, "D")):
        xx, yy = P(b, pi_of(b))
        if mk == "D":
            diamond(cv, xx, yy, col, r=1.1)
        elif mk == "s":
            square(cv, xx, yy, col, half=0.85)
        else:
            G.ellipse(cv, xx, yy, 0.9, 0.9, fc=col, ec=col, lw=0.4, z=8)
    G.label(cv, px - 1.2, py - 1.5, r"predicted switch cost $\Pi(\beta)$", ha="left", va="bottom", size=FS_C)
    G.label(cv, px, py + ph + 0.7, "0", va="top", size=FS_C)
    G.label(cv, px + pw, py + ph + 0.7, "1", va="top", size=FS_C)
    G.label(cv, P(BETA, 0)[0], py + ph + 0.5, r"$\beta^{*}$", va="top", color=C_ACORN)
    G.label(cv, px + pw + 1.4, py + ph, r"$\beta$", ha="left", va="center", size=FS_C)
    lines(cv, (P(lo, 0)[0] + P(hi, 0)[0]) / 2, py + 0.8, ["at least as", "good as both"], color=C_ACORN, step=STEP_C,
          size=FS_C)


# ---------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output directory (paper/if_v6/figures)")
    ap.add_argument("--thumbs", default=None, help="directory of the thumbnail PNGs (default: $V6_THUMBS)")
    ap.add_argument("--require-thumbs", action="store_true", help="fail instead of drawing placeholders")
    ap.add_argument("--draft", action="store_true", help="write despite layout problems (scratch only)")
    a = ap.parse_args(argv)
    if a.require_thumbs:
        os.environ["V6_THUMBS_REQUIRE"] = "1"
    thumbs_dir = a.thumbs or os.environ.get("V6_THUMBS")
    S.setup()
    lo, hi = check_values()
    F = S.V6Figure(height_mm=H_MM)
    panel_a(F, thumbs_dir)
    panel_b(F)
    panel_c(F, lo, hi)
    name = "figV6_problem" + ("_placeholder" if (S.PLACEHOLDERS or F.placeholders) else "")
    if a.draft and os.path.abspath(a.out).startswith(S.ROOT + os.sep):
        raise SystemExit("--draft output is refused inside the repository")
    F.save(a.out, name, strict=not a.draft)


if __name__ == "__main__":
    main()
