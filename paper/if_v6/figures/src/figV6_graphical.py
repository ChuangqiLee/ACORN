"""Graphical abstract of the ACORN paper. Schematic, drawn from the content of Fig. 1.

Aspect 2.5:1 (173.8 x 69.52 mm; the PNG at 300 dpi is 2053 x 821 px, above the journal's minimum of 1328 x 531 px),
read left to right:
  1. two visits of one patient: four MRI sequences at the first visit, t1c not acquired at the second (dashed ghost);
  2. three ways to measure the change on one measurement axis (as in Fig. 1(b)): as-acquired, common-subset and ACORN,
     which credits the second visit with a share (1 - beta) of the revision observed at the first, against the
     change with every sequence (dashed);
  3. the label-free weight: the predicted switch cost Pi(beta) from complete visit pairs, its minimum beta* and the
     weights at least as good as both estimates (as in Fig. 1(c));
and one short claim line underneath. No result of the paper and no number is printed (the journal shows the graphical
abstract on its own; numbers stay in the abstract and highlights, which come from the generator). Every value is the
illustration of Fig. 1 (imported from figV6_problem.py, whose check_values() asserts the identities drawn). Type is
larger than in the paper's figures (labels 9 pt, headers 10 pt) so that it reads at the journal's display size
(about 13 x 5 cm on screen).

Thumbnails as in Fig. 1: v6glyphs.thumb() (v1_* = visit 1, v2_* = visit 2). Without real thumbnails they are synthetic
and the output is figV6_graphical_placeholder.*; pass V6_THUMBS (the thumbnails of one BraTS 2024 GLI training-set pair,
as for Figs. 1 and 2, written by figures/examples/brats_thumbs_v6.py) and V6_THUMBS_REQUIRE=1 to write
figV6_graphical.{pdf,png} (the SVG is written too).

    python -I -B paper/if_v6/figures/src/figV6_graphical.py --out paper/if_v6/figures [--thumbs DIR] [--require-thumbs]
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

import v6style as S  # noqa: E402
import v6glyphs as G  # noqa: E402
import figV6_problem as P  # noqa: E402   (values and marks of Fig. 1)

NAME = "figV6_graphical"
W_MM = S.W_FULL
H_MM = round(S.W_FULL / 2.5, 2)          # 69.52 mm: aspect 2.5:1
FS_L = 9.0                               # labels
FS_H = 10.0                              # panel headers
FS_CLAIM = 10.5                          # claim line
TOP, BOT = 2.0, 57.2                     # frames of the three panels (mm)
PANELS = ((2.0, 50.0), (57.0, 66.0), (128.0, 43.8))     # (x, width)
CLAIM = "One label-free weight, learned from complete visit pairs, fuses the two change estimates of any fusion network"
C_ACQ, C_COM, C_ACN, C_FULL = P.C_ACQ, P.C_COM, P.C_ACORN, P.C_FULL


def frame(F, x, w, title):
    F.cv.add_patch(FancyBboxPatch((x, TOP), w, BOT - TOP, boxstyle="round,pad=0,rounding_size=1.2", fc=S.WHITE,
                                  ec=S.FRAME, lw=0.6, transform=F.cv.transData, clip_on=False, zorder=0))
    F.cv.text(x + 2.0, TOP + 1.6, title, fontsize=FS_H, fontweight="bold", ha="left", va="top")


def lab(cv, x, y, s, size=FS_L, **kw):
    kw.setdefault("ha", "center")
    return G.label(cv, x, y, s, size=max(size, S.label_size(s)), **kw)


def flow_arrow(cv, x0, x1, y):
    G.arrow(cv, [(x0, y), (x1, y)], kind="data", lw=1.2, head_len=2.2, head_w=1.8)


# ------------------------------------------------------------------------------------------------ 1. two visits
def panel_visits(F, thumbs_dir):
    cv = F.cv
    x0, w = PANELS[0]
    frame(F, x0, w, "Two visits of one patient")
    s, dx, dy, pitch = 7.6, 2.3, 1.8, 11.4
    for vis, y_lab in ((1, 11.4), (2, 31.6)):
        head = "Visit 1: all four sequences" if vis == 1 else "Visit 2: t1c not acquired"
        lab(cv, x0 + 2.4, y_lab, head, ha="left", color=S.INK if vis == 1 else S.mix(C_ACN, S.INK, 0.15))
        vy = y_lab + 4.4
        for j, src in enumerate(S.SOURCES):
            vx = x0 + 3.2 + j * pitch
            if vis == 2 and src == "t1c":
                G.ghost(cv, G.cuboid, vx, vy, s, s, dx, dy, S.SOURCE_STRONG[src], lw=0.7)
                G.strike(cv, vx, vy, vx + s, vy + s, lw=0.8)
                lab(cv, vx + s / 2 + 0.6, vy + s + 1.9, src, color=S.GHOST)
            else:
                nm = f"v{vis}_{src}"
                G.volume(cv, vx, vy, s, dx, dy, S.SOURCE_STRONG[src], img=G.thumb(nm, thumbs_dir), n_slices=5,
                         name=nm)
                lab(cv, vx + s / 2 + 0.6, vy + s + 1.9, src, color=S.SOURCE_EDGE[src])
    lab(cv, x0 + w / 2, BOT - 3.2, "each visit measured with what it has", color=S.GREY_TXT, style="italic")


# ------------------------------------------------------------------------------------------------ 2. the change
def panel_change(F):
    cv = F.cv
    x0, w = PANELS[1]
    frame(F, x0, w, "Three ways to measure the change")
    yp0, yp1 = 13.4, 46.0                 # plot band
    vlo, vhi = 0.58, 3.00

    def Y(v):
        return yp1 - (v - vlo) / (vhi - vlo) * (yp1 - yp0)
    xa, xb = x0 + 9.0, x0 + 33.0
    # axis
    G.arrow(cv, [(x0 + 4.0, yp1 + 1.2), (x0 + 4.0, yp0 - 1.2)], kind="plain", color=S.EDGE, lw=0.6, head_len=1.4,
            head_w=1.1)
    lab(cv, x0 + 2.6, yp0 - 0.6, "$m$", ha="center")
    G.line(cv, [(x0 + 4.0, yp1 + 1.2), (x0 + w - 2.0, yp1 + 1.2)], color=S.EDGE, lw=0.6)
    lab(cv, xa, yp1 + 4.0, "visit 1")
    lab(cv, xb, yp1 + 4.0, "visit 2")
    # measurements and the revision observed at visit 1
    r = 1.15
    P.mark(cv, xa, Y(P.M_TOP_A), "top", r=r)
    P.mark(cv, xa, Y(P.M_C_A), "sub", r=r)
    P.mark(cv, xb, Y(P.M_C_B), "sub", r=r)
    P.mark(cv, xb, Y(P.M_TOP_B), "ghost", r=r, z=5)
    xr = xa + 2.6
    P.varrow(cv, xr, Y(P.M_C_A) - 0.4, Y(P.M_TOP_A) + 1.6, C_FULL, lw=0.9, head_len=1.4, head_w=1.1)
    ym_ = (Y(P.M_C_A) + Y(P.M_TOP_A)) / 2 + 1.2
    lab(cv, xr + 1.2, ym_ - 1.9, r"$R_A$: revision", ha="left")
    lab(cv, xr + 1.2, ym_ + 2.0, "seen at visit 1", ha="left", color=S.GREY_TXT)
    # the three estimates: a line from m_top(A) to visit 2 completed with the imputed revision; F dashed
    ests = [("as-acquired", C_ACQ, 0.0, None), ("common-subset", C_COM, P.R_A, "s"),
            ("ACORN", C_ACN, (1 - P.BETA) * P.R_A, "D")]
    tol = 1e-12
    for name, col, rhat, mk in ests:
        tip = P.M_C_B + rhat
        D = {"as-acquired": P.D_ACQ, "common-subset": P.D_COM, "ACORN": P.D_ACORN}[name]
        assert abs((tip - P.M_TOP_A) - D) < tol, name           # the drawn line is the estimate of Fig. 1
        G.line(cv, [(xa + 1.2, Y(P.M_TOP_A)), (xb, Y(tip))], color=col, lw=1.6 if name == "ACORN" else 1.2, z=6)
        if mk == "s":
            P.square(cv, xb, Y(tip), col, half=1.0)
        elif mk == "D":
            P.diamond(cv, xb, Y(tip), col, r=1.35)
    G.line(cv, [(xa + 1.2, Y(P.M_TOP_A)), (xb - 1.2, Y(P.M_TOP_B))], color=C_FULL, lw=0.8, ls=P.F_DASH, z=6.5)
    # ACORN's imputed share of the revision at visit 2
    P.varrow(cv, xb + 2.6, Y(P.M_C_B) - 0.3, Y(P.M_IMP) + 0.3, C_ACN, lw=0.9, head_len=1.3, head_w=1.0, z=7)
    # names at the right of each end point (y order: common-subset, ACORN, every sequence, as-acquired)
    xl = xb + 4.6
    lab(cv, xl, Y(P.M_C_B + P.R_A), "common-subset", ha="left", color=C_COM)
    lab(cv, xl, Y(P.M_IMP), r"ACORN: $(1-\beta)\,R_A$", ha="left", color=C_ACN, weight="bold")
    lab(cv, xl, Y(P.M_TOP_B) + 0.6, "every sequence", ha="left", color=S.GHOST)
    lab(cv, xl, Y(P.M_C_B) + 0.6, "as-acquired", ha="left", color=C_ACQ)
    assert Y(P.M_C_B + P.R_A) + 3.1 <= Y(P.M_IMP) and Y(P.M_IMP) + 3.1 <= Y(P.M_TOP_B) + 0.6 \
        and Y(P.M_TOP_B) + 0.6 + 3.1 <= Y(P.M_C_B) + 0.6, "end labels of panel 2 overlap"


# ------------------------------------------------------------------------------------------------ 3. the weight
def panel_weight(F, lo, hi):
    cv = F.cv
    x0, w = PANELS[2]
    frame(F, x0, w, "Label-free weight")
    px, py, pw, ph = x0 + 7.0, 13.6, w - 13.0, 24.0
    top_v = max(P.pi_of(0.0), P.pi_of(1.0)) * 1.08

    def Q(b, v):
        return (px + b * pw, py + ph - v / top_v * ph)
    G.rect(cv, Q(lo, 0)[0], py, Q(hi, 0)[0] - Q(lo, 0)[0], ph, fc=S.lighten(C_ACN, 0.86), ec=None, z=2)
    G.line(cv, [(px, py - 1.2), (px, py + ph), (px + pw + 1.2, py + ph)], color=S.EDGE, lw=0.6, z=3)
    bs = np.linspace(0, 1, 80)
    G.line(cv, [Q(b, P.pi_of(b)) for b in bs], color=S.INK, lw=1.1, z=4)
    G.line(cv, [Q(P.BETA, 0), Q(P.BETA, P.pi_of(P.BETA))], color=C_ACN, lw=0.7, ls=(0, (1.4, 1.1)), z=3)
    for b, col, mk in ((0.0, C_COM, "s"), (1.0, C_ACQ, "o"), (P.BETA, C_ACN, "D")):
        xx, yy = Q(b, P.pi_of(b))
        if mk == "D":
            P.diamond(cv, xx, yy, col, r=1.35)
        elif mk == "s":
            P.square(cv, xx, yy, col, half=1.0)
        else:
            G.ellipse(cv, xx, yy, 1.05, 1.05, fc=col, ec=col, lw=0.4, z=8)
    lab(cv, px - 1.4, py + 1.0, r"$\Pi(\beta)$", ha="right")
    lab(cv, px, py + ph + 2.4, "0")
    lab(cv, px + pw, py + ph + 2.4, "1")
    lab(cv, Q(P.BETA, 0)[0], py + ph + 2.8, r"$\beta^{*}$", color=C_ACN)
    lab(cv, px + pw + 2.6, py + ph, r"$\beta$", ha="left")
    lab(cv, (Q(lo, 0)[0] + Q(hi, 0)[0]) / 2 + 0.6, py + 3.2, "at least as", color=C_ACN)
    lab(cv, (Q(lo, 0)[0] + Q(hi, 0)[0]) / 2 + 0.6, py + 6.7, "good as both", color=C_ACN)
    lab(cv, x0 + w / 2, py + ph + 7.8, "predicted switch cost, from", color=S.INK)
    lab(cv, x0 + w / 2, py + ph + 11.6, "complete visit pairs, no labels", color=S.INK)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output directory (paper/if_v6/figures)")
    ap.add_argument("--thumbs", default=None, help="directory of the thumbnail PNGs (default: $V6_THUMBS)")
    ap.add_argument("--require-thumbs", action="store_true", help="fail instead of drawing placeholders")
    a = ap.parse_args(argv)
    if a.require_thumbs:
        os.environ["V6_THUMBS_REQUIRE"] = "1"
    thumbs_dir = a.thumbs or os.environ.get("V6_THUMBS")
    S.setup()
    lo, hi = P.check_values()                     # the identities of Fig. 1 hold for the values drawn here
    F = S.V6Figure(height_mm=H_MM, width_mm=W_MM)
    panel_visits(F, thumbs_dir)
    panel_change(F)
    panel_weight(F, lo, hi)
    cv = F.cv
    for (xa_, wa), (xb_, _) in zip(PANELS[:-1], PANELS[1:]):
        flow_arrow(cv, xa_ + wa + 0.6, xb_ - 0.6, (TOP + BOT) / 2)
    size = FS_CLAIM
    while S.text_size_mm(F.fig, CLAIM, size, fontweight="bold")[0] > W_MM - 6.0:
        size -= 0.25
    assert size >= 9.0, "claim line too long for the width"
    cv.text(W_MM / 2, (BOT + H_MM) / 2 + 0.3, CLAIM, fontsize=size, fontweight="bold", ha="center", va="center",
            color=S.mix(C_ACN, S.INK, 0.25))
    name = NAME + ("_placeholder" if (S.PLACEHOLDERS or F.placeholders) else "")
    pdf = F.save(a.out, name)
    from PIL import Image
    png = os.path.join(a.out, name + ".png")
    wpx, hpx = Image.open(png).size
    assert wpx >= 1328 and hpx >= 531 and abs(wpx / hpx - 2.5) < 0.01, (wpx, hpx)
    print(f"graphical abstract: {wpx} x {hpx} px (aspect {wpx / hpx:.3f}), claim at {size:g} pt; {pdf}")


if __name__ == "__main__":
    main()
