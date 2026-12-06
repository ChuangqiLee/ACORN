"""Fig. v6-framework (Fig. 2 of the ACORN paper): the ACORN framework.

Row 1, ACORN-K (the network): (a) pipeline, (b) sampling and the fusion block at one level, (c) training by cross-input
self-distillation. Row 2, ACORN change fusion: (d) the stored measurements of a pair, (e) the label-free weight from
complete visit pairs and the predicted switch cost, (f) the change estimate of a switched pair.
Faithful to the ACORN-K implementation (src/anvs/models/tandem/, configs/exp/K_brats2024_gli_acorn_k.yaml; Appendix B
of the paper) and to the change-fusion algorithm of Section 3 of the paper.
The only data drawn are the six weights of ACORN used in the experiments (column beta_W of the BraTS per-setting table),
printed in the table of panel (e). Everything else is schematic: the scatter of (e) is 25 fixed illustrative points
(seeded), and the curve of (e) and the weight used in (f) are computed from the moments of those points; the
measurements of (d) and (f) and the change bars of (f) (the signed heights of the three change lines, same scale) are
illustrative.

    python -I -B paper/if_v6/figures/src/figV6_framework.py \
        --brats <folder of the BraTS analysis outputs> --keys paper/if_v6/generated/results_v6.tex --out paper/if_v6/figures

Without real thumbnails they are synthetic placeholders and the output is named figV6_framework_placeholder.*;
V6_THUMBS=<dir> V6_THUMBS_REQUIRE=1 (thumbnails written by figures/examples/brats_thumbs_v6.py) gives the final
figV6_framework.*; the fonts follow V6_FONT_DIR / V6_FONT_CACHE as for every figure. Thumbnails used: v1_t1n, v1_t1c, v1_t2w, v1_t2f (inputs of
(a)), v1_t2f with v1_t2f_mask (output of (a)), v1_t1c and v1_t2f_mask (the reference-grid drawing of (a)).

Icons are used in place of formula text, with a balance between text and icons: exactly four display formulas
(m = V^(1/3) in (a); 1 - beta* = M_AB / M_AA in (e); the imputation and the change estimate in (f)); the fusion-block
equations, the loss terms, the moment definitions and the predicted costs are in Section 3 and Appendix B of the paper,
and the figure shows flat icons for them (v6icons.py). The script counts the formulas and the words of every panel and stops unless there are exactly four
formulas, in (a), (e), (f), (f); every text is at least 7.5 pt.
"""
from __future__ import annotations

import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import v6style as S  # noqa: E402
import v6glyphs as G  # noqa: E402
import v6icons as I  # noqa: E402

NAME = "figV6_framework"
H_MM = 182.0

# ----------------------------------------------------------------------------------------------------- layout (mm)
M0 = 0.6                     # outer margin
GAP = 1.6                    # gap between frames
ROW1_H = 101.0
ROW2_Y = M0 + ROW1_H + GAP
ROW2_H = 66.4
A_W = 107.0                  # width of panel (a); (b) and (c) share the rest of row 1
BC_X = M0 + A_W + GAP
BC_W = S.W_FULL - M0 - BC_X
BC_H = (ROW1_H - GAP) / 2
D_W, E_W = 49.4, 67.8
E_X = M0 + D_W + GAP
F_X = E_X + E_W + GAP
F_W = S.W_FULL - M0 - F_X
LEG_Y = ROW2_Y + ROW2_H + 3.4
LEG_ROW = 4.0

FS_W = 8.0                   # words
FS_S = 7.5                   # words where the space is short (the floor of the figure)
FS_M = S.FS_MATH             # symbols (8.6 pt: a script stays at 6 pt)
MIN_PT = 7.5                 # no text below this size (words 8 pt where possible, never < 7.5)

SRC = S.SOURCES                               # t1n, t1c, t2w, t2f
WITHHELD = "t1c"                              # the source left out of the subset c drawn in (a)-(d) and (f)
C_SUB = "+".join(s for s in SRC if s != WITHHELD)
GREEN = S.MODULE_COL["fusion"]
OCHRE = S.MODULE_COL["sas"]
GREYM = S.MODULE_COL["decoder"]
TRAIN = S.MODULE_COL["train"]
ACORN = S.EST_COL["acorn"]
NAVY = S.EST_COL["common_subset"]
ACQ = S.EST_COL["as_acquired"]

# symbols. STIX sets \top with wide side bearings, so a subscript full set reads 'm  T'; the negative spaces close it up.
TOP = r"{\!\!\top\!}"
BSTAR = r"\beta^{\!*}"     # STIX puts the asterisk well right of beta

# the four display formulas of the figure, drawn exactly once each
F1 = r"$m=V^{1/3}$"
F2 = r"$1-%s=M_{AB}/M_{AA}$" % BSTAR
F3 = r"$\widehat R_B=(1-\hat\beta)\,R_A$"
F4 = r"$\widehat\Delta=s_B\,(m^{(B)}_c+\widehat R_B-m^{(A)}_%s)$" % TOP
FORMULAS = {F1: "a", F2: "e", F3: "f", F4: "f"}

# illustrative measurements of the pair in (d) and (f) (complete visit first, s_B = +1)
PTS = {"Ac": 1.85, "At": 2.45, "Bc": 2.30, "Bt": 2.95}


# ----------------------------------------------------------------------------------------------------- data
def read_weights(brats_dir: str, allow_dry: bool, keys_file: str | None):
    """The six weights of ACORN (region x direction) from the BraTS per-setting table, with the checks."""
    df, dry = S.load_cells(os.path.join(brats_dir, "cells_coreg_cube.csv"), allow_dry)
    J, dry_j = S.read_json_checked(os.path.join(brats_dir, "results_rule_C_test.json"), allow_dry)
    six = df[df["method"].isin(S.MULTI)]
    # every setting of the six systems: 6 systems x 3 regions x 14 subsets x 2 directions = 504, as in the JSON
    n_set = len(six)
    assert n_set == len(S.MULTI) * len(S.REGIONS) * len(S.SUBSETS) * len(S.DIRS), n_set
    assert n_set == int(J["primary"]["hypotheses"]["n_cells"]), (n_set, J["primary"]["hypotheses"]["n_cells"])
    assert set(six["subset"]) == set(S.SUBSETS), "subsets of the table differ from the 14 proper subsets"
    beta = {}
    for r in S.REGIONS:
        for d in S.DIRS:
            v = six[(six["region"] == r) & (six["direction"] == d)]["beta_W"].dropna().unique()
            assert len(v) == 1, f"beta_W is not one value for {r} {d}: {v}"
            b = float(v[0])
            assert 0.0 < b < 1.0, (r, d, b)
            beta[(r, d)] = b
    # the other two systems of the table carry the same fixed weight (one weight per region x direction)
    rest = df[~df["method"].isin(S.MULTI)]
    for (r, d), b in beta.items():
        vv = rest[(rest["region"] == r) & (rest["direction"] == d)]["beta_W"].dropna().unique()
        assert all(abs(float(x) - b) < 1e-12 for x in vv), (r, d, vv, b)
    # the printed values equal the generated keys of the text (\res{brats.beta.<region>.<direction>})
    if keys_file and os.path.isfile(keys_file):
        with open(keys_file, encoding="utf-8") as fh:
            ktxt = fh.read()
        for (r, d), b in beta.items():
            k = f"brats.beta.{r.lower()}.{'first' if d == 'full_first' else 'second'}"
            m = re.search(r"\\csname res@" + re.escape(k) + r"\\endcsname\{([^}]*)\}", ktxt)
            assert m, f"key {k} not found in {keys_file}"
            assert m.group(1).strip() == f"{b:.3f}", (k, m.group(1), f"{b:.3f}")
        print(f"checked: the six weights equal the keys brats.beta.* of {keys_file}")
    else:
        print("note: generated key file not found; weights checked against the table and the JSON only")
    for (r, d), b in beta.items():
        print(f"weight {r} {d}: {b:.6f} (printed {b:.3f})")
    return beta, (dry or dry_j)


def illustrative_revisions(n=25, seed=2034):
    """25 schematic pairs of revisions (R_A, R_B) of complete visit pairs (no data): R_B carries a share of R_A plus
    noise. Returns the points and their uncentred moments (M_AA, M_AB, M_BB), scaled so that M_AA = 1."""
    rng = np.random.default_rng(seed)
    ra = rng.normal(0.55, 0.42, n)
    rb = 0.62 * ra + rng.normal(0.0, 0.30, n)
    m_aa, m_ab, m_bb = float(np.mean(ra * ra)), float(np.mean(ra * rb)), float(np.mean(rb * rb))
    return ra, rb, (1.0, m_ab / m_aa, m_bb / m_aa)


RA_PTS, RB_PTS, ILLUSTRATIVE_M = illustrative_revisions()
B_ILL = 1.0 - ILLUSTRATIVE_M[1] / ILLUSTRATIVE_M[0]          # beta* of the illustrative points (used in (e) and (f))


# ----------------------------------------------------------------------------------------------------- helpers
_MEAS = []
SEG_PAIRS: list = []          # adjacent parts of one mixed line (seg), allowed to touch in the layout check
BOXES: list = []              # (x0, y0, x1, y1, clearance, name): text anchored inside must keep the clearance (mm)
FRAMES: dict = {}             # letter -> (x0, y0, x1, y1) of the panel frame (for the census of formulas and words)
TITLES: list = []             # texts of the panel titles (excluded from the census)


def tw(s: str, size: float | None = None, **kw) -> float:
    """Width (mm) of a text at its final size, measured on a 1200-dpi figure (hinting at 100 dpi inflates long
    strings)."""
    if not _MEAS:
        import matplotlib.pyplot as plt
        _MEAS.append(plt.figure(figsize=(1, 1), dpi=1200))
    return S.text_size_mm(_MEAS[0], s, _size(s, size), **kw)[0]


def _size(s: str, size: float | None) -> float:
    if size is not None:
        return size
    if S.script_depth(s) > 0:
        return S.label_size(s)
    return FS_M if "$" in s else FS_W


def box(x, y, w, h, name, clear=0.6):
    """Register a box: every text anchored inside it must keep `clear` mm from its left and right edges (and 0.25 mm
    from top and bottom). The library's layout check sees text against text only, not text against a frame."""
    BOXES.append((x, y, x + w, y + h, clear, name))


def txt(ax, x, y, s, size=None, **kw):
    """A label: words at 8 pt, symbols at 8.6 pt (scripts >= 6 pt) unless size is given."""
    return G.label(ax, x, y, s, size=_size(s, size), **kw)


def grey(ax, x, y, s, **kw):
    kw.setdefault("color", S.GREY_TXT)
    return txt(ax, x, y, s, **kw)


def _part_size(p: str, words: float | None) -> float:
    if S.script_depth(p) > 0:
        return S.label_size(p)
    if "$" in p:
        return FS_M
    return words if words is not None else FS_W


def seg(ax, x, y, parts, color=S.INK, ha="left", weight="normal", words=None, colors=None):
    """One line of text and maths, parts on a common baseline; (x, y) = anchor and visual centre. Maths is set at
    8.6 pt (scripts >= 6 pt), words at 8 pt (words= overrides). colors: one colour per part."""
    sz = [_part_size(p, words) for p in parts]
    ws = [tw(p, s, fontweight=weight) for p, s in zip(parts, sz)]
    tot = sum(ws)
    x0 = x - tot if ha == "right" else (x - tot / 2 if ha == "center" else x)
    for i, (p, s, w) in enumerate(zip(parts, sz, ws)):
        G.label(ax, x0, y + 0.85, p, size=s, ha="left", va="baseline", color=(colors[i] if colors else color),
                weight=weight)
        x0 += w
    SEG_PAIRS.extend(zip(parts[:-1], parts[1:]))
    return x0


def seg_width(parts, words=None) -> float:
    return sum(tw(p, _part_size(p, words)) for p in parts)


def lines(ax, x, y, rows, step=3.1, size=None, **kw):
    """Two (or more) short lines centred on (x, y) as a whole."""
    y0 = y - step * (len(rows) - 1) / 2
    for i, r in enumerate(rows):
        txt(ax, x, y0 + i * step, r, size=size, **kw)


marker = I.marker


def dashed_circle(ax, x, y, r, color=S.GHOST, z=6):
    G.ellipse(ax, x, y, r, r, fc=S.WHITE, ec=color, lw=0.6, ls=(0, (1.4, 1.0)), z=z)


def frame(F, x, y, w, h, letter, title):
    box(x, y, w, h, f"frame ({letter})", clear=0.5)
    FRAMES[letter] = (x, y, x + w, y + h)
    TITLES.extend([f"({letter})", title])
    return S.framed_panel(F, x, y, w, h, letter, title)


def subbox(ax, x, y, w, h, header, tag_color=None, size=FS_W, name=None):
    box(x, y, w, h, name or header, clear=0.5)
    return G.subbox(ax, x, y, w, h, header, tag_color=tag_color, size=size)


def check_boxes(F) -> list[str]:
    """Every text anchored inside a registered box lies inside it with the box's clearance (measured at 600 dpi)."""
    fig = F.fig
    old = fig.dpi
    fig.set_dpi(600)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = F.cv.transData.inverted()
    probs = []
    for t in F.cv.texts:
        s = t.get_text()
        if not s.strip():
            continue
        ax_, ay_ = t.get_position()
        bb = t.get_window_extent(r)
        (x0, yb), (x1, yt) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        for bx0, by0, bx1, by1, cl, name in BOXES:
            if not (bx0 <= ax_ <= bx1 and by0 <= ay_ <= by1):
                continue
            if x0 < bx0 + cl - 1e-6 or x1 > bx1 - cl + 1e-6 or yt < by0 + 0.25 - 1e-6 or yb > by1 - 0.25 + 1e-6:
                probs.append(f"{s!r} [{x0:.2f}, {x1:.2f}] x [{yt:.2f}, {yb:.2f}] not inside {name} "
                             f"[{bx0:.2f}, {bx1:.2f}] x [{by0:.2f}, {by1:.2f}] with {cl} mm")
    fig.set_dpi(old)
    for p in probs:
        print("BOX:", p)
    if not probs:
        print(f"boxes: {len(BOXES)} boxes, every text inside its box with the clearance")
    return probs


def check_min_size(F, floor=MIN_PT) -> list[str]:
    """No text of the figure below `floor` pt (words 8 pt where possible, never below 7.5 pt)."""
    F.fig.canvas.draw()
    probs = [f"{t.get_fontsize():.2f} pt < {floor} pt: {t.get_text()!r}" for t in S._text_artists(F.fig)
             if t.get_fontsize() < floor - 1e-6]
    for p in probs:
        print("SIZE:", p)
    if not probs:
        print(f"sizes: every text at {floor} pt or more")
    return probs


_MATH_PART = re.compile(r"\$[^$]*\$")


def census(F) -> dict:
    """Formulas, single symbols and words of every panel (texts anchored inside the panel frame; titles excluded).
    A formula is a maths text with '='; 'q > 0.5' counts as the one allowed relation."""
    out = {k: dict(formulas=[], relations=[], symbols=[], words=[], numbers=[]) for k in FRAMES}
    out["key"] = dict(formulas=[], relations=[], symbols=[], words=[], numbers=[])
    for t in F.cv.texts:
        s = t.get_text()
        if not s.strip() or s in TITLES:
            continue
        x, y = t.get_position()
        k = next((L for L, (x0, y0, x1, y1) in FRAMES.items() if x0 <= x <= x1 and y0 <= y <= y1), "key")
        c = out[k]
        for m in _MATH_PART.findall(s):
            if "=" in m:
                c["formulas"].append(m)
            elif ">" in m:
                c["relations"].append(m)
            else:
                c["symbols"].append(m)
        rest = _MATH_PART.sub(" ", s)
        for tok in re.findall(r"[A-Za-z][A-Za-z\-]*|\d+(?:[.\u2013]\d+)?", rest):
            (c["numbers"] if tok[0].isdigit() else c["words"]).append(tok)
    return out


def report_census(cs: dict) -> list[str]:
    probs = []
    allf = [f for k in cs for f in cs[k]["formulas"]]
    for k in sorted(cs):
        c = cs[k]
        syms = sorted(set(c["symbols"]))
        print(f"census ({k}): {len(c['formulas'])} formula(s), {len(c['relations'])} relation(s), "
              f"{len(c['words'])} words, {len(c['numbers'])} numbers, symbols {syms}")
    if sorted(allf) != sorted(FORMULAS):
        probs.append(f"display formulas {allf} are not exactly the four expected")
    for f, L in FORMULAS.items():
        if f not in cs.get(L, {}).get("formulas", []):
            probs.append(f"formula {f} is not in panel ({L})")
    for p in probs:
        print("CENSUS:", p)
    if not probs:
        print("census: exactly four display formulas, F1 in (a), F2 in (e), F3 and F4 in (f)")
    return probs


# ----------------------------------------------------------------------------------------------------- panel (a)
def panel_a(F):
    cv = F.cv
    X, Y, W, H = frame(F, M0, M0, A_W, ROW1_H, "a", "ACORN-K: any subset of sources in, one measurement out")
    rows = {s: Y + 8.0 + i * 15.4 for i, s in enumerate(SRC)}
    yc = (rows["t1n"] + rows["t2f"]) / 2                     # main flow line
    x_vol, s_vol = X + 5.0, 8.4
    x_enc, x_pyr, x_smp, x_sw, x_fu = X + 18.2, X + 27.2, X + 37.5, X + 46.8, X + 53.2
    smp_w, fu_w = 6.8, 8.0
    slices = {"t1n": (5, False), "t1c": (12, False), "t2w": (5, True), "t2f": (4, True)}
    # own slice grid of each non-reference source, schematic: slabs thicker than the reference cells, t1n sagittal
    # (perpendicular), t2w and t2f tilted; t1c is the reference grid itself (identity: the reference lattice only)
    grid_icon = {"t1n": (1, 3, 90.0), "t2w": (1, 4, 10.0), "t2f": (1, 3, 15.0)}
    for s in SRC:
        y = rows[s]
        col = S.SOURCE_STRONG[s]
        txt(cv, X + 0.0, y, s, ha="left", color=S.SOURCE_EDGE[s], weight="bold")
        n, thick = slices[s]
        G.volume(cv, x_vol, y - s_vol / 2, s_vol, 2.6, 2.0, col, img=G.thumb(f"v1_{s}"), n_slices=n,
                 thick=thick, name=f"v1_{s}")
        G.arrow(cv, [(x_vol + s_vol + 2.6 + 0.3, y), (x_enc - 0.2, y)])
        G.prism(cv, x_enc, y, 7.4, 8.0, 4.2, 1.4, 1.1, col, title=r"$E_{\mathrm{%s}}$" % s)
        x_pe = G.feature_pyramid(cv, x_pyr, y, col, heights=(6.6, 5.5, 4.5, 3.6, 2.8),
                                 widths=(0.5, 0.75, 1.0, 1.25, 1.5), step=0.55, lw=0.3)
        G.arrow(cv, [(x_pe + 0.2, y), (x_smp - 0.2, y)])
        # sampling onto the reference grid: the source's own slice grid over the grey reference lattice
        G.rect(cv, x_smp, y - 3.8, smp_w, 7.6, fc=S.lighten(GREEN, 0.86), ec=GREEN, lw=S.LW, r=0.5, z=2)
        if s != "t1c":
            nx, ny, ang = grid_icon[s]
            G.lattice(cv, x_smp + smp_w / 2, y, 4.4, 4.4, nx, ny, angle=ang, color=S.SOURCE_EDGE[s],
                      fc=S.lighten(S.SOURCE_EDGE[s], 0.70), lw=0.45, z=3)
        G.lattice(cv, x_smp + smp_w / 2, y, 4.4, 4.4, 4, 4, color="#7A7A7A", lw=0.25, z=3.2)
        on = s != WITHHELD
        G.arrow(cv, [(x_smp + smp_w + 0.2, y), (x_sw - 0.3, y)])
        G.switch(cv, x_sw, y, on=on)
        if on:
            G.arrow(cv, [(x_sw + 3.7, y), (x_fu - 0.2, y)])
    # fusion column: one fusion block per level; x = a present source's weighted slot, the hatched token = the learned
    # token in the slot of the withheld source; Sigma = the sum over the present sources
    top, bot = Y + 0.8, rows["t2f"] + 4.4
    G.cuboid(cv, x_fu, top + 1.2, fu_w, bot - top - 1.2, 1.6, 1.2, GREEN)
    xo = x_fu + fu_w / 2
    assert tw("fusion", FS_S, fontweight="bold") < fu_w - 0.6, "the fusion label is wider than the column"
    txt(cv, xo, top + 3.0, "fusion", weight="bold", size=FS_S)
    G.line(cv, [(xo, rows["t1n"]), (xo, rows["t2f"])], color=GREEN, lw=0.6, z=3)
    for s in SRC:
        y = rows[s]
        if s == WITHHELD:
            I.dashed_slot(cv, xo - 3.0, y - 2.2, 6.0, 4.4, z=5)
            I.token_tile(cv, xo - 1.3, y - 1.3, 2.6, S.SOURCE_EDGE[s], z=5.5)
        else:
            G.op(cv, xo, y, "x")
    I.sum_node(cv, xo, yc, r=1.5)
    # column labels: above the sampling column, under the inputs and the switches
    x_fr = x_fu + fu_w + 1.6                                  # right edge of the fusion column (with its depth)
    lab_s = "to reference grid"
    assert x_smp + smp_w / 2 + tw(lab_s) / 2 < x_fu + fu_w / 2 - tw("fusion", FS_S, fontweight="bold") / 2 - 0.6, \
        "the sampling label runs into the fusion label"
    txt(cv, x_smp + smp_w / 2, Y + 2.0, lab_s)
    y_cap = rows["t2f"] + s_vol / 2 + 2.3
    lines(cv, X + 0.0 + max(tw("sources on"), tw("own grids")) / 2, y_cap + 1.55, ["sources on", "own grids"],
          size=FS_W)
    x_swc = x_sw + 1.6
    lines(cv, x_swc, y_cap + 1.55, ["present", "subset"], size=FS_W)
    # slice state-space stage (ochre) on the two coarsest levels, then the decoder (grey); skips below
    x_sas, sas_w = x_fr + 3.0, 7.0
    G.arrow(cv, [(x_fr + 0.2, yc), (x_sas - 0.2, yc)])
    G.cuboid(cv, x_sas, yc - 7.0, sas_w, 14.0, 1.4, 1.05, OCHRE)
    I.linked_slices(cv, x_sas + 1.0, yc - 5.7, sas_w - 2.0, 11.4, n=5)
    x_sasc = x_sas + sas_w / 2
    lab_sas = ["slice", "state space"]
    assert x_sasc - tw(lab_sas[1], FS_S) / 2 > x_fr + 0.4, "the state-space label touches the fusion column"
    lines(cv, x_sasc, yc + 7.0 + 3.6, lab_sas, size=FS_S, step=2.9)
    x_dec, dec_w, dec_h1, dec_h2 = x_sas + sas_w + 1.4 + 2.2, 6.2, 7.0, 13.0
    G.arrow(cv, [(x_sas + sas_w + 1.4 + 0.2, yc), (x_dec - 0.2, yc)])
    G.prism(cv, x_dec, yc, dec_w, dec_h1, dec_h2, 1.4, 1.05, GREYM)
    ys = Y + 50.6
    u_sk = 0.3
    xsk = x_dec + u_sk
    y_bot = yc + dec_h1 / 2 + (dec_h2 - dec_h1) / 2 * u_sk / dec_w      # lower face of the decoder at xsk
    G.arrow(cv, [(x_fr + 0.2, ys), (xsk, ys), (xsk, y_bot + 0.05)], kind="plain")
    txt(cv, x_fr + 1.0, ys - 1.9, "skips", ha="left")
    # training heads (dashed): deep supervision (labels max-pooled by 2 and 4), occupancy along z, sampled outlines
    hx, hy, hw, hh = x_fr + 0.4, Y + 0.3, X + W - (x_fr + 0.4), 21.0
    assert hy + hh < yc - 7.0 - 1.05 - 0.4, "training heads box touches the state-space block"
    G.rect(cv, hx, hy, hw, hh, fc=S.WHITE, ec=TRAIN, lw=0.5, ls=(0, (2.2, 1.4)), r=0.6, z=1)
    box(hx, hy, hw, hh, "training heads", clear=0.5)
    txt(cv, hx + 1.0, hy + 2.2, "training heads", ha="left", weight="bold", color=S.GREY_TXT)
    heads = [(["deep", "supervision"], "ds"), (["occupancy"], "occ"), (["stochastic", "segmentation"], "ssn")]
    hw_ = [max(tw(t_, FS_S) for t_ in lab) for lab, _ in heads]
    gap_h = (hw - 2 * 0.8 - sum(hw_)) / 2
    assert gap_h >= 0.5, f"labels of the training heads do not fit ({gap_h:.2f} mm between columns)"
    cx_ = hx + 0.8
    y_ic, s_ic = hy + 4.3, 7.4
    y_lab = hy + 15.0
    for (lab, kind), w_ in zip(heads, hw_):
        c = cx_ + w_ / 2
        if kind == "ds":
            I.coarse_mask(cv, c - 5.1, y_ic + 1.2, 5.0, 8, seed=4)
            I.coarse_mask(cv, c + 0.1, y_ic + 1.2, 5.0, 4, seed=4)
        elif kind == "occ":
            I.occupancy_icon(cv, c - 3.6, y_ic, 7.2, s_ic)
        else:
            I.contour_samples(cv, c - s_ic / 2, y_ic, s_ic, seed=5)
        lines(cv, c, y_lab + (3.1 / 2 if len(lab) == 2 else 1.4), lab, size=FS_S, color=S.GREY_TXT)
        cx_ += w_ + gap_h
    x_dc = x_dec + dec_w / 2 + 0.6
    G.arrow(cv, [(x_dc, yc - dec_h2 / 2 - 0.3), (x_dc, hy + hh + 0.2)], kind="train")
    # outputs: region probabilities on the reference grid (opaque WT, TC, ET fills), thresholded volume, measurement
    xm = x_dec + dec_w + 1.4 + 1.2
    wm = X + W - xm
    ts = 14.4
    assert ts <= wm - 0.2, "output tile wider than its column"
    G.arrow(cv, [(x_dec + dec_w + 1.4 + 0.2, yc), (xm + (wm - ts) / 2 - 0.2, yc)])
    G.image_tile(cv, xm + (wm - ts) / 2, yc - ts / 2, ts, ts, G.thumb("v1_t2f"), mask=G.thumb("v1_t2f_mask"),
                 overlay="solid", name="v1_t2f")
    # decoder label under the decoder (right of the skip line), region names under the tile (right-aligned)
    x_lab = xsk + 0.6 + tw("decoder") / 2
    txt(cv, x_lab, yc + dec_h2 / 2 + 2.2, "decoder")
    reg_w = [tw(r_, fontweight="bold") for r_ in S.REGIONS]
    gap_r = 1.3
    rx_ = X + W - 0.6 - (sum(reg_w) + gap_r * 2)
    assert rx_ > x_lab + tw("decoder") / 2 + 0.6, "region names run into the decoder label"
    for r_, w_ in zip(S.REGIONS, reg_w):
        txt(cv, rx_, yc + ts / 2 + 2.0, r_, ha="left", color=S.REGION_COL[r_], weight="bold")
        rx_ += w_ + gap_r
    y_q = yc + ts / 2 + 3.6
    xq = xm + wm / 2
    G.arrow(cv, [(xq, y_q), (xq, y_q + 4.2)])
    txt(cv, xq - 0.9, y_q + 2.3, r"$q>0.5$", ha="right")
    G.chip(cv, xm, y_q + 4.4, wm, 4.6, r"$V$ (mL)", size=FS_W)
    box(xm, y_q + 4.4, wm, 4.6, "V chip", clear=0.5)
    G.arrow(cv, [(xq, y_q + 9.2), (xq, y_q + 11.0)])
    G.chip(cv, xm, y_q + 11.2, wm, 5.2, F1, color=S.INK)
    box(xm, y_q + 11.2, wm, 5.2, "m chip", clear=0.5)
    # bottom right: encode once, fuse all 15 subsets (stored features fan out to the 15 subsets, one measurement each)
    rx = x_fr + 3.8
    ry = y_q + 19.0
    rw, rh = X + W - rx, Y + H - ry
    assert ry > bot + 0.4, "subset box collides with the fusion column"
    assert ry > y_cap + 1.55 + 3.1 + 1.0 or rx > x_swc + tw("present") / 2 + 0.6, "subset box hits the labels"
    G.arrow(cv, [(xq, y_q + 16.6), (xq, ry - 0.1)])
    cy1 = subbox(cv, rx, ry, rw, rh, "Encode once, fuse all")
    xb_r, _, _ = I.stored_features(cv, rx + 1.2, (cy1 + ry + rh) / 2 - 5.6, w=5.2, h=3.0, d=1.3, step=2.6)
    order = [S.FULL] + list(S.SUBSETS_BY_SIZE)
    assert len(order) == 15
    sq, gp = 1.0, 0.16
    gw = S.glyph_width(sq, gp)
    y_r0, y_r1 = cy1 + 1.2, ry + rh - 4.6
    pitch = (y_r1 - y_r0) / 14
    x_ch = rx + 14.6
    x0f, y0f = xb_r + 0.4, (cy1 + ry + rh) / 2
    # schematic measurement of each subset (no data): the full set and three-source subsets a little above the rest
    vals = (0.80, 0.74, 0.66, 0.78, 0.71, 0.60, 0.69, 0.55, 0.64, 0.73, 0.50, 0.45, 0.58, 0.40, 0.62)
    mx0, mx1 = x_ch + gw + 2.6, rx + rw - 1.6
    for i, sub in enumerate(order):
        yy = y_r0 + i * pitch
        G.line(cv, [(x0f, y0f), (x_ch - 0.5, yy)], color="#9A9A9A", lw=0.3, z=2)
        S.subset_glyph(cv, x_ch, yy, sub, sq=sq, gap=gp, style="source", absent="dashed")
        if sub == C_SUB:
            G.rect(cv, x_ch - 0.45, yy - 0.95, gw + 0.9, 1.9, fc="none", ec=ACORN, lw=0.7, r=0.3, z=6)
        G.line(cv, [(x_ch + gw + 0.6, yy), (mx1, yy)], color="#D0D0D0", lw=0.3, z=2)
        xv = mx0 + vals[i] * (mx1 - mx0)
        col = S.INK if sub == S.FULL else (ACORN if sub == C_SUB else "#7A7A7A")
        G.line(cv, [(xv, yy - 0.7), (xv, yy + 0.7)], color=col, lw=0.9 if sub in (S.FULL, C_SUB) else 0.6, z=4)
    ya = ry + rh - 2.2
    G.arrow(cv, [(mx0, ya), (mx1, ya)], kind="plain", head_len=1.0, head_w=0.8)
    txt(cv, mx1 + 0.2, ya - 1.6, r"$m$", ha="right")
    # bottom left: the encoder of one source, level by level
    by = y_cap + 1.55 + 3.1 + 1.6
    bh = Y + H - by
    ew_ = 44.2
    cy0 = subbox(cv, X, by, ew_, bh, "Encoder, one per source")
    lev_s = (5.8, 4.3, 3.2, 2.4, 1.8)            # in-plane side, schematic: stride 1, 2, 4, 8, 16
    dz = (1.9, 1.45)                             # slice depth: the same at every level (no stride in z)
    ch = (32, 64, 128, 256, 320)
    lab_w = max(tw("channels"), tw("in-plane"))
    xx = X + 0.8 + lab_w + 0.9
    base = cy0 + 3.2 + dz[1] + lev_s[0]
    r1, r2 = base + 3.6, base + 7.4
    for l in range(5):
        G.volume(cv, xx, base - lev_s[l], lev_s[l], dz[0], dz[1], GREYM, n_slices=6, lw=0.4)
        xc = xx + lev_s[l] / 2 + dz[0] / 2
        txt(cv, xc, r1, f"{ch[l]}")
        txt(cv, xc, r2, f"/{2 ** l}" if l else "1")
        if l:
            assert xc - x_prev >= (tw(f"{ch[l - 1]}") + tw(f"{ch[l]}")) / 2 + 0.5, "channel numbers touch"
        x_prev = xc
        xx += lev_s[l] + dz[0] + 0.95
    assert xx - 0.95 < X + ew_ - 0.6, f"encoder levels do not fit the box ({xx - 0.95 - X - ew_:.2f})"
    grey(cv, X + 0.8, r1, "channels", ha="left")
    grey(cv, X + 0.8, r2, "in-plane", ha="left")
    assert r2 + 1.6 < by + bh, "encoder rows run out of the box"
    # bottom middle: the reference grid = the grid of t1c and of the labels; the lattice stays when t1c is withheld
    gx0 = X + ew_ + 1.4
    gw0 = rx - 1.4 - gx0
    cyg = subbox(cv, gx0, by, gw0, bh, "Reference grid")
    st = 7.0
    gap_t = gw0 - 2 * st - 2 * 0.9
    assert gap_t >= 0.8, f"reference-grid tiles do not fit ({gap_t:.2f})"
    xa_, xb_ = gx0 + 0.9, gx0 + 0.9 + st + gap_t
    ty1 = cyg + 0.6
    mask = G.thumb("v1_t2f_mask")
    I.lattice_tile(cv, xa_, ty1, st, img=G.thumb("v1_t1c"), name="v1_t1c")
    I.lattice_tile(cv, xb_, ty1, st, mask=mask, name="v1_t2f_mask")
    txt(cv, xa_ + st / 2, ty1 + st + 1.9, "t1c", color=S.SOURCE_EDGE["t1c"])
    txt(cv, xb_ + st / 2, ty1 + st + 1.9, "labels")
    ty2 = ty1 + st + 3.8
    I.lattice_tile(cv, xa_, ty2, st, ghost=True)
    I.lattice_tile(cv, xb_, ty2, st, mask=mask, name="v1_t2f_mask")
    txt(cv, gx0 + gw0 / 2, ty2 + st + 1.9, "t1c withheld", color=S.GREY_TXT)
    assert ty2 + st + 3.3 < by + bh, "reference-grid drawing runs out of its box"
    return dict(X=X, Y=Y)


# ----------------------------------------------------------------------------------------------------- panel (b)
def panel_b(F):
    cv = F.cv
    X, Y, W, H = frame(F, BC_X, M0, BC_W, BC_H, "b", "Sampling and fusion at one level")
    sw = 29.4
    y1 = subbox(cv, X, Y, sw, H, "Sampling", tag_color=GREEN)
    # main view (in-plane): the reference lattice (grey) and a source's own in-plane grid (tilted, coarser), the part
    # of the reference grid outside the source's coverage shaded by its validity (fraction of the cell inside)
    n_ref, c_ref = 6, 2.6
    L = n_ref * c_ref
    cx, cy = X + 1.2 + L / 2, y1 + 2.4 + L / 2
    ang, n_src, c_src = 20.0, 4, 3.5
    sx, sy = cx + 2.4, cy + 0.8
    a = np.radians(ang)
    ca, sa = np.cos(a), np.sin(a)

    def to_src(px, py):                            # mm -> source grid units (0..n_src)
        dx, dy = px - sx, py - sy
        return (dx * ca + dy * sa) / c_src + n_src / 2, (-dx * sa + dy * ca) / c_src + n_src / 2

    def from_src(u, v):
        x_, y_ = (u - n_src / 2) * c_src, (v - n_src / 2) * c_src
        return sx + x_ * ca - y_ * sa, sy + x_ * sa + y_ * ca
    sub_ = (np.arange(6) + 0.5) / 6
    low = []
    for i in range(n_ref):
        for j in range(n_ref):
            x0, y0 = cx - L / 2 + j * c_ref, cy - L / 2 + i * c_ref
            u, v = to_src(x0 + sub_[None, :] * c_ref + 0 * sub_[:, None], y0 + sub_[:, None] * c_ref + 0 * sub_[None, :])
            frac = float(np.mean((u >= 0) & (u <= n_src) & (v >= 0) & (v <= n_src)))
            if frac < 1.0:
                G.rect(cv, x0, y0, c_ref, c_ref, fc=S.mix(S.WHITE, "#8C8C8C", 0.55 * (1 - frac)), ec=None, z=1.5)
                low.append((x0 + c_ref / 2, y0 + c_ref / 2, frac))
    assert low, "no reference cell lies outside the source's coverage"
    G.lattice(cv, sx, sy, n_src * c_src, n_src * c_src, n_src, n_src, angle=ang, color=S.T2_FAMILY,
              fc=S.lighten(S.T2_FAMILY, 0.88), lw=0.45, z=2)
    G.lattice(cv, cx, cy, L, L, n_ref, n_ref, color="#6E6E6E", lw=0.3, z=3)
    corners = [from_src(u, v) for u, v in ((0, 0), (n_src, 0), (n_src, n_src), (0, n_src))]
    assert min(p[1] for p in corners) > y1 - 0.2, "the source grid pokes into the header"
    # one reference voxel j (outlined) and its sample position inside one cell of the source grid: the four corners of
    # that cell are its four in-plane neighbours (bilinear; the drawn source lattice is the lattice of sample points)
    j_i, j_j = 2, 3
    jx0, jy0 = cx - L / 2 + j_j * c_ref, cy - L / 2 + j_i * c_ref
    G.rect(cv, jx0, jy0, c_ref, c_ref, fc="none", ec=S.INK, lw=0.7, z=4)
    px, py = jx0 + c_ref / 2, jy0 + c_ref / 2
    u, v = to_src(px, py)
    u0, v0 = float(np.floor(u)), float(np.floor(v))
    assert 0 <= u0 <= n_src - 1 and 0 <= v0 <= n_src - 1, "voxel j must lie inside a cell of the source grid"
    fu, fv = u - u0, v - v0
    assert 0.15 < fu < 0.85 and 0.15 < fv < 0.85, "voxel j too close to a line of the source grid"
    cell = [(0, 0), (1, 0), (1, 1), (0, 1)]                    # corners of the cell, in order around it
    nb = [from_src(u0 + du, v0 + dv) for du, dv in cell]
    wts = [(fu if du else 1 - fu) * (fv if dv else 1 - fv) for du, dv in cell]      # bilinear weights
    assert abs(sum(wts) - 1.0) < 1e-12
    # the voxel lies inside the cell drawn (point-in-polygon on the four corners)
    from matplotlib.path import Path as _P
    assert _P(nb).contains_point((px, py)), "voxel j is not inside the drawn source cell"
    for q, w_ in zip(nb, wts):
        G.line(cv, [(px, py), q], color=S.T2_FAMILY, lw=0.25 + 1.1 * w_, z=4.5)
        marker(cv, q[0], q[1], "o", S.T2_FAMILY, ms=1.9, z=5)
    marker(cv, px, py, "o", S.INK, ms=1.9, z=6)
    # labels of the main view: the source grid at the top right (leader to the grid's right-hand corner), the
    # reference grid under the view, the validity with a leader to a low-validity cell of the bottom row
    cright = max(corners, key=lambda p: p[0])
    x_sg = X + sw - 0.8
    y_sg = Y + 2.1
    txt(cv, x_sg, y_sg, "source grid", ha="right", color=S.T2_FAMILY, size=FS_S)
    y_bot = max(max(p[1] for p in corners), cy + L / 2)
    yl = y_bot + 2.0
    bottom = [t for t in low if t[1] > cy + L / 2 - c_ref]
    lx, ly, _ = min(bottom or low, key=lambda t: (t[2], t[0]))
    txt(cv, X + 1.2, yl, "validity", ha="left", size=FS_S)
    x_rg = X + sw - 0.8
    txt(cv, x_rg, yl, "reference grid", ha="right", color=S.GREY_TXT, size=FS_S)
    assert X + 1.2 + tw("validity", FS_S) + 0.8 < x_rg - tw("reference grid", FS_S), "labels under the view touch"
    xv_end, yv = X + 1.2 + tw("validity", FS_S) / 2, yl
    # right: zoom on the four neighbours (bilinear, in-plane)
    # an exact enlarged copy of that rotated cell (centred on the cell's centre): four corners, the voxel inside,
    # four spokes whose thickness follows the bilinear weights
    zr = 4.4
    zx, zy = X + sw - 0.9 - zr, y1 + 1.4 + zr
    cc = from_src(u0 + 0.5, v0 + 0.5)
    k = (zr - 0.75) / (c_src * np.sqrt(0.5))                 # the half-diagonal of the cell fits the circle
    assert k > 1.0, "the zoom does not enlarge"

    def Z(q):
        return zx + (q[0] - cc[0]) * k, zy + (q[1] - cc[1]) * k
    G.ellipse(cv, zx, zy, zr, zr, fc=S.WHITE, ec=S.EDGE, lw=0.5, z=6)
    zq = [Z(q) for q in nb]
    zp = Z((px, py))
    G.line(cv, [(px + 0.5, py - 0.3), (zx - zr * 0.97, zy + zr * 0.25)], color="#A6A6A6", lw=0.35, z=5.5)
    G.poly(cv, zq, fc=S.lighten(S.T2_FAMILY, 0.85), ec=S.T2_FAMILY, lw=0.45, z=6.1)
    for q, w_ in zip(zq, wts):
        G.line(cv, [zp, q], color=S.T2_FAMILY, lw=0.3 + 1.6 * w_, z=6.2)
        marker(cv, q[0], q[1], "o", S.T2_FAMILY, ms=2.2, z=6.3)
    marker(cv, zp[0], zp[1], "o", S.INK, ms=2.2, z=6.4)
    assert _P(zq).contains_point(zp)
    assert max(np.hypot(q[0] - zx, q[1] - zy) for q in zq) < zr - 0.5
    lines(cv, zx, zy + zr + 2.9, ["bilinear", "in-plane"], size=FS_S, step=2.9)
    # leader from 'source grid' to the right-hand corner of the source grid, or to its top edge when the zoom covers
    # that corner
    tgt = cright
    if np.hypot(tgt[0] - zx, tgt[1] - zy) < zr + 0.4:
        ctop = min(corners, key=lambda p: p[1])
        tgt = (ctop[0] * 0.55 + cright[0] * 0.45, ctop[1] * 0.55 + cright[1] * 0.45)
    x_lead = x_sg - tw("source grid", FS_S) / 2
    G.line(cv, [(x_lead, y_sg + 1.3), (tgt[0], tgt[1] - 0.15)], color=S.T2_FAMILY, lw=0.35, z=6)
    # bottom: the slices of the source seen from the side; the reference voxel (black square) takes the nearest slice
    vx, vw = X + 1.2, 15.6
    vy, vh = yl + 3.0, Y + H - 1.0 - (yl + 3.0)
    assert vh >= 7.0, f"no room for the side view ({vh:.1f} mm)"
    G.line(cv, [(lx, ly), (xv_end, yv - 1.4)], color=S.GREY_TXT, lw=0.35, z=6)
    marker(cv, lx, ly, "o", S.GREY_TXT, ms=1.1, z=6)
    _k0, yc0, yp = I.slab_side_view(cv, vx, vy, vw, vh, 3, S.T2_FAMILY, z_point=0.39)
    xp = vx + vw * 0.55
    vs = 1.6
    G.rect(cv, xp - vs / 2, yp - vs / 2, vs, vs, fc="none", ec=S.INK, lw=0.6, z=6)
    marker(cv, xp, yp, "o", S.INK, ms=1.9, z=6.1)
    G.arrow(cv, [(xp + 1.6, yp), (xp + 1.6, yc0 + 0.05)], kind="plain", head_len=0.6, head_w=0.6, z=6)
    lines(cv, (vx + vw + X + sw) / 2, vy + vh / 2, ["nearest", "slice"], size=FS_S, step=2.9)
    assert vx + vw + 0.6 < (vx + vw + X + sw) / 2 - tw("nearest", FS_S) / 2, "side-view label touches the view"
    # fusion block (Appendix B eq. B.2) as a data flow: four slots; the withheld source's slot holds its learned token;
    # per-voxel weight maps over the present sources only (a softmax: they sum to one in every voxel); weighted sum;
    # a joint term from all slots and the subset code, gated, added; the fused feature H
    fx = X + sw + 1.2
    fw = W - sw - 1.2
    y2 = subbox(cv, fx, Y, fw, H, "Fusion block", tag_color=GREEN)
    blk_x0, blk_y0 = fx + 0.6, y2 + 4.0
    s_sl, s_w = 4.0, 3.4
    x_sl = blk_x0 + 1.5
    x_x = x_sl + s_sl + 1.15
    x_w = x_x + 1.0
    pitch = 5.4
    ry_ = {s: blk_y0 + 3.2 + i * pitch for i, s in enumerate(SRC)}
    present = [s for s in SRC if s != WITHHELD]
    wmaps = I.softmax_maps(len(present), n=4, seed=7)
    x_sum = x_w + s_w + 5.2
    y_sum = (ry_["t1n"] + ry_["t2f"]) / 2
    x_plus = x_sum + 3.5
    y_j = ry_["t2f"] + s_sl / 2 + 2.6
    blk_x1 = x_plus + 1.5
    blk_y1 = y_j + 4.6
    G.rect(cv, blk_x0, blk_y0, blk_x1 - blk_x0, blk_y1 - blk_y0, fc=S.lighten(GREEN, 0.93), ec=GREEN, lw=0.5, r=0.6,
           z=1.2)
    x_wl = blk_x0 + 0.3
    txt(cv, x_wl, y2 + 1.6, "per-voxel weights", ha="left", size=FS_S)
    # leader from the label to the top weight map
    x_wc = x_w + s_w / 2
    assert x_wl < x_wc < x_wl + tw("per-voxel weights", FS_S)
    G.line(cv, [(x_wc, y2 + 2.75), (x_wc, ry_["t1n"] - s_w / 2 - 0.15)], color=S.GREY_TXT, lw=0.35, z=6)
    for i, s in enumerate(SRC):
        y = ry_[s]
        if s == WITHHELD:
            I.dashed_slot(cv, x_sl, y - s_sl / 2, s_sl, s_sl, z=3)
            I.token_tile(cv, x_sl + 0.7, y - s_sl / 2 + 0.7, s_sl - 1.4, S.SOURCE_EDGE[s], z=3.5)
            lines(cv, x_x - 0.6 + tw("learned", FS_S) / 2, y, ["learned", "token"], size=FS_S, step=2.9)
            G.line(cv, [(blk_x0 + 0.4, y), (x_sl, y)], color="#9A9A9A", lw=0.3, z=2)
        else:
            I.feature_tile(cv, x_sl, y - s_sl / 2, s_sl, S.SOURCE_STRONG[s], n=3, seed=3 + i, ec=S.SOURCE_EDGE[s])
            I.times_node(cv, x_x, y, r=0.6)
            I.weight_map(cv, x_w, y - s_w / 2, s_w, wmaps[present.index(s)])
            G.line(cv, [(x_w + s_w + 0.2, y), (x_sum, y)], color=S.INK, lw=0.6, z=4)
            G.line(cv, [(blk_x0 + 0.4, y), (x_sl, y)], color="#9A9A9A", lw=0.3, z=2)
    G.line(cv, [(x_sum, ry_["t1n"]), (x_sum, ry_["t2f"])], color=S.INK, lw=0.6, z=4)
    marker(cv, x_sum, ry_["t2w"], "o", S.INK, ms=1.2, z=4.2)
    I.sum_node(cv, x_sum, y_sum, r=1.35)
    G.arrow(cv, [(x_sum + 1.4, y_sum), (x_plus - 1.25, y_sum)], head_len=1.0, head_w=0.8)
    I.plus_node(cv, x_plus, y_sum, r=1.15)
    # the joint term: all four slots (the token too) on a thin bus, the subset code joining it, through the gate
    xbus = blk_x0 + 0.4
    G.line(cv, [(xbus, ry_["t1n"]), (xbus, y_j)], color="#9A9A9A", lw=0.4, z=2)
    x_g = (blk_x0 + x_plus) / 2 + 0.6
    G.line(cv, [(xbus, y_j), (x_g - 1.3, y_j)], color=S.EDGE, lw=0.5, z=2)
    I.gate(cv, x_g, y_j, r=1.2)
    G.arrow(cv, [(x_g + 1.2, y_j), (x_plus, y_j), (x_plus, y_sum + 1.2)], kind="plain", head_len=1.0, head_w=0.8)
    lines(cv, x_g, y_j + 2.6, ["gated residual"], size=FS_S)
    # the subset code (here {t1n, t2w, t2f}) enters the block under the weight maps (eq. B.2: it conditions the
    # reliability logits and the gated residual), not at the gate
    gsq = 1.0
    y_c = blk_y1 + 2.9
    gwc = S.glyph_width(gsq, 0.18)
    x_cg = x_wc - gwc / 2
    S.subset_glyph(cv, x_cg, y_c, C_SUB, sq=gsq, gap=0.18, style="source", absent="dashed")
    G.arrow(cv, [(x_wc, y_c - 0.8), (x_wc, blk_y1 + 0.1)], kind="plain", head_len=0.8, head_w=0.7)
    txt(cv, x_cg + gwc + 0.8, y_c, "subset code", ha="left", size=FS_S)
    assert y_c + 1.6 < Y + H, "subset code runs out of the fusion box"
    # output: the fused feature H on the reference grid
    hs = 4.6
    x_h = blk_x1 + 1.2
    G.arrow(cv, [(x_plus + 1.15, y_sum), (x_h - 0.2, y_sum)], head_len=1.0, head_w=0.8)
    I.feature_tile(cv, x_h, y_sum - hs / 2, hs, GREEN, n=3, seed=12, ec=GREEN)
    assert x_h + hs / 2 + tw("feature", FS_S) / 2 < fx + fw - 0.6, "the fused feature does not fit the fusion box"
    txt(cv, x_h + hs / 2, y_sum - hs / 2 - 2.0, r"$H$")
    lines(cv, x_h + hs / 2, y_sum + hs / 2 + 3.4, ["fused", "feature"], size=FS_S, step=2.9)
    return dict(X=X, Y=Y)


# ----------------------------------------------------------------------------------------------------- panel (c)
def panel_c(F):
    cv = F.cv
    X, Y, W, H = frame(F, BC_X, M0 + BC_H + GAP, BC_W, BC_H, "c", "Training: cross-input self-distillation")
    yt, ys = Y + 3.4, Y + 18.6
    gsq, ggp = 1.15, 0.2
    gwd = S.glyph_width(gsq, ggp)
    # the two passes: teacher on all sources; student, with probability 0.75, on a proper subset; one network
    wl = max(tw("teacher"), tw("student"))
    txt(cv, X, yt, "teacher", ha="left")
    txt(cv, X, ys, "student", ha="left")
    grey(cv, X, yt + 3.1, "all sources", ha="left", size=FS_S)
    grey(cv, X, ys + 3.1, "proper subset", ha="left", size=FS_S)
    xg = X + wl + 0.8
    S.subset_glyph(cv, xg, yt, S.FULL, sq=gsq, gap=ggp, style="source")
    S.subset_glyph(cv, xg, ys, C_SUB, sq=gsq, gap=ggp, style="source", absent="dashed")
    x_end = xg + gwd
    x_r = x_end + 1.6                       # riser of the augmentation (training only) into both inputs
    bx, bw = x_end + 3.8, 14.0
    assert x_r - 0.6 > X + tw("proper subset", FS_S), "the augmentation riser touches 'proper subset'"
    G.arrow(cv, [(x_end + 0.5, yt), (bx - 0.2, yt)])
    G.arrow(cv, [(x_end + 0.5, ys), (bx - 0.2, ys)])
    x_pr = x_r - 0.9
    txt(cv, x_pr, ys - 3.1, "prob. 0.75", ha="right", size=FS_S)
    assert x_pr - tw("prob. 0.75", FS_S) > X - 0.01
    bh = ys - yt + 6.0
    G.block(cv, bx, yt - 3.0, bw, bh, GREYM, None, None, d=1.2)
    yb_c = yt - 3.0 + bh / 2
    txt(cv, bx + bw / 2, yb_c - 2.2, "ACORN-K", weight="bold", size=FS_S)
    lines(cv, bx + bw / 2, yb_c + 3.0, ["shared", "weights"], size=FS_S, step=2.9, color=S.GREY_TXT)
    box(bx, yt - 3.0, bw, bh, "ACORN-K block", clear=0.4)
    # outputs: the teacher's and the student's region maps (schematic masks)
    ts = 6.8
    xo = bx + bw + 1.2 + 3.9
    G.arrow(cv, [(bx + bw + 1.4, yt), (xo - 0.2, yt)])
    G.arrow(cv, [(bx + bw + 1.4, ys), (xo - 0.2, ys)])
    I.seg_tile(cv, xo, yt - ts / 2, ts, seed=21)
    I.seg_tile(cv, xo, ys - ts / 2, ts, seed=22)
    txt(cv, (bx + bw + 1.4 + xo) / 2, yt - 2.0, r"$q_%s$" % TOP)
    txt(cv, (bx + bw + 1.4 + xo) / 2, ys + 2.1, r"$q_c$")
    # the student is distilled towards the teacher (probabilities and volume) through the stop-gradient
    xl = xo + ts / 2
    ym_ = (yt + ys) / 2
    G.arrow(cv, [(xl, yt + ts / 2 + 0.2), (xl, ys - ts / 2 - 0.2)], kind="plain")
    G.stop_grad(cv, xl, ym_ - 0.6, size=0.75)
    I.volume_pair(cv, xl + 1.3, ym_ - 1.7, 3.2, 3.2)
    x_m = xl + 1.3 + 3.2 + 0.7
    txt(cv, x_m, ym_, "match", ha="left", size=FS_S)
    # labels: both outputs are trained against the reference labels
    lsz = 6.8
    lx = X + W - lsz
    ly = ym_ - lsz / 2
    assert x_m + tw("match", FS_S) < lx - 0.6, "'match' runs into the labels tile"
    I.seg_tile(cv, lx, ly, lsz, seed=21, outline=True)
    txt(cv, lx + lsz / 2, ly + lsz + 1.9, "labels")
    G.arrow(cv, [(lx - 0.2, ly + 0.9), (xo + ts + 0.3, yt + 1.0)], kind="plain", head_len=1.0, head_w=0.8)
    G.arrow(cv, [(lx - 0.2, ly + lsz - 0.9), (xo + ts + 0.3, ys - 1.0)], kind="plain", head_len=1.0, head_w=0.8)
    # mismatch augmentation (training only): a source other than t1c re-sliced into thick, tilted slices on another
    # grid; it acts on the inputs of both passes (dashed riser into the teacher's and the student's input arrows)
    my = ys + 8.2
    ms = 13.4
    gap_r = 10.4
    x_r_end = I.reslice(cv, X + 1.0, my, ms, S.T2_FAMILY, n_thin=12, n_thick=3, angle=16.0, gap=gap_r)
    txt(cv, X + 1.0 + ms + gap_r / 2, my + ms / 2 - 2.0, "re-sliced", size=FS_S)
    x_thc = x_r_end - ms / 2
    y_turn = my - 2.0
    assert y_turn > ys + 3.1 + 1.6, "the augmentation path runs into 'proper subset'"
    assert y_turn > yt - 3.0 + bh + 1.0, "the augmentation path touches the ACORN-K block"
    G.arrow(cv, [(x_thc, my - 0.6), (x_thc, y_turn), (x_r, y_turn), (x_r, yt + 0.45)], kind="train", head_len=1.0,
            head_w=0.8)
    marker(cv, x_r, ys, "o", TRAIN, ms=1.4, z=6)
    lines(cv, x_r_end + 2.0 + tw("augmentation") / 2, my + ms / 2, ["mismatch", "augmentation"])
    assert x_r_end + 2.0 + tw("augmentation") < X + W - 0.4
    assert my + ms < Y + H - 0.4, f"augmentation runs out of (c) ({my + ms - Y - H:.2f})"
    return dict(X=X, Y=Y)


# ----------------------------------------------------------------------------------------------------- panel (d)
def axis_m(cv, x0, y_top, y_base, x_end):
    G.arrow(cv, [(x0, y_base), (x0, y_top)], kind="plain")
    txt(cv, x0 - 0.9, y_top + 1.6, r"$m$", ha="right")
    G.line(cv, [(x0, y_base), (x_end, y_base)], color=S.EDGE, lw=0.5)


def panel_d(F):
    cv = F.cv
    X, Y, W, H = frame(F, M0, ROW2_Y, D_W, ROW2_H, "d", "Stored measurements of a pair")
    x0, ay0, ay1 = X + 3.0, Y + 1.6, Y + 35.0
    axis_m(cv, x0, ay0, ay1, X + W)
    xa, xb = X + 14.0, X + 30.5
    ms_ = 3.4
    sqg, gpg = 1.2, 0.2
    gwg = S.glyph_width(sqg, gpg)

    def ym(m):
        return ay1 - (m - 1.50) * 20.0
    assert ym(PTS["Bt"]) - 3.6 > ay0 - 0.5, "the ghost of m_T(B) runs above the axis"
    for xv, l1 in ((xa, "visit A"), (xb, "visit B")):
        G.line(cv, [(xv, ay1), (xv, ay1 + 0.9)], color=S.EDGE, lw=0.5)
        txt(cv, xv, ay1 + 2.5, l1)
    # everything stored for the complete visit: one measurement per subset (15 ticks: the full set and the 14 proper
    # subsets), m_T and m_c picked out
    others = (1.62, 1.68, 1.74, 1.80, 1.92, 1.98, 2.04, 2.10, 2.16, 2.22, 2.28, 2.34, 2.40)    # illustrative
    assert len(others) + 2 == 15
    for m_ in others:
        G.line(cv, [(xa - 4.2, ym(m_)), (xa - 1.7, ym(m_))], color="#9A9A9A", lw=0.6, z=2)
    for key in ("Ac", "At"):
        G.line(cv, [(xa - 4.2, ym(PTS[key])), (xa - 1.7, ym(PTS[key]))], color=S.INK, lw=0.8, z=2)
    marker(cv, xa, ym(PTS["At"]), "o", S.INK, ms=ms_)
    marker(cv, xa, ym(PTS["Ac"]), "o", S.INK, ms=ms_, filled=False)
    marker(cv, xb, ym(PTS["Bc"]), "o", S.INK, ms=ms_, filled=False)
    dashed_circle(cv, xb, ym(PTS["Bt"]), 1.1)
    G.arrow(cv, [(xa, ym(PTS["Ac"]) - 1.2), (xa, ym(PTS["At"]) + 1.2)], kind="data")
    G.line(cv, [(xb, ym(PTS["Bc"]) - 1.2), (xb, ym(PTS["Bt"]) + 1.3)], color=S.GHOST, lw=0.75, ls=(0, (1.2, 1.0)))
    G.poly(cv, [(xb, ym(PTS["Bt"]) + 1.15), (xb - 0.55, ym(PTS["Bt"]) + 2.5), (xb + 0.55, ym(PTS["Bt"]) + 2.5)],
           fc=S.GHOST, ec=S.GHOST, lw=0.3)
    yra = (ym(PTS["Ac"]) + ym(PTS["At"])) / 2
    yrb = (ym(PTS["Bc"]) + ym(PTS["Bt"])) / 2
    seg(cv, xa + 1.3, yra, [r"$R_A$", " observed"])
    seg(cv, xb + 1.3, yrb, [r"$R_B$", " missing"], color=S.GHOST)
    assert xb + 1.3 + seg_width([r"$R_B$", " missing"]) < X + W - 0.4, "R_B label does not fit"
    # source glyphs at the markers, 0.8 mm clear of their labels
    xgl = 2.0
    for xv, key, sub, lab in ((xa, "At", S.FULL, r"$m^{(A)}_%s$" % TOP), (xa, "Ac", C_SUB, r"$m^{(A)}_c$"),
                              (xb, "Bc", C_SUB, r"$m^{(B)}_c$")):
        S.subset_glyph(cv, xv + xgl, ym(PTS[key]), sub, sq=sqg, gap=gpg, style="source", absent="dashed")
        txt(cv, xv + xgl + gwg + 0.8, ym(PTS[key]), lab, ha="left")
    assert xb + xgl + gwg + 0.8 + tw(r"$m^{(B)}_c$") < X + W - 0.4, "m_c(B) label does not fit"
    txt(cv, xb + 1.7, ym(PTS["Bt"]), r"$m^{(B)}_%s$" % TOP, ha="left", color=S.GHOST)
    txt(cv, xb, ym(PTS["Bt"]) - 3.3, "not acquired", color=S.GHOST, size=FS_S)
    # what each visit stores, as chip rows beside its column: complete visit (upper left, above the 15 ticks of A),
    # reduced visit (under the one measurement of B)
    sqc, gpc = 1.3, 0.22
    gwc = S.glyph_width(sqc, gpc)

    def chip_row(xr_, yr_, sub, l1, l2):
        S.subset_glyph(cv, xr_, yr_, sub, sq=sqc, gap=gpc, style="source", absent="dashed")
        txt(cv, xr_, yr_ + 2.8, l1, ha="left", size=FS_S)
        txt(cv, xr_, yr_ + 5.7, l2, ha="left", size=FS_S, color=S.GREY_TXT)
        return xr_ + max(gwc, tw(l1, FS_S), tw(l2, FS_S)), yr_ + 5.7 + 1.4
    xA = X + 5.2
    xe_A, ye_A = chip_row(xA, ay0 + 1.4, S.FULL, "complete visit", "all 15 stored")
    assert xe_A + 0.8 < xb - tw("not acquired", FS_S) / 2, "the complete-visit row runs into 'not acquired'"
    assert ye_A + 0.8 < ym(PTS["At"]) - 1.6, "the complete-visit row runs into m_T(A)"
    y_B = ym(PTS["Bc"]) + 5.6
    xe_B, ye_B = chip_row(xb - 1.0, y_B, C_SUB, "reduced visit", "one stored")
    assert xe_B < X + W - 0.4 and ye_B < ay1 - 0.4, "the reduced-visit row does not fit under visit B"
    # Hasse diagram of the 15 subsets (coloured glyphs as in the key; c outlined, the line full -> c in red)
    ly = ay1 + 5.0
    lh = Y + H - ly
    yb = subbox(cv, X, ly, W, lh, "15 subsets, by inclusion", size=FS_S)
    sqh, gph = 1.15, 0.2
    rg = (ly + lh - 1.3 - (yb + 1.0)) / 3
    pos = I.subset_hasse(cv, X + W / 2, yb + 1.0, row_gap=rg, col_gap=7.4, sq=sqh, gap=gph, highlight=[C_SUB],
                         hl_color=ACORN)
    (x1, y1_), (x2, y2_) = pos[S.FULL], pos[C_SUB]
    assert max(y for _, y in pos.values()) + sqh / 2 + 0.6 < ly + lh, "the lattice does not fit its box"
    gwh = S.glyph_width(sqh, gph)
    assert min(x for x, _ in pos.values()) - gwh / 2 > X + 0.6 and max(x for x, _ in pos.values()) + gwh / 2 < X + W - 0.6
    G.line(cv, [(x1, y1_ + 0.6), (x2, y2_ - 0.6)], color=ACORN, lw=0.9, z=4)
    return dict(X=X, Y=Y)


# ----------------------------------------------------------------------------------------------------- panel (e)
def panel_e(F, beta):
    cv = F.cv
    X, Y, W, H = frame(F, E_X, ROW2_Y, E_W, ROW2_H, "e", "Label-free weight from complete visit pairs")
    m_aa, m_ab, m_bb = ILLUSTRATIVE_M
    bstar = 1 - m_ab / m_aa
    # 1. complete visit pairs without labels: at both visits every source and the subset c are measured, so both
    #    revisions are observed (a stack of cards: many pairs)
    cw_, ch_ = 13.6, 11.2
    col1 = max(tw("complete visit", FS_S), tw("pairs, unlabelled", FS_S))
    kx, ky = X + (col1 - cw_) / 2, Y + 2.4
    for d_ in (1.2, 0.6):
        G.rect(cv, kx + d_, ky - d_, cw_, ch_, fc=S.WHITE, ec=S.SUBBOX, lw=0.45, r=0.5, z=2)
    G.rect(cv, kx, ky, cw_, ch_, fc=S.WHITE, ec=S.EDGE, lw=0.5, r=0.5, z=2.2)
    gsq, ggp = 1.0, 0.18
    gwd = S.glyph_width(gsq, ggp)
    for j, vis in enumerate(("A", "B")):
        gx = kx + 1.0 + j * (cw_ - 2.0 - gwd)
        txt(cv, gx + gwd / 2, ky + 1.8, vis, size=FS_S)
        S.subset_glyph(cv, gx, ky + 4.0, S.FULL, sq=gsq, gap=ggp, style="source", zorder=3)
        S.subset_glyph(cv, gx, ky + 9.4, C_SUB, sq=gsq, gap=ggp, style="source", absent="dashed", zorder=3)
        G.arrow(cv, [(gx + gwd / 2, ky + 8.7), (gx + gwd / 2, ky + 4.8)], kind="plain", head_len=0.8, head_w=0.7,
                z=3)
    lines(cv, X + col1 / 2, ky + ch_ + 4.4, ["complete visit", "pairs, unlabelled"], size=FS_S, step=2.9)
    # 2. the scatter of the two revisions (schematic, 25 points) with the least-squares line through the origin: its
    #    slope M_AB / M_AA is 1 - beta*
    pw, ph = 19.6, 21.0
    px0 = X + col1 + 2.6
    py0 = Y + 1.0
    ra, rb = RA_PTS, RB_PTS
    lo_a, hi_a = min(ra.min(), 0) - 0.12, ra.max() + 0.12
    lo_b, hi_b = min(rb.min(), 0) - 0.12, rb.max() + 0.12

    def Pt(a_, b_):
        return px0 + (a_ - lo_a) / (hi_a - lo_a) * pw, py0 + ph - (b_ - lo_b) / (hi_b - lo_b) * ph
    G.arrow(cv, [(kx + cw_ + 0.4, ky + ch_ / 2), (px0 - 0.4, ky + ch_ / 2)])
    ox, oy = Pt(0, 0)
    G.arrow(cv, [(px0, oy), (px0 + pw + 1.0, oy)], kind="plain", head_len=1.0, head_w=0.8)
    G.arrow(cv, [(ox, py0 + ph), (ox, py0 - 0.8)], kind="plain", head_len=1.0, head_w=0.8)
    txt(cv, px0 + pw + 1.0, oy + 2.4, r"$R_A$", ha="right")
    txt(cv, ox - 0.8, py0 - 0.2, r"$R_B$", ha="right")
    for a_, b_ in zip(ra, rb):
        q = Pt(a_, b_)
        marker(cv, q[0], q[1], "o", "#6E6E6E", ms=1.7, mew=0.0, z=4)
    k = float(np.sum(ra * rb) / np.sum(ra * ra))
    # the drawn line is the least-squares fit through the origin, and its slope is the weight 1 - beta* of (e)/(f)
    assert abs(k - m_ab / m_aa) < 1e-12 and abs((1 - k) - B_ILL) < 1e-12
    a_lo, a_hi = lo_a + 0.05, hi_a - 0.02
    a_hi = min(a_hi, (hi_b - 0.02) / k)
    G.line(cv, [Pt(a_lo, k * a_lo), Pt(a_hi, k * a_hi)], color=ACORN, lw=0.9, z=5)
    xe_, ye_ = Pt(a_hi, k * a_hi)
    x_f2 = xe_ + 0.9
    assert x_f2 + tw(F2) < X + W - 0.4, f"F2 does not fit at the end of the line ({x_f2 + tw(F2) - X - W:.2f} mm)"
    y_f2 = ye_ + 0.4
    txt(cv, x_f2, y_f2, F2, ha="left", color=ACORN)
    txt(cv, x_f2 + tw(F2) / 2, y_f2 + 3.6, "slope of the line", color=ACORN, size=FS_S)
    # 3. the predicted switch cost of the weight (schematic curve of the same moments), under the weight
    pi_star = m_bb - m_ab ** 2 / m_aa
    lo, hi = max(0.0, 2 * bstar - 1), min(1.0, 2 * bstar)
    cx_, cy_, cwp, chp = X + 36.2, Y + 26.0, 24.4, 20.6
    P = G.parabola(cv, cx_, cy_, cwp, chp, beta_star=bstar, pi_star=pi_star, curvature=m_aa, shade=(lo, hi),
                   marks=[(0.0, NAVY, "s"), (1.0, ACQ, "o"), (bstar, ACORN, "D")], xlabel=None, ylabel=None,
                   shade_color=ACORN)
    assert abs((m_aa - 2 * m_ab + m_bb) - (pi_star + m_aa * (0.0 - bstar) ** 2)) < 1e-12
    assert abs(m_bb - (pi_star + m_aa * (1.0 - bstar) ** 2)) < 1e-12
    txt(cv, cx_ + cwp + 0.9, cy_ + chp, r"$\beta$", ha="left")
    txt(cv, cx_ - 0.8, cy_ + 0.6, r"$\Pi(\beta)$", ha="right")
    ybase = cy_ + chp
    for b, s_, c in ((0.0, "0", S.INK), (1.0, "1", S.INK), (bstar, r"$%s$" % BSTAR, ACORN)):
        G.line(cv, [(P(b, 0)[0], ybase), (P(b, 0)[0], ybase + 0.8)], color=S.EDGE, lw=0.5)
        txt(cv, P(b, 0)[0], ybase + 2.6, s_, color=c)
    x0p, y0p = P(0.0, m_aa - 2 * m_ab + m_bb)
    x1p, y1p = P(1.0, m_bb)
    xs_, ys_ = P(bstar, pi_star)
    txt(cv, x0p + 1.0, y0p - 3.4, "common-subset", ha="left", color=NAVY)
    txt(cv, x1p - 1.4, y1p - 0.2, "as-acquired", ha="right", color=ACQ)
    txt(cv, xs_ + 1.4, ys_ + 2.6, "ACORN", ha="left", color=ACORN)
    xi0, xi1 = P(lo, 0)[0], P(hi, 0)[0]
    yb_ = ybase + 5.4
    G.line(cv, [(xi0, yb_), (xi1, yb_)], color=ACORN, lw=0.6)
    for xv in (xi0, xi1):
        G.line(cv, [(xv, yb_ - 0.7), (xv, yb_ + 0.7)], color=ACORN, lw=0.6)
    lab_b = "at least as good as both"   # the wording of Figs. 1, 3 and 5
    x_lb = max((xi0 + xi1) / 2, X + 27.6 + tw(lab_b) / 2)
    txt(cv, x_lb, yb_ + 2.6, lab_b, color=ACORN)
    assert yb_ + 4.0 < Y + H
    # 4. the six weights used in the experiments (read from the per-setting table), bottom left
    tx0 = X + 0.4
    ty0 = Y + 25.2
    txt(cv, tx0, ty0, "Weights used", ha="left", weight="bold")
    grey(cv, tx0, ty0 + 3.6, "BraTS 2024 GLI", ha="left")
    cw, chh = 10.0, 6.2
    gx = tx0 + 7.2
    gy = ty0 + 10.2
    grey(cv, gx + cw, gy - 3.0, "complete visit", color=S.INK)
    for j, lab in enumerate(("first", "second")):
        txt(cv, gx + j * cw + cw / 2, gy + 0.1, lab)
    for i, r in enumerate(S.REGIONS):
        yy = gy + 2.0 + i * chh
        marker(cv, tx0 + 0.9, yy + chh / 2, S.REGION_MARKER[r], S.REGION_COL[r], ms=2.6)
        txt(cv, tx0 + 2.1, yy + chh / 2, r, ha="left")
        for j, d in enumerate(S.DIRS):
            b = beta[(r, d)]
            G.rect(cv, gx + j * cw, yy, cw, chh, fc=S.lighten(ACORN, 0.97 - 0.5 * b), ec=S.WHITE, lw=0.6, z=3)
            box(gx + j * cw, yy, cw, chh, f"weight cell {r} {d}", clear=0.4)
            txt(cv, gx + j * cw + cw / 2, yy + chh / 2 + 0.1, f"{b:.3f}", z=4)
    assert gx + 2 * cw < cx_ - tw(r"$\Pi(\beta)$") - 1.4, "the weights table runs into the curve"
    assert gy + 2.0 + 3 * chh < Y + H - 0.2, "the weights table does not fit"
    return dict(X=X, Y=Y, bstar=bstar)


# ----------------------------------------------------------------------------------------------------- panel (f)
def panel_f(F, bstar):
    cv = F.cv
    X, Y, W, H = frame(F, F_X, ROW2_Y, F_W, ROW2_H, "f", "Change estimate of a switched pair")
    txt(cv, X, Y + 1.8, "any fusion system", ha="left")
    # the six systems: a small encoder-decoder glyph above each name (ACORN-K in the module colours of (a))
    cw = W / 3
    for i, s in enumerate(S.MULTI):
        r_, c_ = divmod(i, 3)
        xc = X + (c_ + 0.5) * cw
        yg = Y + 5.4 + r_ * 6.9
        isk = s == "acorn_k"
        I.backbone_glyph(cv, xc, yg, w=7.4, h=3.0, acorn=isk)
        nm = S.SYSTEM_NAME[s]
        assert tw(nm, FS_S, fontweight="bold" if isk else "normal") < cw - 0.8, f"name {nm} wider than its column"
        txt(cv, xc, yg + 3.3, nm, weight="bold" if isk else "normal", size=FS_S)
    # the switched pair on the measurement axis (illustrative values; complete visit first, s_B = +1)
    x0, ay0, ay1 = X + 2.6, Y + 18.4, Y + 44.0
    axis_m(cv, x0, ay0, ay1, X + W)
    xa, xb = X + 12.6, X + 27.0
    r_a = PTS["At"] - PTS["Ac"]
    imp = (1 - bstar) * r_a
    lev = {"Ac": PTS["Ac"], "At": PTS["At"], "Bc": PTS["Bc"], "Bi": PTS["Bc"] + imp}
    sc = 21.0                                   # mm per unit of m (also the scale of the change bars)

    def ym(m):
        return ay1 - (m - 1.68) * sc
    assert ym(lev["Bi"]) - 1.5 > ay0 + 1.0, "the imputed point runs above the axis"
    assert ym(lev["Ac"]) + 3.0 < ay1, "m_c(A) runs into the visit axis"
    for xv, l1, sub in ((xa, "visit A", S.FULL), (xb, "visit B", C_SUB)):
        G.line(cv, [(xv, ay1), (xv, ay1 + 0.9)], color=S.EDGE, lw=0.5)
        txt(cv, xv, ay1 + 2.5, l1)
        gw_ = S.glyph_width(1.0, 0.18)
        S.subset_glyph(cv, xv - gw_ / 2, ay1 + 5.4, sub, sq=1.0, gap=0.18, style="source", absent="dashed")
    # the three change estimates: ACORN (dark red, to the imputed point), common-subset (navy, between the two open
    # markers) and as-acquired (grey, from m_T(A) to m_c(B)); the two thin lines run into m_c(B) and carry their
    # estimator markers at their midpoints
    pA_t, pA_c, pB_c, pB_i = (xa, ym(lev["At"])), (xa, ym(lev["Ac"])), (xb, ym(lev["Bc"])), (xb, ym(lev["Bi"]))
    ch = {"common_subset": (lev["Bc"] - lev["Ac"]), "as_acquired": (lev["Bc"] - lev["At"]),
          "acorn": (lev["Bi"] - lev["At"])}
    # ACORN's change is the combination (1 - beta) common-subset + beta as-acquired (eq. v6-acorn)
    assert abs(ch["acorn"] - ((1 - bstar) * ch["common_subset"] + bstar * ch["as_acquired"])) < 1e-12
    r_mk = 0.62                                  # radius (mm) of the 3.0 pt markers

    def thin(p0, p1, k):
        d = np.subtract(p1, p0)
        L = float(np.hypot(*d))
        st, e = np.add(p0, d * r_mk / L), np.add(p0, d * (L - r_mk) / L)
        G.line(cv, [tuple(st), tuple(e)], color=S.EST_COL[k], lw=0.7, z=3)
        mid = np.add(p0, d * 0.5)
        marker(cv, mid[0], mid[1], S.EST_MARKER[k], S.EST_COL[k], ms=2.6, z=5)
    thin(pA_c, pB_c, "common_subset")
    thin(pA_t, pB_c, "as_acquired")
    d = np.subtract(pB_i, pA_t)
    L = float(np.hypot(*d))
    G.arrow(cv, [tuple(np.add(pA_t, d * 1.3 / L)), tuple(np.add(pA_t, d * (L - 1.5) / L))], color=ACORN, lw=1.1,
            head_len=1.4, head_w=1.1, z=4)
    # the stored measurements and the observed revision at A
    marker(cv, *pA_t, "o", S.INK, ms=3.0)
    marker(cv, *pA_c, "o", S.INK, ms=3.0, filled=False)
    marker(cv, *pB_c, "o", S.INK, ms=3.0, filled=False)
    G.arrow(cv, [(xa, pA_c[1] - 1.1), (xa, pA_t[1] + 1.1)], kind="data")
    txt(cv, xa - 1.4, pA_t[1], r"$m^{(A)}_%s$" % TOP, ha="right")
    txt(cv, xa - 1.4, pA_c[1], r"$m^{(A)}_c$", ha="right")
    txt(cv, xa - 1.2, (pA_t[1] + pA_c[1]) / 2, r"$R_A$", ha="right")
    assert xa - 1.4 - tw(r"$m^{(A)}_%s$" % TOP) > x0 + 0.4, "labels of visit A run into the axis"
    # the imputed revision lifts m_c(B) to ACORN's diamond
    G.arrow(cv, [(xb, pB_c[1] - 1.1), (xb, pB_i[1] + 1.2)], color=ACORN, lw=0.75, head_len=1.1, head_w=0.9)
    G.line(cv, [(xb, pB_c[1] - 1.1), (xb, pB_i[1] + 2.2)], color=S.WHITE, lw=0.9, z=4.05)
    G.line(cv, [(xb, pB_c[1] - 1.1), (xb, pB_i[1] + 2.2)], color=ACORN, lw=0.75, ls=(0, (1.6, 1.0)), z=4.1)
    marker(cv, *pB_i, S.EST_MARKER["acorn"], ACORN, ms=3.0, z=6)
    txt(cv, xb + 1.6, pB_c[1], r"$m^{(B)}_c$", ha="left")
    y_f3 = (pB_c[1] + pB_i[1]) / 2 - 0.8
    txt(cv, xb + 1.4, y_f3, F3, ha="left", color=ACORN)
    assert xb + 1.4 + tw(F3) < X + W - 0.4, "F3 does not fit right of visit B"
    assert pB_c[1] - y_f3 > 3.4, "F3 and the label of m_c(B) touch"
    # the three changes side by side as bars from one baseline (same scale as the axis: each bar is the signed
    # height of its change line), each ending in its estimator marker
    order = ("as_acquired", "common_subset", "acorn")
    up = max(0.0, max(ch.values())) * sc
    dn = max(0.0, -min(ch.values())) * sc
    y0b = ay1 - 1.2 - dn
    bw_, bgap = 2.0, 1.6
    xbars = X + W - 1.2 - 3 * bw_ - 2 * bgap
    x_lab_end = xb + 1.6 + tw(r"$m^{(B)}_c$")
    assert y0b - up - 1.0 > pB_c[1] + 2.0 or xbars > x_lab_end + 0.8, "change bars run into m_c(B)"
    assert y0b - up - 1.0 > y_f3 + 1.8, "change bars run into F3"
    G.line(cv, [(xbars - 1.0, y0b), (X + W - 0.2, y0b)], color=S.EDGE, lw=0.5, z=3)
    for i, k in enumerate(order):
        xbl = xbars + i * (bw_ + bgap)
        hgt = ch[k] * sc
        top = y0b - hgt
        G.rect(cv, xbl, min(y0b, top), bw_, abs(hgt), fc=S.lighten(S.EST_COL[k], 0.55), ec=S.EST_COL[k], lw=0.5,
               z=3.5)
        marker(cv, xbl + bw_ / 2, top, S.EST_MARKER[k], S.EST_COL[k], ms=2.6, z=5)
    txt(cv, xbars - 1.4, y0b, "change", ha="right", size=FS_S, color=S.GREY_TXT)
    assert xbars - 1.4 - tw("change", FS_S) > xb + 0.8, "'change' runs into the visit-B column"
    # the change estimate
    fy = Y + H - 6.6
    G.rect(cv, X, fy, W, 6.4, fc=S.lighten(ACORN, 0.86), ec=ACORN, lw=0.5, r=0.4, z=3)
    box(X, fy, W, 6.4, "estimate box", clear=0.6)
    txt(cv, X + W / 2, fy + 3.2, F4, z=4)
    assert ay1 + 5.4 + 1.2 < fy - 0.6, "visit glyphs run into the estimate box"
    return dict(X=X, Y=Y)


# ----------------------------------------------------------------------------------------------------- legend
KEY_XH = 0.45 * 25.4 / 72 / 2      # half the x-height of Times (0.45 em) in mm per pt


def legend_rows(F, x, y, rows, max_w, gap=2.1, group_gap=3.4, size=FS_S):
    """Legend in fixed rows (one group never wraps). Item kinds 'head', 'patch' (fc, ec), 'marker', 'arrow', 'sg',
    'glyph', 'ring', 'token' and 'sep' (a group without a heading). Asserts that every row fits the width."""
    cv = F.cv
    for r_, items in enumerate(rows):
        cx, cy = x, y + r_ * LEG_ROW
        for it in items:
            k = it["kind"]
            lab = it.get("label", "")
            st = "italic" if k == "head" else "normal"
            if k in ("head", "sep") and cx > x:
                cx += group_gap - gap
            if k == "sep":
                continue
            wl = tw(lab, size, style=st) if lab else 0.0
            sw = {"head": 0.0, "patch": 3.2, "marker": 2.4, "arrow": 4.6, "sg": 2.6, "ring": 2.4, "token": 2.4,
                  "glyph": S.glyph_width(1.3, 0.22)}[k]
            need = sw + (0.9 if sw else 0.0) + wl
            if k == "patch":
                G.rect(cv, cx, cy - 1.1, sw, 2.2, fc=it["fc"], ec=it.get("ec", S.EDGE), lw=S.LW)
            elif k == "marker":
                marker(cv, cx + sw / 2, cy, it["marker"], it["color"], ms=3.2, filled=it.get("filled", True))
            elif k == "ring":
                dashed_circle(cv, cx + sw / 2, cy, 0.95)
            elif k == "token":
                I.token_tile(cv, cx + 0.1, cy - 1.1, 2.2, S.SOURCE_EDGE[WITHHELD], z=4)
            elif k == "arrow":
                G.arrow(cv, [(cx, cy), (cx + sw, cy)], kind=it.get("akind", "data"))
            elif k == "sg":
                G.stop_grad(cv, cx + sw / 2, cy, size=0.9)
            elif k == "glyph":
                S.subset_glyph(cv, cx, cy, it["subset"], sq=1.3, gap=0.22, style="source", absent="dashed")
            if lab:
                # one shared baseline per row: the swatches are centred on the x-height (0.45 em above the baseline)
                G.label(cv, cx + sw + (0.9 if sw else 0.0), cy + KEY_XH * size, lab, size=size, ha="left",
                        va="baseline", style=st)
            cx += need + gap
        assert cx - gap <= x + max_w, f"legend row {r_ + 1} is {cx - gap - x:.1f} mm wide, more than {max_w:.1f} mm"
        print(f"legend row {r_ + 1}: {cx - gap - x:.1f} of {max_w:.1f} mm")


def legend_row(F):
    row1 = [{"kind": "head", "label": "Sources:"}]
    for s in SRC:      # the colours of the subset glyphs
        row1.append({"kind": "patch", "fc": S.SOURCE_STRONG[s], "ec": S.EDGE, "label": s})
    row1 += [{"kind": "head", "label": "Modules:"},
             {"kind": "patch", "fc": G.faces(GREEN)["front"], "ec": GREEN, "label": "sampling, fusion"},
             {"kind": "patch", "fc": G.faces(OCHRE)["front"], "ec": OCHRE, "label": "slice state space"},
             {"kind": "patch", "fc": G.faces(GREYM)["front"], "ec": GREYM, "label": "backbone"},
             {"kind": "sep"},
             {"kind": "glyph", "subset": C_SUB, "label": "present / withheld"}]
    row2 = [{"kind": "head", "label": "Flow:"},
            {"kind": "arrow", "akind": "data", "label": "data"},
            {"kind": "arrow", "akind": "train", "label": "training only"},
            {"kind": "sg", "label": "stop-gradient"},
            {"kind": "sep"},
            {"kind": "token", "label": "learned token"},
            {"kind": "ring", "label": "not acquired"},
            {"kind": "head", "label": "Estimates:"},
            {"kind": "marker", "marker": S.EST_MARKER["as_acquired"], "color": ACQ, "label": "as-acquired"},
            {"kind": "marker", "marker": S.EST_MARKER["common_subset"], "color": NAVY, "label": "common-subset"},
            {"kind": "marker", "marker": S.EST_MARKER["acorn"], "color": ACORN, "label": "ACORN"}]
    legend_rows(F, M0 + 1.0, LEG_Y, [row1, row2], max_w=S.W_FULL - 2 * M0 - 2.0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--brats", required=True, help="folder of the BraTS analysis outputs (cells_coreg_cube.csv, results_rule_C_test.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keys", default=os.path.join(S.ROOT, "paper", "if_v6", "generated", "results_v6.tex"),
                    help="generated key file to cross-check the printed weights (skipped when absent)")
    ap.add_argument("--allow-dry-run", action="store_true")
    ap.add_argument("--no-strict", action="store_true", help="development: write despite layout problems (outside "
                                                               "the repository only)")
    a = ap.parse_args(argv)
    if a.no_strict and os.path.abspath(a.out).startswith(S.ROOT + os.sep):
        raise SystemExit("--no-strict writes only outside the repository")
    S.setup()
    beta, dry = read_weights(a.brats, a.allow_dry_run, a.keys)
    S.refuse_repo_out(a.out, dry)
    assert LEG_Y + LEG_ROW + 2.4 <= H_MM, "the key strip runs off the canvas"
    F = S.V6Figure(height_mm=H_MM)
    panel_a(F)
    panel_b(F)
    panel_c(F)
    panel_d(F)
    e = panel_e(F, beta)
    assert abs(e["bstar"] - B_ILL) < 1e-12, "the illustrative weights of (e) and (f) differ"
    panel_f(F, e["bstar"])
    legend_row(F)
    if dry:
        S.stamp_dry_run(F, axes=[F.cv])
    probs = check_boxes(F)
    probs += check_min_size(F)
    probs += report_census(census(F))
    if probs and not a.no_strict:
        raise SystemExit(f"{len(probs)} problem(s) of the figure's own checks (see BOX / SIZE / CENSUS lines)")
    F.save(a.out, NAME + ("_placeholder" if (S.PLACEHOLDERS or F.placeholders) else ""), strict=not a.no_strict,
           allow_overlap=sorted(set(SEG_PAIRS)))


if __name__ == "__main__":
    main()
