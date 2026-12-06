"""Icons of Fig. 2 (framework): flat glyphs used in place of formula text. Same conventions as v6glyphs (mm, origin
top-left, y down; outlines 0.5 pt, lattice lines 0.3 pt, flow arrows 0.75 pt; flat fills, no gradients or shadows;
colours from v6style). Every icon is a schematic of a property of the ACORN-K architecture; none draws a measured
value.

Contents
  shapes      blob_pts (a closed wobbly outline), sum_node (Sigma), plus_node
  masks       seg_tile (nested WT / TC / ET fills, schematic), coarse_mask (a label map on a coarse grid),
              occupancy_column (the fraction of each slice that a region fills along z), occupancy_icon (side view
              with a probe and the per-slice profile of that fraction), contour_samples (several sampled outlines of
              one region)
  features    feature_tile (a feature map in a source hue), weight_map (a per-voxel weight map, grey levels),
              token_tile (a learned token: hatched), gate (a gate: sigmoid in a circle), stored_features (four feature
              slabs, one per source)
  slices      linked_slices (slices joined by a recurrence in both directions: the slice state-space stage),
              lattice_tile (an image or label tile with the reference lattice drawn over it, solid or dashed),
              slab_side_view (slices of a source seen from the side, one highlighted)
  misc        volume_pair (two equal bars: the same volume), reslice (a stack re-sliced into thick tilted slices),
              subset_hasse (the 15 subsets by inclusion, in the coloured glyph of the key), backbone_glyph (a fusion
              system as a small encoder-decoder; ACORN-K with its fusion and slice state-space stages)
"""
from __future__ import annotations

import math

import numpy as np
from matplotlib.lines import Line2D

import v6style as S
import v6glyphs as G

LW = S.LW
THIN = S.LW_THIN
BG = "#E9E9E9"             # background of the schematic mask tiles
DARK = "#3C3C3C"           # dark end of the grey weight maps (the 'dark' fill of the subset glyphs)


# ---------------------------------------------------------------------------------------------------- shapes
def blob_pts(cx, cy, rx, ry=None, seed=0, wob=0.10, n=90):
    """Points of a closed, smooth, wobbly outline around (cx, cy) with radii rx, ry (deterministic per seed)."""
    ry = rx if ry is None else ry
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 2 * np.pi, 3)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    f = 1 + wob * (0.55 * np.sin(2 * t + a[0]) + 0.30 * np.sin(3 * t + a[1]) + 0.15 * np.sin(5 * t + a[2]))
    return np.c_[cx + rx * f * np.cos(t), cy + ry * f * np.sin(t)]


def _inside(pts, x, y):
    """Point-in-polygon (even-odd) for arrays x, y."""
    from matplotlib.path import Path
    P = Path(pts)
    xy = np.c_[np.ravel(x), np.ravel(y)]
    return P.contains_points(xy).reshape(np.shape(x))


def sum_node(ax, cx, cy, r=1.35, size=8.0, color=S.INK, z=5):
    """Summation node: a circle with a capital sigma (8 pt; the library's op() sets it at 7 pt)."""
    G.ellipse(ax, cx, cy, r, r, fc=S.WHITE, ec=color, lw=0.6, z=z)
    G.label(ax, cx, cy + 0.05, r"$\Sigma$", size=size, color=color, z=z + 0.1)


def plus_node(ax, cx, cy, r=1.2, color=S.INK, z=5):
    G.op(ax, cx, cy, "+", r=r, color=color, z=z)


def times_node(ax, cx, cy, r=0.85, color=S.INK, z=5):
    G.op(ax, cx, cy, "x", r=r, color=color, lw=0.5, z=z)


# ---------------------------------------------------------------------------------------------------- masks
def _regions(cx, cy, r, seed):
    """Outlines of the nested regions of a schematic lesion: whole tumour, tumour core (drawn as the enhancing rim,
    ET) and the non-enhancing centre (TC not ET), as in the label maps (ET over TC over WT)."""
    wt = blob_pts(cx, cy, r, r * 0.92, seed=seed, wob=0.16)
    et = blob_pts(cx + 0.06 * r, cy - 0.04 * r, 0.56 * r, 0.52 * r, seed=seed + 1, wob=0.12)
    core = blob_pts(cx + 0.08 * r, cy - 0.05 * r, 0.27 * r, 0.25 * r, seed=seed + 2, wob=0.10)
    return wt, et, core


def seg_tile(ax, x, y, s, seed=0, r_frac=0.36, bg=BG, frame=S.EDGE, outline=True, z=3):
    """A square tile (top-left x, y; side s) holding a schematic segmentation: opaque WT, ET and TC fills in
    S.SEG_FILL with thin white outlines, the encoding of the output tile of panel (a)."""
    G.rect(ax, x, y, s, s, fc=bg, ec=None, z=z)
    wt, et, core = _regions(x + s / 2, y + s / 2, r_frac * s, seed)
    for pts, reg in ((wt, "WT"), (et, "ET"), (core, "TC")):
        G.poly(ax, pts, fc=S.SEG_FILL[reg], ec=S.SEG_EDGE if outline else None, lw=S.SEG_EDGE_LW, z=z + 0.1)
    if frame:
        G.rect(ax, x, y, s, s, fc="none", ec=frame, lw=LW, z=z + 0.3)


def coarse_mask(ax, x, y, s, n, seed=0, r_frac=0.36, bg=BG, z=3):
    """The same schematic segmentation on an n x n grid (labels max-pooled in-plane, as for the deep-supervision
    heads): every cell takes the highest label whose region covers part of it."""
    G.rect(ax, x, y, s, s, fc=bg, ec=None, z=z)
    wt, et, core = _regions(x + s / 2, y + s / 2, r_frac * s, seed)
    c = s / n
    sub = (np.arange(4) + 0.5) / 4
    for i in range(n):
        for j in range(n):
            xs = x + (j + sub[None, :]) * c + 0 * sub[:, None]
            ys = y + (i + sub[:, None]) * c + 0 * sub[None, :]
            lab = None
            for pts, reg in ((core, "TC"), (et, "ET"), (wt, "WT")):
                if _inside(pts, xs, ys).mean() >= (0.5 if reg == "TC" else 1e-9):
                    lab = reg
                    break
            if lab:
                G.rect(ax, x + j * c, y + i * c, c, c, fc=S.SEG_FILL[lab], ec=None, z=z + 0.1)
    for k in range(1, n):
        G.line(ax, [(x + k * c, y), (x + k * c, y + s)], color=S.WHITE, lw=0.25, z=z + 0.2)
        G.line(ax, [(x, y + k * c), (x + s, y + k * c)], color=S.WHITE, lw=0.25, z=z + 0.2)
    G.rect(ax, x, y, s, s, fc="none", ec=S.EDGE, lw=LW, z=z + 0.3)


def occupancy_column(ax, x, y, w, h, n=5, extent=(0.55, 3.7), color=None, z=3):
    """Occupancy (Appendix B: the fraction of each voxel that the region fills along z): a column of n slices
    stacked along z, each filled by the part of it that the region (from extent[0] to extent[1], in slices) covers;
    the end slices are partly filled."""
    color = color or S.SEG_FILL["WT"]
    c = h / n
    lo, hi = extent
    for k in range(n):
        y0 = y + k * c
        G.rect(ax, x, y0, w, c, fc=BG, ec=None, z=z)
        a, b = max(lo, k), min(hi, k + 1)
        if b > a:
            G.rect(ax, x, y + a * c, w, (b - a) * c, fc=color, ec=None, z=z + 0.1)
    for k in range(1, n):
        G.line(ax, [(x, y + k * c), (x + w, y + k * c)], color=S.EDGE, lw=THIN, z=z + 0.2)
    G.rect(ax, x, y, w, h, fc="none", ec=S.EDGE, lw=LW, z=z + 0.3)


def occupancy_fractions(n=5, extent=(0.55, 3.7)):
    """Fraction of each of n slices that a region spanning extent (in slices) fills along z."""
    lo, hi = extent
    return [max(0.0, min(hi, k + 1) - max(lo, k)) for k in range(n)]


def occupancy_icon(ax, x, y, w, h, n=5, extent=(1.45, 4.6), z=3):
    """Occupancy in the box (x, y, w, h) (Appendix B: 'the fraction of each voxel that the region fills along z').
    Left, the region seen from the side across n thick slices (z downwards), with a dark probe line at one in-plane
    position; right, a per-slice profile: one horizontal bar per slice, its length the fraction of that slice's
    thickness the region fills along the probe (0 for an empty slice, partial at the two end slices), left-aligned in
    a thin frame; dotted leaders tie each slice band to its bar. Returns the fractions drawn."""
    c = h / n
    lo, hi = extent
    xl, wl = x, w * 0.44
    xr, wr = x + w * 0.60, w * 0.40
    G.rect(ax, xl, y, wl, h, fc=BG, ec=None, z=z)
    xp = xl + wl / 2
    # the probe passes through the centre of the region, so its chord is the region's full z extent [lo, hi]
    G.ellipse(ax, xp, y + (lo + hi) / 2 * c, wl * 0.40, (hi - lo) / 2 * c, fc=S.SEG_FILL["WT"],
              ec=S.SEG_EDGE, lw=S.SEG_EDGE_LW, z=z + 0.1)
    for k in range(1, n):
        G.line(ax, [(xl, y + k * c), (xl + wl, y + k * c)], color=S.EDGE, lw=THIN, z=z + 0.2)
    G.line(ax, [(xp, y + 0.15), (xp, y + h - 0.15)], color=S.INK, lw=0.5, z=z + 0.25)
    G.rect(ax, xl, y, wl, h, fc="none", ec=S.EDGE, lw=LW, z=z + 0.3)
    fr = occupancy_fractions(n, extent)
    assert min(fr) == 0.0 and max(fr) == 1.0 and any(0 < f < 1 for f in fr), fr
    G.rect(ax, xr, y, wr, h, fc=S.WHITE, ec=None, z=z)
    for k, f in enumerate(fr):
        yc = y + (k + 0.5) * c
        G.line(ax, [(xl + wl + 0.15, yc), (xr - 0.15, yc)], color="#9A9A9A", lw=0.3, ls=(0, (0.7, 0.6)), z=z + 0.2)
        if f > 0:
            G.rect(ax, xr + 0.15, yc - 0.32 * c, f * (wr - 0.3), 0.64 * c, fc=S.SEG_FILL["WT"], ec=None, z=z + 0.1)
    for k in range(1, n):
        G.line(ax, [(xr, y + k * c), (xr + wr, y + k * c)], color="#D0D0D0", lw=THIN, z=z + 0.05)
    G.rect(ax, xr, y, wr, h, fc="none", ec=S.EDGE, lw=THIN, z=z + 0.3)
    return fr


def contour_samples(ax, x, y, s, n=4, seed=3, bg=BG, z=3):
    """Several sampled outlines of one region (the stochastic segmentation head draws samples of the logits)."""
    G.rect(ax, x, y, s, s, fc=bg, ec=None, z=z)
    shades = [S.mix(S.SEG_FILL["WT"], S.INK, t) for t in (0.0, 0.25, 0.45, 0.65)]
    for k in range(n):
        pts = blob_pts(x + s / 2 + 0.05 * s * math.cos(1.7 * k), y + s / 2 + 0.05 * s * math.sin(1.7 * k),
                       0.31 * s, 0.28 * s, seed=seed + 7 * k, wob=0.20)
        G.poly(ax, pts, fc="none", ec=shades[k % len(shades)], lw=0.55, z=z + 0.1 + 0.01 * k)
    G.rect(ax, x, y, s, s, fc="none", ec=S.EDGE, lw=LW, z=z + 0.3)


# ---------------------------------------------------------------------------------------------------- features
def feature_tile(ax, x, y, s, color, n=3, seed=0, ec=None, z=3):
    """A feature map in a source hue: n x n cells of tints of the colour."""
    rng = np.random.default_rng(seed)
    v = rng.uniform(0.2, 0.85, size=(n, n))
    c = s / n
    for i in range(n):
        for j in range(n):
            G.rect(ax, x + j * c, y + i * c, c, c, fc=S.mix(S.WHITE, color, v[i, j]), ec=None, z=z)
    for k in range(1, n):
        G.line(ax, [(x + k * c, y), (x + k * c, y + s)], color=S.WHITE, lw=0.25, z=z + 0.1)
        G.line(ax, [(x, y + k * c), (x + s, y + k * c)], color=S.WHITE, lw=0.25, z=z + 0.1)
    G.rect(ax, x, y, s, s, fc="none", ec=ec or S.SOURCE_EDGE.get(color, S.EDGE), lw=LW, z=z + 0.2)


def weight_map(ax, x, y, s, vals, color=DARK, z=3):
    """A per-voxel weight map: cells from white (weight 0) to `color` (weight 1)."""
    vals = np.asarray(vals, float)
    n = vals.shape[0]
    c = s / n
    for i in range(n):
        for j in range(vals.shape[1]):
            G.rect(ax, x + j * c, y + i * c, c, c, fc=S.mix(S.WHITE, color, float(vals[i, j])), ec=None, z=z)
    G.rect(ax, x, y, s, s, fc="none", ec=S.EDGE, lw=LW, z=z + 0.2)


def softmax_maps(n_sources, n=4, seed=11):
    """Weight maps that sum to one in every cell over the present sources (a softmax per voxel): n x n cells."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(0.0, 1.1, size=(n_sources, n, n))
    e = np.exp(logits)
    w = e / e.sum(axis=0, keepdims=True)
    assert np.allclose(w.sum(axis=0), 1.0)
    return w


def token_tile(ax, x, y, s, color, z=4):
    """A learned token (absent-source embedding): a small hatched tile in the source's family colour."""
    G.rect(ax, x, y, s, s, fc=S.WHITE, ec=color, lw=LW, z=z, hatch="//////")
    # matplotlib draws the hatch in the edge colour; a second outline keeps the edge at 0.5 pt
    G.rect(ax, x, y, s, s, fc="none", ec=color, lw=LW, z=z + 0.1)


def dashed_slot(ax, x, y, w, h, z=4):
    G.rect(ax, x, y, w, h, fc=S.WHITE, ec=S.GHOST, lw=0.5, ls=(0, (1.4, 1.0)), r=0.3, z=z)


def gate(ax, cx, cy, r=1.35, color=S.INK, z=5):
    """A gate: a circle holding a small sigmoid curve (the gated residual sig(g) * v)."""
    G.ellipse(ax, cx, cy, r, r, fc=S.WHITE, ec=color, lw=0.6, z=z)
    t = np.linspace(-1, 1, 30)
    yy = 1 / (1 + np.exp(-5.0 * t))
    G.line(ax, list(zip(cx + 0.68 * r * t, cy + 0.55 * r - 1.1 * r * yy)), color=color, lw=0.55, z=z + 0.1)


def stored_features(ax, x, y, w=4.4, h=2.6, d=1.0, step=2.0, z=3):
    """Encoder features stored once per visit: four slabs, one per source (t1n, t1c, t2w, t2f), stacked."""
    for i, s in enumerate(S.SOURCES):
        G.cuboid(ax, x, y + i * step, w, h, d, d * 0.75, S.SOURCE_STRONG[s], lw=0.4, z=z + 0.01 * i)
    return x + w + d, y - d * 0.75, y + 3 * step + h          # right edge (with depth), top, bottom


# ---------------------------------------------------------------------------------------------------- slices
def linked_slices(ax, x, y, w, h, n=5, color=S.MODULE_COL["sas"], z=4):
    """The slice state-space stage: n slices along z joined by a recurrence that runs both ways (a forward and a
    backward scan, one sequence per in-plane position)."""
    t = 0.8                                    # slice thickness (mm)
    gap = (h - n * t) / (n - 1)
    xs0, xs1 = x + 0.25 * w, x + 0.75 * w
    for k in range(n):
        y0 = y + k * (t + gap)
        G.rect(ax, x, y0, w, t, fc=S.lighten(color, 0.55), ec=color, lw=0.4, z=z)
        if k < n - 1:
            ya, yb = y0 + t + 0.08, y0 + t + gap - 0.08
            G.arrow(ax, [(xs0, ya), (xs0, yb)], kind="plain", color=S.EDGE, lw=0.45, head_len=0.55, head_w=0.6,
                    z=z + 0.1)
            G.arrow(ax, [(xs1, yb), (xs1, ya)], kind="plain", color=S.EDGE, lw=0.45, head_len=0.55, head_w=0.6,
                    z=z + 0.1)


def lattice_tile(ax, x, y, s, n=6, img=None, mask=None, name=None, ghost=False, z=3):
    """A tile on the reference lattice: an image (img), a label map drawn as opaque fills (mask) or both, with the
    n x n lattice drawn over it. ghost=True: the image is absent (dashed outline, dashed lattice) and the mask, if
    given, stays."""
    if ghost:
        G.rect(ax, x, y, s, s, fc=S.WHITE, ec=None, z=z)
    elif img is not None:
        G.image_tile(ax, x, y, s, s, img, frame=None, z=z, name=name)
    else:
        G.rect(ax, x, y, s, s, fc="#2B2B2B", ec=None, z=z)
    if mask is not None:
        base = np.zeros(np.shape(mask)) + (1.0 if ghost else 0.17)
        G.image_tile(ax, x, y, s, s, base, mask=mask, overlay="solid", frame=None, z=z + 0.05, name=name)
    col = S.GHOST if ghost else "#BDBDBD"
    ls = (0, (1.0, 0.8)) if ghost else "-"
    for k in range(1, n):
        G.line(ax, [(x + k * s / n, y), (x + k * s / n, y + s)], color=col, lw=THIN, ls=ls, z=z + 0.3)
        G.line(ax, [(x, y + k * s / n), (x + s, y + k * s / n)], color=col, lw=THIN, ls=ls, z=z + 0.3)
    G.rect(ax, x, y, s, s, fc="none", ec=S.GHOST if ghost else S.EDGE, lw=LW, ls=(0, (1.6, 1.0)) if ghost else "-",
           z=z + 0.4)


def slab_side_view(ax, x, y, w, h, n, color, z_point, hl_color=None, z=3):
    """Slices of a source seen from the side (z downwards in the drawing): n slabs of equal thickness in the box
    (x, y, w, h); the slab nearest to z_point (a fraction of h from the top) is highlighted and the point is drawn
    with a short arrow to the centre of that slab. Returns (index of the nearest slab, its centre y, point y)."""
    c = h / n
    yp = y + z_point * h
    centres = [y + (k + 0.5) * c for k in range(n)]
    k0 = int(np.argmin([abs(yc - yp) for yc in centres]))
    for k in range(n):
        fc = S.lighten(color, 0.45) if k == k0 else S.lighten(color, 0.86)
        G.rect(ax, x, y + k * c, w, c, fc=fc, ec=color, lw=0.4, z=z)
    G.line(ax, [(x, centres[k0]), (x + w, centres[k0])], color=color, lw=0.5, ls=(0, (1.6, 1.0)), z=z + 0.1)
    return k0, centres[k0], yp


# ---------------------------------------------------------------------------------------------------- misc
def volume_pair(ax, x, y, w, h, colors=(S.EDGE, "#9A9A9A"), z=4):
    """Two bars of equal height joined by '=': the student's volume matches the teacher's (box x, y, w, h)."""
    bw = w * 0.28
    G.rect(ax, x, y, bw, h, fc=colors[0], ec=None, z=z)
    G.rect(ax, x + w - bw, y, bw, h, fc=colors[1], ec=None, z=z)
    xm = x + w / 2
    for dy in (-0.32, 0.32):
        G.line(ax, [(xm - 0.55, y + h / 2 + dy), (xm + 0.55, y + h / 2 + dy)], color=S.INK, lw=0.5, z=z)
    G.line(ax, [(x - 0.3, y + h), (x + w + 0.3, y + h)], color=S.EDGE, lw=0.4, z=z)


def reslice(ax, x, y, s, color, n_thin=10, n_thick=3, angle=14.0, gap=4.6, z=3):
    """Mismatch augmentation: a source stack of thin slices (left) re-sliced into thick, tilted slices on another
    grid (right, drawn over the dashed outline of the original stack). Returns the right edge (mm)."""
    G.rect(ax, x, y, s, s, fc=S.lighten(color, 0.86), ec=color, lw=LW, z=z)
    for k in range(1, n_thin):
        G.line(ax, [(x, y + k * s / n_thin), (x + s, y + k * s / n_thin)], color=color, lw=THIN, z=z + 0.1)
    x2 = x + s + gap
    G.arrow(ax, [(x + s + 0.6, y + s / 2), (x2 - 0.6, y + s / 2)], kind="data")
    G.rect(ax, x2, y, s, s, fc="none", ec=S.GHOST, lw=0.45, ls=(0, (1.4, 1.0)), z=z)
    G.lattice(ax, x2 + s / 2, y + s / 2, s * 0.92, s * 0.92, 1, n_thick, angle=angle, color=color,
              fc=S.lighten(color, 0.70), lw=0.5, z=z + 0.1)
    # alternate thick slabs a shade darker, as in the input volumes drawn thick
    a = math.radians(angle)
    ca, sa = math.cos(a), math.sin(a)
    w_, h_ = s * 0.92, s * 0.92
    cx, cy = x2 + s / 2, y + s / 2
    for k in range(0, n_thick, 2):
        pts = []
        for u, v in ((0, k / n_thick), (1, k / n_thick), (1, (k + 1) / n_thick), (0, (k + 1) / n_thick)):
            px, py = (u - 0.5) * w_, (v - 0.5) * h_
            pts.append((cx + px * ca - py * sa, cy + px * sa + py * ca))
        G.poly(ax, pts, fc=S.lighten(color, 0.50), ec=color, lw=0.5, z=z + 0.15)
    return x2 + s


def subset_hasse(ax, cx, y_top, row_gap, col_gap, sq=1.1, gap=0.2, highlight=(), hl_color="#8B1A1A", z=5):
    """Hasse diagram of the 15 subsets (full set on top, then 3-, 2-, 1-source subsets; grey edges between a set and
    its subsets of one source fewer), every subset drawn with the coloured source glyph of the key (present cells in
    the source hues, absent cells dashed). Same positions as v6glyphs.subset_lattice. Returns {subset: (x, y)}."""
    gw = S.glyph_width(sq, gap)
    rows = [[S.FULL]] + [[s for s in S.SUBSETS_BY_SIZE if s.count("+") == k - 1] for k in (3, 2, 1)]
    pos = {}
    for r_, row in enumerate(rows):
        n = len(row)
        for i, s in enumerate(row):
            pos[s] = (cx + (i - (n - 1) / 2) * col_gap, y_top + r_ * row_gap)
    assert len(pos) == 15
    for a, (xa, ya) in pos.items():
        for b, (xb, yb) in pos.items():
            A, B = set(a.split("+")), set(b.split("+"))
            if B < A and len(A) - len(B) == 1:
                G.line(ax, [(xa, ya + sq / 2 + 0.2), (xb, yb - sq / 2 - 0.2)], color="#C8C8C8", lw=0.35, z=z - 2)
    for s, (x, y) in pos.items():
        S.subset_glyph(ax, x - gw / 2, y, s, sq=sq, gap=gap, style="source", absent="dashed", zorder=z)
        if s in set(highlight):
            G.rect(ax, x - gw / 2 - 0.5, y - sq / 2 - 0.5, gw + 1.0, sq + 1.0, fc="none", ec=hl_color, lw=0.8, r=0.3,
                   z=z + 1)
    return pos


def backbone_glyph(ax, cx, cy, w=7.0, h=3.2, acorn=False, z=3):
    """A fusion system as a small flat encoder-decoder: a trapezoid narrowing to the bottleneck (encoder) and one
    widening again (decoder), grey (backbone colour); acorn=True puts the fusion (green) and slice state-space (ochre)
    stages of ACORN-K between them, in the module colours of panel (a)."""
    grey = S.MODULE_COL["decoder"]
    mid = 1.6 if acorn else 0.5
    tw_ = (w - mid) / 2
    x0 = cx - w / 2
    hn = h * 0.42
    G.poly(ax, [(x0, cy - h / 2), (x0 + tw_, cy - hn / 2), (x0 + tw_, cy + hn / 2), (x0, cy + h / 2)],
           fc=G.faces(grey)["front"], ec=grey, lw=0.45, z=z)
    x1 = x0 + tw_ + mid
    G.poly(ax, [(x1, cy - hn / 2), (x1 + tw_, cy - h / 2), (x1 + tw_, cy + h / 2), (x1, cy + hn / 2)],
           fc=G.faces(grey)["front"], ec=grey, lw=0.45, z=z)
    if acorn:
        g, o = S.MODULE_COL["fusion"], S.MODULE_COL["sas"]
        G.rect(ax, x0 + tw_ + 0.12, cy - h / 2, 0.62, h, fc=G.faces(g)["front"], ec=g, lw=0.45, z=z + 0.1)
        G.rect(ax, x0 + tw_ + 0.86, cy - hn / 2 - 0.2, 0.62, hn + 0.4, fc=G.faces(o)["front"], ec=o, lw=0.45,
               z=z + 0.1)
    else:
        G.line(ax, [(x0 + tw_, cy), (x1, cy)], color=grey, lw=0.45, z=z)


def marker(ax, x, y, mk, color, ms=3.4, filled=True, mew=0.7, z=6):
    ln = Line2D([x], [y], ls="none", marker=mk, ms=ms * np.sqrt(S.AREA.get(mk, 1.0)), mec=color,
                mfc=color if filled else S.WHITE, mew=mew, transform=ax.transData, zorder=z, clip_on=False)
    ax.add_artist(ln)
    return ln
