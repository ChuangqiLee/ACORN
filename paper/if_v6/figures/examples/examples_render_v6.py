"""Draw the figure of visual examples (Fig. 7 of the ACORN paper) from the private folder.

    python -I -B examples_render_v6.py          # after examples_selfcheck_v6.py --stage pre has passed
    V6_FONT_DIR=<folder with texgyretermes-*.otf> python -I -B examples_render_v6.py    # the one face of the figures

Inputs (nothing else is read): the selection, the saved masks of the prediction job, the volumes written by the
self-check (checks/readings.json: ET volumes and the five change values per pair) and the cached images of the six
examinations. No inference, no selection, no statistic.

What is drawn (the same panels for the three pairs, whatever the values are):
  * one block per pair, bold letters (a), (b), (c) in the order of the positions 10, 50, 90 %, with a neutral bold
    title that names the pair's position (no word about the direction of the change); two rows, visit 1
    and visit 2; per visit the axial section with the largest reference whole-tumour area at that visit;
  * left: t1n, t1c, t2w, t2f (2 x 2), each with its own grey-scale window (percentiles 0.5 and 99.5 of that image inside
    the brain mask = voxels non-zero in any of the four sequences), the name in the top-left corner; at visit 2 the t1c
    tile has a dashed frame: t1c is not given to ACORN-K in the reduced configuration (shown for reference);
  * middle, on t1c: the reference, the ACORN-K segmentation (run of seed 2026) with all four sources and with t1c
    withheld (t1n, t2w, t2f), all three in one encoding (opaque fills of WT, TC, ET in the library's SEG_FILL, the
    saturated region colours, with a thin white outline, as the output tile of Fig. 2); the ET volume in mL in one
    corner of each of these tiles, the same corner for the six tiles of a pair: the corner whose label covers the
    fewest segmented pixels of the six tiles (label_corner; top-left when a visit of the pair has an inset) (reference;
    the volume of each configuration from checks/readings.json = the evaluated volumes, 0 for an empty prediction);
  * right, one change panel per pair with its own x range: the five change values of ET on the cube-root scale (visit 1
    complete, visit 2 without t1c): the reference change as a vertical line and one bar per estimate (complete-source,
    as-acquired, common-subset, ACORN) from the reference line to the estimate, its error about the reference
    (estimate minus reference) printed at the end of the bar.
Display choices (data-independent):
  * radiological orientation (patient's right on the left, anterior up); voxels outside the brain mask black;
  * one field of view for every tile of every pair: a square of FOV_MM (100 mm) centred on the centroid of the
    reference whole tumour on the shown section of that visit; outside the cached grid black;
  * grey images windowed on the voxel grid, then resampled by cubic convolution to at least 300 dpi at the printed size;
    fills at the voxel grid (nearest), outlines as vector contours along the voxel edges (display only);
  * inset: where the ET (reference and both segmentations together) spans at most INSET_MAX_MM (16 mm) on the section
    of a visit, the three segmentation tiles of that visit carry an inset (40 % of the tile) that enlarges a white box
    (20 mm, centred on that ET) twofold, in the corner (not the top left) farthest from it that leaves the box free;
  * one 20 mm white bar in the first sequence tile; full width 173.8 mm, about 192 mm high, drawn for scale 1.0;
  * type: TeX Gyre Termes when V6_FONT_DIR names its folder (the library's option, v6style.register_termes), else
    Times New Roman, Liberation Serif, Nimbus Roman or TeX Gyre Termes as found (drafts); lettering 7 pt and more,
    letters and titles 8 pt bold; WT, TC, ET and the estimators in the colours of the other figures (v6style).
Layout checks (refused when one fails): no text below 7 pt, no text outside the page, no two texts overlapping, no text
over an image tile, an inset or the dashed frame of the withheld tile except a corner label inside its own tile, every
corner label inside its tile, every axes inside the page.
Writes out/fig_examples_v6.pdf, out/fig_examples_v6.png, out/figure_texts.json, out/render_info.json and
logs/RENDER_SUMMARY.txt into the private folder; prints no identifier and no per-pair value.
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "2")
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
from typing import Any, Dict, List, Optional, Sequence, Tuple  # noqa: E402

import numpy as np  # noqa: E402

import examples_common_v6 as C  # noqa: E402

LIB_DIR = Path(__file__).resolve().parents[1] / "src"      # paper/if_v6/figures/src: the figure library (v6style.py)

# ---------------------------------------------------------------------------------------------------- geometry (mm)
W_FIG = 173.8                  # cas-dc text width
H_MAX = 200.0                  # the figure and a legend of at most 130 words fit the text height at scale 1.0
FOV_MM = 100.0                 # one field of view for every tile (square, centred on the reference WT centroid)
B = 25.5                       # side of a segmentation tile
G = 0.8                        # gap between tiles (and between the two visit rows)
A = (B - G) / 2.0              # side of a sequence tile (2 x 2 beside the segmentation tiles)
LBL_W = 4.0                    # column of the visit labels (rotated)
G1 = 1.8                       # sequences to segmentations
G2 = 3.0                       # segmentations to the change panel
X_SEQ = LBL_W
X_SEG = X_SEQ + B + G1
X_CH = X_SEG + 3 * B + 2 * G + G2
CH_LBL = 19.0                  # names of the estimators left of the change axes
CH_RIGHT = 3.0                 # room right of the change axes (half a tick label)
CH_TICKS = 3.4                 # tick labels under the change axes
CH_XLAB = 3.3                  # axis label under the tick labels
CH_ROOM = 8.5                  # room for an error label beyond the farthest bar end, each side
CH_MIN_SPAN = 0.02             # smallest x span of a change panel (cube root of mL)
TITLE_H = 4.8                  # block title line
HEAD_H = 3.9                   # column heads (above the first block only)
BLOCK_GAP = 2.4
KEY_GAP = 2.4
KEY_LH = 3.75
FS = 7.0
FS_TITLE = 8.0
DPI_IMG = 300.0                # images resampled to at least this resolution at the printed size
BAR_MM = 20.0
INSET_FRAC = 0.40              # side of an inset / side of its tile
ZOOM = 2.0                     # enlargement of an inset (its box is INSET_FRAC / ZOOM = 20 % of the field)
INSET_MAX_MM = 16.0            # an inset is drawn where the ET spans at most this much on the section
INSET_PAD = 0.5                # inset to the tile edges
BADGE_PAD = 0.45               # corner label to the tile edges
BADGE_BOX = 0.18               # padding of the corner label's box (fraction of the font size)
BADGE_ALPHA = 0.62
FRAME_OFF = 0.3                # the dashed frame lies this far outside the withheld tile
FRAME_BAND = 0.35              # half width of the band around the dashed frame that no text may enter
OUTLINE_ALPHA = 0.95

# ---------------------------------------------------------------------------------------------------- colours
# opaque fills of segmentations on images and their thin white outline: the library's SEG_FILL / SEG_EDGE /
# SEG_EDGE_LW (v6style.py; the same encoding as the output tile of Fig. 2), the saturated variants of the region
# colours teal, ochre, plum (v6style.REGION_COL). Taken from the library when it can be imported (seg_style()).
SEG_FILL = {"WT": "#2FA4B8", "TC": "#E3AE1E", "ET": "#8A3BB0"}
SEG_EDGE = "#FFFFFF"
SEG_EDGE_LW = 0.35
REGION_NAME = {"WT": "WT (whole tumour)", "TC": "TC (tumour core)", "ET": "ET (enhancing tumour)"}
EST = (  # key, label, colour, hollow
    ("complete", "complete-source", "#000000", True),
    ("as_acquired", "as-acquired", "#7F7F7F", False),
    ("common_subset", "common-subset", "#1F3F7A", False),
    ("acorn", "ACORN", "#8B1A1A", False),
)
INK = "#000000"
GREY_TXT = "#555555"
WITHHELD_EDGE = "#555555"
REF_LINE = "#000000"
ZERO_LINE = "#9A9A9A"
ROW_GUIDE = "#E4E4E4"          # = v6style.GRID
WHITE = "#FFFFFF"

# ---------------------------------------------------------------------------------------------------- fixed texts
LETTERS = ("(a)", "(b)", "(c)")
PCT = {1: "10th", 2: "50th", 3: "90th"}
VISIT_LABEL = {1: "Visit 1", 2: "Visit 2"}
COL_HEADS = ("Sequences", "Reference", "ACORN-K, all four", "ACORN-K, no t1c")
CH_HEAD = "ET change, visit 1 to 2"
CH_XLABEL = "cube root of mL"
REF_LABEL = "reference"
SEQ_BADGE = {"t1n": "t1n", "t1c": "t1c", "t2w": "t2w", "t2f": "t2f"}
KEY_REG_TAIL = "opaque fills with a white outline on t1c, reference and ACORN-K alike; corner: ET volume"
KEY_EST_HEAD = "Bars:"
KEY_REF = "reference change"
KEY_EST_TAIL = "number: error about the reference"
KEY_LINE3 = ("Dashed frame: t1c at visit 2, not read by ACORN-K without t1c.  "
             "Field of view 100 mm in every tile; bar 20 mm; radiological orientation.")
KEY_INSET = "Inset: white box enlarged twofold."


def pair_title(slot: int, replaced: bool = False) -> str:
    """Neutral title of a block: the pair's position, never the direction of its change."""
    if replaced:
        return f"First drawable pair above the {PCT[slot]} percentile of the reference ET change"
    return f"Pair at the {PCT[slot]} percentile of the reference ET change"


def fmt_ml(v: float) -> str:
    v = float(v)
    if v <= 0:
        return "0"
    if v < 10:
        return f"{v:.2f}"
    if v < 100:
        return f"{v:.1f}"
    return f"{v:.0f}"


def fmt_err(e: float) -> str:
    """Signed error with a typographic minus; two decimals, three when two would print zero."""
    e = float(e)
    s = f"{abs(e):.2f}"
    if s == "0.00":
        s = f"{abs(e):.3f}"
        if s == "0.000":
            return "0"
    return ("−" if e < 0 else "+") + s


def total_height() -> float:
    return 3 * TITLE_H + HEAD_H + 3 * (2 * B + G) + 2 * BLOCK_GAP + KEY_GAP + 3 * KEY_LH


# ==================================================================================================================
# Typeface
# ==================================================================================================================
COLOUR_SOURCE = {"fills": "local copy"}


def seg_style() -> str:
    """Take SEG_FILL, SEG_EDGE and SEG_EDGE_LW from the figure library (v6style.py) when it can be imported, so that
    Fig. 7 and the output tile of Fig. 2 share one encoding; else keep the copies above. Returns where they came from."""
    global SEG_FILL, SEG_EDGE, SEG_EDGE_LW
    if str(LIB_DIR) not in sys.path:
        sys.path.insert(0, str(LIB_DIR))
    try:
        import v6style as S  # noqa: N812
        fill, edge, lw = dict(S.SEG_FILL), str(S.SEG_EDGE), float(S.SEG_EDGE_LW)
    except Exception:  # noqa: BLE001
        COLOUR_SOURCE["fills"] = "local copy"
        return COLOUR_SOURCE["fills"]
    if set(fill) != set(C.REGIONS):
        raise C.Stop("the figure library's segmentation fills do not name WT, TC and ET")
    SEG_FILL, SEG_EDGE, SEG_EDGE_LW = fill, edge, lw
    COLOUR_SOURCE["fills"] = "library"
    return COLOUR_SOURCE["fills"]


def setup_typeface() -> Tuple[str, str]:
    """V6_FONT_DIR set: TeX Gyre Termes through the figure library (v6style.register_termes converts the four .otf
    faces to TrueType outlines and registers them); every text must resolve to it. Unset: the order of
    examples_common_v6.setup_fonts (Times New Roman where installed, for drafts; else Liberation Serif).
    Also takes the segmentation fills from the library (seg_style). Returns (family, file name of the regular face)."""
    seg_style()
    font_dir = (os.environ.get("V6_FONT_DIR") or "").strip()
    if not font_dir:
        return C.setup_fonts()
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager as fm

    if str(LIB_DIR) not in sys.path:
        sys.path.insert(0, str(LIB_DIR))
    try:
        import v6style as S  # noqa: N812
        register, family = S.register_termes, S.TERMES_FAMILY
    except Exception:  # noqa: BLE001
        raise C.Stop("V6_FONT_DIR is set but the figure library's typeface option is not available") from None
    try:
        register(font_dir)
    except SystemExit:
        raise C.Stop("V6_FONT_DIR does not hold the four TeX Gyre Termes faces") from None
    except Exception:  # noqa: BLE001
        raise C.Stop("the TeX Gyre Termes faces could not be converted or registered") from None
    regular = ""
    for w, st in (("normal", "normal"), ("bold", "normal")):
        try:
            p = fm.findfont(fm.FontProperties(family=family, weight=w, style=st), fallback_to_default=False)
        except Exception:  # noqa: BLE001
            raise C.Stop("TeX Gyre Termes is not registered after the conversion") from None
        if not (re.search(r"texgyretermes", Path(p).name, re.I) and p.lower().endswith(".ttf")):
            raise C.Stop("a face of TeX Gyre Termes does not resolve to its converted TrueType file")
        if w == "normal":
            regular = Path(p).name
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": [family] + [f for f in C.FONT_FAMILIES if f != family],
        "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "axes.unicode_minus": True, "lines.scale_dashes": False, "font.size": 7.0,
        "figure.facecolor": "white", "savefig.facecolor": "white", "axes.facecolor": "none", "axes.linewidth": 0.6,
        "xtick.direction": "in", "xtick.major.size": 2.5, "xtick.major.width": 0.6, "xtick.major.pad": 2.0,
        "ytick.direction": "in", "ytick.major.size": 2.5, "ytick.major.width": 0.6, "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0, "lines.solid_capstyle": "butt", "pdf.compression": 6, "path.simplify": False,
        "image.interpolation": "none"})
    return family, regular


# ==================================================================================================================
# Data
# ==================================================================================================================
def stage_pre_ok(roots: C.Roots) -> Dict[str, Any]:
    st = roots.checks_stamp("pre")
    if not st.is_file():
        raise C.Refuse("the self-check of stage pre has not run (examples_selfcheck_v6.py --stage pre)")
    js = C.read_private_json(roots, st)
    if not js.get("passed"):
        raise C.Refuse("the self-check of stage pre did not pass")
    for p in (roots.selection_json, roots.pred_index, roots.readings):
        if not p.is_file() or (js.get("sha256") or {}).get(p.name) != C.sha256_file(p):
            raise C.Refuse("a file checked at stage pre changed or is missing (run the self-check again)")
    idx = C.read_private_json(roots, roots.pred_index).get("files") or {}
    for slot in C.SLOTS:
        for visit in C.VISITS:
            for config, _ in C.CONFIGS:
                p = roots.pred_file(slot, visit, config)
                if p.is_symlink() or not p.is_file() or idx.get(p.name) != C.sha256_file(p):
                    raise C.Refuse("a mask file differs from the one checked")
    return js


def windowed(a: np.ndarray, win: Tuple[float, float], brain: np.ndarray) -> np.ndarray:
    """Grey values in [0, 1] in the window of the sequence inside the brain mask; 0 outside it."""
    lo, hi = win
    return np.where(brain, np.clip((np.asarray(a, np.float64) - lo) / (hi - lo), 0.0, 1.0), 0.0)


def inset_plan(et_union: np.ndarray, px: float) -> Optional[Dict[str, Any]]:
    """Inset of one visit: None unless the ET of the three tiles spans at most INSET_MAX_MM. Returns
    the box (first row, first column, side in pixels of the crop) and the corner of the inset in the tile."""
    bb = C.bbox2d(et_union)
    if bb is None:
        return None
    r0, r1, c0, c1 = bb
    if max(r1 - r0 + 1, c1 - c0 + 1) * px > INSET_MAX_MM + 1e-9:
        return None
    side = et_union.shape[0]
    zpx = max(2, int(round(FOV_MM * INSET_FRAC / ZOOM / px)))
    zpx = min(zpx, side)
    cy, cx = (r0 + r1) / 2.0, (c0 + c1) / 2.0
    y0 = min(max(int(round(cy - (zpx - 1) / 2.0)), 0), side - zpx)
    x0 = min(max(int(round(cx - (zpx - 1) / 2.0)), 0), side - zpx)
    # corners in fractions of the tile (u right, v down); the top-left corner holds the volume label
    f, pad = INSET_FRAC, INSET_PAD / B
    corners = {"tr": (1 - pad - f, pad), "br": (1 - pad - f, 1 - pad - f), "bl": (pad, 1 - pad - f)}
    bu0, bu1, bv0, bv1 = x0 / side - 0.01, (x0 + zpx) / side + 0.01, y0 / side - 0.01, (y0 + zpx) / side + 0.01
    ue, ve = (cx + 0.5) / side, (cy + 0.5) / side

    def free(u, v):
        return not (u < bu1 and bu0 < u + f and v < bv1 and bv0 < v + f)

    def dist(u, v):
        return math.hypot(u + f / 2 - ue, v + f / 2 - ve)

    cand = [k for k, (u, v) in corners.items() if free(u, v)] or list(corners)
    corner = max(cand, key=lambda k: (dist(*corners[k]), k))
    return {"y0": y0, "x0": x0, "zpx": zpx, "corner": corner, "uv": corners[corner]}


def prepare_pair(roots: C.Roots, pair: Dict[str, Any]) -> Dict[str, Any]:
    slot = int(pair["slot"])
    vis = []
    for v in C.VISITS:
        exam = pair[f"visit{v}"]
        ex = C.load_exam(roots, exam)
        aff = ex["affine"]
        px = C.display_pixel_mm(ex["affine"])          # axial grid, square in-plane pixels (also tested by the selection)
        k = C.largest_section(ex["class_map"], "WT")
        brain = C.brain_mask(ex["images"])
        win = {f: C.window(ex["images"][f], brain) for f in C.FAMS}
        img = {f: C.to_display(ex["images"][f][k], aff) for f in C.FAMS}
        lab = C.to_display(C.nested_from_labels(ex["class_map"][k]), aff)
        pm = {}
        for config, _ in C.CONFIGS:
            z = C.load_npz_keys(roots.pred_file(slot, v, config), ("WT", "TC", "ET", "affine"))
            if any(z[r].shape != ex["class_map"].shape for r in C.REGIONS) or \
                    not np.allclose(z["affine"], aff, atol=1e-3):
                raise C.Stop("a saved segmentation is not on the grid of its examination")
            pm[config] = C.to_display(C.nested_from_masks({r: z[r][k] for r in C.REGIONS}), aff)
        rr, cc = np.nonzero(lab > 0)
        if rr.size == 0:
            raise C.Stop("an examination to draw has no reference whole tumour on its section")
        vis.append({"img": img, "win": win, "lab": lab, "pm": pm, "px": px, "shape": lab.shape,
                    "centre": (float(rr.mean()), float(cc.mean())), "brain": C.to_display(brain[k], aff)})
        del ex
    # one field of view in mm for every tile; the two visits of a pair share the pixel size (the selection replaces a
    # pair where they do not: examples_common_v6.pair_drawable), so one scale bar holds for both
    if not abs(vis[0]["px"] - vis[1]["px"]) <= C.PIXEL_TOL_MM:
        raise C.Stop("the two visits of a pair do not have the same in-plane pixel size")
    px = vis[0]["px"]
    side = max(8, int(round(FOV_MM / px)))
    for b in vis:
        cy, cx = b["centre"]
        g = {f: windowed(b["img"][f], b["win"][f], b["brain"]) for f in C.FAMS}
        b["grey_c"] = {f: C.crop_square(g[f], cy, cx, side, 0.0) for f in C.FAMS}
        b["lab_c"] = C.crop_square(b["lab"], cy, cx, side, 0)
        b["pm_c"] = {c: C.crop_square(b["pm"][c], cy, cx, side, 0) for c in b["pm"]}
        b["outside_ref"] = int((b["lab"] > 0).sum()) - int((b["lab_c"] > 0).sum())
        b["outside_pred"] = int(sum(int((b["pm"][c] > 0).sum()) - int((b["pm_c"][c] > 0).sum()) for c in b["pm"]))
        et = (b["lab_c"] == 3) | (b["pm_c"]["full"] == 3) | (b["pm_c"]["reduced"] == 3)
        b["inset"] = inset_plan(et, px)
        for key in ("img", "lab", "pm", "brain"):
            del b[key]
    return {"slot": slot, "visits": vis, "side_px": side, "side_mm": side * px}


# ==================================================================================================================
# Drawing helpers (canvas in mm, origin top-left)
# ==================================================================================================================
def bicubic(a: np.ndarray, n: int) -> np.ndarray:
    """Resample a square 2D array to n x n pixels by cubic convolution (Keys, a = -0.5; pixel centres kept; edges
    clamped; numpy only). Display only."""
    a = np.asarray(a, np.float64)
    m = a.shape[0]
    if n == m:
        return a.copy()
    c = (np.arange(n) + 0.5) * m / n - 0.5
    i = np.floor(c).astype(int)
    t = c - i

    def kern(x):
        x = np.abs(x)
        return np.where(x <= 1.0, (1.5 * x - 2.5) * x * x + 1.0,
                        np.where(x < 2.0, ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0, 0.0))

    idx = [np.clip(i + o, 0, m - 1) for o in (-1, 0, 1, 2)]
    w = [kern(t - o) for o in (-1, 0, 1, 2)]
    rows = sum(w[j][:, None] * a[idx[j], :] for j in range(4))
    return sum(w[j][None, :] * rows[:, idx[j]] for j in range(4))


def upsampling(n_vox: int, tile_mm: float) -> int:
    """Integer factor that brings n_vox pixels to at least DPI_IMG at tile_mm (nearest masks stay exact)."""
    return max(1, int(math.ceil(tile_mm / 25.4 * DPI_IMG / n_vox - 1e-9)))


def grey_rgb(g: np.ndarray, n: int) -> np.ndarray:
    v = np.clip(bicubic(g, n), 0.0, 1.0)
    return np.repeat(v[..., None], 3, axis=2)


def seg_rgb(g: np.ndarray, cat: np.ndarray, up: int) -> Tuple[np.ndarray, np.ndarray]:
    """Grey t1c with opaque region fills (nearest, at the voxel grid); returns the image and the upsampled categories."""
    from matplotlib.colors import to_rgb

    n = cat.shape[0] * up
    out = grey_rgb(g, n)
    m = C.resize(cat, n, 0) if up > 1 else np.asarray(cat)
    for k, r in ((1, "WT"), (2, "TC"), (3, "ET")):
        out[m == k] = np.asarray(to_rgb(SEG_FILL[r]))
    return out, m


class Canvas:
    def __init__(self, height_mm: float):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        self.plt = plt
        self.H = height_mm
        self.fig = plt.figure(figsize=(W_FIG / 25.4, height_mm / 25.4), dpi=300)
        self.cv = self.fig.add_axes([0, 0, 1, 1])
        self.cv.set_xlim(0, W_FIG)
        self.cv.set_ylim(height_mm, 0)
        self.cv.axis("off")
        self._r = None
        self.keep_out: List[Tuple[str, float, float, float, float]] = []   # (kind, x, y, w, h): no text may enter
        self.badges: List[Tuple[Any, Tuple[float, float, float, float]]] = []  # corner labels and their tiles
        self.roles: Dict[int, str] = {}

    def renderer(self):
        if self._r is None:
            self.fig.canvas.draw()
            self._r = self.fig.canvas.get_renderer()
        return self._r

    def text(self, x, y, s, size=FS, ha="left", va="top", color=INK, weight="normal", role="other", **kw):
        t = self.cv.text(x, y, s, fontsize=size, ha=ha, va=va, color=color, fontweight=weight, **kw)
        self.roles[id(t)] = role
        return t

    def width_mm(self, t) -> float:
        bb = t.get_window_extent(self.renderer())
        return bb.width / self.fig.dpi * 25.4

    def image(self, x, y, s, rgb, kind="image tile"):
        self.keep_out.append((kind, x, y, s, s))
        im = self.cv.imshow(rgb, extent=(x, x + s, y + s, y), origin="upper", aspect="auto", interpolation="none",
                            zorder=2 if kind == "image tile" else 6)
        im.set_clip_on(False)
        return im

    def rect(self, x, y, w, h, ec, lw=0.5, ls="-", fc="none", z=3):
        from matplotlib.patches import Rectangle
        r = Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
        r.set_clip_on(False)
        self.cv.add_patch(r)
        return r

    def outlines(self, x, y, s, m: np.ndarray, z=4):
        """White outlines of WT, TC and ET along the voxel edges (contour 0.5 of the upsampled nearest categories)."""
        n = m.shape[0]
        X = x + (np.arange(n) + 0.5) * s / n
        Y = y + (np.arange(n) + 0.5) * s / n
        for k, r in ((1, "WT"), (2, "TC"), (3, "ET")):
            b = (m >= k).astype(float) if r != "ET" else (m == 3).astype(float)
            if b.max() == 0 or b.min() == 1:
                continue
            cs = self.cv.contour(X, Y, b, levels=[0.5], colors=[SEG_EDGE], linewidths=SEG_EDGE_LW, alpha=OUTLINE_ALPHA,
                                 zorder=z)
            try:
                cs.set_clip_on(False)
            except AttributeError:
                pass

    def badge(self, x, y, s, label, role, corner="tl"):
        """A corner label inside the tile at (x, y, s): white on a translucent black box; corner tl, bl, tr or br."""
        off = BADGE_PAD + BADGE_BOX * FS * 25.4 / 72.0
        top, left = corner[0] == "t", corner[1] == "l"
        t = self.text(x + off if left else x + s - off, y + off if top else y + s - off, label, color=WHITE,
                      role=role, zorder=8, ha="left" if left else "right", va="top" if top else "bottom",
                      bbox=dict(boxstyle=f"square,pad={BADGE_BOX}", fc="black", ec="none", alpha=BADGE_ALPHA))
        self.badges.append((t, (x, y, s, s)))
        return t

    def frame_bands(self, x, y, w, h):
        """Keep-out bands along the four lines of a frame (a text may lie inside the frame, never across it)."""
        e = FRAME_BAND
        for bx, by, bw, bh in ((x - e, y - e, w + 2 * e, 2 * e), (x - e, y + h - e, w + 2 * e, 2 * e),
                               (x - e, y - e, 2 * e, h + 2 * e), (x + w - e, y - e, 2 * e, h + 2 * e)):
            self.keep_out.append(("withheld frame", bx, by, bw, bh))

    def axes_mm(self, x, y, w, h):
        return self.fig.add_axes([x / W_FIG, 1 - (y + h) / self.H, w / W_FIG, h / self.H])


def nice_ticks(lo: float, hi: float, nmax: int = 5) -> List[float]:
    span = hi - lo
    raw = span / max(nmax - 1, 1)
    mag = 10 ** math.floor(math.log10(raw)) if raw > 0 else 1.0
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw - 1e-12)
    t0 = math.ceil(lo / step - 1e-9) * step
    out, t = [], t0
    while t <= hi + 1e-9 * step:
        out.append(0.0 if abs(t) < 1e-12 else round(t, 10))
        t += step
    return out


def tick_text(v: float) -> str:
    s = f"{v:.3f}".rstrip("0").rstrip(".")
    if s in ("-0", ""):
        s = "0"
    return s.replace("-", "−")


# ==================================================================================================================
# The figure
# ==================================================================================================================
BADGE_CORNERS = ("tl", "bl", "tr", "br")       # order of preference of the volume label's corner


def label_corner(p: Dict[str, Any], rd: Dict[str, Any]) -> str:
    """Corner of the ET volume labels of one pair (display only; the same for its six segmentation tiles): the corner
    whose label box covers the fewest ET pixels, then the fewest segmented pixels, of the reference and of both
    ACORN-K configurations at the two visits; ties in the order top-left, bottom-left, top-right, bottom-right.
    Top-left when a visit of the pair has an inset (the insets keep that corner free). Uses the masks that are drawn
    and the lengths of the labels only."""
    if any(b["inset"] is not None for b in p["visits"]):
        return "tl"
    n = max(len("ET " + fmt_ml(v) + " mL") for k in ("ref_ml", "full_ml", "reduced_ml") for v in rd[k][:2])
    em = FS * 25.4 / 72.0
    off = BADGE_PAD + BADGE_BOX * em
    wf = min(1.0, (off + 0.5 * em * n + 2 * BADGE_BOX * em + 0.6) / B)      # label box with a margin, fraction of B
    hf = min(1.0, (off + 1.15 * em + 2 * BADGE_BOX * em + 0.6) / B)
    best = None
    for c in BADGE_CORNERS:
        cover_et, cover = 0, 0
        for b in p["visits"]:
            for cat in (b["lab_c"], b["pm_c"]["full"], b["pm_c"]["reduced"]):
                m = np.asarray(cat)
                h, w = m.shape
                nh, nw = int(math.ceil(hf * h)), int(math.ceil(wf * w))
                rows = slice(0, nh) if c[0] == "t" else slice(h - nh, h)
                cols = slice(0, nw) if c[1] == "l" else slice(w - nw, w)
                cover_et += int((m[rows, cols] == 3).sum())
                cover += int((m[rows, cols] > 0).sum())
        if best is None or (cover_et, cover) < best[0]:
            best = ((cover_et, cover), c)
    return best[1]


def draw_seg_tiles(K: Canvas, b: Dict[str, Any], vi: int, rd: Dict[str, Any], yr: float, n_up: int,
                   corner: str = "tl") -> bool:
    """Reference, ACORN-K all four, ACORN-K no t1c on t1c of one visit, with corner labels and the inset."""
    g = b["grey_c"]["t1c"]
    cats = (b["lab_c"], b["pm_c"]["full"], b["pm_c"]["reduced"])
    vols = (rd["ref_ml"][vi - 1], rd["full_ml"][vi - 1], rd["reduced_ml"][vi - 1])
    ins = b["inset"]
    side = g.shape[0]
    for j, (cat, vol) in enumerate(zip(cats, vols)):
        x = X_SEG + j * (B + G)
        rgb, m = seg_rgb(g, cat, n_up)
        K.image(x, yr, B, rgb)
        K.outlines(x, yr, B, m)
        K.badge(x, yr, B, "ET " + fmt_ml(vol) + " mL", role="volume label", corner=corner)
        if ins is None:
            continue
        y0, x0, z = ins["y0"], ins["x0"], ins["zpx"]
        s_in = INSET_FRAC * B
        u, v = ins["uv"]
        xi, yi = x + u * B, yr + v * B
        up_i = upsampling(z, s_in)
        rgb_i, m_i = seg_rgb(g[y0:y0 + z, x0:x0 + z], cat[y0:y0 + z, x0:x0 + z], up_i)
        K.image(xi, yi, s_in, rgb_i, kind="inset")
        K.outlines(xi, yi, s_in, m_i, z=7)
        K.rect(xi, yi, s_in, s_in, ec=WHITE, lw=0.7, z=7.5)
        K.rect(x + x0 / side * B, yr + y0 / side * B, z / side * B, z / side * B, ec=WHITE, lw=0.5, z=5)
    return ins is not None


def draw_change(K: Canvas, rd: Dict[str, Any], y_top: float) -> Dict[str, Any]:
    """Change panel of one pair (own x range): reference line, one bar per estimate, its error at the bar end."""
    ch = rd["change"]
    ref = float(ch["reference"])
    vals = [ref] + [float(ch[k]) for k, *_ in EST]
    lo, hi = min(vals), max(vals)
    span = max(hi - lo, CH_MIN_SPAN)
    mid = (lo + hi) / 2.0
    lo, hi = mid - span / 2.0, mid + span / 2.0
    ax_x = X_CH + CH_LBL
    ax_w = W_FIG - CH_RIGHT - ax_x
    ax_h = 2 * B + G - CH_TICKS - CH_XLAB
    room = span * CH_ROOM / (ax_w - 2 * CH_ROOM)
    xl = (lo - room, hi + room)
    ax = K.axes_mm(ax_x, y_top, ax_w, ax_h)
    ax.set_xlim(*xl)
    n = len(EST)
    ax.set_ylim(-0.65, n - 1 + 1.2)
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.6)
    ticks = nice_ticks(xl[0], xl[1])
    ax.set_xticks(ticks)
    ax.set_xticklabels([tick_text(t) for t in ticks])
    ax.tick_params(axis="x", labelsize=FS, length=2.5, width=0.6, direction="in", pad=2.0)
    rows = [n - 1 - i for i in range(n)]                       # first estimator on top
    ax.set_yticks(rows)
    ax.set_yticklabels([lab for _, lab, *_ in EST])
    ax.tick_params(axis="y", labelsize=FS, length=0, pad=3.0)
    for tl in ax.get_yticklabels():
        K.roles[id(tl)] = "estimator name"
    if xl[0] < 0.0 < xl[1]:
        ax.axvline(0.0, color=ZERO_LINE, lw=0.5, ls=(0, (1.2, 1.6)), zorder=1)
    ax.plot([ref, ref], [-0.65, n - 1 + 0.45], color=REF_LINE, lw=1.0, solid_capstyle="butt", zorder=4)
    t = ax.text(ref, n - 1 + 0.55, REF_LABEL, ha="center", va="bottom", fontsize=FS, color=INK)
    K.roles[id(t)] = "reference label"
    for (key, _lab, col, hollow), yrow in zip(EST, rows):
        ax.axhline(yrow, color=ROW_GUIDE, lw=0.4, zorder=0)
        v = float(ch[key])
        e = v - ref
        ax.barh(yrow, e, left=ref, height=0.46, color=WHITE if hollow else col, edgecolor=col,
                linewidth=0.8 if hollow else 0.0, zorder=3)
        ax.plot([v, v], [yrow - 0.23, yrow + 0.23], color=col, lw=1.3, solid_capstyle="butt", zorder=5)
        right = e >= 0
        t = ax.annotate(fmt_err(e), (v, yrow), xytext=(2.4 if right else -2.4, 0), textcoords="offset points",
                        ha="left" if right else "right", va="center", fontsize=FS, color=INK, zorder=6,
                        bbox=dict(boxstyle="square,pad=0.08", fc=WHITE, ec="none"))
        K.roles[id(t)] = "error label"
    ax.set_xlabel(CH_XLABEL, fontsize=FS, labelpad=2.0)
    K.roles[id(ax.xaxis.label)] = "axis label"
    return {"x_range": [float(xl[0]), float(xl[1])], "n_ticks": len(ticks)}


def draw(pairs: List[Dict[str, Any]], readings: Dict[str, Any],
         titles: Optional[Sequence[str]] = None) -> Tuple[Any, Dict[str, Any]]:
    H = total_height()
    if H > H_MAX:
        raise C.Stop("the figure would be taller than 200 mm")
    K = Canvas(H)
    cv = K.cv
    info: Dict[str, Any] = {"tile_mm": B, "seq_tile_mm": A, "fov_mm": [], "blocks": []}
    any_inset = False
    y = 0.0
    for bi, p in enumerate(pairs):
        rd = readings["pairs"][str(p["slot"])]
        title = titles[bi] if titles else pair_title(int(p["slot"]))
        t = K.text(0.0, y, LETTERS[bi], size=FS_TITLE, weight="bold", role="panel letter")
        K.text(K.width_mm(t) + 1.3, y, title, size=FS_TITLE, weight="bold", role="pair title")
        y += TITLE_H
        if bi == 0:                                            # column heads, once
            heads_x = (X_SEQ + B / 2,) + tuple(X_SEG + j * (B + G) + B / 2 for j in range(3))
            for hx, hs in zip(heads_x, COL_HEADS):
                K.text(hx, y, hs, ha="center", role="column head")
            ax_x = X_CH + CH_LBL
            K.text(ax_x + (W_FIG - CH_RIGHT - ax_x) / 2, y, CH_HEAD, ha="center", role="column head")
            y += HEAD_H
        side = p["visits"][0]["grey_c"]["t1c"].shape[0]
        up_seq, up_seg = upsampling(side, A), upsampling(side, B)
        insets = []
        corner = label_corner(p, rd)
        for vi, b in zip(C.VISITS, p["visits"]):
            yr = y + (vi - 1) * (B + G)
            K.text(LBL_W / 2 - 0.2, yr + B / 2, VISIT_LABEL[vi], ha="center", va="center", rotation=90,
                   role="visit label")
            for j, f in enumerate(C.FAMS):                         # t1n t1c / t2w t2f
                x = X_SEQ + (j % 2) * (A + G)
                ys = yr + (j // 2) * (A + G)
                K.image(x, ys, A, grey_rgb(b["grey_c"][f], side * up_seq))
                K.badge(x, ys, A, SEQ_BADGE[f], role="sequence label")
                if vi == 2 and f == C.WITHHELD:
                    K.rect(x - FRAME_OFF, ys - FRAME_OFF, A + 2 * FRAME_OFF, A + 2 * FRAME_OFF,
                           ec=WITHHELD_EDGE, lw=0.8, ls=(0, (2.2, 1.4)), z=6)
                    K.frame_bands(x - FRAME_OFF, ys - FRAME_OFF, A + 2 * FRAME_OFF, A + 2 * FRAME_OFF)
                if bi == 0 and vi == 1 and j == 0:
                    L = BAR_MM / p["side_mm"] * A
                    cv.plot([x + A - 1.0 - L, x + A - 1.0], [ys + A - 1.1] * 2, color=WHITE, lw=1.2,
                            solid_capstyle="butt", zorder=5, clip_on=False)
            insets.append(draw_seg_tiles(K, b, vi, rd, yr, up_seg, corner))
        any_inset |= any(insets)
        chi = draw_change(K, rd, y)
        info["fov_mm"].append(p["side_mm"])
        info["blocks"].append({"insets": insets, "label_corner": corner, "x_range": chi["x_range"],
                               "n_ticks": chi["n_ticks"],
                               "outside_ref_px": sum(v["outside_ref"] for v in p["visits"]),
                               "outside_pred_px": sum(v["outside_pred"] for v in p["visits"])})
        y += 2 * B + G + BLOCK_GAP
    # key (three lines)
    y_k = y - BLOCK_GAP + KEY_GAP
    x = 0.0
    for r in C.REGIONS:
        K.rect(x, y_k + 0.35, 2.6, 2.6, ec="#333333", lw=0.3, fc=SEG_FILL[r], z=3)
        t = K.text(x + 3.4, y_k, REGION_NAME[r], role="key")
        x += 3.4 + K.width_mm(t) + 3.0
    K.text(x, y_k, KEY_REG_TAIL, color=GREY_TXT, role="key")
    y_k2 = y_k + KEY_LH
    t = K.text(0.0, y_k2, KEY_EST_HEAD, role="key")
    x = K.width_mm(t) + 2.0
    cv.plot([x + 0.8, x + 0.8], [y_k2 + 0.1, y_k2 + 2.9], color=REF_LINE, lw=1.0, clip_on=False)
    t = K.text(x + 2.4, y_k2, KEY_REF, role="key")
    x += 2.4 + K.width_mm(t) + 3.0
    for key, lab, col, hollow in EST:
        K.rect(x, y_k2 + 0.75, 3.6, 1.9, ec=col, lw=0.8 if hollow else 0.0, fc=WHITE if hollow else col, z=3)
        t = K.text(x + 4.4, y_k2, lab, role="key")
        x += 4.4 + K.width_mm(t) + 3.0
    K.text(x, y_k2, KEY_EST_TAIL, color=GREY_TXT, role="key")
    line3 = KEY_LINE3 + ("  " + KEY_INSET if any_inset else "")
    K.text(0.0, y_k2 + KEY_LH, line3, color=GREY_TXT, role="key")
    info.update({"fig_mm": [W_FIG, H], "any_inset": bool(any_inset)})
    return K, info


# ==================================================================================================================
# Layout checks (text size, page, overlaps, image tiles, corner labels)
# ==================================================================================================================
def layout_problems(K: Canvas) -> Dict[str, Any]:
    from matplotlib.text import Text
    from matplotlib.transforms import Bbox

    fig = K.fig
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    W, Hpx = fig.bbox.width, fig.bbox.height
    texts = list(fig.findobj(Text))
    ticks = {id(tl) for ax in fig.axes if ax.axison for tl in ax.xaxis.get_ticklabels() + ax.yaxis.get_ticklabels()}

    def role(t) -> str:
        r = K.roles.get(id(t))
        if r is not None:
            return r
        return "axis tick label" if id(t) in ticks else "other"

    def extent(t):
        bb = t.get_window_extent(rend)
        patch = t.get_bbox_patch()
        if patch is not None:
            bb = Bbox.union([bb, patch.get_window_extent(rend)])
        return bb

    badge_tile = {id(t): rect for t, rect in K.badges}
    boxes, small, small_roles, min_pt = [], 0, [], 99.0
    for t in texts:
        if not t.get_visible() or not t.get_text().strip():
            continue
        min_pt = min(min_pt, t.get_fontsize())
        if t.get_fontsize() < 7.0 - 1e-9:
            small += 1
            small_roles.append(role(t))
        boxes.append((extent(t), t.get_text(), role(t), id(t)))
    out = [(t, r) for bb, t, r, _ in boxes if bb.x0 < -0.5 or bb.y0 < -0.5 or bb.x1 > W + 0.5 or bb.y1 > Hpx + 0.5]
    overlaps, overlap_roles = [], []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][0], boxes[j][0]
            if a.x0 < b.x1 - 0.5 and b.x0 < a.x1 - 0.5 and a.y0 < b.y1 - 0.5 and b.y0 < a.y1 - 0.5:
                overlaps.append((boxes[i][1], boxes[j][1]))
                overlap_roles.append(" / ".join(sorted((boxes[i][2], boxes[j][2]))))
    # texts over an image tile, an inset or the dashed frame (mm -> pixels; canvas origin top-left); a corner label may
    # lie on its own tile only, and must lie inside it
    sx, sy = W / W_FIG, Hpx / K.H

    def px_rect(x, y, w, h):
        return x * sx, (x + w) * sx, Hpx - (y + h) * sy, Hpx - y * sy

    over_roles = []
    for kind, x, y, w, h in K.keep_out:
        X0, X1, Y0, Y1 = px_rect(x, y, w, h)
        for bb, _t, r, tid in boxes:
            if bb.x0 < X1 - 0.5 and X0 < bb.x1 - 0.5 and bb.y0 < Y1 - 0.5 and Y0 < bb.y1 - 0.5:
                own = badge_tile.get(tid)
                if own is not None and kind == "image tile" and \
                        all(abs(p - q) < 1e-9 for p, q in zip(own, (x, y, w, h))):
                    continue
                over_roles.append(r + " / " + kind)
    badge_out = []
    for bb, _t, r, tid in boxes:
        own = badge_tile.get(tid)
        if own is None:
            continue
        X0, X1, Y0, Y1 = px_rect(*own)
        if bb.x0 < X0 - 0.5 or bb.x1 > X1 + 0.5 or bb.y0 < Y0 - 0.5 or bb.y1 > Y1 + 0.5:
            badge_out.append(r)
    ax_out = 0
    for ax in fig.axes:
        bb = ax.get_position()
        if bb.x0 < -1e-6 or bb.y0 < -1e-6 or bb.x1 > 1 + 1e-6 or bb.y1 > 1 + 1e-6:
            ax_out += 1
    return {"min_pt": min_pt, "n_small": small, "n_outside": len(out), "n_overlap": len(overlaps),
            "n_over_image": len(over_roles), "n_badge_out": len(badge_out), "n_axes_outside": ax_out,
            "n_texts": len(boxes), "texts": [t for _, t, _, _ in boxes],
            "roles": {"overlap": sorted(overlap_roles), "outside": sorted(r for _, r in out),
                      "small": sorted(small_roles), "over image": sorted(over_roles),
                      "corner label outside its tile": sorted(badge_out)}}


def layout_ok(lp: Dict[str, Any]) -> bool:
    return lp["n_overlap"] == 0 and lp["n_outside"] == 0 and lp["n_small"] == 0 and lp["n_axes_outside"] == 0 \
        and lp["n_over_image"] == 0 and lp["n_badge_out"] == 0


PDF_METADATA = {"CreationDate": None, "Creator": None}     # no time stamp: equal renders give equal files


def save(K: Canvas) -> Tuple[bytes, bytes]:
    from matplotlib.image import AxesImage

    for im in K.fig.findobj(AxesImage):
        im.set_interpolation("none")
    b1 = io.BytesIO()
    K.fig.savefig(b1, format="pdf", metadata=PDF_METADATA)
    for im in K.fig.findobj(AxesImage):
        im.set_interpolation("antialiased")
    b2 = io.BytesIO()
    K.fig.savefig(b2, format="png", dpi=300, metadata={"Software": None})
    return b1.getvalue(), b2.getvalue()


def pdf_fonts(pdf: bytes) -> List[str]:
    """Names of the faces the PDF embeds (subset prefix removed)."""
    return sorted({m.decode("latin-1").split("+")[-1] for m in re.findall(rb"/BaseFont\s*/([A-Za-z0-9+_.-]+)", pdf)})


def block_titles(sel: Dict[str, Any]) -> List[str]:
    """Titles from the selection: the chosen position, or 'first drawable pair above' when it was replaced."""
    out = []
    for c in sorted(sel["pairs"], key=lambda c: int(c["slot"])):
        replaced = "position_by_rule" in c and "position" in c and int(c["position"]) != int(c["position_by_rule"])
        out.append(pair_title(int(c["slot"]), replaced))
    return out


# ==================================================================================================================
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Draw the figure of visual examples.")
    C.add_root_args(ap)
    a = ap.parse_args(argv)
    roots = C.roots_from(a)
    C.set_process_limits()
    C.check_private(roots, create=False)
    sel = C.read_private_json(roots, roots.selection_json)
    C.register_forbidden(sel["exams"])
    C.reset_log()
    C.emit("== render")
    try:
        return _render(roots, sel)
    except BaseException as e:  # noqa: BLE001 - the summary records the stop (label or type only), then re-raises
        tail = ("STOP: " + e.label) if isinstance(e, (C.Stop, C.Refuse)) else ("STOPPED: error " + C.safe_type_name(e))
        try:
            if not C.find_identifier(tail):
                C._LOG.append(tail)
            C.write_summary(roots, "RENDER")
        except BaseException:  # noqa: BLE001
            pass
        raise


def _render(roots: C.Roots, sel: Dict[str, Any]) -> int:
    stage_pre_ok(roots)
    C.emit("stage pre: passed; selection, masks and readings unchanged since the check")
    readings = C.read_private_json(roots, roots.readings)
    if readings.get("run") != C.RUN_MAIN or int(readings.get("seed", -1)) != C.SEED_MAIN or \
            set(readings.get("pairs") or {}) != {str(s) for s in C.SLOTS}:
        raise C.Stop("the readings are not those of the run shown for the three pairs")
    family, ffile = setup_typeface()
    pairs = sorted(sel["pairs"], key=lambda c: int(c["slot"]))
    prepared = [prepare_pair(roots, p) for p in pairs]
    K, info = draw(prepared, readings, block_titles(sel))
    lp = layout_problems(K)
    ok = layout_ok(lp)
    C.emit("layout (lettering from 7 pt, no overlapping text, no text over an image, an inset or the withheld frame "
           "except corner labels inside their own tiles, no text or axes outside the page): {r}",
           r="pass" if ok else "fail")
    if not ok:
        for kind in ("overlap", "outside", "small", "over image", "corner label outside its tile"):
            rr = lp["roles"][kind]
            for name in sorted(set(rr)):
                C.emit("layout problem ({k}): {n} x {r}", k=C.Lit(kind), n=rr.count(name), r=C.Lit(name))
        C.emit("axes outside the page: {n}", n=lp["n_axes_outside"])
        raise C.Stop("the layout check failed (overlapping, clipped or too small lettering)")
    fov_dev = max(abs(f - FOV_MM) for f in info["fov_mm"])
    C.emit("figure {w} x {h} mm; segmentation tiles {t} mm, sequence tiles {s} mm; field of view {f} mm in every tile "
           "(largest deviation {d} mm); texts {n}; smallest lettering {m} pt; font {fa} ({ff})",
           w=C.Agg(info["fig_mm"][0], ".1f"), h=C.Agg(info["fig_mm"][1], ".1f"), t=C.Agg(B, ".2f"),
           s=C.Agg(A, ".2f"), f=C.Agg(FOV_MM, ".0f"), d=C.Agg(fov_dev, ".2f"), n=lp["n_texts"],
           m=C.Agg(lp["min_pt"], ".1f"), fa=C.Lit(family), ff=C.Lit(ffile))
    C.emit("segmentation fills and outline: {s} (v6style SEG_FILL, SEG_EDGE, SEG_EDGE_LW)",
           s=C.Lit(COLOUR_SOURCE["fills"]))
    n_ins = sum(sum(1 for x in b["insets"] if x) for b in info["blocks"])
    C.emit("visits with an inset (ET spanning at most {m} mm): {k} of 6", m=C.Agg(INSET_MAX_MM, ".0f"), k=n_ins)
    C.emit("voxels of the shown sections outside the field of view (all tiles together): reference {r}, "
           "segmentations {p}", r=sum(b["outside_ref_px"] for b in info["blocks"]),
           p=sum(b["outside_pred_px"] for b in info["blocks"]))
    pdf, png = save(K)
    fonts = pdf_fonts(pdf)
    C.emit("PDF embeds: {f}", f=C.Lit(", ".join(fonts) or "no font"))
    if (os.environ.get("V6_FONT_DIR") or "").strip() and \
            (not fonts or any(not f.startswith("TeXGyreTermes-") for f in fonts) or b"/Type3" in pdf):
        raise C.Stop("V6_FONT_DIR is set but the PDF embeds a face other than TeX Gyre Termes (TrueType)")
    for t in lp["texts"]:
        if C.find_identifier(t) or C.find_date(t):
            raise C.Stop("a text of the figure holds an identifier or a date")
    C.write_private(roots, roots.fig_pdf, pdf)
    C.write_private(roots, roots.fig_png, png)
    C.write_private(roots, roots.fig_texts, json.dumps({"texts": lp["texts"]}, indent=1))
    C.write_private(roots, roots.out_dir / "render_info.json", json.dumps(info, indent=1))
    C.emit("sha256 fig_examples_v6.pdf {h}", h=C.sha256_file(roots.fig_pdf))
    C.emit("sha256 fig_examples_v6.png {h}", h=C.sha256_file(roots.fig_png))
    C.emit("result: PASS (figure in out/ of the private folder; run the self-check of stage final next)")
    C.write_summary(roots, "RENDER")
    return 0


if __name__ == "__main__":
    sys.exit(C.run_main(main, sys.argv[1:]))
