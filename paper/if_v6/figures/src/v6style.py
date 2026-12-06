"""Shared look, names and checks for every figure of the ACORN paper.

One module for all figures; schematic glyphs live in v6glyphs.py. Usage:

    import v6style as S
    F = S.V6Figure(height_mm=120)                 # full width (173.8 mm); width_mm=S.W_COL for one column
    ax = F.ax(14, 10, 60, 45)                     # an axes placed in mm from the top-left corner
    S.panel_title(F, 2, 2, "a", "Error by subset") # on the mm canvas (F.cv), or panel_title(ax, ...) above an axes
    F.save(out_dir, "figV6_name")                 # PDF + PNG (300 dpi) + SVG, after check_layout

Rules built in:
- final size: 173.8 mm (full width) or 83.7 mm (one column); save() refuses another width unless check_width=False;
- type: TeX Gyre Termes for every final figure, from the folder named by V6_FONT_DIR (converted once to TrueType
  outlines, see register_termes); without it Times New Roman (drafts) or Liberation Serif; STIX maths;
- panel titles: panel_title_bold() on data panels, framed_panel() on schematic panels; one diverging
  map for "ACORN relative to a comparator" (DIVERGING_ACORN, DIVERGING_ACORN_R, diverging_norm); frame_defining() for
  the settings without the defining source; SEG_FILL for opaque segmentations on images; nothing below 7 pt,
  sub- and superscripts at least 6 pt (matplotlib shrinks scripts to 0.7 of the base, so a label with a script needs
  a base of FS_MATH = 8.6 pt; label_size() picks it); check_layout() reports text below the floor, scripts below
  6 pt, text outside the canvas and overlapping text;
- PDF vector with TrueType fonts embedded (Type 42); save() fails on any font other than the serif list or STIX;
- tables whose 'label' says DRY RUN are refused (load_cells, read_json_checked) unless allow_dry_run; such a figure is
  stamped and never written into the repository;
- a figure that used a synthetic thumbnail (v6glyphs.thumb) is written only under a name ending in '_placeholder',
  unless allow_placeholder=True;
- no statistics text blocks and no boxed key values inside panels; numbers go above bars
  (value_label), inside heat cells (heat_table) or into the estimate column of a forest plot (forest).

Dependencies: matplotlib, numpy (pandas only inside load_cells). Tested with matplotlib 3.10 and 3.11; where Times New
Roman is not installed, Liberation Serif or another face of the serif list is used.
"""
from __future__ import annotations

import glob
import json
import logging
import math
import os
import re
import warnings
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import to_rgb, to_hex  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.transforms import Affine2D, ScaledTranslation, blended_transform_factory, offset_copy  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))   # repository root (paper/if_v6/figures/src)

# ------------------------------------------------------------------------------------------------------ sizes
MM_IN = 1 / 25.4            # inches per mm
W_FULL = 173.8              # cas-dc \textwidth (mm)
W_COL = 83.7                # cas-dc \columnwidth (mm)
FS = 7.0                    # floor and base size of all text (pt): ticks, labels, legends, cell numbers
FS_SCRIPT = 6.0             # floor of sub- and superscripts (pt)
FS_MATH = 8.6               # base of a mathtext label that carries a script (0.7 x 8.6 = 6.02 pt)
FS_TITLE = 8.0              # panel letter and panel title (pt)
SHRINK = 0.7                # matplotlib mathtext script shrink factor
LW = 0.5                    # glyph outlines (pt)
LW_THIN = 0.3               # slice lines, lattice lines
LW_ARROW = 0.75             # arrows of the data flow
LW_SPINE = 0.6
LW_CI = 0.6
CAPSIZE = 1.2
MINUS = "−"

# ------------------------------------------------------------------------------------------------------ palette
INK = "#000000"
EDGE = "#333333"            # dark outline of fills
GREY_TXT = "#555555"        # secondary text
FRAME = "#A6A6A6"           # panel frames (0.5 pt, 1 mm radius)
SUBBOX = "#BFBFBF"          # sub-box outlines
GRID = "#E4E4E4"            # faint grid of value axes
GHOST = "#8C8C8C"           # dashed outline of a withheld source / glyph
REFLINE = "#8C8C8C"         # identity and reference lines
WHITE = "#FFFFFF"


def mix(c1, c2, t: float) -> str:
    """Colour between c1 (t = 0) and c2 (t = 1), as hex."""
    a, b = np.array(to_rgb(c1)), np.array(to_rgb(c2))
    return to_hex(a + (b - a) * t)


def lighten(c, f: float = 0.72) -> str:
    """Light tint of colour c (f = share of white)."""
    return mix(c, WHITE, f)


# estimators of the change between two visits (one colour each, in every figure)
EST_KEYS = ("as_acquired", "common_subset", "acorn", "acorn_r", "acorn_site", "complete")
EST_NAME = {"as_acquired": "as-acquired", "common_subset": "common-subset", "acorn": "ACORN", "acorn_r": "ACORN-R",
            "acorn_site": "ACORN, site weight", "complete": "complete-source"}
EST_COL = {"as_acquired": "#7F7F7F", "common_subset": "#1F3F7A", "acorn": "#8B1A1A", "acorn_r": "#B0612E",
           "acorn_site": "#C87F7F", "complete": "#000000"}
EST_HATCH = {"acorn_site": "////"}          # bars of ACORN with the site's own weight: tint + hatch
EST_MARKER = {"as_acquired": "o", "common_subset": "s", "acorn": "D", "acorn_r": "^", "acorn_site": "D",
              "complete": "o"}
# aliases used in the analysis outputs (w = ACORN, g = ACORN-R, naive = as-acquired, meet = common-subset)
EST_ALIAS = {"naive": "as_acquired", "meet": "common_subset", "rule_w": "acorn", "w": "acorn", "rule_g": "acorn_r",
             "g": "acorn_r", "ff": "complete", "full": "complete"}


def est(key: str) -> str:
    """Canonical estimator key from a key or an alias ('naive' -> 'as_acquired')."""
    k = key.lower()
    return EST_ALIAS.get(k, k)


# tumour regions: colour and marker shape; marker areas equalised (AREA scales a scatter size)
REGIONS = ("WT", "TC", "ET")
REGION_COL = {"WT": "#2A7F8F", "TC": "#9A7B1F", "ET": "#6B3F8F"}       # teal, ochre, plum
REGION_MARKER = {"WT": "o", "TC": "s", "ET": "D"}
AREA = {"o": 1.0, "s": math.pi / 4, "D": math.pi / 4, "^": 1.0, "v": 1.0}
REGION_NAME = {"WT": "whole tumour", "TC": "tumour core", "ET": "enhancing tumour"}
KEY = {"WT": "t2f", "TC": "t1c", "ET": "t1c"}                           # the region's defining source
# opaque segmentation fills on images: the region colours, saturated so that nested WT / TC /
# ET read on a grey MRI slice at print size; drawn at full opacity with a thin light outline (SEG_EDGE, SEG_EDGE_LW).
# v6glyphs.image_tile(..., overlay="solid") uses them; Fig. 2 (output mask) and Fig. 7 (visual examples) share them.
SEG_FILL = {"WT": "#2FA4B8", "TC": "#E3AE1E", "ET": "#8A3BB0"}
SEG_EDGE = "#FFFFFF"
SEG_EDGE_LW = 0.35


def region_ms(region: str, base: float = 3.6) -> float:
    """Line2D marker size of a region marker with the same ink area as a circle of size base."""
    return base * math.sqrt(AREA[REGION_MARKER[region]])


def region_s(region: str, base: float = 9.0) -> float:
    """Scatter size (pt^2) of a region marker with the same ink area as a circle of size base."""
    return base * AREA[REGION_MARKER[region]]


# the four sources: family colours, per-source tint and a strong variant for lines
SOURCES = ("t1n", "t1c", "t2w", "t2f")
SOURCE_NAME = {"t1n": "t1n", "t1c": "t1c", "t2w": "t2w", "t2f": "t2f"}
T1_FAMILY = "#3A5F8F"
T2_FAMILY = "#B0612E"
SOURCE_EDGE = {"t1n": T1_FAMILY, "t1c": T1_FAMILY, "t2w": T2_FAMILY, "t2f": T2_FAMILY}
SOURCE_TINT = {"t1n": mix(T1_FAMILY, WHITE, 0.80), "t1c": mix(T1_FAMILY, WHITE, 0.45),
               "t2w": mix(T2_FAMILY, WHITE, 0.45), "t2f": mix(T2_FAMILY, WHITE, 0.80)}
SOURCE_STRONG = {"t1n": mix(T1_FAMILY, WHITE, 0.40), "t1c": T1_FAMILY, "t2w": T2_FAMILY,
                 "t2f": mix(T2_FAMILY, WHITE, 0.40)}

# module colours of the framework schematics (base colour; v6glyphs.faces() derives the face tints)
MODULE_COL = {"fusion": "#3A7D44", "sas": "#9A7B1F", "backbone": "#595959", "decoder": "#595959",
              "heads": "#404040", "train": "#7F7F7F"}

# systems: display names and the keys of the analysis outputs (confirm_rule_c.py MULTI + EXTRA)
SYSTEMS = ("acorn_k", "hemis_k", "rfnet_k", "mmformer_k", "unet_k", "dynunet_k", "dedicated", "unet_k_full")
SYSTEM_NAME = {"acorn_k": "ACORN-K", "hemis_k": "HeMIS-K", "rfnet_k": "RFNet-K", "mmformer_k": "mmFormer-K",
               "unet_k": "U-Net-K", "dynunet_k": "DynUNet-K", "dedicated": "Dedicated networks",
               "unet_k_full": "Full-set-only U-Net"}
MULTI = ("acorn_k", "rfnet_k", "mmformer_k", "hemis_k", "unet_k", "dynunet_k")   # order of confirm_rule_c.py
EXTRA = ("dedicated", "unet_k_full")
# optional per-system style (ACORN-K emphasised; the comparators in greys with distinct markers)
SYSTEM_COL = {"acorn_k": "#8B1A1A", "hemis_k": "#4D4D4D", "rfnet_k": "#4D4D4D", "mmformer_k": "#4D4D4D",
              "unet_k": "#7F7F7F", "dynunet_k": "#7F7F7F", "dedicated": "#A6A6A6", "unet_k_full": "#A6A6A6"}
SYSTEM_MARKER = {"acorn_k": "D", "hemis_k": "o", "rfnet_k": "s", "mmformer_k": "^", "unet_k": "v",
                 "dynunet_k": "P", "dedicated": "X", "unet_k_full": "h"}

# the 14 proper subsets in the order of results/analysis/change_fusion/frozen/confirm_rule_c.py (size 1, 2, 3)
FULL = "+".join(SOURCES)
SUBSETS = tuple("+".join(c) for k in (1, 2, 3) for c in __import__("itertools").combinations(SOURCES, k))
SUBSETS_BY_SIZE = tuple(s for k in (3, 2, 1) for s in SUBSETS if s.count("+") == k - 1)   # three sources first
_ABBR = {"t1n": "n", "t1c": "c", "t2w": "w", "t2f": "f"}
SUBSET_SHORT = {s: "".join(_ABBR[x] for x in s.split("+")) for s in SUBSETS + (FULL,)}    # 't1n+t2f' -> 'nf'
SUBSET_LABEL = {s: s for s in SUBSETS + (FULL,)}


def lacks_key(region: str, subset: str) -> bool:
    """True when the subset lacks the region's defining source (family KEY of the analysis outputs)."""
    return KEY[region] not in subset.split("+")


# directions of a switch
DIRS = ("full_first", "full_second")
DIR_LABEL = {"full_first": "complete visit first", "full_second": "complete visit second"}

# ------------------------------------------------------------------------------------------------------ fonts
SERIF = ["Times New Roman", "Liberation Serif", "Nimbus Roman", "Nimbus Roman No9 L", "TeX Gyre Termes"]
_FONT_GLOBS = [
    "/System/Library/Fonts/Supplemental/Times New Roman*.ttf",                       # macOS
    "/usr/share/fonts/liberation/LiberationSerif-*.ttf",                             # Linux (RHEL 7)
    "/usr/share/fonts/liberation-serif/LiberationSerif-*.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-*.ttf",
]
_FONT_OK = re.compile(r"Times|Liberation|Nimbus|TeXGyreTermes|texgyretermes|STIX", re.I)
_SETUP_DONE = False
FONT_USED = ""              # file of the serif face that setup() resolved (for the run log)

# One typeface for every figure. V6_FONT_DIR (or setup(font_dir=...)) names a folder holding the four
# TeX Gyre Termes faces; when it is given, Termes is the face of every text and a missing file is an error. The .otf
# files carry CFF outlines, which matplotlib cannot embed as Type 42; setup() converts them once to TrueType outlines
# (fontTools cu2qu, max error 0.5 font units: no visible change) into a cache folder (V6_FONT_CACHE, default
# <tmp>/v6fig_fontcache) and registers the converted files. Without V6_FONT_DIR the order of SERIF holds (Times New
# Roman where installed, for drafts; else Liberation Serif).
TERMES_FILES = ("texgyretermes-regular.otf", "texgyretermes-bold.otf", "texgyretermes-italic.otf",
                "texgyretermes-bolditalic.otf")
TERMES_FAMILY = "TeX Gyre Termes"


def _otf_to_ttf(src: str, dst: str, max_err: float = 0.5) -> None:
    """Convert an OpenType font with CFF outlines to TrueType (quadratic) outlines (fontTools' otf2ttf recipe)."""
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont, newTable
    f = TTFont(src)
    if "CFF " not in f:                            # already TrueType outlines: copy as is
        f.save(dst)
        return
    order = f.getGlyphOrder()
    gs = f.getGlyphSet()
    quad = {}
    for g in order:
        pen = TTGlyphPen(gs)
        gs[g].draw(Cu2QuPen(pen, max_err, reverse_direction=True))
        quad[g] = pen.glyph()
    f["loca"] = newTable("loca")
    f["glyf"] = glyf = newTable("glyf")
    glyf.glyphOrder = order
    glyf.glyphs = quad
    del f["CFF "]
    for t in ("VORG",):
        if t in f:
            del f[t]
    glyf.compile(f)
    hmtx = f["hmtx"]
    for g, gl in glyf.glyphs.items():
        if hasattr(gl, "xMin"):
            hmtx[g] = (hmtx[g][0], gl.xMin)
    f["maxp"] = maxp = newTable("maxp")
    maxp.tableVersion = 0x00010000
    for k in ("maxZones",):
        setattr(maxp, k, 1)
    for k in ("maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs", "maxStackElements",
              "maxSizeOfInstructions"):
        setattr(maxp, k, 0)
    maxp.maxComponentElements = max([len(getattr(g, "components", []) or []) for g in quad.values()] + [0])
    maxp.compile(f)
    post = f["post"]
    post.formatType = 2.0
    post.extraNames = []
    post.mapping = {}
    post.glyphOrder = order
    try:
        post.compile(f)
    except OverflowError:  # pragma: no cover
        post.formatType = 3.0
    f.sfntVersion = "\000\001\000\000"
    tmp = dst + ".part"
    f.save(tmp)
    os.replace(tmp, dst)


def register_termes(font_dir: str) -> list[str]:
    """Register the four TeX Gyre Termes faces of font_dir (converted to TrueType outlines, cached). Returns the
    registered files; raises SystemExit when a face is missing."""
    import tempfile
    missing = [n for n in TERMES_FILES if not os.path.isfile(os.path.join(font_dir, n))]
    if missing:
        raise SystemExit(f"V6_FONT_DIR={font_dir}: missing {', '.join(missing)}")
    cache = os.environ.get("V6_FONT_CACHE") or os.path.join(tempfile.gettempdir(), "v6fig_fontcache")
    os.makedirs(cache, exist_ok=True)
    out = []
    for n in TERMES_FILES:
        src = os.path.join(font_dir, n)
        dst = os.path.join(cache, n[:-4] + "-tt.ttf")
        if not os.path.isfile(dst) or os.path.getmtime(dst) < os.path.getmtime(src):
            _otf_to_ttf(src, dst)
        font_manager.fontManager.addfont(dst)
        out.append(dst)
    return out


class _FallbackWatch(logging.Handler):
    """Collects font-manager messages that report a fallback (e.g. to DejaVu)."""

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.msgs: list[str] = []

    def emit(self, record):
        m = record.getMessage()
        if "findfont" in m or "DejaVu" in m or "not found" in m:
            self.msgs.append(m)


WATCH = _FallbackWatch()


def setup(font_dir: str | None = None) -> str:
    """Register the serif font files found on this machine and apply the journal rcParams. Returns the font file used.

    font_dir (default: the environment variable V6_FONT_DIR): folder with the four TeX Gyre Termes .otf faces; when
    given, Termes is the one face of the figure and setup() fails unless the serif family resolves to it.
    Fails when the serif family resolves to a face outside SERIF (for example DejaVu)."""
    global _SETUP_DONE, FONT_USED
    font_dir = font_dir or os.environ.get("V6_FONT_DIR") or None
    extra = os.environ.get("V6_FONT_GLOB")
    for pat in _FONT_GLOBS + ([extra] if extra else []):
        for p in glob.glob(pat):
            if re.search(r"texgyretermes.*\.otf$", p, re.I):
                continue                           # CFF outlines: only through register_termes()
            try:
                font_manager.fontManager.addfont(p)
            except Exception:  # pragma: no cover
                pass
    serif = list(SERIF)
    if font_dir:
        register_termes(font_dir)
        serif = [TERMES_FAMILY] + [s for s in SERIF if s != TERMES_FAMILY]
    lg = logging.getLogger("matplotlib.font_manager")
    lg.setLevel(logging.WARNING)
    if WATCH not in lg.handlers:
        lg.addHandler(WATCH)
    warnings.filterwarnings("always", message=".*Glyph.*missing.*")
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": serif,
        "mathtext.fontset": "stix",
        "mathtext.fallback": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": FS,
        "axes.labelsize": FS,
        "axes.titlesize": FS,
        "xtick.labelsize": FS,
        "ytick.labelsize": FS,
        "legend.fontsize": FS,
        "axes.linewidth": LW_SPINE,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.facecolor": "none",
        "axes.titleweight": "normal",
        "axes.unicode_minus": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": LW_SPINE,
        "ytick.major.width": LW_SPINE,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.size": 1.4,
        "ytick.minor.size": 1.4,
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "axes.labelpad": 2.0,
        "legend.frameon": False,
        "hatch.linewidth": 0.5,
        "patch.linewidth": LW,
        "lines.linewidth": 0.8,
        "text.color": INK,
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
        "pdf.compression": 6,
        "path.simplify": False,
        "image.interpolation": "none",
    })
    try:
        fp = font_manager.findfont(font_manager.FontProperties(family="serif"), fallback_to_default=False)
    except ValueError:
        raise SystemExit(f"no face of {SERIF} is installed (V6_FONT_GLOB can name font files)")
    if not re.search(r"Times New Roman|LiberationSerif|Liberation Serif|NimbusRom|texgyretermes",
                      os.path.basename(fp), re.I):
        raise SystemExit(f"serif resolves to {fp}, not a face of {SERIF}")
    if font_dir and not re.search(r"texgyretermes", os.path.basename(fp), re.I):
        raise SystemExit(f"V6_FONT_DIR is set but the serif family resolves to {fp}")
    for w, st in (("bold", "normal"), ("normal", "italic"), ("bold", "italic")):
        fq = font_manager.findfont(font_manager.FontProperties(family="serif", weight=w, style=st),
                                   fallback_to_default=False)
        if font_dir and not re.search(r"texgyretermes", os.path.basename(fq), re.I):
            raise SystemExit(f"V6_FONT_DIR is set but the {w} {st} face resolves to {fq}")
    FONT_USED = fp
    print(f"v6style: serif face {os.path.basename(fp)}")
    _SETUP_DONE = True
    return fp


# ------------------------------------------------------------------------------------------------------ canvas
class V6Figure:
    """A figure drawn at its final size, with axes placed in mm from the top-left corner.

    F.fig      the matplotlib Figure
    F.ax(...)  a data axes at (x, y, w, h) mm, y measured downwards from the top edge
    F.cv       the mm canvas below all axes (x right, y down, 0..W x 0..H): frames, titles, glyphs
    F.top      a second mm canvas above all axes (arrows or labels that must cross a data axes)
    F.save()   check_layout + PDF/PNG/SVG
    """

    def __init__(self, height_mm: float, width_mm: float = W_FULL):
        if not _SETUP_DONE:
            setup()
        self.W, self.H = float(width_mm), float(height_mm)
        self.fig = plt.figure(figsize=(self.W * MM_IN, self.H * MM_IN))
        self.fig.patch.set_facecolor(WHITE)
        self.fig._v6 = self
        self._cv = None
        self._top = None
        self.placeholders: set[str] = set()

    def ax(self, x: float, y: float, w: float, h: float, style: str | None = "y", **kw):
        """Data axes at x, y (top-left, mm), w x h mm; style as in style_axes ('y', 'x', 'none' or None = untouched)."""
        a = self.fig.add_axes([x / self.W, 1 - (y + h) / self.H, w / self.W, h / self.H], **kw)
        if style is not None:
            style_axes(a, grid=style)
        return a

    def _canvas(self, z: float):
        a = self.fig.add_axes([0, 0, 1, 1], zorder=z)
        a.set_xlim(0, self.W)
        a.set_ylim(self.H, 0)
        a.set_autoscale_on(False)
        a.set_axis_off()
        a.patch.set_visible(False)
        a._v6_canvas = True
        return a

    @property
    def cv(self):
        if self._cv is None:
            self._cv = self._canvas(-10)
        return self._cv

    @property
    def top(self):
        if self._top is None:
            self._top = self._canvas(10)
        return self._top

    def save(self, out_dir: str, name: str, **kw):
        return save(self, out_dir, name, **kw)

    def check(self, label: str = "", **kw):
        return check_layout(self.fig, label, **kw)


def new_figure(height_mm: float, width_mm: float = W_FULL) -> V6Figure:
    return V6Figure(height_mm, width_mm)


def _fig(where):
    if isinstance(where, V6Figure):
        return where.fig
    if hasattr(where, "figure") and not isinstance(where, mpl.figure.Figure):
        return where.figure
    return where


def is_canvas(ax) -> bool:
    return bool(getattr(ax, "_v6_canvas", False))


def local_mm(ax, xa: float, ya: float, trans=None):
    """Transform from local mm (x right, y down, origin at the anchor) to display; the anchor (xa, ya) is given in
    `trans` (default ax.transData). Lets any mm-sized glyph sit on a data axes or in axes-fraction coordinates."""
    fig = ax.figure
    return Affine2D().scale(MM_IN, -MM_IN) + fig.dpi_scale_trans + ScaledTranslation(xa, ya, trans or ax.transData)


def mm_frame(ax, x: float, y: float, trans=None):
    """(transform, x0, y0) for drawing in mm: on a canvas the canvas itself, elsewhere local_mm anchored at (x, y)."""
    if trans is None and is_canvas(ax):
        return ax.transData, x, y
    if trans == "axes":
        trans = ax.transAxes
    return local_mm(ax, x, y, trans), 0.0, 0.0


def text_size_mm(fig, s: str, size: float = FS, **kw) -> tuple[float, float]:
    """Width and height (mm) of a text at its final size."""
    fig = _fig(fig)
    r = fig.canvas.get_renderer()
    t = mpl.text.Text(0, 0, s, fontsize=size, figure=fig, **kw)
    bb = t.get_window_extent(r)
    return bb.width / fig.dpi / MM_IN, bb.height / fig.dpi / MM_IN


# ------------------------------------------------------------------------------------------------------ text sizes
_MATH = re.compile(r"(?<!\\)\$(.+?)(?<!\\)\$", re.S)


def _script_depth(expr: str) -> int:
    """Deepest script level in a mathtext expression (x_a -> 1, x_{a_b} -> 2, \\frac{a}{b} -> 1)."""
    n = len(expr)

    def token(i, level):
        while i < n and expr[i] == " ":
            i += 1
        if i >= n:
            return i, level
        if expr[i] == "{":
            return group(i + 1, level)
        if expr[i] == "\\":
            j = i + 1
            while j < n and expr[j].isalpha():
                j += 1
            return (j if j > i + 1 else j + 1), level
        return i + 1, level

    def group(i, level, stop=True):
        mx = level
        while i < n:
            c = expr[i]
            if c == "}" and stop:
                return i + 1, mx
            if c == "{":
                i, m = group(i + 1, level)
                mx = max(mx, m)
                continue
            if c in "_^":
                i, m = token(i + 1, level + 1)
                mx = max(mx, m, level + 1)
                continue
            if expr.startswith("\\frac", i) or expr.startswith("\\tfrac", i):
                i += 6 if expr.startswith("\\tfrac", i) else 5
                for _ in range(2):
                    i, m = token(i, level + 1)
                    mx = max(mx, m, level + 1)
                continue
            i += 1
        return i, mx

    return group(0, 0, stop=False)[1]


def script_depth(s: str) -> int:
    """Deepest script level over all $...$ parts of a text (0 if none)."""
    return max([_script_depth(m.group(1)) for m in _MATH.finditer(s)] + [0])


def label_size(s: str, base: float = FS) -> float:
    """Font size for a text: base, raised so that its deepest script is at least FS_SCRIPT."""
    d = script_depth(s)
    return base if d == 0 else max(base, FS_SCRIPT / SHRINK ** d + 0.02)


# ------------------------------------------------------------------------------------------------------ checks
def _hidden_ticklabels(fig):
    hidden = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                loc = tk.get_loc()
                if loc is None or not (lo - 1e-12 * max(1, abs(lo)) <= loc <= hi + 1e-12 * max(1, abs(hi))):
                    hidden.add(id(tk.label1))
                    hidden.add(id(tk.label2))
    return hidden


def _text_artists(fig):
    hidden = _hidden_ticklabels(fig)
    out = []
    for t in fig.findobj(mpl.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        if getattr(t, "_v6_stamp", False) or id(t) in hidden:
            continue
        out.append(t)
    return out


_OVERLAP_TOL = float(os.environ.get("V6_OVERLAP_TOL_PX", "1.0"))


def check_layout(fig, label: str = "", allow_overlap: Iterable[tuple[str, str]] = (), floor: float = FS,
                 quiet: bool = False) -> list[str]:
    """Report text below the floor (7 pt), scripts below 6 pt, text outside the canvas and overlapping text boxes.

    Returns the list of problems (empty when the figure passes). allow_overlap: pairs of texts allowed to touch."""
    fig = _fig(fig)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    texts = _text_artists(fig)
    allow = set(allow_overlap)
    probs, boxes = [], []
    for t in texts:
        fs = t.get_fontsize()
        s = t.get_text()
        if fs < floor - 1e-6:
            probs.append(f"font {fs:.2f} pt < {floor} pt: {s!r}")
        d = script_depth(s)
        if d and fs * SHRINK ** d < FS_SCRIPT - 1e-6:
            probs.append(f"script {fs * SHRINK ** d:.2f} pt < {FS_SCRIPT} pt (base {fs:.2f} pt): {s!r}")
        bb = t.get_window_extent(r)
        if bb.x0 < -0.5 or bb.y0 < -0.5 or bb.x1 > W + 0.5 or bb.y1 > H + 0.5:
            probs.append(f"outside canvas: {s!r}")
        boxes.append((t, bb))
    for i in range(len(boxes)):
        a, ba = boxes[i]
        for j in range(i + 1, len(boxes)):
            b, bb = boxes[j]
            if ba.overlaps(bb):
                ix = min(ba.x1, bb.x1) - max(ba.x0, bb.x0)
                iy = min(ba.y1, bb.y1) - max(ba.y0, bb.y0)
                # tolerance in pixels of the check's renderer; the default 1.0 can be widened for a run under other fonts
                # (V6_OVERLAP_TOL_PX), after which the figure should be inspected by eye
                if ix > _OVERLAP_TOL and iy > _OVERLAP_TOL:
                    pair = (a.get_text(), b.get_text())
                    if pair in allow or pair[::-1] in allow:
                        continue
                    probs.append(f"overlap ({ix:.1f} x {iy:.1f} px): {pair[0]!r} / {pair[1]!r}")
    if not quiet:
        for p in probs:
            print(f"LAYOUT {label}: {p}")
        if not probs:
            print(f"layout {label}: {len(texts)} text items, none below {floor} pt, scripts >= {FS_SCRIPT} pt, "
                  f"none outside, no overlap")
    return probs


def pdf_fonts(path: str) -> list[str]:
    """Font names embedded in a PDF written by matplotlib (font dictionaries are not compressed)."""
    with open(path, "rb") as fh:
        data = fh.read()
    return sorted(set(m.decode("latin-1") for m in re.findall(rb"/BaseFont\s*/([A-Za-z0-9+\-_,]+)", data)))


# placeholder thumbnails (v6glyphs.thumb registers every synthetic image it returns)
PLACEHOLDERS: set[str] = set()


def note_placeholder(name: str, fig=None) -> None:
    PLACEHOLDERS.add(name)
    if fig is not None and isinstance(getattr(_fig(fig), "_v6", None), V6Figure):
        _fig(fig)._v6.placeholders.add(name)


def save(fig, out_dir: str, name: str, png_dir: str | None = None, svg_dir: str | None = None,
         allow_overlap: Iterable[tuple[str, str]] = (), allow_placeholder: bool = False, strict: bool = True,
         check_width: bool = True, check: bool = True) -> str:
    """check_layout, then write <name>.pdf (vector, fonts embedded), <name>.png (300 dpi, white) and <name>.svg.

    PNG and SVG go to out_dir unless png_dir / svg_dir are given. Refuses: a width other than W_FULL or W_COL
    (check_width); layout problems and foreign fonts (strict); a figure that used a placeholder thumbnail unless the
    name ends in '_placeholder' or allow_placeholder=True."""
    f = _fig(fig)
    wmm = f.get_figwidth() / MM_IN
    if check_width and not (abs(wmm - W_FULL) < 0.05 or abs(wmm - W_COL) < 0.05):
        raise SystemExit(f"{name}: width {wmm:.2f} mm is neither {W_FULL} nor {W_COL} mm")
    used = set(PLACEHOLDERS)
    if isinstance(getattr(f, "_v6", None), V6Figure):
        used |= f._v6.placeholders
    if used and not name.endswith("_placeholder") and not allow_placeholder:
        raise SystemExit(f"{name}: synthetic placeholder thumbnails were used ({', '.join(sorted(used))}); "
                         f"name the output '<name>_placeholder' or supply real thumbnails (V6_THUMBS)")
    if check:
        probs = check_layout(f, name, allow_overlap=allow_overlap)
        if probs and strict:
            raise SystemExit(f"{name}: {len(probs)} layout problem(s); nothing written")
    os.makedirs(out_dir, exist_ok=True)
    pdf = os.path.join(out_dir, name + ".pdf")
    f.savefig(pdf, format="pdf", metadata={"CreationDate": None, "Creator": "matplotlib (paper/if_v6/figures/src)"})
    fonts = pdf_fonts(pdf)
    bad = [x for x in fonts if not _FONT_OK.search(x)]
    print(f"wrote {pdf}  fonts: {', '.join(fonts)}")
    if WATCH.msgs:
        for m in sorted(set(WATCH.msgs)):
            print(f"FONT FALLBACK {name}: {m}")
    if bad and strict:
        os.remove(pdf)
        raise SystemExit(f"{name}: unexpected fonts embedded {bad}; PDF removed")
    pd_ = png_dir or out_dir
    os.makedirs(pd_, exist_ok=True)
    png = os.path.join(pd_, name + ".png")
    f.savefig(png, format="png", dpi=300, facecolor=WHITE)
    sd = svg_dir or out_dir
    os.makedirs(sd, exist_ok=True)
    svg = os.path.join(sd, name + ".svg")
    f.savefig(svg, format="svg", metadata={"Date": None})
    print(f"wrote {png} and {svg}")
    return pdf


# ------------------------------------------------------------------------------------------------------ DRY RUN
DRY_PAT = re.compile(r"DRY\s*RUN", re.I)


def load_cells(path: str, allow_dry_run: bool = False):
    """Read a cell-level table; refuse a DRY RUN table unless allow_dry_run. Returns (frame, is_dry_run)."""
    import pandas as pd
    if os.path.basename(path).endswith("_cases.csv"):
        raise SystemExit(f"{path}: per-case files are never read by a figure script")
    if not os.path.isfile(path):
        raise SystemExit(f"table not found: {path}")
    d = pd.read_csv(path)
    if "label" not in d.columns:
        raise SystemExit(f"{path}: no 'label' column; refusing a table whose status cannot be checked")
    labels = sorted(set(map(str, d["label"].dropna().unique())))
    dry = any(DRY_PAT.search(s) for s in labels)
    if dry and not allow_dry_run:
        raise SystemExit(f"{path}: label says {labels}; refusing a DRY RUN table (use --allow-dry-run to develop)")
    print(f"read {path}: {len(d)} rows, label {labels}")
    return d, dry


def read_json_checked(path: str, allow_dry_run: bool = False):
    """Read a results JSON; refuse it when its label (top level or meta) says DRY RUN. Returns (dict, is_dry_run)."""
    with open(path) as fh:
        j = json.load(fh)
    lab = str(j.get("label", "")) + " " + str(j.get("meta", {}).get("label", "") if isinstance(j.get("meta"), dict)
                                              else "")
    dry = bool(DRY_PAT.search(lab))
    if dry and not allow_dry_run:
        raise SystemExit(f"{path}: label says DRY RUN; refusing (use --allow-dry-run to develop)")
    print(f"read {path}: label {lab.strip()!r}")
    return j, dry


def stamp_dry_run(fig, axes=None):
    """Diagonal grey 'DRY RUN' across every given axes (default: every non-canvas axes)."""
    f = _fig(fig)
    for ax in axes if axes is not None else [a for a in f.axes if not is_canvas(a)]:
        t = ax.text(0.5, 0.5, "DRY RUN", transform=ax.transAxes, rotation=30, ha="center", va="center",
                    fontsize=24, color="#9E9E9E", alpha=0.45, fontweight="bold", zorder=50, clip_on=False)
        t._v6_stamp = True


def refuse_repo_out(out_dir: str, dry: bool) -> None:
    """A figure made from a DRY RUN table is never written into the repository."""
    if dry and os.path.abspath(out_dir).startswith(ROOT + os.sep):
        raise SystemExit(f"refusing to write a DRY RUN figure into the repository ({out_dir})")


# ------------------------------------------------------------------------------------------------------ axes look
def style_axes(ax, grid: str | None = "y") -> None:
    """Left and bottom spines only, inward ticks, faint grid on the value axis ('y', 'x', 'both' or 'none')."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_axisbelow(True)
    if grid in ("y", "both"):
        ax.yaxis.grid(True, color=GRID, lw=0.4, zorder=0)
    if grid in ("x", "both"):
        ax.xaxis.grid(True, color=GRID, lw=0.4, zorder=0)


def panel_title(where, x: float = 0.0, y: float = 0.0, letter: str = "a", title: str = "",
                bold_title: bool = False, size: float = FS_TITLE, color: str = INK):
    """Bold '(a)' followed by a descriptive title.

    where = V6Figure: (x, y) is the top-left of the text in canvas mm.
    where = Axes: (x, y) is an offset in mm from the axes' top-left corner (y down; default places the title just
    above the axes, flush with its left edge). Returns the x end (mm) of the title in the same frame."""
    if isinstance(where, V6Figure):
        ax, T, x0, y0, va = where.cv, where.cv.transData, x, y, "top"
    else:
        ax = where
        T, x0, y0 = local_mm(ax, 0, 1, ax.transAxes), x, (y if y else -1.4)
        va = "bottom" if not y else "top"
    lt = f"({letter})"
    wl, _ = text_size_mm(ax.figure, lt, size, fontweight="bold")
    ax.text(x0, y0, lt, transform=T, fontsize=size, fontweight="bold", ha="left", va=va, color=color, clip_on=False)
    xe = x0 + wl
    if title:
        ax.text(x0 + wl + 1.2, y0, title, transform=T, fontsize=size, fontweight="bold" if bold_title else "normal",
                ha="left", va=va, color=color, clip_on=False)
        xe += 1.2 + text_size_mm(ax.figure, title, size, fontweight="bold" if bold_title else "normal")[0]
    return xe


def panel_title_bold(where, x: float = 0.0, y: float = 0.0, letter: str = "a", title: str = "",
                     size: float = FS_TITLE, color: str = INK):
    """The one panel-title convention: bold '(a)' and a bold descriptive title.

    Same placement rules and return value as panel_title(): on a V6Figure (x, y) is the top-left in canvas mm; on an
    Axes it is an offset in mm from the axes' top-left corner (default: just above the axes, flush left). Grey frames
    (framed_panel) are used only for schematic panels; data panels call this helper and have no frame."""
    return panel_title(where, x, y, letter, title, bold_title=True, size=size, color=color)


# one colour logic for "ACORN relative to a comparator": ACORN's dark red where ACORN's error is lower,
# white at no difference, neutral grey where it is higher. The map runs from red (0.0) through white (0.5) to grey
# (1.0); use it with a norm centred on "no difference" (diverging_norm). For a quantity where LOW means lower ACORN
# error (difference ACORN minus comparator, ratio ACORN / comparator) use DIVERGING_ACORN; for a quantity where HIGH
# means lower ACORN error ("error reduction, %", positive = better) use DIVERGING_ACORN_R. Sequential maps stay only
# for "error relative to the complete-source change" (Fig. 4d).
DIV_GOOD = "#8B1A1A"        # = EST_COL["acorn"]
DIV_BAD = "#6E6E6E"         # neutral grey (darker than the as-acquired grey so that the far end stays readable)
DIVERGING_ACORN = mpl.colors.LinearSegmentedColormap.from_list(
    "diverging_acorn", [(0.0, DIV_GOOD), (0.25, mix(DIV_GOOD, WHITE, 0.45)), (0.5, WHITE),
                        (0.75, mix(DIV_BAD, WHITE, 0.55)), (1.0, DIV_BAD)], N=257)
DIVERGING_ACORN_R = DIVERGING_ACORN.reversed(name="diverging_acorn_r")
for _cm in (DIVERGING_ACORN, DIVERGING_ACORN_R):
    _cm.set_bad(WHITE)
    try:
        mpl.colormaps.register(_cm)
    except Exception:  # pragma: no cover  (already registered on a re-import)
        pass


def diverging_norm(vmin: float, vcenter: float, vmax: float):
    """Norm for DIVERGING_ACORN(_R): vcenter ('no difference', e.g. 0 % or a ratio of 1) maps to white; the two
    sides are scaled separately so that the colour of a value does not depend on the other side's range."""
    return mpl.colors.TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)


# lighter marking of the settings without the defining source: a 0.6 pt dark-grey frame inside the cell
FRAME_DEF_COL = "#3C3C3C"
FRAME_DEF_LW = 0.6


def frame_defining(ax, x: float, y: float, w: float = 1.0, h: float = 1.0, inset: float = 0.05,
                   color: str = FRAME_DEF_COL, lw: float = FRAME_DEF_LW, ls="-", trans=None, zorder: float = 4):
    """Mark one setting without the region's defining source: a thin dark-grey frame drawn `inset` inside the box
    (x, y, w, h), in data coordinates of ax (heat cells are 1 x 1) or in `trans`. Returns the Rectangle."""
    p = Rectangle((x + inset, y + inset), w - 2 * inset, h - 2 * inset, fc="none", ec=color, lw=lw, ls=ls,
                  zorder=zorder, transform=trans or ax.transData, clip_on=False)
    ax.add_patch(p) if trans is None else ax.add_artist(p)
    return p


def framed_panel(F: V6Figure, x: float, y: float, w: float, h: float, letter: str | None = None, title: str = "",
                 header: float = 5.2, pad: float = 1.6, fc: str = WHITE, ec: str = FRAME, r: float = 1.0,
                 bold_title: bool = True):
    """Light-grey rounded frame with '(a) Title' inside its top-left corner, drawn on the canvas below the axes.

    Returns the inner box (x, y, w, h) in mm, below the header and inside the padding, for the panel's content."""
    F.cv.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=LW,
                                  transform=F.cv.transData, clip_on=False, zorder=0))
    if letter is not None or title:
        if letter is not None:
            panel_title(F, x + 1.5, y + 1.1, letter, title, bold_title=bold_title)
        else:
            F.cv.text(x + 1.5, y + 1.1, title, fontsize=FS_TITLE, fontweight="bold" if bold_title else "normal",
                      ha="left", va="top")
        return (x + pad, y + header, w - 2 * pad, h - header - pad)
    return (x + pad, y + pad, w - 2 * pad, h - 2 * pad)


def tag(ax, s: str, x: float = 1.0, y: float = 1.0, ha: str = "right", va: str = "bottom"):
    """Italic grey data-role tag at the top right of an axes (e.g. 'BraTS 2024 GLI, test role, 168 pairs')."""
    return ax.text(x, y, s, transform=ax.transAxes, ha=ha, va=va, fontsize=FS, style="italic", color=GREY_TXT,
                   clip_on=False)


# ------------------------------------------------------------------------------------------------------ source glyph
def _glyph_at(ax, T, x0, y0, subset, sq=1.6, gap=0.3, style="dark", absent="white", lw=0.4, zorder=5,
              highlight=None):
    """Draw the four-square glyph in an mm frame T (left edge x0, centre y0)."""
    present = set(subset.split("+")) if isinstance(subset, str) else set(subset)
    for j, s in enumerate(SOURCES):
        xx = x0 + j * (sq + gap)
        if s in present:
            fc = {"dark": "#3C3C3C", "source": SOURCE_STRONG[s], "tint": SOURCE_TINT[s]}[style]
            p = Rectangle((xx, y0 - sq / 2), sq, sq, fc=fc, ec=EDGE, lw=lw, transform=T, clip_on=False, zorder=zorder)
        elif absent == "dashed":
            p = Rectangle((xx, y0 - sq / 2), sq, sq, fc="none", ec=GHOST, lw=lw, ls=(0, (1.5, 1.0)), transform=T,
                          clip_on=False, zorder=zorder)
        else:
            p = Rectangle((xx, y0 - sq / 2), sq, sq, fc=WHITE, ec=EDGE, lw=lw, transform=T, clip_on=False,
                          zorder=zorder)
        ax.add_artist(p)
        if highlight == s:
            ax.add_artist(Rectangle((xx, y0 - sq / 2), sq, sq, fc="none", ec=INK, lw=0.9, transform=T, clip_on=False,
                                    zorder=zorder + 0.1))


def subset_glyph(ax, x: float, y: float, subset: str | Iterable[str], sq: float = 1.6, gap: float = 0.3,
                 style: str = "dark", trans=None, lw: float = 0.4, absent: str = "white", zorder: float = 5,
                 highlight: str | None = None) -> float:
    """Four squares t1n, t1c, t2w, t2f (filled = present); left edge x, vertical centre y. Returns the width (mm).

    On a canvas (x, y) are mm; on a data axes (x, y) are data coordinates of the anchor (or axes fraction with
    trans='axes') and the squares keep their size in mm. style 'dark' (#3C3C3C fills), 'source' (each
    source's strong colour) or 'tint'. absent 'white' (empty square) or 'dashed' (dashed grey ghost).
    highlight: a source drawn with a 0.9 pt black outline (e.g. the region's defining source)."""
    T, x0, y0 = mm_frame(ax, x, y, trans)
    _glyph_at(ax, T, x0, y0, subset, sq, gap, style, absent, lw, zorder, highlight)
    return 4 * sq + 3 * gap


def glyph_width(sq: float = 1.6, gap: float = 0.3) -> float:
    return 4 * sq + 3 * gap


# ------------------------------------------------------------------------------------------------------ data helpers
def bar_ci(ax, x: float, h: float, lo: float | None = None, hi: float | None = None, color: str = "#7F7F7F",
           width: float = 0.7, style: str = "solid", hatch: str = "////", tint: float = 0.55, zorder: float = 2,
           horizontal: bool = False):
    """Bar with a dark edge: style 'solid' (tinted fill), 'hatch' (white with hatching in the colour), 'hollow'
    (white) or 'dark' (full colour); plus a thin black 95 % interval when lo and hi are given."""
    fc = {"solid": lighten(color, tint), "hatch": WHITE, "hollow": WHITE, "dark": color}[style]
    kw = dict(color=fc, edgecolor=color, linewidth=LW, zorder=zorder, hatch=hatch if style == "hatch" else None)
    if horizontal:
        b = ax.barh(x, h, height=width, **kw)
    else:
        b = ax.bar(x, h, width=width, **kw)
    if lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi):
        if horizontal:
            ax.errorbar(h, x, xerr=[[h - lo], [hi - h]], fmt="none", ecolor=INK, elinewidth=LW_CI, capsize=CAPSIZE,
                        capthick=LW_CI, zorder=zorder + 1)
        else:
            ax.errorbar(x, h, yerr=[[h - lo], [hi - h]], fmt="none", ecolor=INK, elinewidth=LW_CI, capsize=CAPSIZE,
                        capthick=LW_CI, zorder=zorder + 1)
    return b


def dot_ci(ax, x: float, y: float, lo: float | None = None, hi: float | None = None, color: str = INK,
           marker: str = "o", filled: bool = True, ms: float = 3.6, horizontal: bool = False, zorder: float = 3,
           lw: float = LW_CI):
    """A point with its 95 % interval (vertical by default; horizontal=True for forest-type rows)."""
    if lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi):
        if horizontal:
            ax.plot([lo, hi], [y, y], color=color, lw=lw, zorder=zorder, solid_capstyle="butt")
        else:
            ax.plot([x, x], [lo, hi], color=color, lw=lw, zorder=zorder, solid_capstyle="butt")
    ax.plot([x], [y], ls="none", marker=marker, ms=ms * math.sqrt(AREA.get(marker, 1.0)), mec=color,
            mfc=color if filled else WHITE, mew=0.7, zorder=zorder + 0.5)


def fmt_num(v: float, fmt: str = "{:.1f}") -> str:
    """Format with a typographic minus."""
    return fmt.format(v).replace("-", MINUS)


def value_label(ax, x: float, y: float, value, fmt: str = "{:.1f}", rotation: float = 0, pad: float = 0.6,
                size: float = FS, color: str = INK, below: bool = False):
    """The value of a bar printed above (or below) its top or upper interval end (x, y in data), pad in mm."""
    s = value if isinstance(value, str) else fmt_num(value, fmt)
    T = offset_copy(ax.transData, fig=ax.figure, x=0, y=(-pad if below else pad) * MM_IN, units="inches")
    va = "top" if below else "bottom"
    return ax.text(x, y, s, transform=T, rotation=rotation, ha="center", va=va if rotation == 0 else va,
                   fontsize=size, color=color, clip_on=False, rotation_mode="anchor" if rotation == 0 else "default")


def _ci_text(e, lo, hi, fmt):
    # the paper's one convention: "e (lo–hi)", with "to" when a bound is negative
    sep = " to " if (lo < 0 or hi < 0) else "–"
    return f"{fmt_num(e, fmt)} ({fmt_num(lo, fmt)}{sep}{fmt_num(hi, fmt)})"


def forest(ax, rows: Sequence[dict], ref: float | None = 0.0, xlabel: str | None = None, fmt: str = "{:.1f}",
           est_col: bool = True, est_header: str | None = None, label_pad: float = 1.2, col_pad: float = 2.0,
           ms: float = 3.6, sub_gap: float = 0.22, xlim: tuple[float, float] | None = None, log: bool = False,
           header_style: str = "italic", glyph_sq: float = 1.5, size: float = FS) -> dict:
    """Forest plot: one point and 95 % interval per row, group headers, reference line, estimate column at the right.

    rows: dicts, top to bottom, one of
      {"header": "Group title"}
      {"label": str, "est": e, "lo": l, "hi": h, "color": c, "marker": "o", "glyph": subset (optional),
       "text": str (optional, replaces the estimate text), "bold": bool}
      {"label": str, "points": [{"est", "lo", "hi", "color", "marker"}, ...]}  several series, offset vertically;
       the estimate column prints the first point unless a point has "show": True.
    A marker is filled when its interval excludes `ref`, hollow otherwise (always filled when ref is None).
    Returns {"y": [row y], "label_x_mm": left edge of the label column}."""
    fig = ax.figure
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_yticks([])
    ax.tick_params(axis="y", length=0)
    if log:
        ax.set_xscale("log")
    n = len(rows)
    ys = [-float(i) for i in range(n)]
    ax.set_ylim(-n + 0.5, 1.4 if (est_col and est_header) else 0.6)   # a header row inside the axes
    if ref is not None:
        ax.plot([ref, ref], [-n + 0.5, 0.6], color=REFLINE, lw=0.5, ls=(0, (3, 2)), zorder=1)
    bl = blended_transform_factory(ax.transAxes, ax.transData)
    has_glyph = any("glyph" in r for r in rows)
    gw = glyph_width(glyph_sq, 0.25) + 1.0 if has_glyph else 0.0
    Tl = offset_copy(bl, fig=fig, x=-(label_pad + gw) * MM_IN, y=0, units="inches")
    Tr = offset_copy(bl, fig=fig, x=col_pad * MM_IN, y=0, units="inches")
    widths = [text_size_mm(fig, r["label"], size)[0] for r in rows if r.get("label")]
    lw_max = max(widths) if widths else 0.0
    Th = offset_copy(bl, fig=fig, x=-(label_pad + gw + lw_max) * MM_IN, y=0, units="inches")

    def excl(lo, hi):
        if ref is None:
            return True
        return lo > ref or hi < ref

    for y, r in zip(ys, rows):
        if "header" in r:
            ax.text(0, y, r["header"], transform=Th, ha="left", va="center", fontsize=size, style=header_style,
                    clip_on=False)
            continue
        if r.get("label"):
            ax.text(0, y, r["label"], transform=Tl, ha="right", va="center", fontsize=size,
                    fontweight="bold" if r.get("bold") else "normal", clip_on=False)
        if r.get("glyph"):
            _glyph_at(ax, local_mm(ax, 0, y, bl), -(label_pad + gw) + 1.0, 0, r["glyph"], glyph_sq, 0.25,
                      highlight=r.get("highlight"))
        pts = r.get("points") or [r]
        k = len(pts)
        shown = [p for p in pts if p.get("show")] or [pts[0]]
        for i, p in enumerate(pts):
            yy = y + (k - 1) / 2 * sub_gap - i * sub_gap
            if p.get("est") is None or not np.isfinite(p["est"]):
                continue
            c = p.get("color", INK)
            dot_ci(ax, p["est"], yy, p.get("lo"), p.get("hi"), color=c, marker=p.get("marker", "o"),
                   filled=excl(p.get("lo", p["est"]), p.get("hi", p["est"])), ms=ms, horizontal=True)
        if est_col:
            p = shown[0]
            s = r.get("text") or (_ci_text(p["est"], p["lo"], p["hi"], fmt) if p.get("est") is not None and
                                  p.get("lo") is not None else "")
            if s:
                ax.text(1, y, s, transform=Tr, ha="left", va="center", fontsize=size, clip_on=False)
    if est_col and est_header:
        ax.text(1, 0.95, est_header, transform=Tr, ha="left", va="center", fontsize=size, clip_on=False)
    if xlim:
        ax.set_xlim(*xlim)
    if xlabel:
        ax.set_xlabel(xlabel)
    return {"y": ys, "label_x_mm": -(label_pad + gw + lw_max)}


def _lum(c) -> float:
    r, g, b = to_rgb(c)
    f = lambda v: v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4  # noqa: E731
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


def heat_table(ax, M, row_labels: Sequence[str] | None = None, col_labels: Sequence[str] | None = None,
               row_glyphs: Sequence[str] | None = None, fmt: str = "{:.2f}", cmap="Blues", norm=None,
               vmin: float | None = None, vmax: float | None = None, text=None, outline=None, marks=None,
               col_gaps: Iterable[int] = (), row_gaps: Iterable[int] = (), gap: float = 0.35,
               col_groups: Sequence[tuple[str, int, int]] | None = None, size: float = FS, label_pad: float = 1.0,
               glyph_sq: float = 1.5, glyph_highlight=None, nan_text: str = "–", col_rotation: float = 0,
               cell_edge: str = WHITE) -> dict:
    """Matrix of shaded cells with the number printed in every cell (text colour chosen for contrast).

    M (rows x cols) with NaN for an empty cell; text: optional matrix of strings replacing fmt; outline: boolean
    matrix of cells marked with frame_defining (0.6 pt dark grey); marks: matrix of +1 / -1 / 0 drawing a small up / down triangle
    in the cell's upper-right corner; col_gaps / row_gaps: indices after which a gap of `gap` cells is left;
    col_groups: (label, first, last) headers above the column labels; row_glyphs: subsets drawn as four-square glyphs
    left of the rows; glyph_highlight(row index, subset) -> source to outline, or None. Returns cell centres."""
    M = np.asarray(M, float)
    nr, nc = M.shape
    fig = ax.figure
    cg, rg = set(col_gaps), set(row_gaps)
    xs = np.array([j + gap * sum(1 for g in cg if g < j) for j in range(nc)], float)
    ys = np.array([i + gap * sum(1 for g in rg if g < i) for i in range(nr)], float)
    if norm is None:
        finite = M[np.isfinite(M)]
        lo = vmin if vmin is not None else (finite.min() if finite.size else 0)
        hi = vmax if vmax is not None else (finite.max() if finite.size else 1)
        norm = mpl.colors.Normalize(lo, hi)
    cmap = mpl.colormaps[cmap] if isinstance(cmap, str) else cmap
    ax.set_xlim(-0.02, xs[-1] + 1.02)
    ax.set_ylim(ys[-1] + 1.02, -0.02)
    ax.set_axis_off()
    for i in range(nr):
        for j in range(nc):
            v = M[i, j]
            fc = WHITE if not np.isfinite(v) else to_hex(cmap(norm(v)))
            ax.add_patch(Rectangle((xs[j], ys[i]), 1, 1, fc=fc, ec=cell_edge, lw=0.6, zorder=1))
            s = text[i][j] if text is not None else (fmt_num(v, fmt) if np.isfinite(v) else nan_text)
            tc = WHITE if np.isfinite(v) and _lum(fc) < 0.30 else (GREY_TXT if not np.isfinite(v) else INK)
            ax.text(xs[j] + 0.5, ys[i] + 0.53, s, ha="center", va="center", fontsize=size, color=tc, zorder=3)
            if outline is not None and outline[i][j]:
                frame_defining(ax, xs[j], ys[i])          # 0.6 pt dark-grey frame
            if marks is not None and marks[i][j]:
                up = marks[i][j] > 0
                Tm = local_mm(ax, xs[j] + 1, ys[i])
                ax.plot([-0.75], [0.8], transform=Tm, ls="none", marker="^" if up else "v", ms=2.6,
                        mfc=tc, mec=tc, mew=0, zorder=5, clip_on=False)
    gw = glyph_width(glyph_sq, 0.25) if row_glyphs is not None else 0.0
    if row_labels is not None:
        for i, s in enumerate(row_labels):
            T = local_mm(ax, xs[0], ys[i] + 0.5)
            ax.text(-(label_pad + (gw + 1.0 if gw else 0)), 0, s, transform=T, ha="right", va="center",
                    fontsize=size, clip_on=False)
    if row_glyphs is not None:
        for i, sub in enumerate(row_glyphs):
            hl = glyph_highlight(i, sub) if glyph_highlight else None
            _glyph_at(ax, local_mm(ax, xs[0], ys[i] + 0.5), -(label_pad + gw), 0, sub, glyph_sq, 0.25,
                      highlight=hl)
    top_mm = 0.0
    if col_labels is not None:
        hmax = 0.0
        for j, s in enumerate(col_labels):
            T = local_mm(ax, xs[j] + 0.5, ys[0])
            t = ax.text(0, -0.8, s, transform=T, ha="center" if not col_rotation else "left", va="bottom",
                        rotation=col_rotation, rotation_mode="anchor", fontsize=size, clip_on=False)
            hmax = max(hmax, text_size_mm(fig, s, size, rotation=col_rotation)[1])
        top_mm = 0.8 + hmax
    if col_groups:
        for lab, a, b in col_groups:
            xm = (xs[a] + xs[b] + 1) / 2
            T = local_mm(ax, xm, ys[0])
            ax.text(0, -(top_mm + 1.6), lab, transform=T, ha="center", va="bottom", fontsize=size, clip_on=False)
            x0d, x1d = xs[a] + 0.08, xs[b] + 0.92
            ax.add_artist(Line2D([x0d, x1d], [ys[0], ys[0]], color=EDGE, lw=0.5, clip_on=False,
                                 transform=offset_copy(ax.transData, fig=fig, x=0, y=(top_mm + 1.0) * MM_IN,
                                                       units="inches")))
    return {"x": xs + 0.5, "y": ys + 0.5, "norm": norm, "cmap": cmap}


def plain_log_ticks(ax, axis: str = "both", fmt: str = "{:g}") -> None:
    """Label a log axis with plain numbers (0.1, 1, 10) instead of 10^k: mathtext powers at 7 pt would put the
    exponent below 6 pt. Minor tick labels are switched off."""
    from matplotlib.ticker import FuncFormatter, NullFormatter
    f = FuncFormatter(lambda v, _: fmt_num(v, fmt))
    for a in ((ax.xaxis,) if axis == "x" else (ax.yaxis,) if axis == "y" else (ax.xaxis, ax.yaxis)):
        a.set_major_formatter(f)
        a.set_minor_formatter(NullFormatter())


def colorbar_mm(F: V6Figure, x: float, y: float, w: float, h: float, cmap, norm, label: str | None = None,
                ticks: Sequence[float] | None = None, fmt: str = "{:g}", orientation: str = "horizontal"):
    """A thin colour bar axes at (x, y, w, h) mm."""
    cax = F.ax(x, y, w, h, style=None)
    cb = F.fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation=orientation)
    cb.outline.set_linewidth(0.4)
    if ticks is not None:
        cb.set_ticks(list(ticks))
        cb.set_ticklabels([fmt_num(t, fmt) for t in ticks])
    cb.ax.tick_params(length=1.6, width=0.4)
    if label:
        cb.set_label(label)
    return cb


def marginal_hist(ax, x, y, bins: int = 24, size: float = 6.0, pad: float = 0.6, color: str = "#7F7F7F",
                  groups: Sequence[tuple[np.ndarray, np.ndarray, str]] | None = None, tint: float = 0.45):
    """Histograms of x (above) and y (right of) a scatter axes, size and pad in mm; log bins on log axes.

    groups: optional [(x_i, y_i, colour)] drawn stacked instead of one grey histogram. Returns (ax_top, ax_right)."""
    fig = ax.figure
    pos = ax.get_position()
    Wmm, Hmm = fig.get_figwidth() / MM_IN, fig.get_figheight() / MM_IN
    at = fig.add_axes([pos.x0, pos.y1 + pad / Hmm, pos.width, size / Hmm])
    ar = fig.add_axes([pos.x1 + pad / Wmm, pos.y0, size / Wmm, pos.height])

    def edges(v, scale, lim):
        lo, hi = lim
        return np.logspace(np.log10(lo), np.log10(hi), bins + 1) if scale == "log" else np.linspace(lo, hi, bins + 1)

    ex = edges(x, ax.get_xscale(), ax.get_xlim())
    ey = edges(y, ax.get_yscale(), ax.get_ylim())
    sets = groups or [(np.asarray(x), np.asarray(y), color)]
    bx = np.zeros(len(ex) - 1)
    by = np.zeros(len(ey) - 1)
    for gx, gy, c in sets:                       # stacked by hand: same output on matplotlib 3.10 and 3.11
        hx, _ = np.histogram(np.asarray(gx, float), bins=ex)
        hy, _ = np.histogram(np.asarray(gy, float), bins=ey)
        at.bar(ex[:-1], hx, width=np.diff(ex), bottom=bx, align="edge", color=lighten(c, tint), edgecolor=c,
               linewidth=0.3)
        ar.barh(ey[:-1], hy, height=np.diff(ey), left=by, align="edge", color=lighten(c, tint), edgecolor=c,
                linewidth=0.3)
        bx += hx
        by += hy
    at.set_xscale(ax.get_xscale())
    ar.set_yscale(ax.get_yscale())
    at.set_xlim(ax.get_xlim())
    ar.set_ylim(ax.get_ylim())
    for a, keep in ((at, "bottom"), (ar, "left")):
        for s in ("top", "right", "left", "bottom"):
            a.spines[s].set_visible(s == keep)
            a.spines[s].set_linewidth(0.4)
        a.set_xticks([])
        a.set_yticks([])
        a.minorticks_off()
        a.patch.set_visible(False)
    return at, ar


def legend_strip(ax, x: float, y: float, items: Sequence[dict], size: float = FS, gap: float = 3.0,
                 sym_w: float = 3.6, max_width: float | None = None, row_h: float = 3.6, trans=None) -> tuple:
    """A row (wrapping at max_width mm) of legend entries drawn in mm, starting at (x, y) = left, vertical centre.

    On a canvas (x, y) are mm; on another axes they are data coordinates (or axes fraction with trans='axes').
    items: dicts with "label" and "kind":
      "marker" (marker, color, filled=True, ms), "line" (color, ls, lw), "patch" (color, style='solid'|'hatch'|
      'hollow'|'dark'), "ci" (marker with a horizontal interval), "glyph" (subset), "region" (region key),
      "text" (label only, e.g. a heading in italics with style='italic').
    Returns (x_end, y_end) in mm of the frame."""
    T, x0, y0 = mm_frame(ax, x, y, trans)
    fig = ax.figure
    cx, cy = x0, y0
    for it in items:
        kind = it.get("kind", "marker")
        lab = it.get("label", "")
        fstyle = it.get("style", "normal") if kind == "text" else "normal"
        lw_txt = text_size_mm(fig, lab, size, style=fstyle)[0] if lab else 0.0
        sw = 0.0 if kind == "text" else (glyph_width(1.4, 0.25) if kind == "glyph" else sym_w)
        need = sw + (0.9 if sw else 0) + lw_txt
        if max_width is not None and cx > x0 and cx + need > x0 + max_width:
            cx, cy = x0, cy + row_h
        c = it.get("color", INK)
        if kind in ("marker", "region", "ci"):
            mk = it.get("marker", REGION_MARKER.get(it.get("region", ""), "o"))
            if kind == "region":
                c = REGION_COL[it["region"]]
            if kind == "ci":
                ax.add_artist(Line2D([cx, cx + sw], [cy, cy], color=c, lw=LW_CI, transform=T, clip_on=False))
            ms = it.get("ms", 3.6) * math.sqrt(AREA.get(mk, 1.0))
            ax.add_artist(Line2D([cx + sw / 2], [cy], ls="none", marker=mk, ms=ms, mec=c,
                                 mfc=c if it.get("filled", True) else WHITE, mew=0.7, transform=T, clip_on=False))
        elif kind == "line":
            ax.add_artist(Line2D([cx, cx + sw], [cy, cy], color=c, lw=it.get("lw", 0.9), ls=it.get("ls", "-"),
                                 transform=T, clip_on=False))
        elif kind == "patch":
            st = it.get("style", "solid")
            fc = {"solid": lighten(c, 0.55), "hatch": WHITE, "hollow": WHITE, "dark": c}[st]
            ax.add_artist(Rectangle((cx, cy - 1.1), sw, 2.2, fc=fc, ec=c, lw=LW,
                                    hatch=it.get("hatch", "////") if st == "hatch" else None, transform=T,
                                    clip_on=False))
        elif kind == "glyph":
            _glyph_at(ax, T, cx, cy, it["subset"], 1.4, 0.25)
        if lab:
            ax.text(cx + sw + (0.9 if sw else 0), cy, lab, transform=T, ha="left", va="center", fontsize=size,
                    style=fstyle, color=it.get("text_color", INK),
                    clip_on=False)
        cx += need + gap
    return cx - gap, cy

