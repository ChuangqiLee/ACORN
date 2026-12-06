"""Schematic glyphs of the figures, drawn with matplotlib in mm on a v6style canvas.

Coordinates: mm with the origin at the top-left and y pointing down (the frame of V6Figure.cv / V6Figure.top). Every function takes the canvas axes first; `trans` may give another mm frame (for example
v6style.local_mm(ax, x, y) to place a glyph on a data axes). Look: flat fills, dark outlines about 0.5 pt, no gradients,
no shadows. Face rule of the 3D blocks (faces()): front = light tint, top = tint mixed with white, side = tint mixed
with the base colour, edge = base colour.

Contents
  primitives  poly, line, rect, ellipse, label
  3D blocks   faces, cuboid, tilted_cuboid, prism, block, chip, feature_pyramid
  images      thumb, image_tile, volume
  scene       Cam, slab_scene (slab stacks per source with their own spacing and tilt, lesion ellipsoid cut by them)
  flow        arrow (data / train / plain), stop_grad, op (+, x, sigma, dot, text), switch
  boxes       subbox (rounded sub-box with a header tag), formula_box
  sources     source_glyph (four squares), subset_lattice (Hasse diagram of the 15 configurations), lattice
  insets      parabola, bar_triple, dot_row, curve_tile
  ghost       ghost(ax, fn, ...) draws any glyph as a dashed grey outline (a withheld source)
"""
from __future__ import annotations

import math
import os
import re
import zlib
from typing import Callable, Iterable, Sequence

import numpy as np
import matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, FancyBboxPatch, Polygon, Rectangle
from matplotlib.collections import PathCollection

import v6style as S

LW = S.LW
DASH = (0, (3.0, 2.0))
DOT = (0, (1.2, 1.2))


# ---------------------------------------------------------------------------------------------------- primitives
def _T(ax, trans):
    return trans if trans is not None else ax.transData


def poly(ax, pts, fc="none", ec=S.EDGE, lw=LW, ls="-", alpha=None, z=2, closed=True, trans=None, join="round"):
    """Filled polygon (closed) or polyline (closed=False) in mm."""
    if closed:
        p = Polygon(np.asarray(pts, float), closed=True, fc=fc, ec=ec if ec else "none", lw=lw if ec else 0, ls=ls,
                    alpha=alpha, zorder=z, transform=_T(ax, trans), clip_on=False, joinstyle=join)
        ax.add_artist(p)
        return p
    xy = np.asarray(pts, float)
    ln = Line2D(xy[:, 0], xy[:, 1], color=ec, lw=lw, ls=ls, alpha=alpha, zorder=z, transform=_T(ax, trans),
                clip_on=False, solid_joinstyle=join, solid_capstyle="butt", dash_capstyle="butt")
    ax.add_artist(ln)
    return ln


def line(ax, pts, color=S.EDGE, lw=LW, ls="-", z=2, trans=None):
    return poly(ax, pts, ec=color, lw=lw, ls=ls, z=z, closed=False, trans=trans)


def rect(ax, x, y, w, h, fc=S.WHITE, ec=S.EDGE, lw=LW, ls="-", r=0.0, z=2, alpha=None, trans=None, hatch=None):
    """Rectangle with top-left (x, y); r > 0 rounds the corners (mm)."""
    if r > 0:
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec or "none",
                           lw=lw if ec else 0, ls=ls, zorder=z, alpha=alpha, transform=_T(ax, trans), clip_on=False,
                           hatch=hatch)
    else:
        p = Rectangle((x, y), w, h, fc=fc, ec=ec or "none", lw=lw if ec else 0, ls=ls, zorder=z, alpha=alpha,
                      transform=_T(ax, trans), clip_on=False, hatch=hatch)
    ax.add_artist(p)
    return p


def ellipse(ax, cx, cy, rx, ry, fc=S.WHITE, ec=S.EDGE, lw=LW, ls="-", z=2, alpha=None, angle=0.0, trans=None):
    p = Ellipse((cx, cy), 2 * rx, 2 * ry, angle=angle, fc=fc, ec=ec or "none", lw=lw if ec else 0, ls=ls, zorder=z,
                alpha=alpha, transform=_T(ax, trans), clip_on=False)
    ax.add_artist(p)
    return p


def label(ax, x, y, s, size=None, ha="center", va="center", color=S.INK, weight="normal", style="normal", z=6,
          trans=None, rotation=0, linespacing=1.05):
    """Text (mathtext allowed). size None = 7 pt, raised automatically to 8.6 pt when the text carries a sub- or
    superscript so that the script stays at 6 pt or more."""
    return ax.text(x, y, s, fontsize=size or S.label_size(s), ha=ha, va=va, color=color, fontweight=weight,
                   style=style, zorder=z, transform=_T(ax, trans), clip_on=False, rotation=rotation,
                   linespacing=linespacing)


# ---------------------------------------------------------------------------------------------------- 3D blocks
def faces(color) -> dict:
    """Face colours of a 3D block from a base colour (or a dict with front/top/side/edge)."""
    if isinstance(color, dict):
        return color
    lt = S.lighten(color, 0.72)
    return dict(front=lt, top=S.mix(lt, S.WHITE, 0.5), side=S.mix(lt, color, 0.28), edge=color)


def cuboid(ax, x, y, w, h, dx, dy, color, lw=LW, front=None, alpha=None, z=2, trans=None):
    """3D box: front face (x, y, w, h) with top-left origin, depth vector (dx, -dy) to the upper right."""
    f = faces(color)
    poly(ax, [(x, y), (x + dx, y - dy), (x + w + dx, y - dy), (x + w, y)], fc=f["top"], ec=f["edge"], lw=lw,
         alpha=alpha, z=z, trans=trans)
    poly(ax, [(x + w, y), (x + w + dx, y - dy), (x + w + dx, y + h - dy), (x + w, y + h)], fc=f["side"],
         ec=f["edge"], lw=lw, alpha=alpha, z=z, trans=trans)
    poly(ax, [(x, y), (x + w, y), (x + w, y + h), (x, y + h)], fc=front or f["front"], ec=f["edge"], lw=lw,
         alpha=alpha, z=z, trans=trans)


def tilted_cuboid(ax, cx, cy, s, color, ang=18.0, depth=(0.35, 0.28), lw=LW, z=2, trans=None):
    """Small cube whose front face is rotated in-plane by ang degrees (a source on another orientation)."""
    f = faces(color)
    a = math.radians(ang)
    pts = []
    for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        x, y = u * s / 2, v * s / 2
        pts.append((cx + x * math.cos(a) - y * math.sin(a), cy + x * math.sin(a) + y * math.cos(a)))
    d = (s * depth[0], -s * depth[1])
    back = [(x + d[0], y + d[1]) for x, y in pts]
    poly(ax, back, fc=f["top"], ec=f["edge"], lw=lw, z=z, trans=trans)
    for i in range(4):
        j = (i + 1) % 4
        poly(ax, [pts[i], pts[j], back[j], back[i]], fc=f["side"], ec=f["edge"], lw=lw, z=z, trans=trans)
    poly(ax, pts, fc=f["front"], ec=f["edge"], lw=lw, z=z, trans=trans)


def prism(ax, x, yc, w, h1, h2, dx, dy, color, lw=LW, title=None, title_color=S.INK, z=2, trans=None):
    """Tapered block centred on yc (encoder: h1 > h2; decoder: h1 < h2), optional title on the front face."""
    f = faces(color)
    a0, a1 = (x, yc - h1 / 2), (x + w, yc - h2 / 2)
    b0, b1 = (x, yc + h1 / 2), (x + w, yc + h2 / 2)
    poly(ax, [a0, (a0[0] + dx, a0[1] - dy), (a1[0] + dx, a1[1] - dy), a1], fc=f["top"], ec=f["edge"], lw=lw, z=z,
         trans=trans)
    poly(ax, [a1, (a1[0] + dx, a1[1] - dy), (b1[0] + dx, b1[1] - dy), b1], fc=f["side"], ec=f["edge"], lw=lw, z=z,
         trans=trans)
    poly(ax, [a0, a1, b1, b0], fc=f["front"], ec=f["edge"], lw=lw, z=z, trans=trans)
    if title:
        label(ax, x + w / 2, yc, title, color=title_color, z=z + 1, trans=trans)


def block(ax, x, y, w, h, color, title=None, sub=None, d=1.4, title_size=None, sub_size=None, bold=True, z=2,
          trans=None):
    """Module block: a shallow 3D slab with a bold title and an optional subtitle on the front face."""
    cuboid(ax, x, y, w, h, d, d * 0.75, color, z=z, trans=trans)
    if title and sub:
        label(ax, x + w / 2, y + h * 0.36, title, size=title_size, weight="bold" if bold else "normal", z=z + 1,
              trans=trans)
        label(ax, x + w / 2, y + h * 0.70, sub, size=sub_size, z=z + 1, trans=trans)
    elif title:
        label(ax, x + w / 2, y + h / 2, title, size=title_size, weight="bold" if bold else "normal", z=z + 1,
              trans=trans)


def chip(ax, x, y, w, h, s, color=S.EDGE, solid=False, size=None, bold=False, r=0.3, z=3, text_color=None,
         trans=None):
    """Small box with a thin outline and a short text (tinted when solid)."""
    rect(ax, x, y, w, h, fc=S.lighten(color, 0.72) if solid else S.WHITE, ec=color, lw=LW, r=r, z=z, trans=trans)
    label(ax, x + w / 2, y + h / 2, s, size=size, weight="bold" if bold else "normal", color=text_color or S.INK,
          z=z + 1, trans=trans)


def feature_pyramid(ax, x, yc, color, levels=5, heights=(11.0, 8.8, 6.8, 5.0, 3.6), widths=(0.9, 1.25, 1.6, 2.0, 2.4),
                    step=1.15, lw=0.35, z=2, trans=None) -> float:
    """Feature maps of an encoder as a row of cuboids shrinking in height and growing in depth (channels).
    Returns the x where the pyramid ends."""
    xs = x
    for k in range(levels):
        hh, ww = heights[k], widths[k]
        cuboid(ax, xs, yc - hh / 2 + 0.6, ww, hh, hh * 0.32, hh * 0.24, color, lw=lw, z=z, trans=trans)
        xs += ww + step
    return xs - step + heights[levels - 1] * 0.32


# ---------------------------------------------------------------------------------------------------- thumbnails
THUMB_NAMES = tuple(f"v{v}_{s}{suf}" for v in (1, 2) for s in S.SOURCES for suf in ("", "_seg", "_mask"))
_NAME = re.compile(r"^v([12])_(t1n|t1c|t2w|t2f)(_seg|_mask)?$")
_THUMB_CACHE: dict = {}


def _blur(a, sigma):
    r = max(1, int(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    a = np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, mode="edge"), k, mode="valid"), 0, a)
    return np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, mode="edge"), k, mode="valid"), 1, a)


def _geometry(visit: int, n: int = 160):
    """Synthetic anatomy and nested label map (0 background, 1 WT only, 2 TC not ET, 3 ET) of a visit."""
    yy, xx = np.mgrid[0:n, 0:n]
    u = (xx + 0.5) / n * 2 - 1
    v = (yy + 0.5) / n * 2 - 1
    th = np.arctan2(v, u)
    brain = (u / 0.74) ** 2 + (v / 0.88) ** 2 <= 1.0
    skull = ((u / 0.80) ** 2 + (v / 0.94) ** 2 <= 1.0) & ~brain
    vent = (((u + 0.10) / 0.07) ** 2 + ((v - 0.02) / 0.20) ** 2 <= 1) | (((u - 0.10) / 0.07) ** 2 +
                                                                        ((v - 0.02) / 0.20) ** 2 <= 1)
    gm = brain & ((u / 0.74) ** 2 + (v / 0.88) ** 2 > 0.62 + 0.06 * np.sin(9 * th))
    g = 1.0 if visit == 1 else 1.18
    cx, cy = 0.33, -0.28
    du, dv = u - cx, v - cy
    r = np.hypot(du, dv)
    ph = np.arctan2(dv, du)
    wob = 1 + 0.10 * np.sin(3 * ph + 0.7) + 0.06 * np.sin(5 * ph + 1.9)
    wt = r <= 0.30 * g * wob
    tc = r <= 0.17 * g * (1 + 0.06 * np.sin(4 * ph + 0.3))
    nec = r <= 0.09 * g * (1 + 0.08 * np.sin(3 * ph + 2.0))
    lab = np.zeros((n, n), np.uint8)
    lab[wt & brain] = 1
    lab[tc & brain] = 2
    lab[tc & ~nec & brain] = 3
    return dict(brain=brain, skull=skull, vent=vent, gm=gm, lab=lab, nec=nec & brain)


_CONTRAST = {   # skull, WM, GM, CSF, oedema, non-enhancing core, enhancing rim, necrosis
    "t1n": (0.80, 0.56, 0.44, 0.12, 0.36, 0.30, 0.34, 0.18),
    "t1c": (0.80, 0.56, 0.44, 0.12, 0.38, 0.32, 0.95, 0.18),
    "t2w": (0.30, 0.34, 0.46, 0.92, 0.74, 0.60, 0.55, 0.88),
    "t2f": (0.22, 0.40, 0.50, 0.08, 0.88, 0.70, 0.66, 0.42),
}


def _synthetic(name: str) -> np.ndarray:
    m = _NAME.match(name)
    visit, src, suf = (int(m.group(1)), m.group(2), m.group(3) or "") if m else (1, "t1c", "")
    seed = zlib.crc32(name.encode())
    rng = np.random.default_rng(seed)
    G = _geometry(visit)
    if suf == "_mask":
        return G["lab"].copy()
    sk, wm, gmv, csf, oed, core, rim, nec = _CONTRAST[src]
    n = G["lab"].shape[0]
    img = np.zeros((n, n))
    img[G["skull"]] = sk
    img[G["brain"]] = wm
    img[G["gm"]] = gmv
    img[G["vent"]] = csf
    lab = G["lab"]
    img[lab == 1] = oed
    img[lab == 2] = core
    img[lab == 3] = rim
    img[G["nec"]] = nec
    yy, xx = np.mgrid[0:n, 0:n] / n
    tex = sum(0.025 * np.sin(2 * np.pi * (fx * xx + fy * yy) + ph)
              for fx, fy, ph in rng.uniform([2, 2, 0], [9, 9, 6.28], size=(5, 3)))
    img = _blur(img, 1.1) + tex * (img > 0.05)
    img = np.clip(img, 0, 1)
    if suf == "_seg":
        rgb = np.repeat(img[..., None], 3, axis=2)
        for k, reg in ((1, "WT"), (2, "TC"), (3, "ET")):
            msk = lab >= k
            edge = msk & ~(np.roll(msk, 1, 0) & np.roll(msk, -1, 0) & np.roll(msk, 1, 1) & np.roll(msk, -1, 1))
            rgb[edge] = mpl.colors.to_rgb(S.REGION_COL[reg])
        img = rgb
    return _tag_placeholder(img)


def _tag_placeholder(img: np.ndarray) -> np.ndarray:
    """Burn a small 'placeholder' tag into the lower-left corner (pixels, not a text artist)."""
    from PIL import Image, ImageDraw, ImageFont
    rgb = img.ndim == 3
    arr = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    im = Image.fromarray(arr, "RGB" if rgb else "L")
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.load_default(size=13)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    d.rectangle([2, im.height - 17, 82, im.height - 2], fill=(255, 255, 255) if rgb else 255)
    d.text((5, im.height - 17), "placeholder", fill=(0, 0, 0) if rgb else 0, font=font)
    return np.asarray(im).astype(float) / 255.0


def thumb(name: str, thumbs_dir: str | None = None, require: bool | None = None) -> np.ndarray:
    """Image array of a thumbnail.

    Looks for <thumbs_dir>/<name>.png (thumbs_dir defaults to the environment variable V6_THUMBS). Without it, returns
    a deterministic synthetic placeholder (a brain-like ellipse with a lesion, different per name, a 'placeholder' tag
    burnt into a corner) and registers it, so that v6style.save() writes the figure only under a '_placeholder' name.
    require=True (or V6_THUMBS_REQUIRE=1) fails instead of falling back.
    Names: v1_t1n ... v2_t2f (grey, values 0..1), the same + '_seg' (RGB with reference outlines) and + '_mask'
    (labels 0 background, 1 WT only, 2 TC, 3 ET; PNG pixel values 0-3 or 0/85/170/255)."""
    d = thumbs_dir or os.environ.get("V6_THUMBS")
    req = require if require is not None else os.environ.get("V6_THUMBS_REQUIRE") == "1"
    key = (name, d)
    if key in _THUMB_CACHE:
        arr, ph = _THUMB_CACHE[key]
        if ph:
            S.note_placeholder(name)
        return arr.copy()
    p = os.path.join(d, name + ".png") if d else None
    if p and os.path.isfile(p):
        from PIL import Image
        im = Image.open(p)
        if name.endswith("_mask"):
            a = np.asarray(im.convert("L")).astype(np.int16)
            if a.max() > 3:
                a = np.rint(a / 85.0).astype(np.int16)
            arr = a.astype(np.uint8)
        elif name.endswith("_seg"):
            arr = np.asarray(im.convert("RGB")).astype(float) / 255.0
        else:
            arr = np.asarray(im.convert("L")).astype(float) / 255.0
        _THUMB_CACHE[key] = (arr, False)
        return arr.copy()
    if req:
        raise SystemExit(f"thumbnail {name}.png not found in {d!r} (V6_THUMBS) and placeholders are not allowed")
    arr = _synthetic(name)
    _THUMB_CACHE[key] = (arr, True)
    S.note_placeholder(name)
    return arr.copy()


def _is_placeholder_name(name):
    return name in S.PLACEHOLDERS


def image_tile(ax, x, y, w, h, img, cmap="gray", vmin=0.0, vmax=1.0, mask=None, overlay="outline",
               regions=("WT", "TC", "ET"), frame=S.EDGE, frame_lw=LW, alpha_fill=0.45, contour_lw=0.6, z=3,
               name=None, trans=None):
    """An image placed at (x, y, w, h) mm (top-left origin), optionally with region outlines ('outline'), a
    translucent colour overlay ('fill', alpha_fill) or opaque fills in S.SEG_FILL with a thin light outline ('solid')
    from a nested label map (mask >= 1 WT, >= 2 TC, == 3 ET). name: the thumb name, recorded on the figure
    when it is a placeholder."""
    T = _T(ax, trans)
    if name and _is_placeholder_name(name):
        S.note_placeholder(name, ax.figure)
    im = ax.imshow(img, cmap=None if np.ndim(img) == 3 else cmap, vmin=vmin, vmax=vmax, extent=(x, x + w, y + h, y),
                   origin="upper", aspect="auto", interpolation="none", zorder=z, transform=T)
    im.set_clip_on(False)
    if mask is not None:
        mk = np.asarray(mask)
        ny, nx = mk.shape
        X = x + (np.arange(nx) + 0.5) * w / nx
        Y = y + (np.arange(ny) + 0.5) * h / ny
        lev = {"WT": 1, "TC": 2, "ET": 3}
        for reg in regions:
            b = (mk >= lev[reg]).astype(float) if reg != "ET" else (mk == 3).astype(float)
            if b.max() == 0:
                continue
            if overlay in ("fill", "solid"):
                solid = overlay == "solid"
                rgba = np.zeros((ny, nx, 4))
                rgba[..., :3] = mpl.colors.to_rgb((S.SEG_FILL if solid else S.REGION_COL)[reg])
                rgba[..., 3] = b * (1.0 if solid else alpha_fill)
                ax.imshow(rgba, extent=(x, x + w, y + h, y), origin="upper", aspect="auto", interpolation="none",
                          zorder=z + 0.1 + 0.01 * lev[reg], transform=T).set_clip_on(False)
                if solid:                 # thin light outline around each nested region
                    cs = ax.contour(X, Y, b, levels=[0.5], colors=[S.SEG_EDGE], linewidths=S.SEG_EDGE_LW,
                                    zorder=z + 0.15 + 0.01 * lev[reg], transform=T)
                    try:
                        cs.set_clip_on(False)
                    except AttributeError:  # pragma: no cover
                        pass
            elif overlay == "outline":
                cs = ax.contour(X, Y, b, levels=[0.5], colors=[S.REGION_COL[reg]], linewidths=contour_lw,
                                zorder=z + 0.2, transform=T)
                try:
                    cs.set_clip_on(False)
                except AttributeError:  # pragma: no cover
                    pass
    if frame:
        rect(ax, x, y, w, h, fc="none", ec=frame, lw=frame_lw, z=z + 0.3, trans=trans)
    return im


def volume(ax, x, y, s, dx, dy, color, img=None, n_slices=8, thick=False, mask=None, overlay="outline", name=None,
           lw=LW, z=2, trans=None):
    """Input volume: a cuboid whose front face is an image (or the light tint) and whose top and side faces show the
    slice planes (thin lines) or, with thick=True, alternating thick slabs. (x, y) = top-left of the front face, s =
    side, (dx, -dy) = depth vector."""
    f = faces(color)
    top = [(x, y), (x + dx, y - dy), (x + s + dx, y - dy), (x + s, y)]
    side = [(x + s, y), (x + s + dx, y - dy), (x + s + dx, y + s - dy), (x + s, y + s)]
    poly(ax, top, fc=f["top"], ec="none", z=z, trans=trans)
    poly(ax, side, fc=f["side"], ec="none", z=z, trans=trans)
    if thick:
        for k in range(0, n_slices, 2):
            t0, t1 = k / n_slices, (k + 1) / n_slices
            poly(ax, [(x + t0 * dx, y - t0 * dy), (x + t1 * dx, y - t1 * dy), (x + s + t1 * dx, y - t1 * dy),
                      (x + s + t0 * dx, y - t0 * dy)], fc=f["front"], ec="none", z=z, trans=trans)
            poly(ax, [(x + s + t0 * dx, y - t0 * dy), (x + s + t1 * dx, y - t1 * dy),
                      (x + s + t1 * dx, y + s - t1 * dy), (x + s + t0 * dx, y + s - t0 * dy)],
                 fc=S.mix(f["front"], f["edge"], 0.45), ec="none", z=z, trans=trans)
    for k in range(1, n_slices):
        t = k / n_slices
        poly(ax, [(x + t * dx, y - t * dy), (x + s + t * dx, y - t * dy), (x + s + t * dx, y + s - t * dy)],
             ec=f["edge"], lw=S.LW_THIN if not thick else 0.4, closed=False, z=z, trans=trans)
    poly(ax, top, fc="none", ec=f["edge"], lw=lw, z=z, trans=trans)
    poly(ax, side, fc="none", ec=f["edge"], lw=lw, z=z, trans=trans)
    if img is not None:
        image_tile(ax, x, y, s, s, img, mask=mask, overlay=overlay, frame=f["edge"], frame_lw=0.6, z=z + 0.5,
                   name=name, trans=trans)
    else:
        rect(ax, x, y, s, s, fc=f["front"], ec=f["edge"], lw=lw, z=z, trans=trans)


# ---------------------------------------------------------------------------------------------------- 3D scene
class Cam:
    """Orthographic camera (azimuth, elevation in degrees) mapping world (X, Y, Z) to canvas mm (y down)."""

    def __init__(self, ox, oy, scale=1.0, az=-30.0, el=24.0):
        self.ox, self.oy, self.s = ox, oy, scale
        self.ca, self.sa = math.cos(math.radians(az)), math.sin(math.radians(az))
        self.ce, self.se = math.cos(math.radians(el)), math.sin(math.radians(el))
        self.view = np.array([self.sa * self.ce, self.ca * self.ce, self.se])   # towards the viewer

    def __call__(self, X, Y, Z):
        x1 = X * self.ca - Y * self.sa
        y1 = X * self.sa + Y * self.ca
        return (self.ox + self.s * x1, self.oy - self.s * (Z * self.ce - y1 * self.se))

    def depth(self, P) -> float:
        return float(np.dot(np.asarray(P, float), self.view))


def _rot(orient="axial", tilt=0.0, yaw=0.0):
    """Rotation whose columns are (e1, e2, n) of a slab family: axial (normal z), coronal (y) or sagittal (x), then
    tilted by `tilt` degrees about e2 and turned by `yaw` degrees about z."""
    def Rx(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

    def Ry(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

    def Rz(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    base = {"axial": np.eye(3), "sagittal": Ry(math.pi / 2), "coronal": Rx(-math.pi / 2)}[orient]
    return Rz(math.radians(yaw)) @ base @ Ry(math.radians(tilt))


def _plane(cam, c, e1, e2, a, b):
    return [cam(*(c + s1 * e1 + s2 * e2)) for s1, s2 in ((-a, -b), (a, -b), (a, b), (-a, b))]


def _hull(pts):
    P = sorted(set(map(tuple, np.round(pts, 4))))
    if len(P) < 3:
        return P

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(P):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]


def _section(c, e1, e2, radii, n=48):
    """Points of the section of the ellipsoid sum((P / radii)^2) <= 1 by the plane c + u e1 + v e2, or None."""
    Q = np.diag(1.0 / np.asarray(radii, float) ** 2)
    M = np.array([[e1 @ Q @ e1, e1 @ Q @ e2], [e2 @ Q @ e1, e2 @ Q @ e2]])
    b = np.array([e1 @ Q @ c, e2 @ Q @ c])
    ctr = -np.linalg.solve(M, b)
    k = 1 - (c @ Q @ c - b @ np.linalg.solve(M, b))
    if k <= 1e-6:
        return None
    lam, V = np.linalg.eigh(M)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    uv = ctr[:, None] + V @ (np.sqrt(k / lam)[:, None] * np.vstack([np.cos(t), np.sin(t)]))
    return [c + uv[0, i] * e1 + uv[1, i] * e2 for i in range(n)]


def slab_scene(ax, cam: Cam, sources: Sequence[dict], lesion=(4.6, 4.2, 4.0), world=11.0, frame=True,
               lesion_fc="#EDE3C4", lesion_ec="#8C7A3A", face_alpha=0.5, z=2, trans=None):
    """3D scene: a dashed world-frame cube, slab stacks per source on their own orientation and spacing, and a lesion
    ellipsoid whose section is drawn in every slab it crosses. A source with present=False is a dashed ghost.

    sources: dicts with keys color (base colour), offsets (slab centres along the normal, world units), thick (slab
    thickness), orient ('axial', 'coronal', 'sagittal'), tilt (deg), yaw (deg), half=(a, b) half sizes, shift (in-plane
    shift along e1), present (default True)."""
    if frame:
        W = world
        cs = [np.array((x, y, zz)) for x in (-W, W) for y in (-W, W) for zz in (-W, W)]
        for i, a in enumerate(cs):
            for b in cs[i + 1:]:
                if int(np.sum(a != b)) == 1:
                    line(ax, [cam(*a), cam(*b)], color="#B3BAC2", lw=0.4, ls=DASH, z=z, trans=trans)
    items = []
    for sd in sources:
        R = _rot(sd.get("orient", "axial"), sd.get("tilt", 0.0), sd.get("yaw", 0.0))
        e1, e2, nrm = R[:, 0], R[:, 1], R[:, 2]
        for o in sd["offsets"]:
            c = sd.get("shift", 0.0) * e1 + o * nrm
            items.append((cam.depth(c), sd, o, e1, e2, nrm))
    items.sort(key=lambda t: t[0])
    vw = cam.view
    drawn = False
    zz = z + 0.01

    def draw_lesion():
        u, v = np.meshgrid(np.linspace(0, np.pi, 18), np.linspace(0, 2 * np.pi, 36))
        P = np.stack([lesion[0] * np.sin(u) * np.cos(v), lesion[1] * np.sin(u) * np.sin(v), lesion[2] * np.cos(u)],
                     -1).reshape(-1, 3)
        pts = np.array([cam(*p) for p in P])
        poly(ax, _hull(pts), fc=lesion_fc, ec=lesion_ec, lw=LW, z=zz, trans=trans)

    for dep, sd, o, e1, e2, nrm in items:
        if not drawn and dep > 0:
            draw_lesion()
            drawn = True
        zz += 0.01
        f = faces(sd["color"])
        th = sd.get("thick", 2.4)
        a, b = sd.get("half", (8.6, 8.0))
        c = sd.get("shift", 0.0) * e1
        c0, c1 = c + (o - th / 2) * nrm, c + (o + th / 2) * nrm
        p0, p1 = _plane(cam, c0, e1, e2, a, b), _plane(cam, c1, e1, e2, a, b)
        if not sd.get("present", True):
            for p in (p0, p1):
                poly(ax, p, fc="none", ec=S.GHOST, lw=0.4, ls=DASH, z=zz, trans=trans)
            continue
        near, far = (p1, p0) if np.dot(nrm, vw) > 0 else (p0, p1)
        sides = [((0, 1), e2, -1), ((1, 2), e1, 1), ((2, 3), e2, 1), ((3, 0), e1, -1)]
        for (i, j), axv, sg in sides:
            if sg * float(np.dot(axv, vw)) > 0:
                poly(ax, [p0[i], p0[j], p1[j], p1[i]], fc=S.mix(f["front"], f["edge"], 0.3 if axv is e2 else 0.5),
                     ec=f["edge"], lw=0.4, alpha=min(1.0, face_alpha + 0.3), z=zz, trans=trans)
        poly(ax, near, fc=f["front"], ec=f["edge"], lw=LW, alpha=face_alpha, z=zz, trans=trans)
        sec = _section(c + o * nrm, e1, e2, lesion)
        if sec is not None:
            poly(ax, [cam(*p) for p in sec], fc=f["edge"], ec=f["edge"], lw=LW, alpha=face_alpha, z=zz + 0.001,
                 trans=trans)
    if not drawn:
        draw_lesion()


# ---------------------------------------------------------------------------------------------------- flow
def arrow(ax, pts, kind="data", color=None, lw=None, head=True, head_len=1.5, head_w=1.1, z=4, trans=None):
    """Polyline arrow in mm with a filled triangular head at the last point.
    kind 'data' (solid, 0.75 pt, black), 'train' (dashed grey, training only) or 'plain' (solid 0.5 pt)."""
    col = color or {"data": S.INK, "train": S.MODULE_COL["train"], "plain": S.EDGE}[kind]
    w = lw or {"data": S.LW_ARROW, "train": S.LW_ARROW, "plain": LW}[kind]
    ls = DASH if kind == "train" else "-"
    P = np.asarray(pts, float)
    if head:
        d = P[-1] - P[-2]
        L = float(np.hypot(*d))
        u = d / L if L > 0 else np.array([1.0, 0.0])
        nrm = np.array([-u[1], u[0]])
        tip = P[-1]
        base = tip - u * head_len
        Q = P.copy()
        Q[-1] = tip - u * head_len * 0.8
        line(ax, Q, color=col, lw=w, ls=ls, z=z, trans=trans)
        poly(ax, [tip, base + nrm * head_w / 2, base - nrm * head_w / 2], fc=col, ec=col, lw=0.3, z=z, trans=trans,
             join="miter")
    else:
        line(ax, P, color=col, lw=w, ls=ls, z=z, trans=trans)


def stop_grad(ax, x, y, color=S.INK, size=1.0, z=5, trans=None):
    """Stop-gradient mark '//' centred on (x, y), with a white gap behind it."""
    rect(ax, x - 0.9 * size, y - 1.0 * size, 1.8 * size, 2.0 * size, fc=S.WHITE, ec=None, z=z - 0.1, trans=trans)
    for d in (-0.42, 0.42):
        line(ax, [(x + d * size - 0.5 * size, y + 1.0 * size), (x + d * size + 0.5 * size, y - 1.0 * size)],
             color=color, lw=S.LW_ARROW, z=z, trans=trans)


def op(ax, cx, cy, kind="+", r=1.35, color=S.INK, fc=S.WHITE, lw=0.6, z=5, trans=None):
    """Operator circle: '+', 'x', 'sigma' (summation), 'dot', 'softmax' (letter s) or any short text."""
    ellipse(ax, cx, cy, r, r, fc=fc, ec=color, lw=lw, z=z, trans=trans)
    k = r * 0.58
    if kind == "+":
        line(ax, [(cx - k, cy), (cx + k, cy)], color=color, lw=lw, z=z + 0.1, trans=trans)
        line(ax, [(cx, cy - k), (cx, cy + k)], color=color, lw=lw, z=z + 0.1, trans=trans)
    elif kind == "x":
        k *= 0.78
        line(ax, [(cx - k, cy - k), (cx + k, cy + k)], color=color, lw=lw, z=z + 0.1, trans=trans)
        line(ax, [(cx - k, cy + k), (cx + k, cy - k)], color=color, lw=lw, z=z + 0.1, trans=trans)
    elif kind == "dot":
        ellipse(ax, cx, cy, r * 0.25, r * 0.25, fc=color, ec=None, z=z + 0.1, trans=trans)
    elif kind == "sigma":
        label(ax, cx, cy + 0.05, r"$\Sigma$", size=S.FS, color=color, z=z + 0.1, trans=trans)
    else:
        label(ax, cx, cy, kind, size=S.FS, color=color, z=z + 0.1, trans=trans)


def switch(ax, x, y, on=True, z=5, trans=None):
    """Availability switch (closed when on)."""
    ellipse(ax, x, y, 0.45, 0.45, fc=S.INK, ec=S.INK, lw=0.4, z=z, trans=trans)
    end = (x + 3.0, y) if on else (x + 2.6, y - 1.3)
    line(ax, [(x, y), end], color=S.INK, lw=S.LW_ARROW, z=z, trans=trans)
    ellipse(ax, x + 3.2, y, 0.45, 0.45, fc=S.WHITE, ec=S.INK, lw=0.4, z=z, trans=trans)


# ---------------------------------------------------------------------------------------------------- boxes
def subbox(ax, x, y, w, h, header=None, tag_color=None, ec=S.SUBBOX, r=0.6, fc=S.WHITE, size=S.FS, z=1,
           trans=None) -> float:
    """Rounded sub-box with a bold header at its top-left; tag_color draws the header on a tinted tab.
    Returns the y below the header (mm) for the content."""
    rect(ax, x, y, w, h, fc=fc, ec=ec, lw=LW, r=r, z=z, trans=trans)
    if not header:
        return y + 1.0
    if tag_color:
        tw, th = S.text_size_mm(ax.figure, header, size, fontweight="bold")
        rect(ax, x, y, tw + 2.0, th + 1.1, fc=S.lighten(tag_color, 0.72), ec=tag_color, lw=LW, r=r, z=z + 0.1,
             trans=trans)
    label(ax, x + 1.0, y + 0.6, header, size=size, ha="left", va="top", weight="bold", z=z + 0.2, trans=trans)
    return y + 0.6 + S.text_size_mm(ax.figure, header, size, fontweight="bold")[1] + 0.8


def formula_box(ax, x, y, w, h, s, color=S.EDGE, solid=False, size=None, ha="center", z=3, trans=None):
    """Box holding a formula (mathtext); several lines separated by '\\n' are stacked; centred unless ha='left'."""
    rect(ax, x, y, w, h, fc=S.lighten(color, 0.80) if solid else S.WHITE, ec=color, lw=LW, r=0.4, z=z, trans=trans)
    lines = s.split("\n")          # one text per line: mathtext spacing of multi-line strings is unreliable
    fs = size or max(S.label_size(t) for t in lines)
    step = fs * 25.4 / 72 * 1.48   # 1.25 let two lines with tall accents touch with some serif fonts
    y0 = y + h / 2 - step * (len(lines) - 1) / 2
    for i, t in enumerate(lines):
        label(ax, x + (w / 2 if ha == "center" else 1.0), y0 + i * step, t, size=fs, ha=ha, z=z + 0.1, trans=trans)


# ---------------------------------------------------------------------------------------------------- sources
def source_glyph(ax, x, y, subset, sq=1.8, gap=0.35, style="source", absent="white", highlight=None, z=5,
                 trans=None) -> float:
    """Four-square source glyph (t1n, t1c, t2w, t2f; filled = present) at left edge x, centre y. Returns its width."""
    S._glyph_at(ax, _T(ax, trans), x, y, subset, sq, gap, style, absent, 0.4, z, highlight)
    return S.glyph_width(sq, gap)


def subset_lattice(ax, cx, y_top, row_gap=6.0, col_gap=None, sq=1.3, gap=0.22, style="dark", edges=True,
                   highlight: Iterable[str] = (), hl_color="#8B1A1A", include_full=True, trans=None) -> dict:
    """Hasse diagram of the configurations: the full set at the top, then 3-, 2- and 1-source subsets, with grey
    edges between a set and its subsets. highlight: subsets outlined in hl_color. Returns {subset: (x_centre, y)}."""
    gw = S.glyph_width(sq, gap)
    col_gap = col_gap or gw + 2.2
    rows = ([[S.FULL]] if include_full else []) + [[s for s in S.SUBSETS_BY_SIZE if s.count("+") == k - 1]
                                                   for k in (3, 2, 1)]
    pos = {}
    for r_, row in enumerate(rows):
        y = y_top + r_ * row_gap
        n = len(row)
        for i, s in enumerate(row):
            pos[s] = (cx + (i - (n - 1) / 2) * col_gap, y)
    if edges:
        for a, (xa, ya) in pos.items():
            for b, (xb, yb) in pos.items():
                A, B = set(a.split("+")), set(b.split("+"))
                if B < A and len(A) - len(B) == 1:
                    line(ax, [(xa, ya + sq / 2 + 0.2), (xb, yb - sq / 2 - 0.2)], color="#BDBDBD", lw=0.35, z=3,
                         trans=trans)
    hl = set(highlight)
    for s, (x, y) in pos.items():
        S._glyph_at(ax, _T(ax, trans), x - gw / 2, y, s, sq, gap, style, "white", 0.4, 5)
        if s in hl:
            rect(ax, x - gw / 2 - 0.5, y - sq / 2 - 0.5, gw + 1.0, sq + 1.0, fc="none", ec=hl_color, lw=0.8, r=0.3,
                 z=6, trans=trans)
    return pos


def lattice(ax, cx, cy, w, h, nx, ny, angle=0.0, color=S.EDGE, fc=None, lw=S.LW_THIN, points=None,
            point_color=S.INK, ms=1.6, z=3, trans=None):
    """A grid of nx x ny cells (a voxel lattice or a slab lattice), rotated by angle degrees about its centre;
    points: (u, v) in [0, 1]^2 lattice coordinates drawn as dots. Returns the function mapping (u, v) to mm."""
    a = math.radians(angle)
    ca, sa = math.cos(a), math.sin(a)

    def P(u, v):
        x, y = (u - 0.5) * w, (v - 0.5) * h
        return (cx + x * ca - y * sa, cy + x * sa + y * ca)
    poly(ax, [P(0, 0), P(1, 0), P(1, 1), P(0, 1)], fc=fc or "none", ec=color, lw=LW, z=z, trans=trans)
    for i in range(1, nx):
        line(ax, [P(i / nx, 0), P(i / nx, 1)], color=color, lw=lw, z=z, trans=trans)
    for j in range(1, ny):
        line(ax, [P(0, j / ny), P(1, j / ny)], color=color, lw=lw, z=z, trans=trans)
    if points is not None:
        for u, v in points:
            x, y = P(u, v)
            ax.add_artist(Line2D([x], [y], ls="none", marker="o", ms=ms, mfc=point_color, mec=point_color, mew=0,
                                 transform=_T(ax, trans), zorder=z + 0.2, clip_on=False))
    return P


# ---------------------------------------------------------------------------------------------------- insets
def _inset_axes_lines(ax, x, y, w, h, z, trans, xlabel=None, ylabel=None):
    line(ax, [(x, y), (x, y + h), (x + w, y + h)], color=S.EDGE, lw=LW, z=z, trans=trans)
    if xlabel:
        label(ax, x + w + 0.8, y + h, xlabel, ha="left", va="center", z=z, trans=trans)
    if ylabel:
        label(ax, x - 0.6, y, ylabel, ha="right", va="top", z=z, trans=trans)


def parabola(ax, x, y, w, h, beta_star=0.4, pi_star=0.25, curvature=1.4, marks: Sequence[tuple] = (),
             shade: tuple | None = None, color=S.INK, shade_color="#8B1A1A", xlabel=r"$\beta$", ylabel=None,
             z=3, trans=None):
    """Schematic parabola Pi(beta) = pi_star + curvature (beta - beta_star)^2 on beta in [0, 1], drawn in the box
    (x, y, w, h) mm. marks: (beta, colour, marker, text or None, text side 'above'|'below') points on the curve;
    shade: (beta_lo, beta_hi) interval tinted on the axis. Values are schematic (no data)."""
    f = lambda b: pi_star + curvature * (b - beta_star) ** 2  # noqa: E731
    top = max(f(0.0), f(1.0)) * 1.08

    def P(b, v):
        return (x + b * w, y + h - v / top * h)
    if shade:
        x0, x1 = P(shade[0], 0)[0], P(shade[1], 0)[0]
        rect(ax, x0, y, x1 - x0, h, fc=S.lighten(shade_color, 0.86), ec=None, z=z - 0.1, trans=trans)
    _inset_axes_lines(ax, x, y, w, h, z, trans, xlabel, ylabel)
    bs = np.linspace(0, 1, 60)
    line(ax, [P(b, f(b)) for b in bs], color=color, lw=0.8, z=z + 0.1, trans=trans)
    for m in marks:
        b, c, mk = m[0], m[1], m[2]
        px, py = P(b, f(b))
        ax.add_artist(Line2D([px], [py], ls="none", marker=mk, ms=3.4 * math.sqrt(S.AREA.get(mk, 1.0)), mfc=c,
                             mec=c, mew=0.6, transform=_T(ax, trans), zorder=z + 0.3, clip_on=False))
        if len(m) > 3 and m[3]:
            side = m[4] if len(m) > 4 else "above"
            label(ax, px, py - 1.4 if side == "above" else py + 1.4, m[3], va="bottom" if side == "above" else "top",
                  color=c, z=z + 0.3, trans=trans)
    return P


def bar_triple(ax, x, y, w, h, values: Sequence[float], colors: Sequence[str], styles: Sequence[str] | None = None,
               labels: Sequence[str] | None = None, vmax=None, gap=0.6, z=3, trans=None):
    """Small bar chart in the box (x, y, w, h) mm: one bar per value (schematic sizes), baseline at the bottom;
    labels under the bars. styles: 'solid' | 'hatch' | 'hollow' per bar."""
    n = len(values)
    vmax = vmax or max(values) * 1.1
    bw = (w - gap * (n + 1)) / n
    line(ax, [(x, y + h), (x + w, y + h)], color=S.EDGE, lw=LW, z=z, trans=trans)
    for i, (v, c) in enumerate(zip(values, colors)):
        st = styles[i] if styles else "solid"
        bh = v / vmax * h
        bx = x + gap + i * (bw + gap)
        rect(ax, bx, y + h - bh, bw, bh, fc={"solid": S.lighten(c, 0.55), "hatch": S.WHITE, "hollow": S.WHITE,
                                              "dark": c}[st], ec=c, lw=LW, z=z, trans=trans,
             hatch="////" if st == "hatch" else None)
        if labels:
            label(ax, bx + bw / 2, y + h + 0.6, labels[i], va="top", z=z, trans=trans)


def dot_row(ax, x, y, w, values: Sequence[float], colors: Sequence[str], markers: Sequence[str] | None = None,
            lo: Sequence[float] | None = None, hi: Sequence[float] | None = None, vlim=(0.0, 1.0), ref=None,
            filled: Sequence[bool] | None = None, z=3, trans=None):
    """A horizontal axis of length w at height y with one dot (and optional interval) per value."""
    def X(v):
        return x + (v - vlim[0]) / (vlim[1] - vlim[0]) * w
    line(ax, [(x, y + 1.6), (x + w, y + 1.6)], color=S.EDGE, lw=LW, z=z, trans=trans)
    if ref is not None:
        line(ax, [(X(ref), y - 1.6), (X(ref), y + 1.6)], color=S.REFLINE, lw=0.5, ls=DASH, z=z, trans=trans)
    for i, (v, c) in enumerate(zip(values, colors)):
        if lo is not None and hi is not None:
            line(ax, [(X(lo[i]), y), (X(hi[i]), y)], color=c, lw=S.LW_CI, z=z + 0.1, trans=trans)
        mk = markers[i] if markers else "o"
        ax.add_artist(Line2D([X(v)], [y], ls="none", marker=mk, ms=3.2 * math.sqrt(S.AREA.get(mk, 1.0)), mec=c,
                             mfc=c if (filled is None or filled[i]) else S.WHITE, mew=0.6, transform=_T(ax, trans),
                             zorder=z + 0.2, clip_on=False))


def curve_tile(ax, x, y, w, h, ys: Sequence[float], color=S.INK, ls="-", band=None, band_color=None, z=3,
               trans=None, axes=True):
    """Small line chart of schematic values ys (scaled to the box); band = (lo list, hi list) shaded behind."""
    ys = np.asarray(ys, float)
    allv = ys if band is None else np.concatenate([ys, band[0], band[1]])
    lo, hi = allv.min(), allv.max()
    span = hi - lo or 1.0
    X = np.linspace(x, x + w, len(ys))

    def Y(v):
        return y + h - (np.asarray(v) - lo) / span * h * 0.9 - 0.05 * h
    if band is not None:
        poly(ax, list(zip(X, Y(band[1]))) + list(zip(X[::-1], Y(band[0])[::-1])),
             fc=S.lighten(band_color or color, 0.75), ec=None, z=z - 0.1, trans=trans)
    if axes:
        _inset_axes_lines(ax, x, y, w, h, z, trans)
    line(ax, list(zip(X, Y(ys))), color=color, lw=0.8, ls=ls, z=z, trans=trans)


# ---------------------------------------------------------------------------------------------------- ghost
def ghost(ax, fn: Callable, *args, color=S.GHOST, ls=(0, (2.0, 1.4)), lw=0.45, **kw):
    """Draw any glyph through fn(ax, *args, **kw), then turn what it added into a dashed grey outline (no fills,
    no images, grey text): the 'withheld' state of a source or block. Returns the list of restyled artists."""
    before = set(map(id, ax.get_children()))
    fn(ax, *args, **kw)
    new = [a for a in ax.get_children() if id(a) not in before]
    for a in new:
        if isinstance(a, mpl.image.AxesImage):
            a.remove()
        elif isinstance(a, mpl.patches.Patch):
            a.set_facecolor("none")
            a.set_edgecolor(color)
            a.set_linestyle(ls)
            a.set_linewidth(lw)
            a.set_hatch(None)
            a.set_alpha(None)
        elif isinstance(a, Line2D):
            a.set_color(color)
            a.set_linestyle(ls if a.get_linestyle() not in ("None", "none", "") else a.get_linestyle())
            a.set_linewidth(lw)
            a.set_alpha(None)
            if a.get_marker() not in (None, "None", "none", ""):
                a.set_markerfacecolor("none")
                a.set_markeredgecolor(color)
        elif isinstance(a, mpl.text.Text):
            a.set_color(color)
        elif isinstance(a, (PathCollection, mpl.collections.Collection)):
            try:
                a.set_facecolor("none")
                a.set_edgecolor(color)
                a.set_linestyle(ls)
            except Exception:  # pragma: no cover
                pass
    return [a for a in new if not isinstance(a, mpl.image.AxesImage)]


def strike(ax, x0, y0, x1, y1, color=S.GHOST, lw=0.6, z=6, trans=None):
    """A thin diagonal strike line (e.g. across a ghost labelled 'not acquired')."""
    line(ax, [(x0, y1), (x1, y0)], color=color, lw=lw, z=z, trans=trans)
