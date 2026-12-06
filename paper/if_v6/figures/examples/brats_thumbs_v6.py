"""Thumbnails of one TRAINING-role pair of BraTS 2024 GLI for the schematic figures of the ACORN paper (Figs. 1, 2
and the graphical abstract; pass the output folder as V6_THUMBS or --thumbs).

    python -I -B brats_thumbs_v6.py                  # writes into $ACORN_WORK/if_v6_assets/thumbs (or --out)

The pair: the first patient of the training role in the manifest's order (order of first appearance in ``cases``) that
has two consecutive examinations; its two earliest time points (visit 1, visit 2). Per visit, the axial section with
the largest reference whole-tumour area at that visit; one grey-scale window per sequence (percentiles 0.5 and 99.5 of
that image inside the brain mask, as the figure of visual examples; voxels outside the brain mask black); radiological orientation; a square crop around the
brain on that section (its bounding box + 4 % on each side), resampled to 256 x 256 pixels (bilinear for the images,
nearest for the labels). Files (the names the glyph library reads, paper/if_v6/figures/src/v6glyphs.py, thumb()):
  v<k>_<seq>.png        8-bit grey (seq = t1n, t1c, t2w, t2f; k = 1, 2)
  v<k>_<seq>_seg.png    8-bit RGB: the same with the reference outlines of WT, TC, ET (2 px, colours of the figures)
  v<k>_<seq>_mask.png   8-bit grey label map: 0 background, 1 WT only, 2 TC not ET, 3 ET (the same for the four sequences)
24 files; nothing else is written. Reads only the split manifest and the cached files of the two examinations (training
role; no test-role file is opened). Prints counts and sha256 sums only; no identifier and no number is drawn.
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
import hashlib  # noqa: E402
from typing import Optional, Sequence  # noqa: E402

import numpy as np  # noqa: E402

import examples_common_v6 as C  # noqa: E402

N_PX = 256
BOX_PAD = 0.04
EDGE_PX = 2
REGION_RGB = {"WT": (0x2A, 0x7F, 0x8F), "TC": (0x9A, 0x7B, 0x1F), "ET": (0x6B, 0x3F, 0x8F)}   # v6style.REGION_COL


def edges(m: np.ndarray, width: int) -> np.ndarray:
    """Inner boundary of a 2D mask, ``width`` pixels thick (4-neighbourhood erosion repeated)."""
    inner = m.copy()
    for _ in range(width):
        e = inner.copy()
        e[1:, :] &= inner[:-1, :]
        e[:-1, :] &= inner[1:, :]
        e[:, 1:] &= inner[:, :-1]
        e[:, :-1] &= inner[:, 1:]
        e[0, :] = e[-1, :] = False
        e[:, 0] = e[:, -1] = False
        inner = e
    return m & ~inner


def visit_tiles(roots: C.Roots, exam: str):
    ex = C.load_exam(roots, exam)
    aff = ex["affine"]
    C.display_pixel_mm(aff)               # axial grid, square in-plane pixels
    k = C.largest_section(ex["class_map"], "WT")
    brain = C.brain_mask(ex["images"])
    win = {f: C.window(ex["images"][f], brain) for f in C.FAMS}
    lab = C.to_display(C.nested_from_labels(ex["class_map"][k]), aff)
    b2 = C.to_display(brain[k], aff)
    bb = C.bbox2d(b2)
    if bb is None:
        raise C.Stop("the shown section has no brain voxel")
    r0, r1, c0, c1 = bb
    side = int(np.ceil(max(r1 - r0 + 1, c1 - c0 + 1) * (1 + 2 * BOX_PAD)))
    cy, cx = (r0 + r1) / 2.0, (c0 + c1) / 2.0
    lab_c = C.resize(C.crop_square(lab, cy, cx, side, 0), N_PX, 0).astype(np.uint8)
    b2c = C.crop_square(b2, cy, cx, side, False)
    out = {}
    for f in C.FAMS:
        lo, hi = win[f]
        g = C.crop_square(C.to_display(ex["images"][f][k], aff), cy, cx, side, 0.0)
        g = np.where(b2c, np.clip((g - lo) / (hi - lo), 0.0, 1.0), 0.0)
        g = np.clip(C.resize(g, N_PX, 1), 0.0, 1.0)
        out[f] = np.round(g * 255.0).astype(np.uint8)
    return out, lab_c


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Thumbnails of one training-role pair for the schematic figures.")
    C.add_root_args(ap, thumbs=True)
    a = ap.parse_args(argv)
    roots = C.roots_from(a)
    C.set_process_limits()
    os.umask(0o022)                       # the thumbnails are not private (training role of a public data set)
    out_dir = Path(a.out)
    for f in roots.project_folders():
        if f.exists() and C._inside(out_dir, f):
            raise C.Refuse("the thumbnail folder lies inside a project folder (images do not go through git)")
    e1, e2 = C.train_first_pair(roots)
    C.register_forbidden([e1, e2])
    man = C.load_manifest(roots)
    test_ids = set(man["splits"].get("test") or ())
    if e1 in test_ids or e2 in test_ids:
        raise C.Stop("a chosen examination is in the test role")
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    h = hashlib.sha256()
    for v, exam in ((1, e1), (2, e2)):
        tiles, lab = visit_tiles(roots, exam)
        for f in C.FAMS:
            g = tiles[f]
            rgb = np.repeat(g[..., None], 3, axis=2)
            for kk, r in ((1, "WT"), (2, "TC"), (3, "ET")):
                m = (lab >= kk) if r != "ET" else (lab == 3)
                rgb[edges(m, EDGE_PX)] = REGION_RGB[r]
            for name, arr in ((f"v{v}_{f}.png", g), (f"v{v}_{f}_seg.png", rgb), (f"v{v}_{f}_mask.png", lab)):
                b = C.png_bytes(np.ascontiguousarray(arr))
                tmp = out_dir / (name + ".tmp")
                tmp.write_bytes(b)
                os.replace(tmp, out_dir / name)
                h.update(name.encode() + b"\0" + hashlib.sha256(b).digest())
                n += 1
    C.emit("thumbnails written: {n} (2 visits x 4 sequences x grey, outlines, label map; {p} x {p} pixels)", n=n, p=N_PX)
    C.emit("training-role pair: the first patient in the manifest's order with two examinations; test role not opened")
    C.emit("sha256 over the names and contents of the {n} files: {h}", n=n, h=h.hexdigest())
    return 0


if __name__ == "__main__":
    sys.exit(C.run_main(main, sys.argv[1:]))
