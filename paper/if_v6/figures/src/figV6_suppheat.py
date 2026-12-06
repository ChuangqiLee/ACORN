"""Supplementary Fig. (suppheat): ACORN's error relative to the as-acquired (a) and to the common-subset (b) error, per
setting, for every system on BraTS 2024 GLI (eight small multiples per block; number printed in every cell).

Inputs (aggregate analysis outputs only): <brats>/cells_coreg_cube.csv (primary protocol, one row per setting) and
<brats>/results_rule_C_test.json (pooled values the script checks itself against). First cohort only.

    python -I -B paper/if_v6/figures/src/figV6_suppheat.py --brats <folder of the BraTS analysis outputs> \
        --out paper/if_v6/figures
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import matplotlib as mpl  # noqa: E402
from matplotlib.colors import LogNorm, to_hex  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import v6style as S  # noqa: E402

NAME = "figV6_suppheat"
TOL = 1e-9
COLS = [(r, d) for r in S.REGIONS for d in S.DIRS]          # WT first, WT second, TC ..., ET ...
ROWS = list(S.SUBSETS)                                        # one source, two, three (order of confirm_rule_c.py)
DIR_SHORT = {"full_first": "1st", "full_second": "2nd"}
LO, HI = 0.4, 2.5                                             # colour scale (log, symmetric about 1); saturates outside

# One colour logic for "ACORN relative to a comparator" in Fig. 6(d) and here: the library's
# S.DIVERGING_ACORN (ACORN red where ACORN's error is lower, white at a ratio of 1, neutral grey where it is higher) on
# the same logarithmic scale LogNorm(0.4, 2.5) in both blocks and in figV6_cohort2.py panel (d).
CMAP = S.DIVERGING_ACORN
# digits: black or white by the library's luminance rule (S.heat_table: white below 0.30), applied to the fill of the
# printed (two-decimal) ratio, so that two cells that print the same number get the same digit colour
LUM_WHITE = 0.30


def pooled(g, a, b):
    return g[a].sum() / g[b].sum() - 1.0


def check_against_json(df, J):
    """Assert the pooled values implied by the table equal the reported outputs; stop otherwise."""
    per = J["primary"]["reported"]["per_system"]
    msgs = []
    for m in S.SYSTEMS:
        g = df[df.method == m]
        for key, a, b in (("W_vs_naive", "mse_W", "mse_naive"), ("W_vs_meet", "mse_W", "mse_meet")):
            mine, ref = pooled(g, a, b), per[m][key]["point"]
            if abs(mine - ref) > TOL or per[m][key]["n_cells"] != len(g):
                raise SystemExit(f"{m} {key}: table gives {mine:.12f} over {len(g)} settings, JSON "
                                 f"{ref:.12f} over {per[m][key]['n_cells']}")
            msgs.append(f"{m} {key} {mine:+.4f}")
    six = df[df.method.isin(S.MULTI)]
    H = J["primary"]["hypotheses"]
    for key, a, b in (("C1", "mse_W", "mse_naive"), ("C2", "mse_W", "mse_meet")):
        mine = pooled(six, a, b)
        if abs(mine - H[key]["point"]) > TOL or H["n_cells"] != len(six):
            raise SystemExit(f"six systems {key}: table {mine:.12f} vs JSON {H[key]['point']:.12f}")
        msgs.append(f"six systems {key} {mine:+.4f}")
    key6 = six[six.family == "KEY"]
    for key, a, b in (("W_vs_naive", "mse_W", "mse_naive"), ("W_vs_meet", "mse_W", "mse_meet")):
        ref = H["C5"][key]
        mine = pooled(key6, a, b)
        if abs(mine - ref["point"]) > TOL or ref["n_cells"] != len(key6):
            raise SystemExit(f"settings without the defining source {key}: {mine:.12f} vs {ref['point']:.12f}")
        msgs.append(f"six systems, no defining source, {key} {mine:+.4f}")
    # shares over all eight systems (the legend's lead sentence, keys v6.brats.share8.*), and the majority per system
    sh = J["exploratory_beyond_rule_C"]["primary"]["shares"]["all eight"]
    if sh["n_cells"] != len(df):
        raise SystemExit(f"shares: JSON n_cells {sh['n_cells']} vs {len(df)} settings")
    for key, den in (("share_W_le_naive", "mse_naive"), ("share_W_le_meet", "mse_meet")):
        if ((df.mse_W - df[den]).abs() < 1e-15).any():
            raise SystemExit(f"tie between mse_W and {den}: 'lower' in the legend would be wrong")
        mine = float((df.mse_W <= df[den]).mean())
        if abs(mine - sh[key]) > TOL:
            raise SystemExit(f"all eight {key}: table {mine:.12f} vs JSON {sh[key]:.12f}")
        msgs.append(f"all eight {key} {100 * mine:.1f} % of {len(df)}")
        per_sys = df.assign(lo=df.mse_W < df[den]).groupby("method").lo.sum()
        if (per_sys <= 42).any():
            raise SystemExit(f"ACORN not lower in most settings of every system against {den}: {per_sys.to_dict()}")
        msgs.append(f"per system, ACORN lower than {den} in {per_sys.min()}-{per_sys.max()} of 84")
    print("asserted against the JSON: " + "; ".join(msgs))


def matrix(g, num, den):
    M = np.full((len(ROWS), len(COLS)), np.nan)
    O = np.zeros_like(M, dtype=bool)
    for i, sub in enumerate(ROWS):
        for j, (r, d) in enumerate(COLS):
            row = g[(g.subset == sub) & (g.region == r) & (g.direction == d)]
            if len(row) != 1:
                raise SystemExit(f"{g.method.iloc[0]} {sub} {r} {d}: {len(row)} rows (expected 1)")
            M[i, j] = float(row[num].iloc[0]) / float(row[den].iloc[0])
            O[i, j] = S.lacks_key(r, sub)
            if (row.family.iloc[0] == "KEY") != O[i, j]:
                raise SystemExit(f"family column disagrees with the defining source at {sub} {r}")
    return M, O


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--brats", required=True, help="folder with cells_coreg_cube.csv and results_rule_C_test.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-dry-run", action="store_true")
    a = ap.parse_args(argv)
    S.setup()
    df, dry = S.load_cells(os.path.join(a.brats, "cells_coreg_cube.csv"), a.allow_dry_run)
    J, dry_j = S.read_json_checked(os.path.join(a.brats, "results_rule_C_test.json"), a.allow_dry_run)
    dry = dry or dry_j
    S.refuse_repo_out(a.out, dry)
    if sorted(df.method.unique()) != sorted(S.SYSTEMS) or len(df) != 672:
        raise SystemExit(f"unexpected systems or size: {sorted(df.method.unique())}, {len(df)} rows")
    if set(df.n_pairs) != {J["meta"]["n_pairs"]["coreg_cube"]}:
        raise SystemExit("pairs per setting differ from the JSON")
    check_against_json(df, J)

    # ------------------------------------------------------------------ geometry (mm)
    # drawn to be set at natural size (scale 1.0) on one supplement page with its legend (text block 257 mm high):
    # 230 mm for the figure leaves about 25 mm for the legend.
    H_ROW = 2.7                       # cell height
    GAP_C, GAP_R = 0.30, 0.35         # gaps between regions (cells) and between sizes (rows)
    XT = 9.6                          # left edge of the first table (glyph column to its left)
    TG = 3.6                          # gap between tables
    TW = (S.W_FULL - XT - 0.4 - 3 * TG) / 4
    TH = (len(ROWS) + 2 * GAP_R) * H_ROW
    HEAD = 9.6                        # system name + region groups + direction labels above every table
    GAP_TT = 1.8                      # between the two rows of tables
    BLOCK_TITLE = 4.8
    STRIP = 8.4                       # colour key under each block
    XKEY = 124.0                      # left edge of the shared keys (swatch / glyph); labels at XKEY + 7.6
    blocks = [("a", "ACORN relative to as-acquired: error of ACORN over error of the as-acquired change, per setting",
               "mse_naive", "as_acquired"),
              ("b", "ACORN relative to common-subset: error of ACORN over error of the common-subset change, per setting",
               "mse_meet", "common_subset")]
    block_h = BLOCK_TITLE + 2 * (HEAD + TH) + GAP_TT + STRIP
    H = 1.0 + 2 * block_h + 1.6 + 0.6
    F = S.V6Figure(height_mm=H)
    print(f"figure height {H:.1f} mm")
    norm = LogNorm(LO, HI)
    cmap = CMAP
    order = list(S.SYSTEMS)           # ACORN-K, HeMIS-K, RFNet-K, mmFormer-K | U-Net-K, DynUNet-K, dedicated, full-set
    y = 1.0
    axes = []
    n_frames, n_white = 0, 0
    for letter, title, den, comp in blocks:
        S.panel_title_bold(F, 0.6, y, letter, title)
        for k, m in enumerate(order):
            r, c = divmod(k, 4)
            x = XT + c * (TW + TG)
            ya = y + BLOCK_TITLE + HEAD + r * (TH + GAP_TT + HEAD)
            ax = F.ax(x, ya, TW, TH, style=None)
            axes.append(ax)
            g = df[df.method == m]
            M, O = matrix(g, "mse_W", den)
            # outline=O: settings without the defining source, marked by the library's frame_defining (a 0.6 pt
            # dark-grey frame)
            info = S.heat_table(ax, M, row_glyphs=ROWS if c == 0 else None, fmt="{:.2f}", cmap=cmap, norm=norm,
                                outline=O, col_gaps=(1, 3), row_gaps=(3, 9), gap=GAP_C,
                                col_labels=[DIR_SHORT[d] for _, d in COLS],
                                col_groups=[(rg, 2 * i, 2 * i + 1) for i, rg in enumerate(S.REGIONS)],
                                label_pad=0.9, glyph_sq=1.5)
            want = mpl.colors.to_rgba(S.FRAME_DEF_COL)
            nf = sum(1 for p in ax.patches if isinstance(p, Rectangle) and p.get_facecolor()[3] == 0
                     and np.allclose(p.get_edgecolor(), want))
            if nf != int(O.sum()):
                raise SystemExit(f"{m} {den}: {nf} frames drawn for {int(O.sum())} settings without the defining source")
            n_frames += nf
            # digit colour by the fill of the printed ratio (library luminance rule)
            xc, yc = info["x"], info["y"]
            n_txt = 0
            for t in ax.texts:
                if t.get_transform() is not ax.transData:
                    continue
                tx, ty = t.get_position()
                j = int(np.argmin(np.abs(xc - tx)))
                i = int(np.argmin(np.abs(yc + 0.03 - ty)))
                if abs(xc[j] - tx) > 1e-6 or abs(yc[i] + 0.03 - ty) > 1e-6:
                    continue
                v = round(float(M[i, j]), 2)
                white = S._lum(to_hex(cmap(norm(v)))) < LUM_WHITE
                t.set_color(S.WHITE if white else S.INK)
                n_white += int(white)
                n_txt += 1
            if n_txt != M.size:
                raise SystemExit(f"{m} {den}: {n_txt} cell numbers recoloured, expected {M.size}")
            T = S.local_mm(ax, 0, 1, ax.transAxes)
            ax.text(0, -(HEAD - 0.2), S.SYSTEM_NAME[m], transform=T, ha="left", va="top", fontsize=S.FS,
                    fontweight="bold", color=S.SYSTEM_COL["acorn_k"] if m == "acorn_k" else S.INK, clip_on=False)
        # colour key of this block (the same map and scale in both blocks)
        yk = y + BLOCK_TITLE + 2 * (HEAD + TH) + GAP_TT + 3.8
        cb = S.colorbar_mm(F, XT + 29.0, yk - 1.2, 46.0, 2.4, cmap, norm,
                           ticks=[0.4, 0.5, 0.7, 1, 1.4, 2, 2.5], fmt="{:g}")
        cb.ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        cb.ax.tick_params(labelsize=S.FS, pad=1.0)
        F.cv.text(XT + 27.4, yk, f"({letter}) Error ratio (log scale)", ha="right", va="center", fontsize=S.FS)
        F.cv.text(XT + 78.0, yk - 1.75, "below 1: ACORN lower", ha="left", va="center", fontsize=S.FS,
                  color=S.DIV_GOOD)
        F.cv.text(XT + 78.0, yk + 1.75, f"above 1: {S.EST_NAME[comp]} lower", ha="left", va="center", fontsize=S.FS,
                  color=S.DIV_BAD)
        # keys shared by both blocks, right of the colour key: (a) frame and directions, (b) subset glyph
        xo = XKEY
        if letter == "a":
            yo = yk - 1.75
            F.cv.add_patch(Rectangle((xo, yo - 1.35), 6.0, 2.7, fc=to_hex(cmap(norm(0.8))), ec=S.WHITE, lw=0.6))
            S.frame_defining(F.cv, xo, yo - 1.35, 6.0, 2.7, inset=0.25)
            F.cv.text(xo + 7.6, yo, "setting without the defining source", ha="left", va="center", fontsize=S.FS)
            F.cv.text(xo + 7.6, yk + 1.75, "1st / 2nd: complete visit first / second", ha="left", va="center",
                      fontsize=S.FS)
        else:
            S.subset_glyph(F.cv, xo + 7.6 - 1.45 - S.glyph_width(1.5, 0.25), yk - 1.75, "t1n+t2w", sq=1.5, gap=0.25)
            F.cv.text(xo + 7.6, yk - 1.75, "t1n, t1c, t2w, t2f; filled = present", ha="left", va="center",
                      fontsize=S.FS)
        y += block_h + 1.6
    print(f"frames drawn: {n_frames} (settings without the defining source, 8 systems x 2 blocks); "
          f"white digits: {n_white} of {2 * len(df)}")

    if dry:
        S.stamp_dry_run(F, axes)
    F.save(a.out, NAME)


if __name__ == "__main__":
    main()
