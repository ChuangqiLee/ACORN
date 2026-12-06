"""Fig. v6-cohort2: the second cohort (design, ranking of switch costs, ACORN with the site's own weight per system and
per setting on both cohorts, progression at follow-up).

Inputs (aggregates only; no per-case file is opened):
  --second DIR   LUMIERE analysis outputs: cells_S_coreg_against_F.csv (columns read: method, region,
                 subset, direction, family, n_src, n_pairs, n_patients, mse_naive, mse_meet, mse_C6, plf_naive, label),
                 results_rule_C_lumiere.json (only the entries extracted by allowed_second()), cl4_discovery_cells.json
  --first DIR    BraTS analysis outputs: results_rule_C_test.json, cells_coreg_cube.csv (columns read:
                 method, region, subset, direction, mse_meet, mse_C6, label)
  --out DIR      paper/if_v6/figures

    python -I -B paper/if_v6/figures/src/figV6_cohort2.py \
        --second <LUMIERE analysis outputs> --first <BraTS analysis outputs> \
        --out paper/if_v6/figures

ACORN and ACORN-R with the first cohort's weights against the common-subset estimate were not evaluated on the second
cohort: the columns mse_W and mse_G of the second cohort are never read (usecols), and the JSON entries that carry these
comparisons are never extracted. On the second cohort the figure connects only two pairs of estimators:
{ACORN with the site's own weight, common-subset} (panels c and d, the latter per setting) and {ACORN, as-acquired}
(panel e, AUROC). The as-acquired cost per setting (panel b) stands alone. No display links as-acquired with
common-subset or with the site's own weight (mse_naive is used for panel b only and never enters the heat table).
The only AUROC quantity drawn is the difference ACORN minus as-acquired (L6.systems.<s>.W_minus_naive).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib as mpl  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LogNorm, to_hex  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import v6style as S  # noqa: E402
import v6glyphs as G  # noqa: E402

NAME = "figV6_cohort2"
H_MM = 143.0
SIX = S.MULTI
ALL8 = S.SYSTEMS                     # ACORN-K first, the five comparators, then the dedicated networks, full-set-only
ROWS = list(S.SUBSETS)               # one source, two, three (order of confirm_rule_c.py; as figV6_suppheat)
COLS = [(r, d) for r in S.REGIONS for d in S.DIRS]
DIR_SHORT = {"full_first": "1st", "full_second": "2nd"}
# ACORN with the site's own weight: a light tint and a darker shade of it for lines and text (panels a, c).
# The full ACORN red (#8B1A1A) is kept for ACORN with the first cohort's weights (panels a and e).
SITE_FILL = S.EST_COL["acorn_site"]
SITE_INK = S.mix(SITE_FILL, S.INK, 0.42)
# Panel (d): the one diverging map of "ACORN relative to a comparator" (S.DIVERGING_ACORN, ACORN red
# where ACORN's error is lower, white at no difference, neutral grey where it is higher), on the error ratio with the
# same logarithmic scale as Supplementary Fig. S1 (figV6_suppheat.py: LogNorm(0.4, 2.5), white at 1), so that a cell
# of (d) and a cell of S1 with the same ratio have the same colour. The cells print the error reduction in per cent
# (100 (1 - ratio)), the paper's convention; the colour bar is drawn in per cent over the range of the panel.
RATIO_LO, RATIO_HI = 0.4, 2.5        # = figV6_suppheat.LO, HI (symmetric about 1 on the log scale)
NORM_D = LogNorm(RATIO_LO, RATIO_HI)
CMAP_D = S.DIVERGING_ACORN
LO, HI = -10.0, 60.0                 # range of the colour bar of (d), error reduction in per cent; every cell inside
TOL = 1e-9

CSV_COLS = ["method", "region", "subset", "direction", "family", "n_src", "n_pairs", "n_patients", "mse_naive",
            "mse_meet", "mse_C6", "plf_naive", "label"]
CSV_COLS_FIRST = ["method", "region", "subset", "direction", "mse_meet", "mse_C6", "label"]


# ------------------------------------------------------------------------------------------------ inputs
def read_table(path: str, cols, allow_dry: bool):
    """A cell table with only the named columns (never mse_W / mse_G of the second cohort); refuses per-case files and
    DRY RUN labels (the checks of v6style.load_cells)."""
    if os.path.basename(path).endswith("_cases.csv"):
        raise SystemExit(f"{path}: per-case files are never read by a figure script")
    if not os.path.isfile(path):
        raise SystemExit(f"table not found: {path}")
    d = pd.read_csv(path, usecols=cols)
    labels = sorted(set(map(str, d["label"].dropna().unique())))
    dry = any(S.DRY_PAT.search(s) for s in labels)
    if dry and not allow_dry:
        raise SystemExit(f"{path}: label says {labels}; refusing a DRY RUN table (use --allow-dry-run to develop)")
    print(f"read {path}: {len(d)} rows, columns {cols}, label {labels}")
    return d, dry


def allowed_second(L: dict) -> dict:
    """The entries of results_rule_C_lumiere.json this figure may use; nothing else is kept."""
    L5, L6 = L["L5"], L["L6"]
    more = L["exploratory_beyond_addendum_1"]["more"]["per_system"]
    out = {
        "label": L["label"],
        "n_pairs": L["meta"]["n_pairs_S"], "n_patients": L["meta"]["n_patients_S"],
        "n_cells": L5["n_cells"], "n_key": L5["CL5"]["n_cells"],
        "CL4": {k: L5["CL4"][k] for k in ("spearman", "ratio_of_sums_lumiere_over_brats", "n_cells")},
        "CL6": {k: L5["CL6"][k] for k in ("point", "lo95", "hi95", "n_cells")},
        "CL6_fits": {k: v["n_fold_fits"] for k, v in L5["CL6"]["fold_betas"].items()},
        "C6_vs_meet": {s: dict(more[s]["C6_vs_meet"]) for s in ALL8},
        "L6": {k: L6[k] for k in ("n_pairs_eligible", "n_patients", "n_PD", "n_not_PD")},
        "CL7": {k: L6["CL7"][k] for k in ("point", "lo95", "hi95")},
        "auroc_diff": {s: dict(L6["systems"][s]["W_minus_naive"]) for s in ALL8},
    }
    return out


def allowed_first(J: dict) -> dict:
    hyp = J["primary"]["hypotheses"]
    ps = J["exploratory_beyond_rule_C"]["primary"]["per_system"]
    return {"label": J["label"], "n_pairs": J["meta"]["n_pairs"]["coreg_cube"],
            "n_patients": J["meta"]["n_patients"]["coreg_cube"],
            "C6": {k: hyp["C6"][k] for k in ("point", "lo95", "hi95")},
            "C6_vs_meet": {s: dict(ps[s]["C6_vs_meet"]) for s in ALL8}}


def close(a, b, what, tol=TOL):
    if not (np.isfinite(a) and np.isfinite(b) and abs(a - b) <= tol * max(1.0, abs(b))):
        raise SystemExit(f"ASSERTION FAILED: {what}: computed {a!r}, analysis output {b!r}")
    print(f"assert ok: {what}: {a:.6g}")


def same(a, b, what):
    if a != b:
        raise SystemExit(f"ASSERTION FAILED: {what}: {a!r} != {b!r}")
    shown = f"{len(a)} items" if isinstance(a, (set, list, dict)) and len(a) > 4 else repr(a)
    print(f"assert ok: {what}: {shown}")


def load(a):
    cells, d1 = read_table(os.path.join(a.second, "cells_S_coreg_against_F.csv"), CSV_COLS, a.allow_dry_run)
    with open(os.path.join(a.second, "results_rule_C_lumiere.json")) as fh:
        raw = json.load(fh)
    if S.DRY_PAT.search(str(raw.get("label", ""))) and not a.allow_dry_run:
        raise SystemExit("second-cohort JSON: label says DRY RUN; refusing")
    L = allowed_second(raw)
    del raw
    with open(os.path.join(a.second, "cl4_discovery_cells.json")) as fh:
        disc = json.load(fh)["discovery_E_RB2_cells"]
    Jraw, d2 = S.read_json_checked(os.path.join(a.first, "results_rule_C_test.json"), a.allow_dry_run)
    J = allowed_first(Jraw)
    del Jraw
    bcells, d3 = read_table(os.path.join(a.first, "cells_coreg_cube.csv"), CSV_COLS_FIRST, a.allow_dry_run)
    dry = d1 or d2 or d3 or bool(S.DRY_PAT.search(L["label"])) or bool(S.DRY_PAT.search(str(J["label"])))
    return cells, L, disc, J, bcells, dry


# ------------------------------------------------------------------------------------------------ checks
def checks(cells, L, disc, J, bcells):
    """Every headline value drawn is recomputed from the tables and compared with the analysis outputs."""
    six = cells[cells.method.isin(SIX)].copy()
    same(len(cells), 672, "second-cohort table rows (8 systems x 3 regions x 14 subsets x 2 directions)")
    same(len(bcells), 672, "first-cohort table rows (8 systems x 3 regions x 14 subsets x 2 directions)")
    same(len(six), L["n_cells"], "settings of the six systems = L5.n_cells")
    same(set(cells.n_pairs), {L["n_pairs"]}, "pairs per setting = meta.n_pairs_S")
    same(set(cells.n_patients), {L["n_patients"]}, "patients per setting = meta.n_patients_S")
    lk = six.apply(lambda r: S.lacks_key(r.region, r.subset), axis=1)
    same(int(lk.sum()), L["n_key"], "settings without the defining source = L5.CL5.n_cells")
    same(bool(((six.family == "KEY") == lk).all()), True, "family KEY = lacks the defining source")
    six["lacks_key"] = lk.to_numpy()
    dmax = float((cells.plf_naive - cells.mse_naive).abs().max())
    if dmax > 1e-12:
        raise SystemExit(f"ASSERTION FAILED: plf_naive and mse_naive differ on the second cohort (max {dmax})")
    print(f"assert ok: plf_naive = mse_naive on the second cohort (max |diff| {dmax:.1e})")
    # (b) ranking of switch costs: discovery E[R_B^2] against the second cohort's as-acquired cost
    if not re.search(r"\b118 BraTS discovery pairs\b", disc["definition"]) or "naive error E[R_B^2]" not in \
            disc["definition"]:
        raise SystemExit("cl4_discovery_cells.json: definition is not the 118-pair naive E[R_B^2]")
    n_disc = int(re.search(r"\b(\d+) BraTS discovery pairs\b", disc["definition"]).group(1))
    m = re.search(r"validation (\d+) \+ calibration (\d+)", disc["definition"])
    if not m or int(m.group(1)) + int(m.group(2)) != n_disc:
        raise SystemExit("cl4_discovery_cells.json: validation + calibration pairs do not add up to the stated total")
    print(f"assert ok: discovery pairs {n_disc} = validation {m.group(1)} + calibration {m.group(2)}")
    vals = disc["values"]
    same(len(vals), disc["n_cells"], "discovery values = n_cells")
    keys = six.method + "|" + six.region + "|" + six.subset + "|" + six.direction
    same(set(keys), set(vals), "setting keys of the table = keys of the discovery values (system|region|subset|dir)")
    six["x_disc"] = keys.map(vals).astype(float)
    six["y_second"] = six.plf_naive.astype(float)
    rho = float(six.x_disc.rank().corr(six.y_second.rank()))
    ratio = float(six.y_second.sum() / six.x_disc.sum())
    close(rho, L["CL4"]["spearman"], "rank correlation of the switch costs (CL4 spearman)")
    close(ratio, L["CL4"]["ratio_of_sums_lumiere_over_brats"], "ratio of sums second / first cohort (CL4)")
    same(f"{rho:.3f}", "0.949", "printed rank correlation")
    same(f"{ratio:.3f}", "1.297", "printed ratio of sums")
    same(L["CL4"]["n_cells"], len(six), "CL4 settings = 504")
    # (c) ACORN with the site's own weight against common-subset: pooled and per system, both cohorts
    close(float(six.mse_C6.sum() / six.mse_meet.sum() - 1), L["CL6"]["point"], "second cohort, six systems pooled (CL6)")
    for s in ALL8:
        g = cells[cells.method == s]
        close(float(g.mse_C6.sum() / g.mse_meet.sum() - 1), L["C6_vs_meet"][s]["point"],
              f"second cohort, {s}, site weight vs common-subset")
    b6 = bcells[bcells.method.isin(SIX)].copy()
    close(float(b6.mse_C6.sum() / b6.mse_meet.sum() - 1), J["C6"]["point"], "first cohort, six systems pooled (C6)")
    for s in ALL8:
        g = bcells[bcells.method == s]
        close(float(g.mse_C6.sum() / g.mse_meet.sum() - 1), J["C6_vs_meet"][s]["point"],
              f"first cohort, {s}, site weight vs common-subset")
    same(round(-100 * L["CL6"]["point"], 1), 29.7, "printed second-cohort pooled reduction (29.7 %)")
    same(round(-100 * J["C6"]["point"], 1), 11.7, "printed first-cohort pooled reduction (11.7 %)")
    # (e) AUROC difference: ACORN-K equals the reported CL7
    for k in ("point", "lo95", "hi95"):
        close(L["auroc_diff"]["acorn_k"][k], L["CL7"][k], f"ACORN-K AUROC difference {k} = CL7")
    same(tuple(f"{L['CL7'][k]:+.3f}" for k in ("point", "lo95", "hi95")), ("+0.096", "+0.060", "+0.135"),
         "printed CL7")
    # (a) design counts
    same(L["L6"]["n_PD"] + L["L6"]["n_not_PD"], L["L6"]["n_pairs_eligible"], "rated pairs = PD + other")
    same(set(L["CL6_fits"].values()), {125}, "fold fits per region x direction (5 folds x 25 fold seeds)")
    return six, b6, n_disc


def heat_block(six, what):
    """Per subset (rows) and region x direction (columns), six systems summed: ACORN with the site's own weight over
    common-subset (sum of mse_C6 over sum of mse_meet of the same setting). Only these two columns are read here."""
    cnt = six.groupby(["subset", "region", "direction"]).size()
    same(set(cnt.unique()), {len(SIX)}, f"{what}: six systems in every setting")
    g = six.groupby(["subset", "region", "direction"])[["mse_meet", "mse_C6"]].sum()
    M = np.full((len(ROWS), len(COLS)), np.nan)
    out = np.zeros_like(M, dtype=bool)
    for i, sub in enumerate(ROWS):
        for j, (r, d) in enumerate(COLS):
            v = g.loc[(sub, r, d)]
            M[i, j] = v.mse_C6 / v.mse_meet
            out[i, j] = S.lacks_key(r, sub)
    assert np.isfinite(M).all()
    P = 100 * (1 - M)
    if not (P.min() > LO and P.max() < HI):
        raise SystemExit(f"ASSERTION FAILED: {what}: reductions {P.min():.2f}-{P.max():.2f} % outside the colour scale")
    pooled = float(g.mse_C6.sum() / g.mse_meet.sum())
    return M, out, pooled


def heat_matrix(six, b6, L, J):
    Mb, ob, pb = heat_block(b6, "first cohort")
    Ml, ol, pl = heat_block(six, "second cohort")
    close(pb - 1, J["C6"]["point"], "heat table, first-cohort block pooled = C6.point")
    close(pl - 1, L["CL6"]["point"], "heat table, second-cohort block pooled = L5.CL6.point")
    same(int(ob.sum()), int(ol.sum()), "outlined settings per block")
    same(int(ol.sum()) * len(SIX), L["n_key"], "outlined settings x six systems = L5.CL5.n_cells")
    return np.hstack([Mb, Ml]), np.hstack([ob, ol])


# ------------------------------------------------------------------------------------------------ panels
def txt(ax, x, y, s, **kw):
    kw.setdefault("ha", "left")
    kw.setdefault("va", "center")
    return G.label(ax, x, y, s, **kw)


def _ticks_plain(ax, ticks, fmt="{:g}"):
    from matplotlib.ticker import FixedLocator, FuncFormatter
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: S.fmt_num(v, fmt)))


def panel_a(F, L, n_disc):
    cv = F.cv
    x0, y0, w, h = S.framed_panel(F, 0.4, 0.4, 173.0, 26.6, "a",
                                  "Design: weights carried over unchanged, the site’s own weight and the expert rating")
    yb, hb = y0 + 0.2, h - 0.2
    ymid = yb + hb / 2 + 1.4
    tab = S.FRAME
    # 1. first cohort: the weights from its validation and calibration pairs (schematic cost parabola: common-subset
    #    at beta = 0, as-acquired at beta = 1, the label-free weight at its minimum, shaded the weights at least as
    #    good as both, |beta - beta*| <= min(beta*, 1 - beta*))
    bx, bw = x0, 38.0
    yc = G.subbox(cv, bx, yb, bw, hb, "First cohort: BraTS 2024 GLI", tag_color=tab)
    bstar = 0.42
    G.parabola(cv, bx + 3.4, yc + 0.6, 9.6, 10.0, beta_star=bstar, pi_star=0.22, curvature=1.6,
               marks=[(0.0, S.EST_COL["common_subset"], "s"), (1.0, S.EST_COL["as_acquired"], "o"),
                      (bstar, S.EST_COL["acorn"], "D")],
               shade=(bstar - min(bstar, 1 - bstar), bstar + min(bstar, 1 - bstar)), xlabel=None, ylabel=None)
    txt(cv, bx + 2.8, yc + 0.9, r"$\Pi$", ha="right", va="top")
    txt(cv, bx + 8.2, yc + 12.6, r"weight $\beta$", ha="center")
    for k, s in enumerate([f"{n_disc} validation and", "calibration pairs;", "label-free weight per",
                           "region and direction"]):
        txt(cv, bx + 15.0, yc + 1.4 + 3.05 * k, s)
    # arrow: carried over unchanged
    a0 = bx + bw
    G.arrow(cv, [(a0 + 0.8, ymid), (a0 + 11.2, ymid)])
    txt(cv, a0 + 6.0, ymid - 2.4, "weights", ha="center")
    txt(cv, a0 + 6.0, ymid + 2.6, "unchanged", ha="center")
    # 2. second cohort: pairs, settings, reference change (one of the 14 subsets as an example, t1c withheld)
    bx2, bw2 = a0 + 12.0, 52.0
    yc = G.subbox(cv, bx2, yb, bw2, hb, "Second cohort: LUMIERE", tag_color=tab)
    gy = yc + 1.6
    G.source_glyph(cv, bx2 + 2.0, gy, S.FULL, sq=1.8, gap=0.32, style="dark")
    G.arrow(cv, [(bx2 + 10.6, gy), (bx2 + 14.0, gy)], kind="plain", head_len=1.1, head_w=0.9)
    G.source_glyph(cv, bx2 + 14.6, gy, "t1n+t2w+t2f", sq=1.8, gap=0.32, style="dark", absent="dashed")
    txt(cv, bx2 + 6.0, gy + 3.1, "visit 1", ha="center", color=S.GREY_TXT)
    txt(cv, bx2 + 18.6, gy + 3.1, "visit 2", ha="center", color=S.GREY_TXT)
    txt(cv, bx2 + 24.4, gy - 0.1, f"{L['n_pairs']} visit pairs, {L['n_patients']} patients,")
    txt(cv, bx2 + 24.4, gy + 3.0, "four sources at both visits")
    txt(cv, bx2 + 2.0, gy + 6.6, f"{L['n_cells']} settings, {L['n_key']} without the defining source;")
    txt(cv, bx2 + 2.0, gy + 9.7, "error about the system’s complete-source change")
    # arrow from the site's own weight
    a1 = bx2 + bw2
    G.arrow(cv, [(a1 + 11.2, ymid), (a1 + 0.8, ymid)])
    txt(cv, a1 + 6.0, ymid - 2.4, "own", ha="center")
    txt(cv, a1 + 6.0, ymid + 2.6, "weight", ha="center")
    # 3. the site's own weight, cross-fitted by patient
    bx3, bw3 = a1 + 12.0, 29.0
    yc = G.subbox(cv, bx3, yb, bw3, hb, "Site’s own weight", tag_color=SITE_FILL)
    fw, fh = 4.1, 2.8
    for k in range(5):                               # folds by patient (5 folds); one held out
        G.rect(cv, bx3 + 2.0 + k * (fw + 0.55), yc + 0.6, fw, fh,
               fc=S.WHITE, ec=SITE_INK if k == 2 else S.EDGE, lw=S.LW,
               hatch="////" if k == 2 else None)
    for k, s in enumerate(["from the cohort’s own", "unannotated complete", "visit pairs, cross-fitted",
                           "by patient"]):
        txt(cv, bx3 + 2.0, yc + 5.3 + 2.95 * k, s)
    # 4. the expert rating at the later visit
    bx4 = bx3 + bw3 + 1.6
    bw4 = x0 + w - bx4
    yc = G.subbox(cv, bx4, yb, bw4, hb, "Expert rating", tag_color=tab)
    n_pd, n_ot = L["L6"]["n_PD"], L["L6"]["n_not_PD"]
    bwid = bw4 - 4.0
    w_pd = bwid * n_pd / (n_pd + n_ot)
    G.rect(cv, bx4 + 2.0, yc + 0.4, w_pd, 3.6, fc="#595959", ec=S.EDGE)
    G.rect(cv, bx4 + 2.0 + w_pd, yc + 0.4, bwid - w_pd, 3.6, fc=S.WHITE, ec=S.EDGE)
    txt(cv, bx4 + 2.0 + w_pd / 2, yc + 2.25, f"{n_pd}", ha="center", color=S.WHITE)
    txt(cv, bx4 + 2.0 + w_pd + (bwid - w_pd) / 2, yc + 2.25, f"{n_ot}", ha="center")
    for k, s in enumerate(["progressive disease", "(dark) or other,",
                           f"later visit; {L['L6']['n_pairs_eligible']} pairs"]):
        txt(cv, bx4 + 2.0, yc + 6.6 + 3.0 * k, s)


B_LO, B_HI = 4e-4, 5.0


def panel_b(F, six, ytop):
    S.panel_title_bold(F, 0.4, ytop, "b", "Ranking of as-acquired switch costs")
    # region key in one line above the axes and its histogram (no legend over the data)
    S.legend_strip(F.cv, 13.0, ytop + 6.2, [{"kind": "region", "region": r, "label": r} for r in S.REGIONS],
                   gap=3.0, sym_w=2.2)
    ax = F.ax(12.6, ytop + 14.6, 31.5, 29.6, style="both")
    x, y = six.x_disc.to_numpy(), six.y_second.to_numpy()
    if not (x.min() > B_LO and x.max() < B_HI and y.min() > B_LO and y.max() < B_HI):
        raise SystemExit(f"ASSERTION FAILED: panel b: data range x {x.min():.2e}-{x.max():.2e}, "
                         f"y {y.min():.2e}-{y.max():.2e} not strictly inside the axis limits {B_LO}-{B_HI}")
    print(f"assert ok: panel b: all {len(x)} settings inside the axis limits (x {x.min():.2e}-{x.max():.2e}, "
          f"y {y.min():.2e}-{y.max():.2e})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(B_LO, B_HI)
    ax.set_ylim(B_LO, B_HI)
    ax.plot([B_LO, B_HI], [B_LO, B_HI], color=S.REFLINE, lw=0.6, ls=(0, (3, 2)), zorder=1)
    n_drawn = 0
    for reg in S.REGIONS:                            # one fill for all settings
        m = (six.region == reg).to_numpy()
        col = S.REGION_COL[reg]
        ax.scatter(x[m], y[m], s=S.region_s(reg, 4.6), marker=S.REGION_MARKER[reg],
                   facecolor=col, edgecolor=S.WHITE, linewidth=0.25, zorder=3, alpha=0.95)
        n_drawn += int(m.sum())
    same(n_drawn, len(six), "panel b: settings drawn")
    S.plain_log_ticks(ax)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(mpl.ticker.FixedLocator([0.001, 0.01, 0.1, 1]))
    ax.set_xlabel(r"As-acquired cost $\Pi$, first cohort")
    ax.set_ylabel(r"As-acquired cost $\Pi$, second cohort")
    groups = [(x[(six.region == r).to_numpy()], y[(six.region == r).to_numpy()], S.REGION_COL[r]) for r in S.REGIONS]
    S.marginal_hist(ax, x, y, bins=22, size=4.6, pad=0.5, groups=groups)
    return ax


SIX_ORDER = [s for s in ALL8 if s in SIX]


def forest_rows(vals: dict, pooled: dict, label: bool):
    """Rows of a forest of the error reduction (per cent, positive = lower error): pooled, gap, six, gap, two."""
    def row(name, v, bold=False):
        e, l, u = -100 * v["point"], -100 * v["hi95"], -100 * v["lo95"]
        return {"label": name if label else "", "est": e, "lo": l, "hi": u, "color": SITE_INK, "marker": "D",
                "bold": bold}
    # group headers name the two kinds of system (six any-subset systems; two further systems)
    rows = [row("Six systems pooled", pooled, True), {"header": "Any-subset systems" if label else ""}]
    rows += [row(S.SYSTEM_NAME[s], vals[s]) for s in SIX_ORDER]
    rows += [{"header": "Further systems" if label else ""}]
    rows += [row(S.SYSTEM_NAME[s], vals[s]) for s in S.EXTRA]
    return rows


def facet_header(F, ax, s, width_mm, color=S.INK):
    """Italic header centred over a facet (plot and estimate column), with a thin rule under it."""
    T = S.local_mm(ax, 0, 1, ax.transAxes)
    ax.text(width_mm / 2, -1.6, s, transform=T, ha="center", va="bottom", fontsize=S.FS, style="italic",
            color=color, clip_on=False)
    ax.add_artist(Line2D([0.0, width_mm], [-1.0, -1.0], color=S.EDGE, lw=0.5, transform=T, clip_on=False))


C_X = (81.6, 128.4)                   # left edges of the two facets of (c); (e) starts at the first


def panel_c(F, L, J, ytop):
    S.panel_title_bold(F, 52.6, ytop, "c", "ACORN with the site’s own weight against common-subset, per system")
    xl = (-38, 42)
    for k, (x0, vals, pooled, head) in enumerate([
            (C_X[0], J["C6_vs_meet"], J["C6"], f"First cohort ({J['n_pairs']} pairs)"),
            (C_X[1], L["C6_vs_meet"], L["CL6"], f"Second cohort ({L['n_pairs']} pairs)")]):
        ax = F.ax(x0, ytop + 8.2, 20.5, 34.5, style="x")
        rows = forest_rows(vals, pooled, label=(k == 0))
        S.forest(ax, rows, ref=0.0, est_header="% (95% CI)", xlim=xl, ms=3.0, col_pad=1.4)
        # ACORN with the site's own weight: tinted ACORN fill, darker shade of the tint for edge and interval
        for ln in ax.lines:
            if ln.get_marker() == "D" and str(ln.get_markerfacecolor()).upper() != S.WHITE:
                ln.set_markerfacecolor(SITE_FILL)
        p = rows[0]
        ax.plot([p["est"]], [0], ls="none", marker="D", ms=4.4, mfc=SITE_FILL, mec=SITE_INK, mew=0.7, zorder=6)
        _ticks_plain(ax, [-30, 0, 30])
        ax.set_xlabel("Error reduction (%)")
        facet_header(F, ax, head, 20.5 + 1.4 + 19.6)


def count_frames(ax) -> int:
    """Frames drawn by S.frame_defining on this axes (settings without the defining source)."""
    want = mpl.colors.to_rgba(S.FRAME_DEF_COL)
    return sum(1 for p in ax.patches if isinstance(p, Rectangle) and p.get_facecolor()[3] == 0
               and np.allclose(p.get_edgecolor(), want))


def text_colour(fc: str) -> str:
    """Black or white digits by the library's luminance rule (S.heat_table: white below 0.30)."""
    return S.WHITE if S._lum(fc) < 0.30 else S.INK


def pct_text(P):
    """Integer per cent, true minus sign; a negative value that rounds to 0 prints as -0 (a small increase of the error)."""
    out = []
    for row in P:
        r = []
        for v in row:
            k = int(np.round(v))
            r.append(f"{S.MINUS}{-k}" if (k < 0 or (k == 0 and v < 0)) else f"{k}")
        out.append(r)
    return out


D_X0 = 0.4                            # left edge of panel (d)
D_CELL = 4.55                         # cell width (mm) of the heat table
D_GAP = 0.5                           # gap between the two cohorts, in cells


def panel_d(F, M, out, L, J, ytop):
    S.panel_title_bold(F, D_X0, ytop, "d", "Site’s own weight against common-subset, per setting")
    nb = len(COLS)
    # row labels as in Fig. 4(d): subset name and glyph, rows grouped by the number of sources (rotated labels)
    names = [S.SUBSET_LABEL[s] for s in ROWS]
    name_w = max(S.text_size_mm(F, s)[0] for s in names)
    glyph_sq, label_pad = 1.4, 1.0
    x_ax = D_X0 + 4.0 + name_w + 1.0 + S.glyph_width(glyph_sq, 0.25) + label_pad + 0.2
    w_ax = D_CELL * (2 * nb + D_GAP) + 0.04 * D_CELL
    y_ax = ytop + 16.0
    nru = len(ROWS) + 2 * 0.45
    h_ax = 2.72 * nru + 0.04 * 2.72
    ax = F.ax(x_ax, y_ax, w_ax, h_ax, style=None)
    P = 100.0 * (1.0 - M)                            # error reduction of the site weight against common-subset, %
    T_TXT = pct_text(P)
    cols = [DIR_SHORT[d] for _, d in COLS] * 2
    groups = [(r, 2 * i + b * nb, 2 * i + 1 + b * nb) for b in range(2) for i, r in enumerate(S.REGIONS)]
    res = S.heat_table(ax, M, text=T_TXT, row_labels=names, row_glyphs=ROWS, cmap=CMAP_D, norm=NORM_D, outline=out,
                       col_labels=cols, col_groups=groups, col_gaps=[nb - 1], row_gaps=[3, 9], gap=D_GAP,
                       glyph_sq=glyph_sq, label_pad=label_pad)
    same(count_frames(ax), int(out.sum()), "panel d: framed settings drawn (S.frame_defining)")
    xs, ys = res["x"], res["y"]
    # digits black or white by the printed value (two cells that print the same number get the same colour)
    n_rec = 0
    for t in ax.texts:
        if t.get_transform() is not ax.transData:
            continue
        tx, ty = t.get_position()
        j = int(np.argmin(np.abs(xs - tx)))
        i = int(np.argmin(np.abs(ys + 0.03 - ty)))
        if abs(xs[j] - tx) > 1e-6 or abs(ys[i] + 0.03 - ty) > 1e-6:
            continue
        k = int(T_TXT[i][j].replace(S.MINUS, "-"))
        t.set_color(text_colour(to_hex(CMAP_D(NORM_D(1.0 - k / 100.0)))))
        n_rec += 1
    same(n_rec, M.size, "panel d: digits coloured by the printed value")
    for b, s in enumerate(["First cohort", "Second cohort"]):
        xa, xb = xs[b * nb] - 0.5, xs[b * nb + nb - 1] + 0.5
        T = S.local_mm(ax, xa, ys[0] - 0.5)
        Tb = S.local_mm(ax, xb, ys[0] - 0.5)
        wmm = Tb.transform((0, 0))[0] - T.transform((0, 0))[0]
        wmm /= F.fig.dpi * S.MM_IN
        ax.text(wmm / 2, -9.6, s, transform=T, ha="center", va="bottom", fontsize=S.FS, style="italic",
                clip_on=False)
        ax.add_artist(Line2D([0.1, wmm - 0.1], [-9.0, -9.0], color=S.EDGE, lw=0.5, transform=T, clip_on=False))
    # row groups by the number of sources (as Fig. 4(d))
    for lab, i0, i1 in (("1 source", 0, 3), ("2 sources", 4, 9), ("3 sources", 10, 13)):
        yt0 = y_ax + (ys[i0] - 0.5 + 0.02) / (nru + 0.04) * h_ax
        yt1 = y_ax + (ys[i1] + 0.5 + 0.02) / (nru + 0.04) * h_ax
        F.cv.text(D_X0 + 1.2, (yt0 + yt1) / 2, lab, rotation=90, ha="center", va="center", fontsize=S.FS)
        F.cv.add_line(Line2D([D_X0 + 3.0, D_X0 + 3.0], [yt0 + 0.4, yt1 - 0.4], color=S.EDGE, lw=0.5))
    # vertical colour bar at the right, in per cent (linear axis), colours of the shared ratio scale
    xr = x_ax + w_ax
    cb_x, cb_y, cb_h = xr + 1.6, y_ax + 2.0, h_ax - 4.0
    cax = F.ax(cb_x, cb_y, 1.6, cb_h, style=None)
    pv = np.linspace(LO, HI, 351)
    img = np.array([[CMAP_D(NORM_D(1.0 - p / 100.0))] for p in pv])
    cax.imshow(img, aspect="auto", origin="lower", extent=(0, 1, LO, HI), interpolation="nearest")
    cax.set_xlim(0, 1)
    cax.set_ylim(LO, HI)
    cax.set_xticks([])
    cax.yaxis.tick_right()
    cax.set_yticks([0, 20, 40, 60])
    cax.set_yticklabels([S.fmt_num(v, "{:g}") for v in (0, 20, 40, 60)])
    cax.tick_params(axis="y", length=1.6, width=0.4, direction="out", pad=1.0)
    for sp in cax.spines.values():
        sp.set_linewidth(0.4)
    G.label(F.cv, cb_x + 0.8, cb_y - 1.2, "%", va="bottom", ha="center")
    return ax, cb_x + 1.6 + 1.0 + S.text_size_mm(F, "60")[0]


def panel_e(F, L, ytop, x_left):
    S.panel_title_bold(F, x_left, ytop, "e", "Progression, t1c withheld: AUROC gain of ACORN")
    rows = [{"header": "Any-subset systems"}]
    for s in ALL8:
        if s == "dedicated":
            rows.append({"header": "Further systems"})
        v = L["auroc_diff"][s]
        rows.append({"label": S.SYSTEM_NAME[s], "est": v["point"], "lo": v["lo95"], "hi": v["hi95"],
                     "color": S.EST_COL["acorn"], "marker": "D", "bold": s == "acorn_k"})
    lab_w = max(max(S.text_size_mm(F, r["label"])[0] for r in rows if r.get("label")),
                max(S.text_size_mm(F, r["header"], style="italic")[0] for r in rows if "header" in r))
    col_pad = 1.4
    est_w = max(S.text_size_mm(F, "0.096 (0.060–0.135)")[0], S.text_size_mm(F, "Difference (95% CI)")[0])
    x_ax = x_left + lab_w + 1.2 + 0.4
    w_ax = 173.4 - est_w - col_pad - x_ax
    if w_ax < 24.0:
        raise SystemExit(f"panel e: plot only {w_ax:.1f} mm wide")
    ax = F.ax(x_ax, ytop + 8.2, w_ax, 41.4, style="x")
    S.forest(ax, rows, ref=0.0, est_header="Difference (95% CI)", fmt="{:.3f}", xlim=(-0.02, 0.16), ms=3.0,
             col_pad=col_pad)
    k0 = next(i for i, r in enumerate(rows) if r.get("label") == S.SYSTEM_NAME["acorn_k"])
    y0 = -float(k0)
    ax.axhspan(y0 - 0.5, y0 + 0.5, xmin=0, xmax=1, color=S.lighten(S.EST_COL["acorn"], 0.88), zorder=0, lw=0)
    ax.plot([rows[k0]["est"]], [y0], ls="none", marker="D", ms=4.4, mfc=S.EST_COL["acorn"], mec=S.EST_COL["acorn"],
            zorder=6)
    _ticks_plain(ax, [0, 0.05, 0.1, 0.15])
    ax.set_xlabel("AUROC, ACORN − as-acquired")
    facet_header(F, ax, f"{L['L6']['n_pairs_eligible']} rated pairs of {L['L6']['n_patients']} patients",
                 w_ax + col_pad + est_w)
    print(f"panel e: labels from {x_left:.1f} mm, plot {x_ax:.1f}-{x_ax + w_ax:.1f} mm, estimates to "
          f"{x_ax + w_ax + col_pad + est_w:.1f} mm")
    return ax


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--second", required=True, help="analysis outputs of the second cohort (LUMIERE folder)")
    ap.add_argument("--first", required=True, help="analysis outputs of the first cohort (BraTS folder)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-dry-run", action="store_true")
    ap.add_argument("--draft", action="store_true", help="write despite layout problems (never into the repository)")
    a = ap.parse_args(argv)
    if a.draft and os.path.abspath(a.out).startswith(S.ROOT + os.sep):
        raise SystemExit("--draft output is never written into the repository")
    fp = S.setup()
    # this figure only: reproducible SVG ids; Greek letters of mathtext in the text face that setup() resolved (TeX Gyre
    # Termes with V6_FONT_DIR, else Times New Roman or Liberation Serif; one face for all figures)
    fam = font_manager.FontProperties(fname=fp).get_name()
    mpl.rcParams.update({"svg.hashsalt": NAME, "mathtext.fontset": "custom", "mathtext.rm": fam,
                         "mathtext.it": f"{fam}:italic", "mathtext.bf": f"{fam}:bold",
                         "mathtext.cal": f"{fam}:italic", "mathtext.sf": fam, "mathtext.tt": fam})
    print(f"text and mathtext face: {fam} ({os.path.basename(fp)})")
    cells, L, disc, J, bcells, dry = load(a)
    S.refuse_repo_out(a.out, dry)
    six, b6, n_disc = checks(cells, L, disc, J, bcells)
    M, out = heat_matrix(six, b6, L, J)
    nb = len(COLS)
    print(f"heat (descriptive): site weight / common-subset, first cohort {M[:, :nb].min():.2f}-{M[:, :nb].max():.2f}, "
          f"second cohort {M[:, nb:].min():.2f}-{M[:, nb:].max():.2f}; second-cohort cells below 1: "
          f"{int((M[:, nb:] < 1).sum())} of {M[:, nb:].size}; first-cohort cells printed below 1.00: "
          f"{int((np.round(M[:, :nb], 2) < 1).sum())} of {M[:, :nb].size}")

    F = S.V6Figure(height_mm=H_MM)
    panel_a(F, L, n_disc)
    panel_b(F, six, 29.8)
    panel_c(F, L, J, 29.8)
    _, d_right = panel_d(F, M, out, L, J, 83.0)
    panel_e(F, L, 83.0, d_right + 3.0)
    if dry:
        S.stamp_dry_run(F)
    F.save(a.out, NAME, strict=not a.draft)


if __name__ == "__main__":
    main()
