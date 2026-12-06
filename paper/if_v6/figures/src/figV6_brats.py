"""Fig. v6-brats: change error on BraTS 2024 GLI (first cohort), four panels, drawn to fit its page at scale 1.0.

Letters follow the reading order (left to right, top to bottom):
(a) top left: pooled error reductions (six any-subset systems) with the three sensitivity analyses under each primary
    estimate;
(b) top right: ablation-style table of levels: the error of each estimate (as-acquired, common-subset, ACORN, ACORN with
    the site's own weight, ACORN-R) relative to that of the complete-source change, six systems and both directions
    pooled; rows: all settings and each region, the settings without the defining source and each region, and the
    number of sources at the reduced visit x region (descriptive regroupings, exact sums);
(c) middle: the four comparisons per system, all eight systems (six any-subset systems and two further systems), with
    the estimate and its 95 % interval printed beside each facet;
(d) bottom: heat table: error of as-acquired, common-subset and ACORN relative to the complete-source change, per subset
    and region x direction, six systems pooled (descriptive, exact sums).

Inputs (aggregate analysis outputs only): <brats>/results_rule_C_test.json, cells_coreg_cube.csv, cells_coreg_log.csv,
cells_unaligned_cube.csv. Every plotted number is read from these files; the pooled and per-system values drawn in (a)
and (c) are taken from the JSON and re-derived from the per-setting tables (the script stops when they differ); the
regrouped sums of (b) and (d) are checked to reproduce every pooled point estimate of the JSON they contain (C1, C2, C3,
C5, C6, C6 against as-acquired and the per-region values without the defining source).

    python -I -B figV6_brats.py --brats <folder of the BraTS analysis outputs> --out paper/if_v6/figures
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import matplotlib as mpl  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import v6style as S  # noqa: E402

NAME = "figV6_brats"
TOL = 1e-9                         # agreement of a re-derived pooled value with the JSON (fractions)
HEIGHT = 196.0                     # canvas (mm); the page takes it at scale 1.0 with a legend of about 8 lines

# keys of the JSON sensitivities and the display names (order = order of the sub-rows)
SENS = (("ln(V + 0.5 mL) scale (coreg; log-scale parameters)", "logarithmic scale", "P", "log"),
        ("unaligned protocol (cube root; primary parameters)", "separate acquisition grids", "X", "grids"),
        ("trimmed at the discovery 95th percentile of |R| (coreg, cube root)", "extreme revisions trimmed", "v", "trim"))

# comparison -> (numerator column, denominator column)
COMP_COLS = {"W_vs_naive": ("mse_W", "mse_naive"), "W_vs_meet": ("mse_W", "mse_meet"),
             "G_vs_meet": ("mse_G", "mse_meet"), "C6_vs_meet": ("mse_C6", "mse_meet")}


# ------------------------------------------------------------------------------------------------- data and checks
def red(c: dict) -> tuple[float, float, float]:
    """Error reduction in % (positive = lower error) and its interval, from a JSON comparison (fractions)."""
    return -100.0 * c["point"], -100.0 * c["hi95"], -100.0 * c["lo95"]


def pooled(d, num: str, den: str) -> float:
    """Pooled change in error over the settings of d: sum of num / sum of den - 1 (confirm_rule_c.py pooled())."""
    return float(d[num].sum() / d[den].sum() - 1.0)


def check(name: str, got: float, want: float, tol: float = TOL) -> None:
    if not (abs(got - want) <= tol):
        raise SystemExit(f"ASSERTION FAILED {name}: re-derived {got:.12f} != JSON {want:.12f}")
    CHECKS.append(f"{name}: {want:+.6f} (re-derived {got:+.6f})")


CHECKS: list[str] = []


def load(brats: str, allow_dry: bool):
    J, dry_j = S.read_json_checked(os.path.join(brats, "results_rule_C_test.json"), allow_dry)
    cube, d1 = S.load_cells(os.path.join(brats, "cells_coreg_cube.csv"), allow_dry)
    logt, d2 = S.load_cells(os.path.join(brats, "cells_coreg_log.csv"), allow_dry)
    unal, d3 = S.load_cells(os.path.join(brats, "cells_unaligned_cube.csv"), allow_dry)
    dry = dry_j or d1 or d2 or d3
    if not dry:
        if J.get("label") != "RULE C TEST READING":
            raise SystemExit(f"unexpected JSON label {J.get('label')!r}")
    return J, cube, logt, unal, dry


def derive_and_assert(J, cube, logt, unal):
    """Re-derive every value drawn in (a) and (c) from the per-setting tables and compare it with the JSON."""
    H = J["primary"]["hypotheses"]
    six = cube[cube["method"].isin(S.MULTI)]
    # design facts
    if len(six) != H["n_cells"] or len(six) != 504:
        raise SystemExit(f"six systems: {len(six)} settings, JSON n_cells {H['n_cells']}")
    nkey = int((six["family"] == "KEY").sum())
    if nkey != H["C5"]["n_cells"] or nkey != 252:
        raise SystemExit(f"settings without the defining source: {nkey}, JSON {H['C5']['n_cells']}")
    for col, key in (("n_pairs", "n_pairs"), ("n_patients", "n_patients")):
        vals = set(cube[col].unique())
        want = J["meta"][key]["coreg_cube"]
        if vals != {want}:
            raise SystemExit(f"{col} {vals} != JSON meta {want}")
    CHECKS.append(f"504 settings of the six systems, 252 without the defining source, n_pairs "
                  f"{J['meta']['n_pairs']['coreg_cube']}, n_patients {J['meta']['n_patients']['coreg_cube']} in every row")
    # the defining-source family of the table equals the definition in v6style (lacks_key)
    bad = [(r.region, r.subset) for r in six.itertuples() if (r.family == "KEY") != S.lacks_key(r.region, r.subset)]
    if bad:
        raise SystemExit(f"family KEY differs from lacks_key for {bad[:3]}")
    key = six[six["family"] == "KEY"]
    # primary, pooled
    check("C1 ACORN vs as-acquired (504)", pooled(six, "mse_W", "mse_naive"), H["C1"]["point"])
    check("C2 ACORN vs common-subset (504)", pooled(six, "mse_W", "mse_meet"), H["C2"]["point"])
    check("C3 ACORN-R vs common-subset (504)", pooled(six, "mse_G", "mse_meet"), H["C3"]["point"])
    check("C5 ACORN vs as-acquired (252)", pooled(key, "mse_W", "mse_naive"), H["C5"]["W_vs_naive"]["point"])
    check("C5 ACORN vs common-subset (252)", pooled(key, "mse_W", "mse_meet"), H["C5"]["W_vs_meet"]["point"])
    check("C6 site weight vs common-subset (504)", pooled(six, "mse_C6", "mse_meet"), H["C6"]["point"])
    # sensitivities
    tabs = {"log": logt, "grids": unal, "trim": cube}
    for jk, _lab, _mk, short in SENS:
        sj = J["sensitivities"][jk]
        t = tabs[short]
        s6 = t[t["method"].isin(S.MULTI)]
        k6 = s6[s6["family"] == "KEY"]
        pre = "mse_t_" if short == "trim" else "mse_"
        check(f"sens {short} C1", pooled(s6, pre + "W", pre + "naive"), sj["C1_W_vs_naive"]["point"])
        check(f"sens {short} C2", pooled(s6, pre + "W", pre + "meet"), sj["C2_W_vs_meet"]["point"])
        check(f"sens {short} C3", pooled(s6, pre + "G", pre + "meet"), sj["C3_G_vs_meet"]["point"])
        check(f"sens {short} C5 vs as-acquired", pooled(k6, pre + "W", pre + "naive"),
              sj["C5_key_W_vs_naive"]["point"])
        check(f"sens {short} C5 vs common-subset", pooled(k6, pre + "W", pre + "meet"),
              sj["C5_key_W_vs_meet"]["point"])
    # per system, all eight
    P = J["primary"]["reported"]["per_system"]
    E = J["exploratory_beyond_rule_C"]["primary"]["per_system"]
    for m in S.SYSTEMS:
        dm = cube[cube["method"] == m]
        if len(dm) != P[m]["n_cells"] or len(dm) != 84:
            raise SystemExit(f"{m}: {len(dm)} settings, JSON {P[m]['n_cells']}")
        for comp in ("W_vs_naive", "W_vs_meet", "G_vs_meet"):
            check(f"{m} {comp}", pooled(dm, *COMP_COLS[comp]), P[m][comp]["point"])
        check(f"{m} C6_vs_meet", pooled(dm, *COMP_COLS["C6_vs_meet"]), E[m]["C6_vs_meet"]["point"])
    return six


# ------------------------------------------------------------------------------------------------- drawing helpers
def fmt_ci(e: float, lo: float, hi: float) -> str:
    """'32.9 (22.7–43.9)'; with a negative bound '−5.5 (−15.0 to 0.6)' (the library's one convention)."""
    return S._ci_text(e, lo, hi, "{:.1f}")


def row_axes(F, x, y, w, h, xlim, ticks, zero=True):
    """A data axes whose y runs in mm from its top edge (rows are placed in mm); zero=False leaves the zero line to
    the caller (drawn in segments that stop short of heading rows)."""
    ax = F.ax(x, y, w, h, style="x")
    ax.set_ylim(h, 0)
    ax.set_xlim(*xlim)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: S.fmt_num(v, "{:g}")))
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])
    ax.tick_params(axis="y", length=0)
    if zero:
        ax.axvline(0, color=S.REFLINE, lw=0.5, ls=(0, (3, 2)), zorder=1)
    return ax


def point(ax, x, y, lo, hi, color, marker, ms, lw=S.LW_CI, ref=0.0):
    filled = lo > ref or hi < ref
    S.dot_ci(ax, x, y, lo, hi, color=color, marker=marker, filled=filled, ms=ms, horizontal=True, lw=lw)


XLAB = "Error reduction, %"          # one wording on every axis and column header


# ------------------------------------------------------------------------------------------------- panel (a)
def panel_a(F, J, x0, y0, w_lab, w_plot, w_est):
    H = J["primary"]["hypotheses"]
    SE = J["sensitivities"]
    A, R, SW = S.EST_COL["acorn"], S.EST_COL["acorn_r"], S.EST_COL["acorn_site"]
    MA, MR = S.EST_MARKER["acorn"], S.EST_MARKER["acorn_r"]

    def sens(code):
        return [(lab, mk, red(SE[jk][code])) for jk, lab, mk, _ in SENS]

    groups = [
        (f"All {H['n_cells']} settings", [
            ("ACORN vs as-acquired", A, MA, red(H["C1"]), sens("C1_W_vs_naive")),
            ("ACORN vs common-subset", A, MA, red(H["C2"]), sens("C2_W_vs_meet")),
            ("ACORN-R vs common-subset", R, MR, red(H["C3"]), sens("C3_G_vs_meet"))]),
        (f"{H['C5']['n_cells']} settings without the defining source", [
            ("ACORN vs as-acquired", A, MA, red(H["C5"]["W_vs_naive"]), sens("C5_key_W_vs_naive")),
            ("ACORN vs common-subset", A, MA, red(H["C5"]["W_vs_meet"]), sens("C5_key_W_vs_meet"))]),
        (f"All {H['C6']['n_cells']} settings, the site’s own weight", [
            ("ACORN, site’s own weight\nvs common-subset", SW, MA, red(H["C6"]), [])]),
    ]
    # row positions (mm from the axes top)
    P_HEAD, P_PRI, P_SEN, P_TWO, GAP = 2.6, 2.5, 2.25, 4.4, 1.0
    rows, y = [], 1.6
    for gi, (head, items) in enumerate(groups):
        if gi:
            y += GAP
        rows.append(("head", y, head))
        y += P_HEAD
        for lab, col, mk, val, sl in items:
            two = "\n" in lab
            yy = y + (P_TWO - P_PRI) / 2 if two else y
            rows.append(("pri", yy, lab, col, mk, val))
            y += P_TWO if two else P_PRI
            for slab, smk, sval in sl:
                rows.append(("sen", y, slab, col, smk, sval))
                y += P_SEN
    h = y + 0.4
    xa = x0 + w_lab
    ax = row_axes(F, xa, y0, w_plot, h, (-5, 55), [0, 10, 20, 30, 40, 50], zero=False)
    ax.set_xlabel(XLAB)
    # zero line in segments: from just below each group's heading rule to just above the next heading
    heads = [r[1] for r in rows if r[0] == "head"]
    for gi, yh in enumerate(heads):
        y_end = heads[gi + 1] - 1.6 if gi + 1 < len(heads) else h
        ax.plot([0, 0], [yh + 1.35 + 0.3, y_end], color=S.REFLINE, lw=0.5, ls=(0, (3, 2)), zorder=1)
    xe = xa + w_plot + 2.0
    drawn = []
    for r in rows:
        kind, yy = r[0], r[1]
        if kind == "head":
            F.cv.text(x0, y0 + yy, r[2], ha="left", va="center", fontsize=S.FS, style="italic")
            F.cv.add_line(Line2D([x0, xe + w_est], [y0 + yy + 1.35, y0 + yy + 1.35], color=S.GRID, lw=0.5))
            continue
        lab, col, mk, (e, lo, hi) = r[2], r[3], r[4], r[5]
        if kind == "pri":
            F.cv.text(x0 + 1.5, y0 + yy, lab, ha="left", va="center", fontsize=S.FS, linespacing=1.05)
            point(ax, e, yy, lo, hi, col, mk, 3.6)
            F.cv.text(xe, y0 + yy, fmt_ci(e, lo, hi), ha="left", va="center", fontsize=S.FS)
        else:
            F.cv.text(x0 + 4.5, y0 + yy, lab, ha="left", va="center", fontsize=S.FS, color=S.GREY_TXT)
            # the plus and cross carry less ink than a triangle of the same size: drawn 15 % larger
            point(ax, e, yy, lo, hi, S.mix(col, S.WHITE, 0.25), mk, 2.4 * (1.15 if mk in "PX" else 1.0), lw=0.45)
            F.cv.text(xe, y0 + yy, fmt_ci(e, lo, hi), ha="left", va="center", fontsize=S.FS, color=S.GREY_TXT)
        drawn.append((lab.replace("\n", " "), kind, e, lo, hi))
    F.cv.text(x0, y0 - 0.6, "Comparison", ha="left", va="bottom", fontsize=S.FS)
    F.cv.text(xe, y0 - 0.6, "% (95 % CI)", ha="left", va="bottom", fontsize=S.FS)
    return ax, h, drawn


# ------------------------------------------------------------------------------------------------- panel (b): levels
# the five estimates of the ablation-style table: (estimator key, column of the per-setting table, header lines)
B_EST = (("as_acquired", "mse_naive", ("as-acquired",)),
         ("common_subset", "mse_meet", ("common-subset",)),
         ("acorn", "mse_W", ("ACORN",)),
         ("acorn_site", "mse_C6", ("ACORN, site’s", "own weight")),
         ("acorn_r", "mse_G", ("ACORN-R",)))
SUMCOLS = ["mse_ff"] + [c for _, c, _ in B_EST]
N_BY_SIZE = {1: 4, 2: 6, 3: 4}     # proper subsets of each size


def levels(six, J):
    """Rows of panel (b): sums over the six systems (and both directions) of each estimate's squared error, divided by
    the same sum for the complete-source change. Every pooled ratio that the JSON also holds is asserted."""
    H = J["primary"]["hypotheses"]
    X = J["exploratory_beyond_rule_C"]["primary"]
    key = six[six["family"] == "KEY"]
    groups = []

    def row(label, region, d, want_n):
        if len(d) != want_n:
            raise SystemExit(f"(b) {label} {region}: {len(d)} settings, expected {want_n}")
        s = d[SUMCOLS].sum()
        return {"label": label, "region": region, "n": len(d),
                "v": {ek: float(s[c] / s["mse_ff"]) for ek, c, _ in B_EST}, "sums": s}

    g1 = [row("all regions", None, six, 504)] + [row("", r, six[six["region"] == r], 168) for r in S.REGIONS]
    g2 = [row("all regions", None, key, 252)] + [row("", r, key[key["region"] == r], 84) for r in S.REGIONS]
    g3 = []
    for n in (1, 2, 3):
        for i, r in enumerate(S.REGIONS):
            d = six[(six["n_src"] == n) & (six["region"] == r)]
            g3.append(row(f"{n} source{'s' if n > 1 else ''}" if i == 0 else "", r, d,
                          len(S.MULTI) * 2 * N_BY_SIZE[n]))
    groups = [(f"All {H['n_cells']} settings", g1),
              (f"{H['C5']['n_cells']} settings without the defining source", g2),
              ("By the number of sources at the reduced visit", g3)]

    def ratio(r, a, b):
        return float(r["sums"][a] / r["sums"][b] - 1.0)

    a1, a2 = g1[0], g2[0]
    check("(b) all: ACORN vs as-acquired", ratio(a1, "mse_W", "mse_naive"), H["C1"]["point"])
    check("(b) all: ACORN vs common-subset", ratio(a1, "mse_W", "mse_meet"), H["C2"]["point"])
    check("(b) all: ACORN-R vs common-subset", ratio(a1, "mse_G", "mse_meet"), H["C3"]["point"])
    check("(b) all: site's own weight vs common-subset", ratio(a1, "mse_C6", "mse_meet"), H["C6"]["point"])
    check("(b) all: site's own weight vs as-acquired (exploratory)", ratio(a1, "mse_C6", "mse_naive"),
          X["C6_vs_naive"]["point"])
    check("(b) without the defining source: ACORN vs as-acquired", ratio(a2, "mse_W", "mse_naive"),
          H["C5"]["W_vs_naive"]["point"])
    check("(b) without the defining source: ACORN vs common-subset", ratio(a2, "mse_W", "mse_meet"),
          H["C5"]["W_vs_meet"]["point"])
    KR = X["key_family_by_region"]
    for rr in g2[1:]:
        ks = [k for k in KR if k.startswith(rr["region"] + ":")]
        if len(ks) != 1:
            raise SystemExit(f"(b) no unique exploratory key for {rr['region']}: {ks}")
        kr = KR[ks[0]]
        if int(kr["n_cells"]) != rr["n"]:
            raise SystemExit(f"(b) {ks[0]}: n_cells {kr['n_cells']} != {rr['n']}")
        for comp, (a, b) in (("W_vs_naive", ("mse_W", "mse_naive")), ("W_vs_meet", ("mse_W", "mse_meet")),
                             ("G_vs_meet", ("mse_G", "mse_meet")), ("meet_vs_naive", ("mse_meet", "mse_naive"))):
            check(f"(b) {rr['region']} without the defining source: {comp} (exploratory)", ratio(rr, a, b),
                  kr[comp]["point"])
    # the regroupings partition the 504 settings
    for nm, g in (("regions", g1[1:]), ("regions without the defining source", g2[1:]), ("sizes x regions", g3)):
        tot = sum(r["sums"] for r in g)
        want = (g1[0] if nm != "regions without the defining source" else g2[0])["sums"]
        if not np.allclose(tot.to_numpy(float), want.to_numpy(float), rtol=1e-12, atol=0):
            raise SystemExit(f"(b) the rows by {nm} do not add up to the pooled sums")
        CHECKS.append(f"(b) rows by {nm} add up to the pooled sums")
    return groups


def panel_levels(F, groups, x0, y0, w, y_bottom, w_lab=19.0):
    """(b): ablation-style table; one column per estimate (a bar from 0 and the value), one row per regrouping.
    Rows are spread so that the panel ends at y_bottom (mm), the bottom of panel (a)'s axes."""
    ncol = len(B_EST)
    cw = (w - w_lab) / ncol
    vmax = max(r["v"][ek] for _, g in groups for r in g for ek, _, _ in B_EST)
    wv = max(S.text_size_mm(F.fig, f"{r['v'][ek]:.2f}", S.FS)[0] for _, g in groups for r in g for ek, _, _ in B_EST)
    pad_l, pad_t, pad_r = 0.5, 0.6, 0.5
    scale = (cw - pad_l - pad_t - wv - pad_r) / vmax            # mm per unit of relative error, one scale for all
    # vertical layout: header block, then groups (heading + rows); rows spread to end at y_bottom
    y_hdr = y0 + 6.2                                            # bottom of the column headers (their coloured rule)
    P_HEAD, GAP, SUB = 3.0, 1.2, 0.8
    nrows = sum(len(g) for _, g in groups)
    nsub = 2                                                    # gaps between the size triples of the last group
    avail = y_bottom - (y_hdr + 1.0) - len(groups) * P_HEAD - (len(groups) - 1) * GAP - nsub * SUB
    pitch = avail / nrows
    if not 2.55 <= pitch <= 3.2:
        raise SystemExit(f"(b) row pitch {pitch:.2f} mm outside 2.55-3.2")
    bh = min(1.75, pitch - 0.85)
    xcol = [x0 + w_lab + k * cw for k in range(ncol)]
    # column headers, centred, in the estimator's colour, with a coloured rule (as the block headers of (d))
    for k, (ek, _c, hdr) in enumerate(B_EST):
        xm = xcol[k] + cw / 2
        F.cv.text(xm, y_hdr - 0.9, "\n".join(hdr), ha="center", va="bottom", fontsize=S.FS, fontweight="bold",
                  color=S.EST_COL[ek], linespacing=1.05, multialignment="center")
        F.cv.add_line(Line2D([xcol[k] + 0.4, xcol[k] + cw - 0.4], [y_hdr - 0.35, y_hdr - 0.35],
                             color=S.EST_COL[ek], lw=1.2))
    y = y_hdr + 1.0
    drawn = []
    for gi, (head, g) in enumerate(groups):
        if gi:
            y += GAP
        F.cv.text(x0, y + P_HEAD / 2 - 0.2, head, ha="left", va="center", fontsize=S.FS, style="italic")
        F.cv.add_line(Line2D([x0, x0 + w], [y + P_HEAD - 0.15, y + P_HEAD - 0.15], color=S.GRID, lw=0.5))
        y += P_HEAD
        yg0 = y
        for i, r in enumerate(g):
            if gi == len(groups) - 1 and i and i % 3 == 0:
                y += SUB
            yc = y + pitch / 2
            if r["label"]:
                F.cv.text(x0 + 1.5, yc, r["label"], ha="left", va="center", fontsize=S.FS)
            if r["region"]:
                rg = r["region"]
                F.cv.add_artist(Line2D([x0 + w_lab - 6.4], [yc], ls="none", marker=S.REGION_MARKER[rg],
                                       ms=S.region_ms(rg, 3.0), mfc=S.REGION_COL[rg], mec=S.REGION_COL[rg]))
                F.cv.text(x0 + w_lab - 5.2, yc, rg, ha="left", va="center", fontsize=S.FS)
            for k, (ek, _c, _h) in enumerate(B_EST):
                v = r["v"][ek]
                xb = xcol[k] + pad_l
                F.cv.add_patch(Rectangle((xb, yc - bh / 2), v * scale, bh, fc=S.EST_COL[ek], ec="none", lw=0,
                                         zorder=2))
                F.cv.text(xb + v * scale + pad_t, yc, f"{v:.2f}", ha="left", va="center", fontsize=S.FS)
                drawn.append((head, r["label"] or "", r["region"] or "all", ek, v))
            y += pitch
        # the complete-source change (= 1) as a dashed line in every column, one segment per group
        for k in range(ncol):
            xr = xcol[k] + pad_l + scale
            F.cv.add_line(Line2D([xr, xr], [yg0 + 0.2, y - 0.2], color=S.EST_COL["complete"], lw=0.6,
                                 ls=(0, (2.2, 1.6)), zorder=3))
    return y, drawn, pitch, scale


# ------------------------------------------------------------------------------------------------- panel (c): per system
B_COMPS = (("W_vs_naive", "acorn", "ACORN", "vs as-acquired", "C1"),
           ("W_vs_meet", "acorn", "ACORN", "vs common-subset", "C2"),
           ("G_vs_meet", "acorn_r", "ACORN-R", "vs common-subset", "C3"),
           ("C6_vs_meet", "acorn_site", "ACORN, site’s own weight", "vs common-subset", "C6"))
XLIM_C = {"W_vs_naive": ((-6, 72), [0, 30, 60]), "other": ((-36, 30), [-30, 0, 30])}


def persystem_values(J):
    P = J["primary"]["reported"]["per_system"]
    E = J["exploratory_beyond_rule_C"]["primary"]["per_system"]
    return {(m, comp): red(E[m][comp] if comp == "C6_vs_meet" else P[m][comp])
            for m in S.SYSTEMS for comp, *_ in B_COMPS}


def panel_persystem(F, J, x0, y0, W, row_p, top):
    """Four facets (forest + estimate column with the 95 % interval); widths follow the printed text."""
    H = J["primary"]["hypotheses"]
    vals = persystem_values(J)
    w_lab = max(S.text_size_mm(F.fig, S.SYSTEM_NAME[m], S.FS, fontweight="bold" if m == "acorn_k" else "normal")[0]
                for m in S.SYSTEMS) + 1.2
    w_est = [max(S.text_size_mm(F.fig, fmt_ci(*vals[(m, comp)]), S.FS)[0] for m in S.SYSTEMS) + 0.4
             for comp, *_ in B_COMPS]
    g_pe, g_ff = 1.3, 1.6                          # plot -> estimate column; estimate column -> next facet
    w_plot = (W - w_lab - sum(w_est) - len(B_COMPS) * g_pe - (len(B_COMPS) - 1) * g_ff) / len(B_COMPS)
    if w_plot < 15.0:
        raise SystemExit(f"(c) facet plots {w_plot:.1f} mm wide (< 15)")
    rule_gap = 2.0
    ys, y = {}, 1.0 + row_p / 2
    for i, m in enumerate(S.SYSTEMS):
        if i == len(S.MULTI):
            y += rule_gap
        ys[m] = y
        y += row_p
    h = y - row_p / 2 + 1.0
    y_rule = ys[S.EXTRA[0]] - row_p / 2 - rule_gap / 2
    for m in S.SYSTEMS:
        F.cv.text(x0, y0 + ys[m], S.SYSTEM_NAME[m], ha="left", va="center", fontsize=S.FS,
                  fontweight="bold" if m == "acorn_k" else "normal")
    F.cv.add_line(Line2D([x0, x0 + W], [y0 + y_rule, y0 + y_rule], color=S.EDGE, lw=0.5))
    axes = []
    xa = x0 + w_lab
    for k, (comp, ek, n1, n2, hk) in enumerate(B_COMPS):
        xlim, ticks = XLIM_C["W_vs_naive" if comp == "W_vs_naive" else "other"]
        ax = row_axes(F, xa, y0, w_plot, h, xlim, ticks)
        axes.append(ax)
        col, mk = S.EST_COL[ek], S.EST_MARKER[ek]
        # pooled value of the six systems (panel a) as a faint vertical line
        pe = -100.0 * H[hk]["point"]
        ax.plot([pe, pe], [ys[S.MULTI[0]] - row_p / 2, ys[S.SYSTEMS[len(S.MULTI) - 1]] + row_p / 2],
                color=S.mix(col, S.WHITE, 0.45), lw=0.9, zorder=1.5, solid_capstyle="butt")
        xe = xa + w_plot + g_pe
        for m in S.SYSTEMS:
            e, lo, hi = vals[(m, comp)]
            if not (xlim[0] < lo and hi < xlim[1]):
                raise SystemExit(f"(c) {m} {comp}: interval ({lo:.1f}, {hi:.1f}) outside {xlim}")
            point(ax, e, ys[m], lo, hi, col, mk, 3.3)
            F.cv.text(xe, y0 + ys[m], fmt_ci(e, lo, hi), ha="left", va="center", fontsize=S.FS)
        ax.add_line(Line2D(list(xlim), [y_rule, y_rule], color=S.EDGE, lw=0.5, clip_on=False, zorder=0))
        # facet title: marker + estimator, second line 'vs comparator'
        S.legend_strip(F.cv, xa, y0 - top + 1.3, [{"kind": "marker", "marker": mk, "color": col, "label": n1}])
        F.cv.text(xa + 3.6 + 0.9, y0 - top + 4.3, n2, ha="left", va="center", fontsize=S.FS)
        xa = xe + w_est[k] + g_ff
    if xa - g_ff > x0 + W + 0.05:
        raise SystemExit(f"(c) ends at {xa - g_ff:.2f} mm, beyond {x0 + W:.2f}")
    return axes, h, vals, w_plot


# ------------------------------------------------------------------------------------------------- panel (d): heat table
C_EST = (("as_acquired", "mse_naive"), ("common_subset", "mse_meet"), ("acorn", "mse_W"))


def heat_matrices(six):
    """Sums over the six systems per subset (rows, S.SUBSETS order) and region x direction (columns)."""
    cols = [(r, d) for r in S.REGIONS for d in S.DIRS]
    g = six.groupby(["subset", "region", "direction"])[["mse_ff", "mse_naive", "mse_meet", "mse_W"]].sum()
    cnt = six.groupby(["subset", "region", "direction"]).size()
    if set(cnt.unique()) != {len(S.MULTI)}:
        raise SystemExit("a heat cell does not pool exactly the six systems")
    num = {c: np.array([[g.loc[(s, r, d), c] for (r, d) in cols] for s in S.SUBSETS]) for _, c in C_EST}
    den = np.array([[g.loc[(s, r, d), "mse_ff"] for (r, d) in cols] for s in S.SUBSETS])
    out = np.array([[S.lacks_key(r, s) for (r, d) in cols] for s in S.SUBSETS])
    return cols, num, den, out


def heat_cmap():
    return mpl.colors.LinearSegmentedColormap.from_list(
        "v6heat", [mpl.colormaps["YlGnBu"](t) for t in np.linspace(0.02, 0.88, 64)])


def panel_heat(F, six, J, x0, y0, w, row_h, x_axes):
    cols, num, den, out = heat_matrices(six)
    H = J["primary"]["hypotheses"]
    # the regrouped sums reproduce the pooled point estimates of panel (a)
    check("(d) sums: ACORN vs as-acquired", num["mse_W"].sum() / num["mse_naive"].sum() - 1, H["C1"]["point"])
    check("(d) sums: ACORN vs common-subset", num["mse_W"].sum() / num["mse_meet"].sum() - 1, H["C2"]["point"])
    check("(d) outlined sums: ACORN vs as-acquired", num["mse_W"][out].sum() / num["mse_naive"][out].sum() - 1,
          H["C5"]["W_vs_naive"]["point"])
    check("(d) outlined sums: ACORN vs common-subset", num["mse_W"][out].sum() / num["mse_meet"][out].sum() - 1,
          H["C5"]["W_vs_meet"]["point"])
    M = np.hstack([num[c] / den for _, c in C_EST])
    O = np.hstack([out] * 3)
    vmax = float(np.ceil(M.max()))
    norm = mpl.colors.LogNorm(1.0, vmax)
    if M.min() < 0.98:
        raise SystemExit(f"heat value {M.min():.3f} below the colour scale")
    cmap = heat_cmap()
    nr = len(S.SUBSETS)
    gap = 0.45
    nru = nr + 2 * gap                 # = last row position + 1 (two row gaps of `gap` cells)
    h = nru * row_h
    ax = F.ax(x_axes, y0, w, h, style=None)
    col_labels = ["1st", "2nd"] * 9
    groups = []
    for b in range(3):
        for i, r in enumerate(S.REGIONS):
            groups.append((r, 6 * b + 2 * i, 6 * b + 2 * i + 1))
    labels = [S.SUBSET_LABEL[s] for s in S.SUBSETS]
    res = S.heat_table(ax, M, row_labels=labels, row_glyphs=list(S.SUBSETS), fmt="{:.2f}", cmap=cmap, norm=norm,
                       outline=O, col_gaps=(5, 11), row_gaps=(3, 9), gap=gap, col_groups=groups,
                       col_labels=col_labels, glyph_sq=1.45, label_pad=1.2)
    # block headers (estimator names) above the region headers
    xs = res["x"]
    T = S.local_mm
    for b, (ek, _c) in enumerate(C_EST):
        xl, xr = xs[6 * b] - 0.5 + 0.08, xs[6 * b + 5] + 0.5 - 0.08
        xm = (xl + xr) / 2
        ax.text(0, 0, S.EST_NAME[ek], transform=T(ax, xm, 0) + mpl.transforms.ScaledTranslation(
            0, 9.6 * S.MM_IN, F.fig.dpi_scale_trans), ha="center", va="bottom", fontsize=S.FS,
            fontweight="bold", color=S.EST_COL[ek], clip_on=False)
        ax.add_artist(Line2D([xl, xr], [0, 0], color=S.EST_COL[ek], lw=1.2, clip_on=False,
                             transform=mpl.transforms.offset_copy(ax.transData, fig=F.fig, x=0, y=9.2 * S.MM_IN,
                                                                  units="inches")))
    # row groups by the number of sources (rotated labels at the far left)
    ys = res["y"]
    for lab, i0, i1 in (("1 source", 0, 3), ("2 sources", 4, 9), ("3 sources", 10, 13)):
        yt0 = y0 + (ys[i0] - 0.5 + 0.02) / (nru + 0.04) * h
        yt1 = y0 + (ys[i1] + 0.5 + 0.02) / (nru + 0.04) * h
        F.cv.text(x0 + 1.2, (yt0 + yt1) / 2, lab, rotation=90, ha="center", va="center", fontsize=S.FS)
        F.cv.add_line(Line2D([x0 + 3.0, x0 + 3.0], [yt0 + 0.4, yt1 - 0.4], color=S.EDGE, lw=0.5))
    # corner heading over the row labels, on the line of the 1st / 2nd column labels
    F.cv.text(x_axes - 1.2, y0 - 2.0, "Subset at the reduced visit", ha="right", va="center", fontsize=S.FS,
              style="italic")
    return ax, h, M, O, norm, cmap


# ------------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--brats", required=True, help="folder with the BraTS analysis outputs")
    ap.add_argument("--out", required=True, help="output folder (PDF, PNG, SVG)")
    ap.add_argument("--allow-dry-run", action="store_true")
    a = ap.parse_args(argv)
    S.setup()
    J, cube, logt, unal, dry = load(a.brats, a.allow_dry_run)
    S.refuse_repo_out(a.out, dry)
    six = derive_and_assert(J, cube, logt, unal)
    groups_b = levels(six, J)

    F = S.V6Figure(height_mm=HEIGHT)
    W = S.W_FULL

    # ---- band 1: (a) left, (b) right
    ya = 9.0
    S.panel_title_bold(F, 0.0, 0.6, "a", "Error reduction, six any-subset systems pooled")
    W_LAB_A, W_PLOT_A, W_EST_A = 33.5, 25.0, 17.4
    ax_a, h_a, drawn_a = panel_a(F, J, x0=0.0, y0=ya, w_lab=W_LAB_A, w_plot=W_PLOT_A, w_est=W_EST_A)
    xb = W_LAB_A + W_PLOT_A + 2.0 + W_EST_A + 3.2
    S.panel_title_bold(F, xb, 0.6, "b", "Error relative to the complete-source change")
    yb_end, drawn_b, pitch_b, scale_b = panel_levels(F, groups_b, xb, ya - 2.6, W - xb, ya + h_a)
    # key of (b), on the line of (a)'s axis title
    yk_b = ya + h_a + 6.1
    F.cv.add_line(Line2D([xb + 0.5, xb + 0.5], [yk_b - 1.3, yk_b + 1.3], color=S.EST_COL["complete"], lw=0.6,
                         ls=(0, (2.2, 1.6))))
    F.cv.text(xb + 1.6, yk_b, "complete-source change (= 1); bars from 0, one scale for all columns",
              ha="left", va="center", fontsize=S.FS)

    # ---- band 2: (c)
    yc_title = ya + h_a + 10.4
    S.panel_title_bold(F, 0.0, yc_title, "c", "Error reduction, % (95 % CI), per system: the six any-subset "
                       "systems and two further systems")
    top_c = 7.6
    yc = yc_title + 4.2 + top_c
    axes_c, h_c, vals_c, w_plot_c = panel_persystem(F, J, 0.0, yc, W, 2.95, top_c)

    # ---- band 3: (d)
    yd_title = yc + h_c + 5.6
    S.panel_title_bold(F, 0.0, yd_title, "d", "Error relative to the complete-source change per subset, region and "
                       "direction, six any-subset systems pooled")
    yd = yd_title + 15.6
    x_axes_d = 30.0
    ax_d, h_d, M, O, norm, cmap = panel_heat(F, six, J, 0.0, yd, W - x_axes_d - 0.3, 3.0, x_axes_d)
    # key row: colour-bar label, colour bar, frame, directions (one line)
    yk = yd + h_d + 2.4
    cb_lab = "Relative error (log scale)"
    F.cv.text(0.0, yk + 1.1, cb_lab, ha="left", va="center", fontsize=S.FS)
    xcb, wcb = S.text_size_mm(F.fig, cb_lab, S.FS)[0] + 2.2, 30.0
    ticks = [t for t in (1, 2, 4, 8) if t <= norm.vmax]
    cb = S.colorbar_mm(F, xcb, yk, wcb, 2.2, cmap, norm, ticks=ticks, fmt="{:g}")
    cb.ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    xo = xcb + wcb + 5.0
    F.cv.add_patch(Rectangle((xo, yk - 0.3), 4.2, 2.8, fc=mpl.colors.to_hex(cmap(norm(4.0))), ec=S.WHITE, lw=0.6))
    S.frame_defining(F.cv, xo, yk - 0.3, 4.2, 2.8, inset=0.12)
    lab_o = "setting without the defining source"
    F.cv.text(xo + 5.2, yk + 1.1, lab_o, ha="left", va="center", fontsize=S.FS)
    xo2 = xo + 5.2 + S.text_size_mm(F.fig, lab_o, S.FS)[0] + 5.0
    F.cv.text(xo2, yk + 1.1, "1st, 2nd: complete visit first, second", ha="left", va="center", fontsize=S.FS)

    if dry:
        S.stamp_dry_run(F)
    used_h = yk + 5.8
    if used_h > HEIGHT + 0.01:
        raise SystemExit(f"content ends at {used_h:.1f} mm, beyond the canvas ({HEIGHT} mm)")
    print(f"content ends at {used_h:.1f} mm of {HEIGHT} mm; (b) row pitch {pitch_b:.2f} mm, bar scale "
          f"{scale_b:.2f} mm per unit; (c) facet plots {w_plot_c:.1f} mm wide")
    F.save(a.out, NAME + ("_placeholder" if S.PLACEHOLDERS else ""))
    print("ASSERTIONS PASSED:")
    for c in CHECKS:
        print("  " + c)
    print("panel (a) rows drawn (reduction %, CI):")
    for lab, kind, e, lo, hi in drawn_a:
        print(f"  {kind:3s} {lab:45s} {e:6.1f} ({lo:.1f}, {hi:.1f})")
    print("panel (b) values (error / complete-source error; descriptive):")
    cur = None
    for head, lab, reg, ek, v in drawn_b:
        if (head, lab, reg) != cur:
            cur = (head, lab, reg)
            print(f"\n  {head[:28]:28s} {lab:10s} {reg:4s}", end="")
        print(f" {S.EST_NAME[ek]} {v:.3f};", end="")
    print()
    print("panel (c) values (reduction %, CI):")
    for (m, comp), (e, lo, hi) in vals_c.items():
        print(f"  {m:12s} {comp:11s} {fmt_ci(e, lo, hi)}")


if __name__ == "__main__":
    main()
