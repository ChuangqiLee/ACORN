"""Supplementary Fig. (suppsens): per setting (six systems, 504 settings), ACORN's error relative to the common-subset
error in the primary analysis (x) against the same (a) on the logarithmic volume scale and (b) with the sources on
separate acquisition grids (y). BraTS 2024 GLI only.

Inputs (aggregate analysis outputs only): <brats>/cells_coreg_cube.csv, cells_coreg_log.csv, cells_unaligned_cube.csv and
results_rule_C_test.json (pooled values the script checks itself against).

    python -I -B paper/if_v6/figures/src/figV6_suppsens.py --brats <folder of the BraTS analysis outputs> \
        --out paper/if_v6/figures
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

import v6style as S  # noqa: E402

NAME = "figV6_suppsens"
TOL = 1e-9
SENS = {"log": ("cells_coreg_log.csv", "ln(V + 0.5 mL) scale (coreg; log-scale parameters)"),
        "unaligned": ("cells_unaligned_cube.csv", "unaligned protocol (cube root; primary parameters)")}
KEYCOLS = ["method", "region", "subset", "direction"]


def pooled(g, a, b):
    return g[a].sum() / g[b].sum() - 1.0


def assert_close(what, mine, ref, n_mine, n_ref):
    if abs(mine - ref) > TOL or n_mine != n_ref:
        raise SystemExit(f"{what}: table gives {mine:.12f} over {n_mine} settings, JSON {ref:.12f} over {n_ref}")
    return f"{what} {mine:+.4f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--brats", required=True, help="folder with the three cell tables and results_rule_C_test.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-dry-run", action="store_true")
    a = ap.parse_args(argv)
    S.setup()
    J, dry = S.read_json_checked(os.path.join(a.brats, "results_rule_C_test.json"), a.allow_dry_run)
    prim, d0 = S.load_cells(os.path.join(a.brats, "cells_coreg_cube.csv"), a.allow_dry_run)
    tabs, dry = {}, dry or d0
    for k, (fn, _) in SENS.items():
        tabs[k], dk = S.load_cells(os.path.join(a.brats, fn), a.allow_dry_run)
        dry = dry or dk
    S.refuse_repo_out(a.out, dry)

    # ------------------------------------------------------------------ the six systems, checks against the JSON
    six = {k: t[t.method.isin(S.MULTI)].copy() for k, t in [("primary", prim)] + list(tabs.items())}
    msgs = []
    H = J["primary"]["hypotheses"]
    p = six["primary"]
    msgs.append(assert_close("primary ACORN vs common-subset", pooled(p, "mse_W", "mse_meet"), H["C2"]["point"],
                             len(p), H["n_cells"]))
    msgs.append(assert_close("primary ACORN vs as-acquired", pooled(p, "mse_W", "mse_naive"), H["C1"]["point"],
                             len(p), H["n_cells"]))
    for k, (_, jkey) in SENS.items():
        t, js = six[k], J["sensitivities"][jkey]
        msgs.append(assert_close(f"{k} ACORN vs common-subset", pooled(t, "mse_W", "mse_meet"),
                                 js["C2_W_vs_meet"]["point"], len(t), js["n_cells"]))
        msgs.append(assert_close(f"{k} ACORN vs as-acquired", pooled(t, "mse_W", "mse_naive"),
                                 js["C1_W_vs_naive"]["point"], len(t), js["n_cells"]))
        kk = t[t.family == "KEY"]
        msgs.append(assert_close(f"{k} no defining source, ACORN vs common-subset", pooled(kk, "mse_W", "mse_meet"),
                                 js["C5_key_W_vs_meet"]["point"], len(kk), js["C5_key_W_vs_meet"]["n_cells"]))
        if set(t.n_pairs) != {js["n_pairs"]}:
            raise SystemExit(f"{k}: pairs per setting differ from the JSON")
    print("asserted against the JSON: " + "; ".join(msgs))

    merged = {}
    for k in SENS:
        m = p[KEYCOLS + ["family", "mse_W", "mse_meet"]].merge(
            six[k][KEYCOLS + ["family", "mse_W", "mse_meet"]], on=KEYCOLS, suffixes=("_p", "_s"), validate="1:1")
        if len(m) != 504 or (m.family_p != m.family_s).any():
            raise SystemExit(f"{k}: settings do not match the primary table one to one ({len(m)})")
        m["x"] = m.mse_W_p / m.mse_meet_p
        m["y"] = m.mse_W_s / m.mse_meet_s
        merged[k] = m
    allv = np.concatenate([np.r_[m.x.values, m.y.values] for m in merged.values()])
    # the axes start just below the smallest ratio (two decimals) so that the data fill
    # the square; every point strictly inside (asserted)
    lo = np.floor(allv.min() * 100 - 0.5) / 100
    hi = np.ceil(allv.max() * 20 + 0.25) / 20
    if not (allv.min() > lo and allv.max() < hi):
        raise SystemExit(f"axis limits {lo}-{hi} do not contain the ratios {allv.min()}-{allv.max()}")
    print(f"ratio range {allv.min():.3f} - {allv.max():.3f}; axes {lo:.3f} - {hi:.3f}")

    # ------------------------------------------------------------------ figure
    F = S.V6Figure(height_mm=80.0)
    AW, AH = 64.0, 55.0
    MH, MP = 6.0, 0.6                 # marginal histograms: size, pad
    xs = (14.0, 101.0)
    ytop = 13.0
    titles = {"log": ("a", "Logarithmic volume scale against the primary analysis"),
              "unaligned": ("b", "Sources on separate acquisition grids against the primary analysis")}
    ylab = {"log": "Logarithmic scale", "unaligned": "Separate grids"}
    ticks = [t for t in (0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.4, 1.7, 2.0) if lo <= t <= hi]
    tint = S.lighten(S.EST_COL["acorn"], 0.93)
    for (k, m), x0 in zip(merged.items(), xs):
        ax = F.ax(x0, ytop, AW, AH, style="none")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        # region where ACORN is below common-subset in both analyses (flat tint), reference lines at 1, identity
        ax.fill_between([lo, 1.0], [lo, lo], [1.0, 1.0], color=tint, lw=0, zorder=0)
        ax.axhline(1.0, color=S.REFLINE, lw=0.4, ls=(0, (1, 1.5)), zorder=1)
        ax.axvline(1.0, color=S.REFLINE, lw=0.4, ls=(0, (1, 1.5)), zorder=1)
        ax.plot([lo, hi], [lo, hi], color=S.INK, lw=0.6, ls=(0, (4, 2)), zorder=1)
        n = 0
        for r in S.REGIONS:
            for key in (False, True):
                g = m[(m.region == r) & ((m.family_p == "KEY") == key)]
                c = S.REGION_COL[r]
                ax.scatter(g.x, g.y, s=S.region_s(r, 10.0), marker=S.REGION_MARKER[r], linewidths=0.5,
                           edgecolors=c, facecolors=c if key else S.WHITE, zorder=3 if key else 2)
                n += len(g)
        if n != 504:
            raise SystemExit(f"{k}: {n} settings drawn")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(FixedLocator(ticks))
            axis.set_minor_locator(NullLocator())
        S.plain_log_ticks(ax)
        ax.set_xlabel("ACORN / common-subset error, primary analysis")
        ax.set_ylabel(ylab[k])
        groups = [(m[m.region == r].x.values, m[m.region == r].y.values, S.REGION_COL[r]) for r in S.REGIONS]
        S.marginal_hist(ax, m.x, m.y, bins=28, size=MH, pad=MP, groups=groups)
        letter, title = titles[k]
        S.panel_title_bold(F, x0 - 13.5, 1.0, letter, title)

    # legend in one line under the panels (no key between the titles and the data)
    items = [{"kind": "region", "region": r, "label": S.REGION_NAME[r]} for r in S.REGIONS]
    items += [{"kind": "marker", "marker": "o", "color": S.INK, "filled": True,
               "label": "filled: without the defining source"},
              {"kind": "marker", "marker": "o", "color": S.INK, "filled": False, "label": "open: with it"},
              {"kind": "line", "color": S.INK, "ls": (0, (4, 2)), "lw": 0.6, "label": "identity"},
              {"kind": "patch", "color": tint, "style": "dark", "label": "ACORN lower in both"}]
    S.legend_strip(F.cv, 1.0, 76.6, items, gap=2.6)
    F.save(a.out, NAME)


if __name__ == "__main__":
    main()
