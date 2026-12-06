#!/usr/bin/env python
"""Generate the result values and table bodies of the ACORN manuscript from the outputs of the two analyses.

    python -I -B paper/if_v6/gen/fill_results_v6.py \
        --brats   <folder of the BraTS analysis outputs> \
        --lumiere <folder of the LUMIERE analysis outputs> \
        --runs    <folder of the training runs> \
        --out     paper/if_v6/generated

Outputs (--out, default paper/if_v6/generated/): results_v6.tex (one macro \\res@<key> per printed value and one switch
\\met@<statement> per statement), the table bodies of WRITE_TABLES (rows only), and KEYS_GENERATED.md (every key written
and the JSON path it was taken from).

Comparisons are printed as error reductions in per cent (positive = lower error): from a comparison {point, lo95, hi95}
(change in pooled MSE as a fraction) the reduction is -point with the interval [-hi95, -lo95]; X.rci is the form
'32.9\\,\\% (95\\,\\% CI 22.7--43.9)' and X.r the form '32.9\\,\\% (22.7--43.9)'. Output file names avoid the words
'case', 'patient', 'ids', 'lum' and 'test'. The two comparisons on the second cohort that were not evaluated (ACORN and
ACORN-R with the first cohort's weights against the common-subset change; closed_steps(), gcmp()) print a dash everywhere
and their values are never looked up. The bodies of an internal summary table (tab_change_*) are built, so that their rows
pass the same checks, but they are not written.

Inputs (either cohort may be left out; its keys are then not written and the text prints \\placeholder{<key>}):
  --brats DIR    the folder written by the BraTS analysis, results/analysis/change_fusion/frozen/confirm_rule_c.py
                 (results_rule_C_test.json, REPORT_rule_C_test.md, cells_coreg_cube.csv, ...);
  --lumiere DIR  the folder written by the LUMIERE analysis, confirm_rule_c_lumiere.py (results_rule_C_lumiere.json,
                 REPORT_rule_C_LUMIERE.md, cells_S_coreg_against_F.csv, cl4_discovery_cells.json, ...);
  --runs DIR     the training run folders (their log.txt gives the parameter count of the dedicated networks);
  --synth FILE   the output of the synthetic study of model (G) (default paper/if_v5/theory/check_v5/model_g_check_output.txt);
  --info FILE    an optional JSON object {"info.<...>": "<LaTeX>"} of further facts (default paper/if_v6/generated/
                 info_v6.json, else paper/if_v5/generated/info_v5.json, when it exists); each entry is copied, through the
                 same static check, as \\res@info.<...>.

Conventions: every number goes through num(); nothing is recomputed that the analysis scripts report (some values are
cross-checked against the per-setting tables; a failed cross-check stops the run). Outcome words: verdict MET ->
'supported', NOT MET -> 'not supported', NOT READ (not evaluated, because the preceding step of the fixed testing
sequence was not supported) -> 'not tested' with estimate '--' (no value is printed), a statement without a test (C6) ->
'no test'. C5 / CL5 are two rows each, one per Holm part, each with its own outcome. An input whose label or role is not
that of the reporting run (a dry run, discovery data, a synthetic file) is refused unless --allow-dry-run, and then every
value is wrapped in a visible \\textcolor{gray}{[dry run] ...} marker and --out must lie outside the repository.
Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent                       # paper/if_v6/gen
ROOT = HERE.parents[2]                                       # repository root
DEFAULT_OUT = ROOT / "paper/if_v6/generated"
SYNTH_DEFAULT = ROOT / "paper/if_v5/theory/check_v5/model_g_check_output.txt"
INFO_DEFAULT = DEFAULT_OUT / "info_v6.json"                  # optional info.* values (facts not in the analysis outputs)
INFO_V5 = ROOT / "paper/if_v5/generated/info_v5.json"        # used when info_v6.json does not exist
FORBIDDEN_NAME = ("case", "patient", "ids", "lum", "test")   # never in the name of an output file

# ---- labels that the two analysis scripts write into their outputs for the reporting run (compared verbatim)
BRATS_LABEL, BRATS_ROLE = "RULE C TEST READING", "test"
LUM_LABEL = "RULE C ADDENDUM 1: THE SINGLE LUMIERE READING"
NB = 2000                                                    # bootstrap draws of the analysis scripts

SIX = ["acorn_k", "hemis_k", "rfnet_k", "mmformer_k", "unet_k", "dynunet_k"]   # display order
EXTRA = ["dedicated", "unet_k_full"]
SYSNAME = {"acorn_k": r"\acornK", "hemis_k": "HeMIS-K", "rfnet_k": "RFNet-K", "mmformer_k": "mmFormer-K",
           "unet_k": "U-Net-K", "dynunet_k": "DynUNet-K", "dedicated": "Dedicated networks",
           "unet_k_full": "Full-set-only U-Net"}
# wording of the generated bodies
V6_DIRS = (("Complete visit first", "full_first"), ("Complete visit second", "full_second"))
V6_HEAD_KEY = "Subset of the three sources other than the defining source, six any-subset systems"
V6_HEAD_DIR = "Direction, six any-subset systems"
REG = [("WT", "wt"), ("TC", "tc"), ("ET", "et")]
DIRS = [("full_first", "first"), ("full_second", "second")]
CMP3 = ["W_vs_naive", "W_vs_meet", "G_vs_meet"]
KEYCELLS = [("WT, subset t1n+t1c+t2w", "WT without t2f (subset t1n+t1c+t2w)"),
            ("TC, subset t1n+t2w+t2f", "TC without t1c (subset t1n+t2w+t2f)"),
            ("ET, subset t1n+t2w+t2f", "ET without t1c (subset t1n+t2w+t2f)")]
SENS = [("Logarithmic scale", "ln(V + 0.5 mL) scale (coreg; log-scale parameters)", "log"),
        ("Separate grids", "unaligned protocol (cube root; primary parameters)", "grids"),   # name used in the main text
        ("Trimmed", "trimmed at the discovery 95th percentile of |R| (coreg, cube root)", "trim")]

# wording of the statement column of the internal summary table (built and checked, not written)
HYP_TEXT = {
    "C1": r"ACORN against as-acquired: change below $-10$\,\%",
    "C2": r"ACORN against common-subset: change below 0",
    "C3": r"ACORN-R against common-subset: change below 0",
    "C4": r"realised against predicted excess, as-acquired; common-subset: ratio of sums in $[0.80,1.25]$ and Spearman $\ge0.85$",
    "C5": r"settings without the defining source: ACORN against as-acquired, change below $-20$\,\%; against common-subset, below 0 (Holm)",
    "C5.naive": r"settings without the defining source: ACORN against as-acquired, change below $-20$\,\% (Holm)",
    "C5.meet": r"settings without the defining source: ACORN against common-subset, change below 0 (Holm)",
    "C6": r"ACORN with the cross-fitted site weight against common-subset",
    "CL1": r"ACORN against as-acquired: change below $-10$\,\%",
    "CL2": r"ACORN against common-subset: change below 0",
    "CL3": r"ACORN-R against common-subset: change below 0",
    "CL4": r"as-acquired excess per setting, BraTS against LUMIERE: Spearman $\ge0.70$",
    "CL5": r"settings without the defining source: ACORN against as-acquired, change below $-20$\,\%; against common-subset, below 0 (Holm)",
    "CL5.naive": r"settings without the defining source: ACORN against as-acquired, change below $-20$\,\% (Holm)",
    "CL5.meet": r"settings without the defining source: ACORN against common-subset, change below 0 (Holm)",
    "CL6": r"ACORN with the cross-fitted LUMIERE weight against common-subset: change below 0",
    "CL7": r"\acornK, AUROC for progressive disease, ACORN minus as-acquired: difference above 0",
}

NA = "not available"
RULE = r"\midrule"
NOTEST = "no test"               # outcome of a statement that carries no test (C6); 'not tested' = not evaluated
PCT = r"\,\%"
MISSING = object()


# ============================================================================================ the one number formatter
def finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def num(x, kind: str) -> str:
    """Every number of the manuscript is printed here.
    pct    signed change in per cent, one decimal, from a fraction (the scripts' 'point', 'lo95', 'hi95'): $-12.3$
    pp     difference of two changes, percentage points, from a fraction, signed: $-1.2$
    red    reduction = minus the change, per cent, one decimal, from the change as a fraction; unsigned when >= 0: 12.3
    share  a share in per cent, one decimal, from a fraction: 61.3
    dec2   ratio of sums, Spearman correlation, site weight: two decimals: 0.95 (a negative value as $-0.12$)
    dec3   AUROC, weight used by ACORN, synthetic study: three decimals: 0.951
    sdec3  signed three decimals (difference of two AUROCs): $+0.031$
    dec4   four decimals (synthetic study, X values): 0.0413
    dec1   one decimal (mean number of pairs kept per setting, as the BraTS analysis prints it): 70.5
    p      p value, three decimals, '$<0.001$' below 0.001
    int    count
    """
    if not finite(x):
        return NA
    x = float(x)
    if kind in ("pct", "pp"):
        return f"${100 * x:+.1f}$"
    if kind == "red":
        s = _nz(f"{-100 * x:.1f}")
        return f"${s}$" if s.startswith("-") else s
    if kind == "share":
        return f"{100 * x:.1f}"
    if kind in ("dec1", "dec2", "dec3", "dec4"):
        s = _nz(f"{x:.{kind[3]}f}")
        return f"${s}$" if s.startswith("-") else s
    if kind == "sdec3":
        return f"${x:+.3f}$"
    if kind == "p":
        return "$<0.001$" if x < 0.001 else f"{x:.3f}"
    if kind == "int":
        return str(int(round(x)))
    raise ValueError(kind)


def _nz(s: str) -> str:
    """An unsigned number that rounds to zero is printed without a minus sign ('-0.000' -> '0.000'). Signed changes
    keep the sign the analysis scripts print (f'{x:+.1f}')."""
    return s[1:] if s.startswith("-") and not s.strip("-0.") else s


def interval(lo, hi, kind: str) -> str:
    return f"[{num(lo, kind)}, {num(hi, kind)}]"


# ============================================================================================ JSON access
def get(o, path):
    cur = o
    for p in path:
        if isinstance(cur, dict) and p in cur:
            cur = cur[p]
        else:
            return MISSING
    return cur


def jpath(prefix: str, path) -> str:
    out = prefix
    for p in path:
        out += f".{p}" if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(p)) else f'["{p}"]'
    return out


def is_cmp(r) -> bool:
    return isinstance(r, dict) and "point" in r


def nonfinite(r) -> int:
    n = r.get("n_draws_nonfinite_dropped") if isinstance(r, dict) else None
    return int(n) if finite(n) and n > 0 else 0


def outcome_word(verdict):
    v = str(verdict or "").strip().upper()
    if v == "MET":
        return "supported"
    if v == "NOT MET":
        return "not supported"
    if v.startswith("NOT READ"):
        return "not tested"
    return None


def met_value(verdict) -> str:
    return "1" if str(verdict or "").strip().upper() == "MET" else "0"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ============================================================================================ collected output
class Out:
    def __init__(self):
        self.keys: dict = {}          # key -> (latex, source)
        self.met: dict = {}           # statement -> ("1"|"0", source)
        self.tables: dict = {}        # name -> (ncol, rows, sources)
        self.warn: list = []
        self.unavailable: list = []   # (where, JSON path, string found)
        self.inputs: list = []
        self.dry_cohorts: set = set()
        self.internal: set = set()    # tables built and checked, not written (internal summary table)

    def wrap(self, cohort: str, v: str) -> str:
        return rf"\textcolor{{gray}}{{[dry run]~{v}}}" if cohort in self.dry_cohorts else v

    def put(self, cohort: str, key: str, latex: str, source: str):
        if key in self.keys:
            raise SystemExit(f"internal error: key {key} written twice")
        if NA in latex:
            self.unavailable.append((key, source, "value missing or not finite"))
        self.keys[key] = (self.wrap(cohort, latex), source)

    def put_met(self, name: str, verdict, source: str):
        self.met[name] = (met_value(verdict), source)


# ============================================================================================ value builders
def note_nf(r) -> str:
    n = nonfinite(r)
    return f" ({n} of {NB} bootstrap draws non-finite, left out of the interval)" if n else ""


def cmp_est(r) -> str:
    return num(r.get("point"), "pct") + PCT if is_cmp(r) else NA


def cmp_ci(r) -> str:
    return interval(r.get("lo95"), r.get("hi95"), "pct") + note_nf(r) if is_cmp(r) else NA


def cmp_estci(r) -> str:
    if not is_cmp(r):
        return NA
    return f"{num(r.get('point'), 'pct')}{PCT} {interval(r.get('lo95'), r.get('hi95'), 'pct')}" + note_nf(r)


def red_estci(r) -> str:
    """Reduction -S with the interval [-U, -L] (convention of the .red keys)."""
    if not is_cmp(r):
        return NA
    return f"{num(r.get('point'), 'red')}{PCT} [{num(r.get('hi95'), 'red')}, {num(r.get('lo95'), 'red')}]" + note_nf(r)


def pp_estci(r) -> str:
    if not is_cmp(r):
        return NA
    return f"{num(r.get('point'), 'pp')} {interval(r.get('lo95'), r.get('hi95'), 'pp')}" + note_nf(r)


def auc_estci(r) -> str:
    if not (isinstance(r, dict) and "auroc" in r):
        return NA
    return f"{num(r.get('auroc'), 'dec3')} {interval(r.get('lo95'), r.get('hi95'), 'dec3')}"


def aucdiff_estci(r) -> str:
    if not is_cmp(r):
        return NA
    return f"{num(r.get('point'), 'sdec3')} {interval(r.get('lo95'), r.get('hi95'), 'sdec3')}"


def site_beta(fb) -> str:
    if not isinstance(fb, dict) or "mean" not in fb:
        return NA
    return f"{num(fb.get('mean'), 'dec2')} [{num(fb.get('min'), 'dec2')}, {num(fb.get('max'), 'dec2')}]"


def site_beta_r(fb) -> str:
    """Version 6 form of the site weight: 'mean (smallest--largest)' over the fold fits."""
    if not isinstance(fb, dict) or "mean" not in fb:
        return NA
    return f"{num(fb.get('mean'), 'dec2')} ({rng(fb.get('min'), fb.get('max'), 'dec2')})"


# ---------------------------------------------------------------------------- one sign convention
# Error reduction, per cent, positive = lower error: from a comparison {point, lo95, hi95} (change in
# pooled MSE as a fraction) the reduction is -point with the interval [-hi95, -lo95]. Bounds are joined by an en dash when
# the lower bound is not negative and by ' to ' otherwise ('8.2 ($-0.4$ to 14.3)'), so that a minus sign never meets a dash.
def span(lo: str, hi: str) -> str:
    """Two printed bounds, lower first: 'a--b', or 'a to b' when the lower one is negative or carries a sign."""
    if NA in (lo, hi):
        return NA
    signed = lo.startswith("$-") or lo.startswith("$+")
    return f"{lo} to {hi}" if signed else f"{lo}--{hi}"


def red_parts(r):
    """(reduction, lower bound, upper bound) as printed strings, or None."""
    if not is_cmp(r):
        return None
    return num(r.get("point"), "red"), num(r.get("hi95"), "red"), num(r.get("lo95"), "red")


def red_rci(r) -> str:
    """'32.9\\,\\% (95\\,\\% CI 22.7--43.9)': first mention."""
    p = red_parts(r)
    if p is None:
        return NA
    return f"{p[0]}{PCT} (95{PCT} CI {span(p[1], p[2])})" + note_nf(r)


def red_r(r) -> str:
    """'32.9\\,\\% (22.7--43.9)': later mentions."""
    p = red_parts(r)
    if p is None:
        return NA
    return f"{p[0]}{PCT} ({span(p[1], p[2])})" + note_nf(r)


def red_pp(r) -> str:
    """A difference of two changes as a difference of the two reductions, percentage points, signed: the point -point and
    the interval [-hi95, -lo95] ('$+0.8$ ($-4.1$ to $+5.3$)')."""
    if not is_cmp(r):
        return NA
    neg = lambda x: -x if finite(x) else x  # noqa: E731
    return f"{num(neg(r.get('point')), 'pp')} ({num(neg(r.get('hi95')), 'pp')} to {num(neg(r.get('lo95')), 'pp')})"


def auc_r(r) -> str:
    """An AUROC with its interval: '0.675 (0.625--0.731)'."""
    if not (isinstance(r, dict) and "auroc" in r):
        return NA
    return f"{num(r.get('auroc'), 'dec3')} ({span(num(r.get('lo95'), 'dec3'), num(r.get('hi95'), 'dec3'))})"


def aucdiff_r(r, ci: bool = False) -> str:
    """A difference of two AUROCs: '$+0.096$ (0.060--0.135)'; bounds signed only when the lower one is negative."""
    if not is_cmp(r):
        return NA
    lo, hi = r.get("lo95"), r.get("hi95")
    kind = "dec3" if finite(lo) and lo >= 0 else "sdec3"
    return f"{num(r.get('point'), 'sdec3')} ({'95' + PCT + ' CI ' if ci else ''}{span(num(lo, kind), num(hi, kind))})"


def rng(a, b, kind: str, unit: str = "") -> str:
    """A range 'smallest--largest' of two values already ordered."""
    sa, sb = num(a, kind), num(b, kind)
    if NA in (sa, sb):
        return NA
    return span(sa, sb) + unit


def mark_of(verdict) -> str:
    """Mark of Table 2: filled circle when the interval lies beyond the margin (verdict MET), open circle when it does not
    (NOT MET), dash when the comparison was not evaluated (NOT READ); empty for a row given without a test."""
    v = str(verdict or "").strip().upper()
    if v == "MET":
        return r"\markmet"
    if v == "NOT MET":
        return r"\marknot"
    if v.startswith("NOT READ"):
        return r"\marknone"
    return ""


class Table:
    """Rows of a generated body; table cells of comparisons carry no unit (the column header or note names it) and a
    non-finite draw count becomes a mark a with a note row at the end."""

    def __init__(self, out: Out, cohort: str, name: str, ncol: int, internal: bool = False):
        """internal: a body (internal summary table) that is built and checked but not written."""
        self.out, self.cohort, self.name, self.ncol = out, cohort, name, ncol
        self.internal = internal
        self.rows: list = []
        self.sources: list = []
        self.nf: list = []
        if cohort in out.dry_cohorts:
            self.rows.append(rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{\textcolor{{gray}}{{[dry run: not a result; every "
                             rf"value below is marked]}}}} \\")

    def w(self, v: str) -> str:
        return self.out.wrap(self.cohort, v)

    def cmp(self, r, where: str, unit: str = "") -> str:
        """unit: printed after the point (PCT in the rows of the internal summary table, which print the per-cent sign)."""
        if not is_cmp(r):
            self.missing(where, r)
            return self.w(NA)
        s = f"{num(r.get('point'), 'pct')}{unit} {interval(r.get('lo95'), r.get('hi95'), 'pct')}"
        if nonfinite(r):
            self.nf.append(nonfinite(r))
            s += "$^{a}$"
        return self.w(s)

    def pp(self, r, where: str) -> str:
        if not is_cmp(r):
            self.missing(where, r)
            return self.w(NA)
        s = f"{num(r.get('point'), 'pp')} {interval(r.get('lo95'), r.get('hi95'), 'pp')}"
        if nonfinite(r):
            self.nf.append(nonfinite(r))
            s += "$^{a}$"
        return self.w(s)

    def red(self, r, where: str) -> str:
        """Cell: error reduction, per cent, positive = lower error, '32.9 (22.7--43.9)' (no unit: the header
        names it)."""
        p = red_parts(r)
        if p is None:
            self.missing(where, r)
            return self.w(NA)
        s = f"{p[0]} ({span(p[1], p[2])})"
        if nonfinite(r):
            self.nf.append(nonfinite(r))
            s += "$^{a}$"
        return self.w(s)

    def redpp(self, r, where: str) -> str:
        """Cell: difference of two reductions, percentage points, signed."""
        if not is_cmp(r):
            self.missing(where, r)
            return self.w(NA)
        s = red_pp(r)
        if nonfinite(r):
            self.nf.append(nonfinite(r))
            s += "$^{a}$"
        return self.w(s)

    def val(self, s: str) -> str:
        return self.w(s)

    def missing(self, where: str, r):
        found = r if isinstance(r, str) else ("absent" if r is MISSING else type(r).__name__)
        self.out.unavailable.append((f"{self.name}: {where}", where, str(found)[:200]))

    def row(self, cells: list, source: str = ""):
        self.rows.append(" & ".join(cells) + r" \\")
        if source:
            self.sources.append(source)

    def na_row(self, label: str, nval: int, where: str, r):
        self.missing(where, r)
        self.rows.append(f"{label} & \\multicolumn{{{nval}}}{{c}}{{{self.w(NA)}}} \\\\")
        self.sources.append(where)

    def head(self, text: str):
        self.rows.append(rf"\multicolumn{{{self.ncol}}}{{@{{}}l}}{{\textit{{{text}}}}} \\")

    def rule(self):
        """A \\midrule between blocks (a line of its own; the static check lets it pass)."""
        self.rows.append(RULE)

    def done(self):
        if self.nf:
            lo, hi = min(self.nf), max(self.nf)
            cnt = f"{lo}" if lo == hi else f"between {lo} and {hi}"
            self.rows.append(rf"\multicolumn{{{self.ncol}}}{{@{{}}l}}{{$^{{a}}$ {cnt} of {NB} bootstrap draws "
                             rf"non-finite, left out of the interval.}} \\")
        if self.name in self.out.tables:
            raise SystemExit(f"internal error: table {self.name} built twice")
        self.out.tables[self.name] = (self.ncol, self.rows, self.sources)
        if self.internal:
            self.out.internal.add(self.name)


# ============================================================================================ input checks
def classify(label, role, want_label, want_role=None) -> bool:
    """True when the input is the reporting run."""
    lab = str(label or "")
    if "DRY RUN" in lab.upper() or "SYNTHETIC" in lab.upper():
        return False
    if lab != want_label:
        return False
    return want_role is None or role == want_role


def load_brats(d: Path, out: Out, allow_dry: bool):
    if not d.is_dir():
        out.warn.append(f"--brats {d}: not a folder; BraTS keys not written")
        return None, None
    js = sorted(d.glob("results_rule_C_*.json"))
    if len(js) != 1:
        out.warn.append(f"--brats {d}: {len(js)} files results_rule_C_*.json (one expected); BraTS keys not written")
        return None, None
    J = json.loads(js[0].read_text(encoding="utf-8"))
    rep = sorted(d.glob("REPORT_rule_C_*.md"))
    title = rep[0].read_text(encoding="utf-8").splitlines()[0] if rep else ""
    real = classify(J.get("label"), J.get("role"), BRATS_LABEL, BRATS_ROLE) and "DRY RUN" not in title.upper() \
        and get(J, ["meta", "role"]) in (BRATS_ROLE, MISSING)
    out.inputs.append(("BraTS", js[0], J.get("label"), J.get("role"), real))
    if rep:
        out.inputs.append(("BraTS report", rep[0], title[:120], "", real))
    if not real:
        if not allow_dry:
            raise SystemExit(f"refused: {js[0]} is not the reporting run (label {J.get('label')!r}, role "
                             f"{J.get('role')!r}; the reporting run has label {BRATS_LABEL!r}, role {BRATS_ROLE!r}). "
                             "A dry run or discovery file is read only with --allow-dry-run, into a folder outside the "
                             "repository.")
        out.dry_cohorts.add("brats")
    cells = None
    cf = d / "cells_coreg_cube.csv"
    if cf.exists():
        with open(cf, newline="", encoding="utf-8") as f:
            cells = list(csv.DictReader(f))
        out.inputs.append(("BraTS cells", cf, "", "", real))
        labs = {r.get("label") for r in cells}
        if labs != {J.get("label")}:
            out.warn.append(f"{cf.name}: column 'label' {sorted(map(str, labs))} differs from the JSON label")
    else:
        out.warn.append(f"{cf} not found: keys brats.beta.* not written")
    return J, cells


def load_lumiere(d: Path, out: Out, allow_dry: bool):
    if not d.is_dir():
        out.warn.append(f"--lumiere {d}: not a folder; LUMIERE keys not written")
        return None, None, None
    full = d / "results_rule_C_lumiere.json"
    disc = sorted(d.glob("results_L5_against_F_*.json"))
    if full.exists():
        L, fmt, path = json.loads(full.read_text(encoding="utf-8")), "full", full
    elif len(disc) == 1:
        L, fmt, path = json.loads(disc[0].read_text(encoding="utf-8")), "discovery_L5", disc[0]
    else:
        out.warn.append(f"--lumiere {d}: no results_rule_C_lumiere.json; LUMIERE keys not written")
        return None, None, None
    rep = d / "REPORT_rule_C_LUMIERE.md"
    title = rep.read_text(encoding="utf-8").splitlines()[0] if rep.exists() else ""
    real = fmt == "full" and classify(L.get("label"), None, LUM_LABEL) and "DRY RUN" not in title.upper() \
        and get(L, ["meta", "label"]) in (LUM_LABEL, MISSING)
    out.inputs.append(("LUMIERE", path, L.get("label"), L.get("role", ""), real))
    if rep.exists():
        out.inputs.append(("LUMIERE report", rep, title[:120], "", real))
    if not real:
        if not allow_dry:
            raise SystemExit(f"refused: {path} is not the LUMIERE reporting run (label {L.get('label')!r}; the reporting run has "
                             f"label {LUM_LABEL!r}). A dry run, discovery or synthetic file is read only with "
                             "--allow-dry-run, into a folder outside the repository.")
        out.dry_cohorts.add("lum")
    cells = None
    cf = d / "cells_S_coreg_against_F.csv"
    if cf.exists():
        with open(cf, newline="", encoding="utf-8") as f:
            cells = list(csv.DictReader(f))
        out.inputs.append(("LUMIERE cells", cf, "", "", real))
    return L, fmt, cells


# ============================================================================================ shared statement blocks
NOVAL = "--"


def seq_statements(out, cohort, pre, names, H, src, hyp, tab):
    """C1-C3 / CL1-CL3: the fixed testing sequence. A statement whose verdict is NOT READ (the step before it was not
    supported) has outcome 'not tested' and estimate '--'; any value the analysis script stores for it is neither looked
    up nor printed."""
    for X in names:
        e = get(H, [X])
        if not isinstance(e, dict):
            tab.na_row(X + " & " + hyp[X], 2, f"{src}.{X}", e)
            continue
        verdict = e.get("verdict")
        if str(verdict or "").strip().upper().startswith("NOT READ"):
            why = f"{src}.{X}.verdict = NOT READ: no value printed"
            for suf in ("est", "ci", "estci", "red.estci", "rci", "r"):
                out.put(cohort, f"{pre}.{X}.{suf}", NOVAL, why)
            out.put(cohort, f"{pre}.{X}.outcome", "not tested", f"{src}.{X}.verdict")
            out.put_met(X, verdict, f"{src}.{X}.verdict")
            tab.row([X, hyp[X], tab.val(NOVAL), tab.val("not tested")], why)
            continue
        vals, vsrc = (e if is_cmp(e) else MISSING), f"{src}.{X}"
        oc = outcome_word(verdict) or NA
        out.put(cohort, f"{pre}.{X}.est", cmp_est(vals), vsrc + ".point")
        out.put(cohort, f"{pre}.{X}.ci", cmp_ci(vals), vsrc + ".lo95, .hi95")
        out.put(cohort, f"{pre}.{X}.estci", cmp_estci(vals), vsrc + ".point, .lo95, .hi95")
        out.put(cohort, f"{pre}.{X}.red.estci", red_estci(vals), vsrc + " (negated: -point [-hi95, -lo95])")
        out.put(cohort, f"{pre}.{X}.rci", red_rci(vals), vsrc + " (v6: reduction -point (95 % CI -hi95 to -lo95))")
        out.put(cohort, f"{pre}.{X}.r", red_r(vals), vsrc + " (v6: reduction -point (-hi95 to -lo95))")
        out.put(cohort, f"{pre}.{X}.outcome", oc, f"{src}.{X}.verdict")
        out.put_met(X, verdict, f"{src}.{X}.verdict")
        tab.row([X, hyp[X], tab.val(cmp_estci(vals)), tab.val(oc)], vsrc)


def holm_statement(out, cohort, pre, X, e, src, hyp, tab):
    """C5 / CL5: two comparisons under Holm (against as-acquired, 'naive', and against common-subset, 'meet'), printed
    as two rows ('C5, against naive', 'C5, against meet') of the internal summary table, each with
    its own outcome (supported / not supported) and the cell 'S [95 % CI]; Holm-adjusted bound U'."""
    parts = [("naive", "W_vs_naive", "a"), ("meet", "W_vs_meet", "b")]
    if not isinstance(e, dict):
        for word, _, _ in parts:
            tab.na_row(f"{X}, against {word} & " + hyp[f"{X}.{word}"], 2, f"{src}.{X}", e)
        return
    verdict = e.get("verdict")
    est, ci, cell, ocs = [], [], [], []
    for word, k, ab in parts:
        r = e.get(k)
        lab = f"{X}, against {word}"
        if not is_cmp(r):
            for lst in (est, ci, cell):
                lst.append(f"against {word} {NA}")
            ocs.append(f"against {word} {NA}")
            tab.na_row(lab + " & " + hyp[f"{X}.{word}"], 2, f"{src}.{X}.{k}", r)
            continue
        ub = num(r.get("upper_bound_holm"), "pct")
        poc = outcome_word(r.get("verdict")) or NA
        c = f"{cmp_estci(r)}; Holm-adjusted bound {ub}{PCT}"
        est.append(f"against {word} {cmp_est(r)}")
        ci.append(f"against {word} {cmp_ci(r)}")
        cell.append(f"against {word} {c}")
        ocs.append(f"against {word} {poc}")
        out.put(cohort, f"{pre}.{X}{ab}.red.estci", red_estci(r), f"{src}.{X}.{k} (negated: -point [-hi95, -lo95])")
        # the two forms of the reduction, and the Holm-adjusted bound as a lower bound of the reduction
        out.put(cohort, f"{pre}.{X}{ab}.rci", red_rci(r), f"{src}.{X}.{k} (v6: reduction -point (95 % CI -hi95 to -lo95))")
        out.put(cohort, f"{pre}.{X}{ab}.r", red_r(r), f"{src}.{X}.{k} (v6: reduction -point (-hi95 to -lo95))")
        out.put(cohort, f"{pre}.{X}{ab}.holm.r", num(r.get("upper_bound_holm"), "red") + PCT,
                f"{src}.{X}.{k}.upper_bound_holm (v6: negated, the Holm-adjusted lower bound of the reduction)")
        out.put(cohort, f"{pre}.{X}.{word}.estci", cmp_estci(r), f"{src}.{X}.{k}.point, .lo95, .hi95")
        out.put(cohort, f"{pre}.{X}.{word}.holmub", ub + PCT, f"{src}.{X}.{k}.upper_bound_holm")
        out.put(cohort, f"{pre}.{X}.{word}.pholm", num(r.get("p_holm"), "p"), f"{src}.{X}.{k}.p_holm")
        out.put(cohort, f"{pre}.{X}.{word}.cell", c, f"{src}.{X}.{k}.point, .lo95, .hi95, .upper_bound_holm")
        out.put(cohort, f"{pre}.{X}.{word}.outcome", poc, f"{src}.{X}.{k}.verdict")
        out.put_met(f"{X}{ab}", r.get("verdict"), f"{src}.{X}.{k}.verdict")
        tcell = tab.cmp(r, f"{src}.{X}.{k}", PCT) + "; Holm-adjusted bound " + tab.val(ub if ub == NA else ub + PCT)
        tab.row([lab, hyp[f"{X}.{word}"], tcell, tab.val(poc)], f"{src}.{X}.{k}")
    v = str(verdict or "").strip().upper()
    oc = outcome_word(verdict) if v in ("MET", "NOT MET") else "; ".join(ocs)
    out.put(cohort, f"{pre}.{X}.est", "; ".join(est), f"{src}.{X}.W_vs_naive / .W_vs_meet .point")
    out.put(cohort, f"{pre}.{X}.ci", "; ".join(ci), f"{src}.{X}.W_vs_naive / .W_vs_meet .lo95, .hi95")
    out.put(cohort, f"{pre}.{X}.estci", "; ".join(cell),
            f"{src}.{X}.W_vs_naive / .W_vs_meet (.point, .lo95, .hi95, .upper_bound_holm)")
    out.put(cohort, f"{pre}.{X}.outcome", oc,
            f"{src}.{X}.verdict (MET / NOT MET); otherwise each part's word from .W_vs_naive / .W_vs_meet .verdict")
    out.put_met(X, verdict, f"{src}.{X}.verdict")


def beta_from_cells(cells, out: Out, cohort: str, fname: str):
    """beta_W of the per-setting table per region x direction (six systems): the weights ACORN used (fitted on the
    first cohort's discovery pairs)."""
    if cells is None:
        return None
    b = {}
    for r in cells:
        if r.get("method") not in SIX:
            continue
        try:
            v = float(r["beta_W"])
        except (KeyError, ValueError):
            continue
        b.setdefault((r.get("region"), r.get("direction")), set()).add(round(v, 12))
    res = {}
    for (rg, dr), vs in b.items():
        if len(vs) != 1:
            out.warn.append(f"{fname}: beta_W not unique for {rg} {dr} ({len(vs)} values)")
        res[(rg, dr)] = sorted(vs)[0]
    return res


# ============================================================================================ BraTS
def do_brats(J: dict, cells, out: Out, hyp: dict):
    C = "brats"
    H = get(J, ["primary", "hypotheses"])
    if not isinstance(H, dict):
        raise SystemExit("BraTS JSON: primary.hypotheses missing")
    hs = "J.primary.hypotheses"
    put = lambda k, v, s: out.put(C, k, v, s)  # noqa: E731
    put("brats.npairs", num(get(J, ["meta", "n_pairs", "coreg_cube"]), "int"), "J.meta.n_pairs.coreg_cube")
    put("brats.npatients", num(get(J, ["meta", "n_patients", "coreg_cube"]), "int"), "J.meta.n_patients.coreg_cube")
    put("brats.ncells", num(H.get("n_cells"), "int"), f"{hs}.n_cells")
    if H.get("complete") is not True:
        out.warn.append(f"BraTS: {hs}.complete is {H.get('complete')!r} (n_cells {H.get('n_cells')} of "
                        f"{H.get('n_cells_expected')})")
    if get(J, ["meta", "analysis_k_changed_since_freeze"]) is True:
        out.warn.append("BraTS: meta.analysis_k_changed_since_freeze is true")
    if cells is not None:
        npc = {r.get("n_pairs") for r in cells if r.get("method") in SIX}
        if npc and npc != {str(get(J, ["meta", "n_pairs", "coreg_cube"]))}:
            out.warn.append(f"BraTS: n_pairs of cells_coreg_cube.csv {sorted(npc)} differs from J.meta.n_pairs.coreg_cube")
    tab = Table(out, C, "tab_change_brats", 4, internal=True)
    seq_statements(out, C, "brats", ["C1", "C2", "C3"], H, hs, hyp, tab)
    if str(get(H, ["C1", "verdict"])).strip().upper() != "MET":
        out.warn.append("BraTS: C1 is not supported; check the text before using these values.")
    # ---- C4 (points; the descriptive bootstrap intervals are in the script's exploratory block)
    c4 = H.get("C4") or {}
    ivs = get(J, ["exploratory_beyond_rule_C", "primary", "C4_bootstrap_intervals"])
    ivs = ivs if isinstance(ivs, dict) else {}
    e_, c_, ec_ = [], [], []
    for s in ("naive", "meet"):
        p = c4.get(s) or {}
        q = ivs.get(s) or {}
        put(f"brats.C4.ratio.{s}", num(p.get("ratio_of_sums"), "dec2"), f"{hs}.C4.{s}.ratio_of_sums")
        put(f"brats.C4.spearman.{s}", num(p.get("spearman"), "dec2"), f"{hs}.C4.{s}.spearman")
        # the C4 cell of the internal summary table (and brats.C4.est / .ci / .estci) with three decimals, so that a point
        # does not coincide with a bound after rounding; the running-text keys above keep two decimals
        ir = interval(q.get("ratio_lo95"), q.get("ratio_hi95"), "dec3")
        isp = interval(q.get("spearman_lo95"), q.get("spearman_hi95"), "dec3")
        if NA in ir + isp:
            out.warn.append(f"BraTS: C4 {s}: bootstrap intervals not in the output; the C4 cell prints the points only")
        e_.append(f"{s}: ratio {num(p.get('ratio_of_sums'), 'dec3')}, Spearman {num(p.get('spearman'), 'dec3')}")
        c_.append(f"{s}: ratio {ir}, Spearman {isp}")
        ec_.append(f"{s}: ratio {num(p.get('ratio_of_sums'), 'dec3')}" + ("" if NA in ir else f" {ir}")
                   + f", Spearman {num(p.get('spearman'), 'dec3')}" + ("" if NA in isp else f" {isp}"))
    isrc = "J.exploratory_beyond_rule_C.primary.C4_bootstrap_intervals"
    put("brats.C4.est", "; ".join(e_), f"{hs}.C4.<naive|meet>.ratio_of_sums, .spearman")
    put("brats.C4.ci", "; ".join(c_), f"{isrc}.<naive|meet>.ratio_lo95, ratio_hi95, spearman_lo95, spearman_hi95")
    put("brats.C4.estci", "; ".join(ec_), f"{hs}.C4 (points) and {isrc} (intervals)")
    oc4 = outcome_word(c4.get("verdict")) or NA
    put("brats.C4.outcome", oc4, f"{hs}.C4.verdict")
    out.put_met("C4", c4.get("verdict"), f"{hs}.C4.verdict")
    tab.row(["C4", hyp["C4"], tab.val("; ".join(ec_)), tab.val(oc4)], f"{hs}.C4; {isrc}")
    # ---- C5 (Holm)
    holm_statement(out, C, "brats", "C5", H.get("C5"), hs, hyp, tab)
    # ---- C6 (no test)
    c6 = H.get("C6") or {}
    put("brats.C6.est", cmp_est(c6), f"{hs}.C6.point")
    put("brats.C6.ci", cmp_ci(c6), f"{hs}.C6.lo95, .hi95")
    put("brats.C6.estci", cmp_estci(c6), f"{hs}.C6.point, .lo95, .hi95")
    put("brats.C6.rci", red_rci(c6), f"{hs}.C6 (v6: reduction -point (95 % CI -hi95 to -lo95))")
    put("brats.C6.r", red_r(c6), f"{hs}.C6 (v6: reduction -point (-hi95 to -lo95))")
    # 'no test', not 'not tested': 'not tested' is reserved for the steps of the fixed sequence that were not evaluated
    put("brats.C6.outcome", NOTEST, f"{hs}.C6.verdict = 'no verdict ...' (C6 carries no test)")
    tab.row(["C6", hyp["C6"], tab.val(cmp_estci(c6)), tab.val(NOTEST)], f"{hs}.C6")
    tab.done()
    fbs = c6.get("fold_betas") or {}
    for R, r in REG:
        for D, d in DIRS:
            put(f"brats.C6.beta.{r}.{d}", site_beta(fbs.get(f"{R}|{D}")), f'{hs}.C6.fold_betas["{R}|{D}"].mean, .min, .max')
            put(f"brats.C6.beta.{r}.{d}.r", site_beta_r(fbs.get(f"{R}|{D}")),
                f'{hs}.C6.fold_betas["{R}|{D}"].mean, .min, .max (v6 form)')
    beta = beta_from_cells(cells, out, C, "cells_coreg_cube.csv")
    if beta:
        for R, r in REG:
            for D, d in DIRS:
                put(f"brats.beta.{r}.{d}", num(beta.get((R, D)), "dec3"),
                    f"cells_coreg_cube.csv column beta_W, rows of the six systems, region {R}, direction {D}")
    # ---- reported without verdict
    Rp = get(J, ["primary", "reported"])
    Rp = Rp if isinstance(Rp, dict) else {}
    rs = "J.primary.reported"
    put("brats.share.w", num(get(Rp, ["shares", "six systems", "share_W_le_better_of_naive_meet"]), "share") + PCT,
        f'{rs}.shares["six systems"].share_W_le_better_of_naive_meet')
    closed = closed_steps(H, "C2", "C3")
    S = J.get("sensitivities") or {}
    for _, vk, short in SENS:
        e = S.get(vk)
        if closed["W_vs_meet"]:
            put(f"brats.sens.{short}.C2.estci", NOVAL, f"{hs}.C2.verdict = NOT READ: no value printed")
            put(f"brats.sens.{short}.C2.r", NOVAL, f"{hs}.C2.verdict = NOT READ: no value printed")
        else:
            put(f"brats.sens.{short}.C2.estci", cmp_estci(get(e, ["C2_W_vs_meet"])),
                f'J.sensitivities["{vk}"].C2_W_vs_meet')
            put(f"brats.sens.{short}.C2.r", red_r(get(e, ["C2_W_vs_meet"])),
                f'J.sensitivities["{vk}"].C2_W_vs_meet (v6: reduction)')
    put("brats.sens.trim.kept", num(get(S, [SENS[2][1], "mean_pairs_kept_per_cell"]), "dec1"),
        f'J.sensitivities["{SENS[2][1]}"].mean_pairs_kept_per_cell')
    # ---- supplement bodies and Table 4 (error reduction, positive = lower error)
    ex = get(J, ["exploratory_beyond_rule_C", "primary", "per_system"])
    ex = ex if isinstance(ex, dict) else {}
    # per-system table: the six systems, then (below a rule) the two systems outside the six, all four columns, so that
    # the family 'ACORN with the site's own weight against common-subset' is complete for all eight systems.
    # The same body is Table 4 of the main text (tab_persystem_brats) and Table S1 of the supplement (tabS_brats_systems).
    for name in ("tab_persystem_brats", "tabS_brats_systems"):
        t = Table(out, C, name, 5)
        for m in SIX + EXTRA:
            if m == EXTRA[0]:
                t.rule()
            r = get(Rp, ["per_system", m])
            if not isinstance(r, dict):
                t.na_row(SYSNAME[m], 4, f"{rs}.per_system.{m}", r)
                continue
            t.row([SYSNAME[m]] + [gcmp(t, r, k, f"{rs}.per_system.{m}.{k}", closed) for k in CMP3]
                  + [t.red(get(ex, [m, "C6_vs_meet"]), f"J.exploratory_beyond_rule_C.primary.per_system.{m}.C6_vs_meet")],
                  f"{rs}.per_system.{m}; J.exploratory_beyond_rule_C.primary.per_system.{m}.C6_vs_meet")
        t.done()
    t = Table(out, C, "tabS_brats_sens", 7)
    for name, vk, _ in SENS:
        e = S.get(vk, MISSING)
        src = f'J.sensitivities["{vk}"]'
        if not isinstance(e, dict):
            t.na_row(name, 6, src, e)
            continue
        lab = name
        sp = e.get("systems_present")
        if isinstance(sp, list):
            present = [m for m in SIX if m in sp]
            if present != SIX:
                lab += " (systems: " + ", ".join(SYSNAME[m] for m in present) + ")"
        sclosed = {"C2_W_vs_meet": closed["W_vs_meet"], "C3_G_vs_meet": closed["G_vs_meet"]}
        t.row([lab, t.val(num(e.get("n_pairs"), "int"))]
              + [gcmp(t, e, k, f"{src}.{k}", sclosed) for k in ("C1_W_vs_naive", "C2_W_vs_meet", "C3_G_vs_meet",
                                                                 "C5_key_W_vs_naive", "C5_key_W_vs_meet")], src)
    t.done()
    t = Table(out, C, "tabS_brats_extra", 5)      # the two systems outside the six are in tabS_brats_systems
    t.head(V6_HEAD_KEY)
    for lab, k in KEYCELLS:
        r = get(Rp, ["key_source_cells", k])
        if not isinstance(r, dict):
            t.na_row(lab, 4, f'{rs}.key_source_cells["{k}"]', r)
            continue
        t.row([lab, t.val(num(r.get("n_cells"), "int"))]
              + [gcmp(t, r, c, f'{rs}.key_source_cells["{k}"].{c}', closed) for c in CMP3], f'{rs}.key_source_cells["{k}"]')
    direction_block(t, get(Rp, ["direction"]), f"{rs}.direction", None, closed)
    t.done()


def closed_steps(H, a: str, b: str) -> dict:
    """The comparisons that were not evaluated in the fixed testing sequence: ACORN (W) against the common-subset change
    (meet) with statement a (C2 / CL2), ACORN-R (G) against the common-subset change with statement b (C3 / CL3). When a
    statement was not tested, the same comparison is not printed for the six systems in any break-down either (per
    system, per direction, defining-source subset, sensitivity)."""
    def nr(X):
        e = get(H, [X])
        return isinstance(e, dict) and str(e.get("verdict") or "").strip().upper().startswith("NOT READ")
    return {"W_vs_meet": nr(a), "G_vs_meet": nr(b)}


def gcmp(t: Table, r, k: str, where: str, closed: dict) -> str:
    """A comparison cell as an error reduction, or '--' when the comparison was not evaluated (the value is then not
    even looked up)."""
    if closed and closed.get(k):
        return t.val(NOVAL)
    return t.red(r.get(k) if isinstance(r, dict) else r, where)


def direction_block(t: Table, D, src: str, pairs_cell, closed=None):
    """Block 'Direction, six systems' (first cohort: 5 columns; second cohort: 7 columns with pairs and an empty last
    column). A dash marks only a comparison that was not evaluated; a cell that has no quantity for the row (pairs and
    settings of the difference row, the site-weight column of the second cohort) is left empty. Cells are reductions;
    the difference row is the reduction with the complete visit first minus that with it second."""
    closed = closed or {}
    t.head(V6_HEAD_DIR)
    D = D if isinstance(D, dict) else {}
    lumi = pairs_cell is not None
    for lab, dk in V6_DIRS:
        ent = [None if closed.get(c) else get(D, [c, dk]) for c in CMP3]
        nc = next((e.get("n_cells") for e in ent if isinstance(e, dict)), None)
        cells = [t.val(NOVAL) if closed.get(c) else t.red(e, f"{src}.{c}.{dk}") for e, c in zip(ent, CMP3)]
        row = [lab] + ([pairs_cell] if lumi else []) + [t.val(num(nc, "int"))] + cells + ([""] if lumi else [])
        t.row(row, f"{src}.<cmp>.{dk}")
    df = "difference_first_minus_second"
    cells = [t.val(NOVAL) if closed.get(c) else t.redpp(get(D, [c, df]), f"{src}.{c}.{df}") for c in CMP3]
    row = ["First minus second, percentage points"] + ([""] if lumi else []) + [""] + cells + ([""] if lumi else [])
    t.row(row, f"{src}.<cmp>.{df}")


# ============================================================================================ LUMIERE
def do_lumiere(L: dict, fmt: str, cells, out: Out, hyp: dict, brats_beta):
    C = "lum"
    put = lambda k, v, s: out.put(C, k, v, s)  # noqa: E731
    if fmt == "discovery_L5":
        return do_lumiere_discovery(L, out, hyp)
    H = get(L, ["L5"])
    if not isinstance(H, dict):
        raise SystemExit("LUMIERE JSON: L5 missing")
    hs = "L.L5"
    put("lum.npairs", num(get(L, ["meta", "n_pairs_S"]), "int"), "L.meta.n_pairs_S")
    put("lum.npatients", num(get(L, ["meta", "n_patients_S"]), "int"), "L.meta.n_patients_S")
    put("lum.ncells", num(H.get("n_cells"), "int"), f"{hs}.n_cells")
    if H.get("complete") is not True:
        out.warn.append(f"LUMIERE: {hs}.complete is {H.get('complete')!r} (n_cells {H.get('n_cells')} of "
                        f"{H.get('n_cells_expected')})")
    tab = Table(out, C, "tab_change_lum", 4, internal=True)
    seq_statements(out, C, "lum", ["CL1", "CL2", "CL3"], H, hs, hyp, tab)
    # ---- CL4 (judged on the point; no interval in the output)
    c4 = H.get("CL4") or {}
    sp, ra = num(c4.get("spearman"), "dec2"), num(c4.get("ratio_of_sums_lumiere_over_brats"), "dec2")
    put("lum.CL4.spearman", sp, f"{hs}.CL4.spearman")
    put("lum.CL4.ratio", ra, f"{hs}.CL4.ratio_of_sums_lumiere_over_brats")
    put("lum.CL4.est", f"Spearman {sp}; ratio of sums {ra}", f"{hs}.CL4.spearman, .ratio_of_sums_lumiere_over_brats")
    put("lum.CL4.estci", f"Spearman {sp}; ratio of sums {ra}", f"{hs}.CL4 (points; CL4 has no interval)")
    oc = outcome_word(c4.get("verdict")) or NA
    put("lum.CL4.outcome", oc, f"{hs}.CL4.verdict")
    out.put_met("CL4", c4.get("verdict"), f"{hs}.CL4.verdict")
    tab.row(["CL4", hyp["CL4"], tab.val(f"Spearman {sp}; ratio of sums {ra}"), tab.val(oc)], f"{hs}.CL4")
    # ---- CL5
    holm_statement(out, C, "lum", "CL5", H.get("CL5"), hs, hyp, tab)
    # ---- CL6
    # applied to every per-system row (the eight systems), the defining-source subsets and the directions; the rows of
    # further pairs and references are listed as the analysis output lists them
    closed = closed_steps(H, "CL2", "CL3")
    c6 = H.get("CL6") or {}
    put("lum.CL6.est", cmp_est(c6), f"{hs}.CL6.point")
    put("lum.CL6.ci", cmp_ci(c6), f"{hs}.CL6.lo95, .hi95")
    put("lum.CL6.estci", cmp_estci(c6), f"{hs}.CL6.point, .lo95, .hi95")
    put("lum.CL6.red.estci", red_estci(c6), f"{hs}.CL6 (negated: -point [-hi95, -lo95])")
    put("lum.CL6.rci", red_rci(c6), f"{hs}.CL6 (v6: reduction -point (95 % CI -hi95 to -lo95))")
    put("lum.CL6.r", red_r(c6), f"{hs}.CL6 (v6: reduction -point (-hi95 to -lo95))")
    # the difference from ACORN with the BraTS weights, together with CL6, would give ACORN with the BraTS weights against
    # the common-subset change (the comparison of CL2) by subtraction, so the difference (key lum.CL6.diff.estci) is
    # looked up and written only when CL2 was tested; the CL6 row of the internal summary table never prints it
    if not closed["W_vs_meet"]:
        put("lum.CL6.diff.estci", pp_estci(c6.get("difference_from_frozen_W")), f"{hs}.CL6.difference_from_frozen_W.point, .lo95, .hi95 (x 100)")
    oc = outcome_word(c6.get("verdict")) or NA
    put("lum.CL6.outcome", oc, f"{hs}.CL6.verdict")
    out.put_met("CL6", c6.get("verdict"), f"{hs}.CL6.verdict")
    tab.row(["CL6", hyp["CL6"], tab.val(cmp_estci(c6)), tab.val(oc)], f"{hs}.CL6")
    fbs = c6.get("fold_betas") or {}
    for R, r in REG:
        for D, d in DIRS:
            put(f"lum.CL6.beta.{r}.{d}", site_beta(fbs.get(f"{R}|{D}")), f'{hs}.CL6.fold_betas["{R}|{D}"].mean, .min, .max')
            put(f"lum.CL6.beta.{r}.{d}.r", site_beta_r(fbs.get(f"{R}|{D}")),
                f'{hs}.CL6.fold_betas["{R}|{D}"].mean, .min, .max (v6 form)')
    # ---- CL7
    L6 = L.get("L6") or {}
    c7 = L6.get("CL7") or {}
    c7_notread = str(c7.get("verdict") or "").strip().upper().startswith("NOT READ")
    if c7_notread:                                   # as for the steps not evaluated: no value printed
        why = "L.L6.CL7.verdict = NOT READ: no value printed"
        for suf in ("est", "ci", "estci", "r", "rci"):
            put(f"lum.CL7.{suf}", NOVAL, why)
    else:
        put("lum.CL7.est", num(c7.get("point"), "sdec3"), "L.L6.CL7.point")
        put("lum.CL7.ci", interval(c7.get("lo95"), c7.get("hi95"), "sdec3") if is_cmp(c7) else NA,
            "L.L6.CL7.lo95, .hi95")
        put("lum.CL7.estci", aucdiff_estci(c7), "L.L6.CL7.point, .lo95, .hi95")
        put("lum.CL7.r", aucdiff_r(c7), "L.L6.CL7.point, .lo95, .hi95 (v6 form)")
        put("lum.CL7.rci", aucdiff_r(c7, ci=True), "L.L6.CL7.point, .lo95, .hi95 (v6 form, first mention)")
    oc = outcome_word(c7.get("verdict")) or NA
    put("lum.CL7.outcome", oc, "L.L6.CL7.verdict")
    out.put_met("CL7", c7.get("verdict"), "L.L6.CL7.verdict")
    c7cell = aucdiff_estci(c7)
    c7cell = c7cell if c7cell == NA else "AUROC difference " + c7cell          # the cell names its unit
    tab.row(["CL7", hyp["CL7"], tab.val(NOVAL if c7_notread else c7cell), tab.val(oc)], "L.L6.CL7")
    tab.done()
    ak = get(L6, ["systems", "acorn_k"])
    for est, kk in (("W", "w"), ("naive", "naive"), ("ff", "ff")):
        put(f"lum.CL7.auroc.{kk}.estci", auc_estci(get(ak, [est])), f"L.L6.systems.acorn_k.{est}.auroc, .lo95, .hi95")
    # forms of the two AUROCs the main text prints (the complete-source AUROC is only in the supplement table)
    for est, kk in (("W", "w"), ("naive", "naive")):
        put(f"lum.CL7.auroc.{kk}.r", auc_r(get(ak, [est])), f"L.L6.systems.acorn_k.{est}.auroc, .lo95, .hi95 (v6 form)")
    put("lum.CL7.npairs", num(L6.get("n_pairs_eligible"), "int"), "L.L6.n_pairs_eligible")
    put("lum.CL7.npatients", num(L6.get("n_patients"), "int"), "L.L6.n_patients")
    put("lum.CL7.npd", num(L6.get("n_PD"), "int"), "L.L6.n_PD")
    put("lum.CL7.nother", num(L6.get("n_not_PD"), "int"), "L.L6.n_not_PD")
    # ---- reported without verdict (the script files the per-system rows under its exploratory key)
    X1 = get(L, ["exploratory_beyond_addendum_1", "per_system_and_cells_coreg"])
    X1 = X1 if isinstance(X1, dict) else {}
    X2 = get(L, ["exploratory_beyond_addendum_1", "more", "per_system"])
    X2 = X2 if isinstance(X2, dict) else {}
    xs = "L.exploratory_beyond_addendum_1.per_system_and_cells_coreg"
    # lum.share.w (share of the settings in which ACORN is at least as good as the better of as-acquired and
    # common-subset) is not written: it rests on ACORN against the common-subset change, the comparison of CL2
    L7 = L.get("L7") if isinstance(L.get("L7"), dict) else {}
    dc = L7.get("dedicated_and_full_set_only_control", MISSING)
    # per-system table: the six systems, then (below a rule) the two systems outside the six with all four columns.
    # For the two, ACORN against as-acquired is the L7 entry; ACORN and ACORN-R against common-subset print a dash when
    # not evaluated, as for the six (the value is not looked up); the site-weight column is
    # ...more.per_system.<m>.C6_vs_meet. Cells are error reductions.
    t = Table(out, C, "tabS_cohort2_systems", 5)
    for m in SIX + EXTRA:
        if m == EXTRA[0]:
            t.rule()
        if m in SIX:
            r, rsrc = get(X1, ["per_system", m]), f"{xs}.per_system.{m}"
        else:
            r = get(dc, [m]) if isinstance(dc, dict) else dc
            rsrc = f"L.L7.dedicated_and_full_set_only_control.{m}"
        if not isinstance(r, dict):
            t.na_row(SYSNAME[m], 4, rsrc, r.get("status") if isinstance(r, dict) else r)
            continue
        t.row([SYSNAME[m]] + [gcmp(t, r, k, f"{rsrc}.{k}", closed) for k in CMP3]
              + [t.red(get(X2, [m, "C6_vs_meet"]), f"L.exploratory_beyond_addendum_1.more.per_system.{m}.C6_vs_meet")],
              f"{rsrc}; L.exploratory_beyond_addendum_1.more.per_system.{m}.C6_vs_meet")
    t.done()
    # ---- L6 every system and estimator (the complete AUROC table of the supplement)
    t = Table(out, C, "tabS_cohort2_auroc", 8)
    systems = L6.get("systems") if isinstance(L6.get("systems"), dict) else {}
    order = [m for m in SIX + EXTRA if m in systems] + [m for m in systems if m not in SIX + EXTRA]
    if not order:
        t.na_row("--", 7, "L.L6.systems", c7.get("verdict", MISSING))
    for m in order:
        s = systems[m]
        cells_ = []
        for est in ("ff", "naive", "meet", "W", "G", "C6"):
            v = auc_r(s.get(est))
            if v == NA:
                t.missing(f"L.L6.systems.{m}.{est}", s.get(est, MISSING))
            cells_.append(t.val(v))
        wn = aucdiff_r(s.get("W_minus_naive"))
        if wn == NA:
            t.missing(f"L.L6.systems.{m}.W_minus_naive", s.get("W_minus_naive", MISSING))
        t.row([SYSNAME.get(m, m.replace("_", r"\_"))] + cells_ + [t.val(wn)], f"L.L6.systems.{m}")
    t.done()
    # ---- items reported without a test (the two systems outside the six are in tabS_cohort2_systems). The site-weight
    # column holds values for the further pairs and references only; it stays, empty in the other rows
    npp = f"{num(get(L, ['meta', 'n_pairs_S']), 'int')} ({num(get(L, ['meta', 'n_patients_S']), 'int')})"
    t = Table(out, C, "tabS_cohort2_extra", 7)
    t.head(V6_HEAD_KEY)
    for lab, k in KEYCELLS:
        r = get(X1, ["key_source_cells", k])
        src = f'{xs}.key_source_cells["{k}"]'
        if not isinstance(r, dict):
            t.na_row(lab, 6, src, r)
            continue
        t.row([lab, t.val(npp), t.val(num(r.get("n_cells"), "int"))]
              + [gcmp(t, r, c, f"{src}.{c}", closed) for c in CMP3] + [""], src)
    direction_block(t, get(X1, ["direction"]), f"{xs}.direction", t.val(npp), closed)
    t.head("Other pairs and references, six any-subset systems")
    # panel (b): with the number of settings without the defining source of each row
    t2 = Table(out, C, "tabS_cohort2_extra_key", 6)
    for lab, k in (("Pre-operative pairs", "first_date_pairs_both_full_coreg"),
                   ("DeepBraTumIA reference", "external_reference_deepbratumia"),
                   ("HD-GLIO-AUTO reference (WT, ET)", "external_reference_hdglio")):
        r = L7.get(k, MISSING)
        src = f"L.L7.{k}"
        if r is MISSING and k == "first_date_pairs_both_full_coreg" and isinstance(L7.get("first_date_pairs"), str):
            r = L7.get("first_date_pairs")
        if r is MISSING and k.startswith("external_reference_") and isinstance(L7.get("external_reference"), str):
            r = L7.get("external_reference")
        if not (isinstance(r, dict) and any(is_cmp(r.get(c)) for c in CMP3)):
            t.na_row(lab, 6, src, r)
            t2.na_row(lab, 5, src, r)
            continue
        # the pre-operative pairs and the two automated references
        t.row([lab, t.val(f"{num(r.get('n_pairs'), 'int')} ({num(r.get('n_patients'), 'int')})"),
               t.val(num(r.get("n_cells"), "int"))]
              + [t.red(r.get(c), f"{src}.{c}") for c in CMP3] + [t.red(r.get("C6_vs_meet"), f"{src}.C6_vs_meet")], src)
        c4r = r.get("C4_ratio") if isinstance(r.get("C4_ratio"), dict) else {}
        rs_ = []
        for s in ("naive", "meet"):
            q = c4r.get(s) or {}
            rs_.append(t2.val(f"{num(q.get('ratio_of_sums'), 'dec2')}; {num(q.get('spearman'), 'dec2')}"))
        kn = get(r, ["key_W_vs_naive", "n_cells"])
        km = get(r, ["key_W_vs_meet", "n_cells"])
        if kn != km:
            out.warn.append(f"{src}: key_W_vs_naive.n_cells {kn} differs from key_W_vs_meet.n_cells {km}")
        t2.row([lab, t2.val(num(kn if kn is not MISSING else None, "int")),
                t2.red(r.get("key_W_vs_naive"), f"{src}.key_W_vs_naive"),
                t2.red(r.get("key_W_vs_meet"), f"{src}.key_W_vs_meet")] + rs_, src)
    t.done()
    t2.done()
    # ---- the weights ACORN used on LUMIERE must be the BraTS ones (transfer)
    lb = beta_from_cells(cells, out, C, "cells_S_coreg_against_F.csv")
    if lb and brats_beta:
        bad = [k for k in lb if k in brats_beta and abs(lb[k] - brats_beta[k]) > 1e-9]
        if bad:
            out.warn.append(f"LUMIERE: beta_W of cells_S_coreg_against_F.csv differs from the BraTS cell table for {bad}")


def do_lumiere_discovery(L: dict, out: Out, hyp: dict):
    """Discovery dry run of the LUMIERE analysis script: only the L5 comparisons on BraTS discovery pairs, no verdict
    except inside CL5. Read only with --allow-dry-run; a mechanics test of the L5 keys."""
    C = "lum"
    put = lambda k, v, s: out.put(C, k, v, s)  # noqa: E731
    put("lum.npairs", num(L.get("n_pairs"), "int"), "L.n_pairs")
    put("lum.npatients", num(L.get("n_patients"), "int"), "L.n_patients")
    put("lum.ncells", num(L.get("n_cells"), "int"), "L.n_cells")
    tab = Table(out, C, "tab_change_lum", 4, internal=True)
    for X, k in (("CL1", "CL1_W_vs_naive"), ("CL2", "CL2_W_vs_meet"), ("CL3", "CL3_G_vs_meet")):
        r = L.get(k)
        put(f"lum.{X}.est", cmp_est(r), f"L.{k}.point")
        put(f"lum.{X}.ci", cmp_ci(r), f"L.{k}.lo95, .hi95")
        put(f"lum.{X}.estci", cmp_estci(r), f"L.{k}")
        put(f"lum.{X}.red.estci", red_estci(r), f"L.{k} (negated)")
        put(f"lum.{X}.rci", red_rci(r), f"L.{k} (v6: reduction)")
        put(f"lum.{X}.r", red_r(r), f"L.{k} (v6: reduction)")
        put(f"lum.{X}.outcome", "not tested", "discovery dry run: no verdict")
        out.put_met(X, None, "discovery dry run: no verdict")
        tab.row([X, hyp[X], tab.val(cmp_estci(r)), tab.val("not tested")], f"L.{k}")
    tab.na_row("CL4 & " + hyp["CL4"], 2, "L.CL4", MISSING)
    holm_statement(out, C, "lum", "CL5", L.get("CL5"), "L", hyp, tab)
    r = L.get("CL6_C6_vs_meet")
    put("lum.CL6.estci", cmp_estci(r), "L.CL6_C6_vs_meet")
    put("lum.CL6.red.estci", red_estci(r), "L.CL6_C6_vs_meet (negated)")
    put("lum.CL6.rci", red_rci(r), "L.CL6_C6_vs_meet (v6: reduction)")
    put("lum.CL6.r", red_r(r), "L.CL6_C6_vs_meet (v6: reduction)")
    put("lum.CL6.outcome", "not tested", "discovery dry run: no verdict")
    out.put_met("CL6", None, "discovery dry run: no verdict")
    tab.row(["CL6", hyp["CL6"], tab.val(cmp_estci(r)), tab.val("not tested")], "L.CL6_C6_vs_meet")
    tab.na_row("CL7 & " + hyp["CL7"], 2, "L.L6.CL7", MISSING)
    tab.done()


# ============================================================================================ Table 2 bodies
class QCol:
    """The question column of Table 2: the label is printed on the first row of each question only."""

    def __init__(self):
        self.last = None

    def __call__(self, q: str) -> str:
        if q == self.last:
            return ""
        self.last = q
        return q


def seq_row(t: Table, H, hs: str, q: str, X: str, label: str):
    """A row of the fixed sequence (C1-C3, CL1-CL3): reduction and its interval with the mark of its verdict; behind a
    step that was not evaluated (NOT READ) a dash in the estimate and the mark \\marknone, and the value is not looked
    up."""
    e = get(H, [X])
    if not isinstance(e, dict):
        t.na_row(f"{q} & {label}", 2, f"{hs}.{X}", e)
        return
    n = e.get("n_cells", H.get("n_cells"))
    lab = f"{label} ({num(n, 'int')})"
    v = e.get("verdict")
    if str(v or "").strip().upper().startswith("NOT READ"):
        t.row([q, lab, t.val(NOVAL), r"\marknone"], f"{hs}.{X}.verdict = NOT READ: no value")
        return
    t.row([q, lab, t.red(e, f"{hs}.{X}"), mark_of(v)], f"{hs}.{X}")


def holm_rows(t: Table, H, hs: str, qc, q: str, X: str, label: str):
    """The two Holm rows (C5 / CL5): reduction, interval and the Holm-adjusted lower bound of the reduction, each with the
    mark of its own verdict."""
    e = get(H, [X])
    for word, k in (("as-acquired", "W_vs_naive"), ("common-subset", "W_vs_meet")):
        r = get(e, [k]) if isinstance(e, dict) else e
        n = get(r, ["n_cells"]) if isinstance(r, dict) else None
        if n is MISSING:
            n = get(e, ["n_cells"])
        lab = f"{label} vs {word} ({num(n, 'int')})"
        if not is_cmp(r):
            t.na_row(f"{qc(q)} & {lab}", 2, f"{hs}.{X}.{k}", r)
            continue
        est = t.red(r, f"{hs}.{X}.{k}") + "; Holm-adjusted lower bound " + t.val(num(r.get("upper_bound_holm"), "red"))
        t.row([qc(q), lab, est, mark_of(r.get("verdict"))], f"{hs}.{X}.{k} (point, lo95, hi95, upper_bound_holm, verdict)")


def summary_brats(J: dict, out: Out):
    """Table 2, first cohort (generated/tab_summary_brats.tex): four columns, question | comparison (settings) | estimate |
    mark. Q1 the error comparisons, Q2 the switch-cost rows."""
    H = get(J, ["primary", "hypotheses"])
    hs = "J.primary.hypotheses"
    t = Table(out, "brats", "tab_summary_brats", 4)
    qc = QCol()
    seq_row(t, H, hs, qc("Q1"), "C1", "ACORN vs as-acquired")
    seq_row(t, H, hs, qc("Q1"), "C2", "ACORN vs common-subset")
    seq_row(t, H, hs, qc("Q1"), "C3", "ACORN-R vs common-subset")
    holm_rows(t, H, hs, qc, "Q1", "C5", "Without the defining source: ACORN")
    c6 = get(H, ["C6"])
    n6 = get(c6, ["n_cells"]) if isinstance(c6, dict) else None
    t.row([qc("Q1"), f"ACORN with the site's own weight vs common-subset ({num(n6, 'int')})", t.red(c6, f"{hs}.C6"), ""],
          f"{hs}.C6 (no test: empty mark)")
    c4 = get(H, ["C4"])
    c4 = c4 if isinstance(c4, dict) else {}
    ivs = get(J, ["exploratory_beyond_rule_C", "primary", "C4_bootstrap_intervals"])
    ivs = ivs if isinstance(ivs, dict) else {}
    for sname, word in (("naive", "as-acquired"), ("meet", "common-subset")):
        pt = c4.get(sname) or {}
        iv = ivs.get(sname) or {}
        ir = rng(iv.get("ratio_lo95"), iv.get("ratio_hi95"), "dec3")
        isp = rng(iv.get("spearman_lo95"), iv.get("spearman_hi95"), "dec3")
        est = (f"ratio of sums {num(pt.get('ratio_of_sums'), 'dec3')}" + ("" if ir == NA else f" ({ir})")
               + f"; rank correlation {num(pt.get('spearman'), 'dec3')}" + ("" if isp == NA else f" ({isp})"))
        if NA in est:
            t.missing(f"{hs}.C4.{sname}", pt)
        t.row([qc("Q2"), f"Predicted vs realised switch cost, {word} ({num(pt.get('n_cells'), 'int')})", t.val(est),
               mark_of(c4.get("verdict"))],
              f"{hs}.C4.{sname} (points, verdict of the pair); J.exploratory_beyond_rule_C.primary.C4_bootstrap_intervals")
    t.done()


def summary_cohort2(L: dict, out: Out):
    """Table 2, second cohort (generated/tab_summary_cohort2.tex): Q2 the ranking of switch costs, Q3 the error comparisons,
    Q4 the AUROC. ACORN and ACORN-R use the first cohort's weight and coefficients unless the row names the site's own
    weight. The two comparisons that were not evaluated print a dash and \\marknone, and their values are not looked up."""
    H = get(L, ["L5"])
    hs = "L.L5"
    t = Table(out, "lum", "tab_summary_cohort2", 4)
    qc = QCol()
    c4 = H.get("CL4") if isinstance(H.get("CL4"), dict) else {}
    t.row([qc("Q2"), f"Ranking of as-acquired switch costs, first vs second cohort ({num(c4.get('n_cells'), 'int')})",
           t.val(f"rank correlation {num(c4.get('spearman'), 'dec2')}; ratio of sums "
                 f"{num(c4.get('ratio_of_sums_lumiere_over_brats'), 'dec2')}"), mark_of(c4.get("verdict"))],
          f"{hs}.CL4.spearman, .ratio_of_sums_lumiere_over_brats, .verdict")
    seq_row(t, H, hs, qc("Q3"), "CL1", "ACORN (first cohort's weights) vs as-acquired")
    seq_row(t, H, hs, qc("Q3"), "CL2", "ACORN (first cohort's weights) vs common-subset")
    seq_row(t, H, hs, qc("Q3"), "CL3", "ACORN-R (first cohort's coefficients) vs common-subset")
    holm_rows(t, H, hs, qc, "Q3", "CL5", "Without the defining source: ACORN (first cohort's weights)")
    c6 = H.get("CL6") if isinstance(H.get("CL6"), dict) else MISSING
    n6 = get(c6, ["n_cells"]) if isinstance(c6, dict) else None
    t.row([qc("Q3"), f"ACORN with the site's own weight vs common-subset ({num(n6, 'int')})",
           t.red(c6, f"{hs}.CL6"), mark_of(get(c6, ["verdict"]) if isinstance(c6, dict) else None)],
          f"{hs}.CL6 (point, lo95, hi95, verdict)")
    L6 = L.get("L6") if isinstance(L.get("L6"), dict) else {}
    c7 = L6.get("CL7") if isinstance(L6.get("CL7"), dict) else {}
    lab = rf"AUROC for progression with \acornK, ACORN minus as-acquired ({num(L6.get('n_pairs_eligible'), 'int')} pairs)"
    if str(c7.get("verdict") or "").strip().upper().startswith("NOT READ"):
        t.row([qc("Q4"), lab, t.val(NOVAL), r"\marknone"], "L.L6.CL7.verdict = NOT READ: no value")
    else:
        v = aucdiff_r(c7)
        if v == NA:
            t.missing("L.L6.CL7", c7)
        t.row([qc("Q4"), lab, t.val(v), mark_of(c7.get("verdict"))], "L.L6.CL7 (point, lo95, hi95, verdict)")
    t.done()


# ============================================================================================ derived keys
def derive_brats(J: dict, cells, out: Out):
    """Keys v6.brats.*: ranges over the six systems, the weights and the share carried over, the two directions."""
    put = lambda k, v, s: out.put("brats", k, v, s)  # noqa: E731
    rs = "J.primary.reported"
    ps = get(J, ["primary", "reported", "per_system"])
    ps = ps if isinstance(ps, dict) else {}
    for k, cmpk in (("acq", "W_vs_naive"), ("com", "W_vs_meet")):
        pts = [get(ps, [m, cmpk, "point"]) for m in SIX]
        if all(finite(x) for x in pts):
            # smallest reduction = largest change; largest reduction = smallest change
            v = span(num(max(pts), "red"), num(min(pts), "red")) + PCT
        else:
            v = NA
        put(f"v6.brats.sys6.{k}.range", v, f"{rs}.per_system.<six systems>.{cmpk}.point: reduction -point, smallest to "
            "largest over the six systems")
    # the two directions against as-acquired (supplement Table S5 rows; reduction with interval)
    for d, dk in (("first", "full_first"), ("second", "full_second")):
        put(f"v6.brats.dir.{d}.acq.r", red_r(get(J, ["primary", "reported", "direction", "W_vs_naive", dk])),
            f"{rs}.direction.W_vs_naive.{dk} (reduction -point (-hi95 to -lo95))")
    beta = beta_from_cells(cells, Out(), "brats", "cells_coreg_cube.csv") if cells is not None else None
    src = "cells_coreg_cube.csv column beta_W, rows of the six systems, one value per region x direction"
    if beta and len(beta) == 6 and all(finite(v) for v in beta.values()):
        b = list(beta.values())
        put("v6.brats.beta.range", rng(min(b), max(b), "dec3"), src + ": smallest to largest of the six (as brats.beta.*)")
        put("v6.brats.carry.range", rng(1 - max(b), 1 - min(b), "share", PCT),
            src + ": 1 - beta in per cent, smallest to largest (the share of the complete visit's revision carried over)")
        tcet = [v for (rg, _), v in beta.items() if rg in ("TC", "ET")]
        put("v6.brats.beta.tcet.range", rng(min(tcet), max(tcet), "dec2"),
            src + ": TC and ET, both directions (4 values), smallest to largest, two decimals")
        # the two ends separately, and 1 - weight per region x direction
        put("v6.brats.beta.min", num(min(b), "dec3"), src + ": smallest of the six, three decimals")
        put("v6.brats.beta.max", num(max(b), "dec3"), src + ": largest of the six, three decimals")
        put("v6.brats.carry.min", num(1 - max(b), "share") + PCT, src + ": 1 - largest weight, per cent, one decimal")
        put("v6.brats.carry.max", num(1 - min(b), "share") + PCT, src + ": 1 - smallest weight, per cent, one decimal")
        for R, r in REG:
            for D, d in DIRS:
                put(f"v6.brats.carry.{r}.{d}", num(1 - beta[(R, D)], "share") + PCT,
                    f"{src}: 1 - beta_W of region {R}, direction {D}, per cent, one decimal (the share carried over)")
    else:
        out.warn.append("v6: weights of cells_coreg_cube.csv not available or not 6 values; v6.brats.beta.* not written")
    H = get(J, ["primary", "hypotheses"])
    # the first cohort's own (site) weights for TC and ET, both directions: smallest to largest of the four fold means
    fb = get(H, ["C6", "fold_betas"])
    fb = fb if isinstance(fb, dict) else {}
    ms = [get(fb, [f"{R}|{D}", "mean"]) for R in ("TC", "ET") for D, _ in DIRS]
    put("v6.brats.sitebeta.tcet.range", rng(min(ms), max(ms), "dec2") if all(finite(x) for x in ms) else NA,
        'J.primary.hypotheses.C6.fold_betas["TC|full_first" ... "ET|full_second"].mean: smallest to largest of the 4 '
        "fold means, two decimals")
    # ACORN with the site's own weight against common-subset, each of the six systems: smallest to largest reduction
    ex = get(J, ["exploratory_beyond_rule_C", "primary", "per_system"])
    pts = [get(ex, [m, "C6_vs_meet", "point"]) for m in SIX]
    put("v6.brats.sys6.own.range",
        (span(num(max(pts), "red"), num(min(pts), "red")) + PCT) if all(finite(x) for x in pts) else NA,
        "J.exploratory_beyond_rule_C.primary.per_system.<six systems>.C6_vs_meet.point: reduction -point, smallest to "
        "largest over the six systems")
    # ACORN against common-subset by direction (reduction with interval); a dash when not evaluated
    closed = closed_steps(H, "C2", "C3") if isinstance(H, dict) else {}
    for d, dk in (("first", "full_first"), ("second", "full_second")):
        if closed.get("W_vs_meet"):
            put(f"v6.brats.dir.{d}.com.r", NOVAL, "J.primary.hypotheses.C2.verdict = NOT READ: no value printed")
        else:
            put(f"v6.brats.dir.{d}.com.r", red_r(get(J, ["primary", "reported", "direction", "W_vs_meet", dk])),
                f"{rs}.direction.W_vs_meet.{dk} (reduction -point (-hi95 to -lo95))")
    # descriptive regrouping of the per-setting errors (exact point, no interval): summed as-acquired error
    # over summed complete-source error, six systems, settings without (family KEY) and with (OTHER) the defining source
    csrc = ("cells_coreg_cube.csv, rows of the six systems with family {fam} ({n} settings): sum mse_naive / sum mse_ff, "
            "two decimals (descriptive)")
    for key, fam in (("v6.brats.def.acq.xff", "KEY"), ("v6.brats.nodef.acq.xff", "OTHER")):
        rows = [r for r in (cells or []) if r.get("method") in SIX and r.get("family") == fam]
        try:
            sn = sum(float(r["mse_naive"]) for r in rows)
            sf = sum(float(r["mse_ff"]) for r in rows)
            v = num(sn / sf, "dec2") if len(rows) == 252 and sf > 0 else NA
        except (KeyError, ValueError):
            v = NA
        if v == NA:
            out.warn.append(f"v6: {key}: {len(rows)} rows of family {fam} (252 expected) or a value not readable")
        put(key, v, csrc.format(fam=fam, n=len(rows)))


def derive_lum(L: dict, out: Out):
    """Keys v6.lum.*: the second cohort's own weights for TC and ET; ACORN with the site's own weight against common-subset
    per system; the AUROC difference ACORN minus as-acquired over the eight systems. Nothing here looks up ACORN or
    ACORN-R with the first cohort's weights against the common-subset change."""
    put = lambda k, v, s: out.put("lum", k, v, s)  # noqa: E731
    fb = get(L, ["L5", "CL6", "fold_betas"])
    fb = fb if isinstance(fb, dict) else {}
    ms = [get(fb, [f"{R}|{D}", "mean"]) for R in ("TC", "ET") for D, _ in DIRS]
    put("v6.lum.sitebeta.tcet.range", rng(min(ms), max(ms), "dec2") if all(finite(x) for x in ms) else NA,
        'L.L5.CL6.fold_betas["TC|full_first" ... "ET|full_second"].mean: smallest to largest of the 4 fold means')
    # ACORN with the site's own weight against common-subset, each of the six systems (mse_C6 against mse_meet); smallest
    # to largest reduction
    mp = get(L, ["exploratory_beyond_addendum_1", "more", "per_system"])
    pts = [get(mp, [m, "C6_vs_meet", "point"]) for m in SIX]
    put("v6.lum.sys6.own.range",
        (span(num(max(pts), "red"), num(min(pts), "red")) + PCT) if all(finite(x) for x in pts) else NA,
        "L.exploratory_beyond_addendum_1.more.per_system.<six systems>.C6_vs_meet.point: reduction -point, smallest to "
        "largest over the six systems")
    sy = get(L, ["L6", "systems"])
    sy = sy if isinstance(sy, dict) else {}
    d = [get(sy, [m, "W_minus_naive"]) for m in SIX + EXTRA]
    if len(sy) != 8 or set(sy) != set(SIX + EXTRA):
        out.warn.append(f"v6: L.L6.systems has {sorted(sy)} (the eight systems expected)")
    if all(is_cmp(x) and finite(x.get("point")) and finite(x.get("lo95")) for x in d):
        pts = [x["point"] for x in d]
        put("v6.lum.auroc.diff.sys8.range", rng(min(pts), max(pts), "dec3" if min(pts) >= 0 else "sdec3"),
            "L.L6.systems.<eight systems>.W_minus_naive.point: smallest to largest")
        put("v6.lum.auroc.diff.sys8.npos", num(sum(1 for x in d if x["lo95"] > 0), "int"),
            "L.L6.systems.<eight systems>.W_minus_naive.lo95 > 0: count")
    else:
        put("v6.lum.auroc.diff.sys8.range", NA, "L.L6.systems.<eight>.W_minus_naive: not complete")
        put("v6.lum.auroc.diff.sys8.npos", NA, "L.L6.systems.<eight>.W_minus_naive: not complete")


# ---------------------------------------------------------------------------- further keys used in the text
def notread(e) -> bool:
    return isinstance(e, dict) and str(e.get("verdict") or "").strip().upper().startswith("NOT READ")


def requests_brats(J: dict, out: Out):
    """The points of the two headline reductions."""
    put = lambda k, v, s: out.put("brats", k, v, s)  # noqa: E731
    H = get(J, ["primary", "hypotheses"])
    for X in ("C1", "C2"):
        e = get(H, [X])
        if notread(e):
            put(f"v6.brats.{X}.red.pt", NOVAL, f"J.primary.hypotheses.{X}.verdict = NOT READ: no value")
        else:
            put(f"v6.brats.{X}.red.pt", (num(e.get("point"), "red") + PCT) if is_cmp(e) else NA,
                f"J.primary.hypotheses.{X}.point (reduction -point, one decimal; the point of brats.{X}.red.estci)")


def _f(r, col):
    return float(r[col])


def _ranks(x: list) -> list:
    """Average ranks (ties share the mean rank), as scipy.stats.rankdata."""
    order = sorted(range(len(x)), key=lambda i: x[i])
    rk = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            rk[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return rk


def _spearman(x: list, y: list) -> float:
    rx, ry = _ranks(x), _ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    return sxy / math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))


def _check(cond: bool, what: str):
    """A cross-check of a value against the analysis outputs: a failure stops the run (nothing is written)."""
    if not cond:
        raise SystemExit(f"cross-check failed: {what}")


def _pooled(rows, a: str, b: str) -> float:
    """The pooled change of the analysis scripts: sum mse_a / sum mse_b - 1 (equal pair counts per setting)."""
    return sum(_f(r, a) for r in rows) / sum(_f(r, b) for r in rows) - 1


def requests_brats2(J: dict, cells, out: Out):
    """Further keys of the first cohort (switch cost, results, supplement heat map). Each value is taken from the JSON (or
    the per-setting table) and cross-checked against the per-setting table cells_coreg_cube.csv: a pooled value of the
    JSON must be reproduced by the sums over its settings."""
    put = lambda k, v, s: out.put("brats", k, v, s)  # noqa: E731
    tol = 1e-9
    six = [r for r in (cells or []) if r.get("method") in SIX]
    allc = [r for r in (cells or []) if r.get("method") in SIX + EXTRA]
    _check(len(six) == 504 and len(allc) == 672, f"cells_coreg_cube.csv: {len(six)} rows of the six systems (504), "
           f"{len(allc)} of the eight (672)")
    H = get(J, ["primary", "hypotheses"])
    E = get(J, ["exploratory_beyond_rule_C", "primary"])
    Rp = get(J, ["primary", "reported"])
    hs, es, rs = "J.primary.hypotheses", "J.exploratory_beyond_rule_C.primary", "J.primary.reported"
    # ---- switch cost: the C4 ratios and rank correlations with their bootstrap intervals, three decimals
    for s, w, pcol, real in (("naive", "acq", "plf_naive", "mse_naive"), ("meet", "com", "plf_meet", "mse_meet")):
        p = get(H, ["C4", s])
        iv = get(E, ["C4_bootstrap_intervals", s])
        pred = [_f(r, pcol) for r in six]
        reald = [_f(r, real) - _f(r, "mse_ff") for r in six]
        _check(abs(sum(reald) / sum(pred) - p["ratio_of_sums"]) < tol, f"C4.{s}.ratio_of_sums from the cells")
        _check(abs(_spearman(pred, reald) - p["spearman"]) < tol, f"C4.{s}.spearman from the cells")
        for q, lo, hi in (("ratio_of_sums", "ratio_lo95", "ratio_hi95"), ("spearman", "spearman_lo95", "spearman_hi95")):
            _check(iv[lo] <= iv[hi], f"C4 interval {s} {q} ordered")
            put(f"v6.brats.C4.{'ratio' if q == 'ratio_of_sums' else 'spearman'}.{w}.r",
                f"{num(p[q], 'dec3')} ({rng(iv[lo], iv[hi], 'dec3')})",
                f"{hs}.C4.{s}.{q} (point; reproduced from cells_coreg_cube.csv, six systems) and {es}.C4_bootstrap_intervals."
                f"{s}.{lo}, .{hi}; three decimals")
        n = sum(1 for x in reald if x <= 0)
        put(f"v6.brats.cost.nonpos.{w}", num(n, "int"),
            f"cells_coreg_cube.csv, the 504 rows of the six systems: count of {real} - mse_ff <= 0 (descriptive)")
    # ---- results
    c6n = get(E, ["C6_vs_naive"])
    _check(abs(_pooled(six, "mse_C6", "mse_naive") - c6n["point"]) < tol and c6n.get("n_cells") == 504,
           "C6_vs_naive from the cells (sum mse_C6 / sum mse_naive - 1, six systems)")
    put("v6.brats.C6.acq.r", red_r(c6n), f"{es}.C6_vs_naive (reduction -point (-hi95 to -lo95); point reproduced from "
        "cells_coreg_cube.csv)")
    ksc = get(Rp, ["key_source_cells"])
    for k, cmpk, (a, b) in (("acq", "W_vs_naive", ("mse_W", "mse_naive")), ("com", "W_vs_meet", ("mse_W", "mse_meet")),
                            ("G", "G_vs_meet", ("mse_G", "mse_meet"))):
        pts = []
        for _, name in KEYCELLS:
            reg, sub = name[:2], name.split("subset ")[1].rstrip(")")
            rows = [r for r in six if r["region"] == reg and r["subset"] == sub]
            e = ksc[name]
            _check(len(rows) == 12 and e.get("n_cells") == 12, f"key_source_cells {name}: 12 settings")
            _check(abs(_pooled(rows, a, b) - e[cmpk]["point"]) < tol, f"key_source_cells {name}.{cmpk} from the cells")
            pts.append(e[cmpk]["point"])
        put(f"v6.brats.def3.{k}.range", span(num(max(pts), "red"), num(min(pts), "red")) + PCT,
            f'{rs}.key_source_cells[<three subsets without only the defining source>].{cmpk}.point: reduction -point, '
            "smallest to largest over the three (each reproduced from cells_coreg_cube.csv)")
    for d, dk in (("first", "full_first"), ("second", "full_second")):
        e = get(Rp, ["direction", "G_vs_meet", dk])
        rows = [r for r in six if r["direction"] == dk]
        _check(len(rows) == 252 and abs(_pooled(rows, "mse_G", "mse_meet") - e["point"]) < tol,
               f"direction.G_vs_meet.{dk} from the cells")
        put(f"v6.brats.dir.{d}.G.r", red_r(e), f"{rs}.direction.G_vs_meet.{dk} (reduction -point (-hi95 to -lo95))")
    pts = []
    for m in SIX + EXTRA:
        e = get(Rp, ["per_system", m, "G_vs_meet"])
        rows = [r for r in allc if r["method"] == m]
        _check(len(rows) == 84 and abs(_pooled(rows, "mse_G", "mse_meet") - e["point"]) < tol,
               f"per_system.{m}.G_vs_meet from the cells")
        pts.append(e["point"])
    put("v6.brats.sys8.G.range", span(num(max(pts), "red"), num(min(pts), "red")) + PCT,
        f"{rs}.per_system.<eight systems>.G_vs_meet.point: reduction -point, smallest to largest over the eight (signed "
        "when a reduction is negative; each reproduced from cells_coreg_cube.csv)")
    # ---- supplement heat map: shares over the 672 settings of the first cohort (descriptive)
    sh = get(E, ["shares", "all eight"])
    for k, comp, jk in (("acq", "mse_naive", "share_W_le_naive"), ("com", "mse_meet", "share_W_le_meet")):
        v = sum(1 for r in allc if _f(r, "mse_W") <= _f(r, comp)) / len(allc)
        _check(abs(v - sh[jk]) < tol, f'shares["all eight"].{jk} from the cells')
        put(f"v6.brats.share8.{k}", num(v, "share") + PCT,
            f"cells_coreg_cube.csv, the 672 rows of the eight systems: share of mse_W <= {comp} (descriptive; equals "
            f'{es}.shares["all eight"].{jk})')
    _check(sh.get("n_cells") == len(allc), 'shares["all eight"].n_cells = 672')
    put("v6.brats.share8.n", num(len(allc), "int"),
        f'cells_coreg_cube.csv, rows of the eight systems (equals {es}.shares["all eight"].n_cells)')


# ---- the parameter count of the dedicated networks: from the training run logs
RUNS_DEFAULT = ROOT / "runs"
SYS_TABLE_TEX = ROOT / "paper/if_v6/04_setup_v6.tex"
LOG_RUN = {"acorn_k": r"\acornK", "hemis_k": "HeMIS-K", "rfnet_k": "RFNet-K", "mmformer_k": "mmFormer-K",
           "unet_k": "U-Net-K", "dynunet_k": "DynUNet-K", "unet_k_full": "Full-set-only U-Net"}


def _log_params(p: Path) -> set:
    return set(re.findall(r"\bparams=(\d+(?:\.\d+)?)M\b", p.read_text(encoding="utf-8", errors="replace")))


def _half_up1(s: str) -> str:
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(s).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def request_params(runs: Path, out: Out):
    """v6.sys.dedicated.params: the 15 dedicated networks' logs (K_brats2024_gli_ded_<subset>/log.txt, line 'model ...
    params=<x>M') must all report one count; it is printed as logged, two decimals. When the manuscript's systems table
    is present, its rounding (one decimal, half up from the logged value) is checked to reproduce every count typed in
    that table for the other systems from their runs' logs."""
    if not runs.is_dir():
        out.warn.append(f"{runs}: not found; v6.sys.dedicated.params not written")
        return
    dd = sorted(runs.glob("K_brats2024_gli_ded_*"))
    vals = {d.name: _log_params(d / "log.txt") if (d / "log.txt").exists() else set() for d in dd}
    allv = set().union(*vals.values()) if vals else set()
    if len(dd) != 15 or any(len(v) != 1 for v in vals.values()) or len(allv) != 1:
        out.warn.append(f"{runs}: {len(dd)} dedicated runs, counts {sorted(allv)}; v6.sys.dedicated.params not written")
        return
    # the rounding of the table, checked on the systems whose counts the table types
    if SYS_TABLE_TEX.exists():
        tex = SYS_TABLE_TEX.read_text(encoding="utf-8")
        for run, label in LOG_RUN.items():
            lp = runs / f"K_brats2024_gli_{run}" / "log.txt"
            pv = _log_params(lp) if lp.exists() else set()
            m = re.search(rf"^\s*{re.escape(label)}(?:~\\cite\{{[^}}]*\}})?\s*&[^&]*&\s*([0-9.]+)\s*&", tex, re.M)
            if len(pv) != 1 or not m:
                out.warn.append(f"v6.sys.dedicated.params: rounding not checked on {run} (log {sorted(pv)}, table row "
                                f"{'found' if m else 'not found'})")
                continue
            _check(_half_up1(next(iter(pv))) == m.group(1),
                   f"systems table: {label} prints {m.group(1)}, its log {next(iter(pv))}M rounds to "
                   f"{_half_up1(next(iter(pv)))}")
    v = next(iter(allv))
    # the logged value (two decimals) is printed as logged; rounding 5.65 to one decimal would guess a digit
    out.put("sys", "v6.sys.dedicated.params", str(v),
            f"{runs.relative_to(ROOT) if runs.is_relative_to(ROOT) else runs}/K_brats2024_gli_ded_<15 subsets>/log.txt: "
            f"'params={v}M' in all 15; printed as logged, two decimals (the counts typed for the other systems, one "
            "decimal half up from their logs, are checked)")


def requests_lum2(L: dict, cells, disc, out: Out):
    """Further keys of the second cohort. Only counts and the CL4 ranking (as-acquired costs only); nothing that involves
    ACORN or ACORN-R with the first cohort's weights."""
    put = lambda k, v, s: out.put("lum", k, v, s)  # noqa: E731
    d = get(disc, ["discovery_E_RB2_cells"]) if isinstance(disc, dict) else MISSING
    if isinstance(d, dict) and isinstance(d.get("definition"), str):
        m = re.search(r"over the (\d+) BraTS discovery pairs \(validation (\d+) \+ calibration (\d+)\)", d["definition"])
        _check(bool(m) and int(m.group(1)) == int(m.group(2)) + int(m.group(3)),
               "cl4_discovery_cells.json definition: N BraTS discovery pairs = validation + calibration")
        _check(d.get("n_cells") == 504 and len(d.get("values") or {}) == 504, "cl4_discovery_cells.json: 504 settings")
        put("v6.cohort2.ndisc", num(int(m.group(1)), "int"),
            'readings/lumiere/cl4_discovery_cells.json discovery_E_RB2_cells.definition: the integer before "BraTS discovery '
            'pairs" (checked = validation + calibration)')
    else:
        out.warn.append("cl4_discovery_cells.json not found or without a definition: v6.cohort2.ndisc not written")
    n5 = get(L, ["L5", "CL5", "n_cells"])
    nk = sum(1 for r in (cells or []) if r.get("method") in SIX and r.get("family") == "KEY")
    _check(n5 == nk == 252, f"L.L5.CL5.n_cells {n5} = family KEY rows of the six systems in cells_S_coreg_against_F.csv {nk}")
    put("v6.cohort2.nkey", num(n5, "int"), "L.L5.CL5.n_cells (= family KEY rows of the six systems, cells_S_coreg_against_F.csv)")
    c4 = get(L, ["L5", "CL4"])
    put("v6.lum.CL4.spearman3", num(get(c4, ["spearman"]), "dec3"), "L.L5.CL4.spearman, three decimals")
    put("v6.lum.CL4.ratio3", num(get(c4, ["ratio_of_sums_lumiere_over_brats"]), "dec3"),
        "L.L5.CL4.ratio_of_sums_lumiere_over_brats, three decimals")
    # CL4 itself from the two tables: discovery E[R_B^2] (x) against the second cohort's as-acquired cost (y), six systems
    if isinstance(d, dict) and cells:
        xs, ys = [], []
        for r in cells:
            if r.get("method") in SIX:
                xs.append(d["values"][f"{r['method']}|{r['region']}|{r['subset']}|{r['direction']}"])
                ys.append(_f(r, "plf_naive"))
        _check(abs(_spearman(xs, ys) - c4["spearman"]) < 1e-9, "CL4 Spearman from the two tables")
        _check(abs(sum(ys) / sum(xs) - c4["ratio_of_sums_lumiere_over_brats"]) < 1e-9, "CL4 ratio from the two tables")


def requests_lum(L: dict, out: Out):
    """The two AUROC points of ACORN-K and the AUROC difference in the form without a plus sign."""
    put = lambda k, v, s: out.put("lum", k, v, s)  # noqa: E731
    ak = get(L, ["L6", "systems", "acorn_k"])
    for est, kk in (("naive", "acq"), ("W", "acorn")):
        put(f"v6.lum.CL7.auroc.{kk}.pt", num(get(ak, [est, "auroc"]), "dec3"),
            f"L.L6.systems.acorn_k.{est}.auroc (the point of lum.CL7.auroc.{'naive' if est == 'naive' else 'w'}.estci)")
    c7 = get(L, ["L6", "CL7"])
    if notread(c7):
        put("v6.lum.CL7.diff.rci", NOVAL, "L.L6.CL7.verdict = NOT READ: no value")
    elif is_cmp(c7) and all(finite(c7.get(x)) and c7.get(x) >= 0 for x in ("point", "lo95", "hi95")):
        put("v6.lum.CL7.diff.rci", f"{num(c7['point'], 'dec3')} (95{PCT} CI {rng(c7['lo95'], c7['hi95'], 'dec3')})",
            "L.L6.CL7.point, .lo95, .hi95 (three decimals; unsigned because point and both bounds are >= 0)")
    else:                                            # a negative value keeps its sign
        put("v6.lum.CL7.diff.rci", aucdiff_r(c7, ci=True), "L.L6.CL7.point, .lo95, .hi95 (signed: a value is negative)")


# ============================================================================================ synthetic study (model G)
def do_synth(path: Path, out: Out):
    txt = path.read_text(encoding="utf-8").splitlines()
    blocks, cur, a1 = [], None, False
    fl = r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
    for line in txt:
        m = re.match(r"^=== (S\d+)\b", line)
        if m:
            cur = {"name": m.group(1), "beta": {}}
            blocks.append(cur)
            a1 = False
            continue
        if cur is None:
            continue
        m = re.search(rf"kappa_top=({fl})", line)
        if m and "kappa" not in cur:
            cur["kappa"] = float(m.group(1))
        s = line.strip()
        if s.startswith("direction A=1"):
            a1 = True
            continue
        if s.startswith("direction A=2"):
            a1 = False
            continue
        if not a1:
            continue
        p = s.split()
        if p and p[0] in ("M_AA", "C_A") and len(p) >= 4:
            cur[p[0]] = (float(p[1]), float(p[3]))                    # closed, mc
        elif p and p[0] in ("beta_star", "beta_circ") and len(p) >= 2:
            cur[p[0]] = float(p[1])
        elif len(p) >= 5 and p[0] == "slope" and p[1] == "F|D":
            cur["slope"] = (float(p[2]), float(p[4]))
        m = re.match(rf"^(\d\.\d{{4}})\s+({fl})\s+({fl})\s+({fl})\s+({fl})\s+(True|False)", s)
        if m:
            cur["beta"].setdefault(m.group(1), float(m.group(3)))      # X_closed
        m = re.match(rf"^ratio (naive|meet)\s+closed ({fl}) exact ({fl}) mc ({fl})", s)
        if m:
            cur["ratio_" + m.group(1)] = (float(m.group(2)), float(m.group(4)))
    m = re.search(r"checks:\s*(\d+),\s*failed:\s*(\d+)", "\n".join(txt[-5:]))
    src = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    if m:
        out.put("synth", "synth.nchecks", m.group(1), f"{src}: last line 'checks: N, failed: M', N")
        out.put("synth", "synth.nfailed", m.group(2), f"{src}: last line 'checks: N, failed: M', M")
        # the supplement prints 'All <synth.nchecks> checks ... agree', which holds only with no failure
        _check(int(m.group(2)) == 0, f"{src}: {m.group(2)} failed checks, but the supplement says that all checks agree")
    else:
        out.warn.append(f"{src}: no line 'checks: N, failed: M'")
    t = Table(out, "synth", "tabS_synth", 9)
    for i, b in enumerate(blocks, 1):
        try:
            ca, maa = b["C_A"], b["M_AA"]
            bs = b["beta_star"]
            xs = b["beta"][f"{bs:.4f}"], b["beta"]["0.0000"], b["beta"]["1.0000"]
            row = [f"G{i}", num(b["kappa"], "dec3"),
                   f"{num(ca[0] / maa[0], 'dec3')} ({num(ca[1] / maa[1], 'dec3')})",
                   num(bs, "dec3"), num(b["beta_circ"], "dec3"),
                   f"{num(b['ratio_naive'][0], 'dec3')} ({num(b['ratio_naive'][1], 'dec3')})",
                   f"{num(b['ratio_meet'][0], 'dec3')} ({num(b['ratio_meet'][1], 'dec3')})",
                   "; ".join(num(x, "dec4") for x in xs),
                   f"{num(b['slope'][0], 'dec3')} ({num(b['slope'][1], 'dec3')})"]
        except (KeyError, ZeroDivisionError) as e:
            t.na_row(f"G{i}", 8, f"{src}: block {b['name']}", f"{type(e).__name__}: {e}")
            continue
        t.row(row, f"{src}: block {b['name']}, direction A=1")
    if len(blocks) != 8:
        out.warn.append(f"{src}: {len(blocks)} blocks (8 expected)")
    t.done()


# ============================================================================================ further facts (optional)
INFO_KEY = re.compile(r"info(?:\.[a-z0-9]+)+")


def do_info(path: Path, out: Out):
    """info.* keys: facts that are not in the analysis outputs. The file is a JSON object {"info.<...>": "<LaTeX>", ...};
    every entry is copied as it stands (it passes the static check with the other keys). Keys outside info.*,
    non-string or empty values are refused."""
    try:
        D = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SystemExit(f"--info {path}: not readable as JSON ({type(e).__name__}: {e})")
    if not isinstance(D, dict):
        raise SystemExit(f"--info {path}: a JSON object {{\"info.<...>\": \"<LaTeX>\"}} is expected")
    bad = [k for k, v in D.items() if not INFO_KEY.fullmatch(str(k)) or not isinstance(v, str) or not v.strip()]
    if bad:
        raise SystemExit(f"--info {path}: refused entries {bad} (key info.<lower-case dot-separated>, value a "
                         "non-empty LaTeX string)")
    out.inputs.append(("info (further facts)", path, "", "", True))
    src = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    for k, v in D.items():
        out.put("info", k, v.strip(), f'{src}: "{k}"')


# ============================================================================================ static LaTeX checks
def braces_ok(s: str) -> bool:
    d, i = 0, 0
    while i < len(s):
        c = s[i]
        if c == "\\":
            i += 2
            continue
        if c == "{":
            d += 1
        elif c == "}":
            d -= 1
            if d < 0:
                return False
        i += 1
    return d == 0


def dollars_ok(s: str) -> bool:
    return len(re.findall(r"(?<!\\)\$", s)) % 2 == 0


def row_span(row: str) -> int:
    """Columns spanned by a row: unescaped & at brace depth 0, plus n-1 for each \\multicolumn{n}."""
    body = row.rstrip()
    if body.endswith(r"\\"):
        body = body[:-2]
    d, amps, i = 0, 0, 0
    while i < len(body):
        c = body[i]
        if c == "\\":
            i += 2
            continue
        if c == "{":
            d += 1
        elif c == "}":
            d -= 1
        elif c == "&" and d == 0:
            amps += 1
        i += 1
    extra = sum(int(n) - 1 for n in re.findall(r"\\multicolumn\{(\d+)\}", body))
    return amps + 1 + extra


def static_check(out: Out):
    bad = []
    for k, (v, _) in out.keys.items():
        if not braces_ok(v) or not dollars_ok(v) or re.search(r"(?<!\\)%", v) or "&" in v.replace(r"\&", ""):
            bad.append(f"key {k}: {v!r}")
    for name, (ncol, rows, _) in out.tables.items():
        for r in rows:
            if r.strip() == RULE:
                continue
            if not braces_ok(r) or not dollars_ok(r) or re.search(r"(?<!\\)%", r):
                bad.append(f"{name}: unbalanced or bare % in {r!r}")
            if not r.rstrip().endswith(r"\\"):
                bad.append(f"{name}: row does not end with \\\\: {r!r}")
            if row_span(r) != ncol:
                bad.append(f"{name}: row spans {row_span(r)} of {ncol} columns: {r!r}")
    if bad:
        raise SystemExit("static LaTeX check failed:\n  " + "\n  ".join(bad))


# ============================================================================================ writing
# the files this generator writes (a body of an absent cohort is removed so that it cannot survive from an earlier run)
WRITE_TABLES = ["tab_summary_brats", "tab_summary_cohort2", "tab_persystem_brats", "tabS_brats_systems", "tabS_brats_sens",
                "tabS_brats_extra", "tabS_cohort2_systems", "tabS_cohort2_auroc", "tabS_cohort2_extra",
                "tabS_cohort2_extra_key", "tabS_synth"]
OWN = ["results_v6.tex", "KEYS_GENERATED.md"] + [f"{n}.tex" for n in WRITE_TABLES]
for _n in OWN:                                    # no forbidden word in the name of an output file
    assert not any(w in _n.lower() for w in FORBIDDEN_NAME), _n


def write_all(out: Out, od: Path, argv: list):
    od.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    head = [f"%% Generated {stamp} by paper/if_v6/gen/fill_results_v6.py; do not edit (rerun the generator).",
            "%% Inputs:"]
    for what, p, lab, role, real in out.inputs:
        head.append(f"%%   {what}: {p} (label {str(lab)!r}{', role ' + repr(role) if role else ''}; "
                    f"{'reporting run' if real else 'DRY RUN / NOT A RESULT'})")
    if out.dry_cohorts:
        head.append("%% DRY RUN: every value of " + ", ".join(sorted(out.dry_cohorts)) + " is marked [dry run]; "
                    "not a result.")
    L = head + ["%% \\res@<key>: the printed value of \\res{<key>}; \\met@<statement>: 1 supported, 0 not supported or "
                "not tested."]
    for k, (v, _) in out.keys.items():
        L.append(f"\\expandafter\\def\\csname res@{k}\\endcsname{{{v}}}")
    for s, (v, _) in out.met.items():
        L.append(f"\\expandafter\\def\\csname met@{s}\\endcsname{{{v}}}")
    written = ["results_v6.tex"]
    (od / "results_v6.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    for name, (ncol, rows, _) in out.tables.items():
        if name in out.internal:                    # internal summary table: built and checked, not written
            continue
        if name not in WRITE_TABLES or any(w in name.lower() for w in FORBIDDEN_NAME):
            raise SystemExit(f"internal error: table {name} is not in WRITE_TABLES or its name holds a forbidden word")
        body = [f"%% {name}.tex -- generated {stamp} by paper/if_v6/gen/fill_results_v6.py; {ncol} columns; rows only."]
        (od / f"{name}.tex").write_text("\n".join(body + rows) + "\n", encoding="utf-8")
        written.append(f"{name}.tex")
    # KEYS_GENERATED.md
    M = [f"# Keys written by fill_results_v6.py ({stamp})", "",
         "Command: `" + " ".join(argv) + "`", "", "## Inputs", "", "| input | file | label | status | sha256 |",
         "|---|---|---|---|---|"]
    for what, p, lab, role, real in out.inputs:
        M.append(f"| {what} | `{p}` | {str(lab).replace('|', '/')} | {'reporting run' if real else 'DRY RUN'} | "
                 f"{sha256(Path(p))[:16]}... |")
    M += ["", "J = the BraTS results JSON, L = the LUMIERE results JSON (paths from the top of the file).", "",
          "## Keys (\\res@<key>)", "", "| key | value source |", "|---|---|"]
    M += [f"| {k} | {s.replace('|', '/')} |" for k, (_, s) in out.keys.items()]
    M += ["", "## Statement switches (\\met@<statement>)", "", "| statement | source |", "|---|---|"]
    M += [f"| {k} | {s} |" for k, (_, s) in out.met.items()]
    M += ["", "## Generated table bodies", "", "| body | columns | rows | sources |", "|---|---|---|---|"]
    for name, (ncol, rows, srcs) in out.tables.items():
        if name in out.internal:
            continue
        M.append(f"| {name}.tex | {ncol} | {len(rows)} | {'; '.join(srcs).replace('|', '/')[:900]} |")
    M += ["", "Built and checked but not written (internal summary table): " + (", ".join(sorted(out.internal)) or "none")]
    M += ["", "## Values not available (printed as 'not available')", ""]
    M += [f"- {w}: `{p}`: {s.replace('|', '/')}" for w, p, s in out.unavailable] or ["- none"]
    M += ["", "## Warnings", ""] + ([f"- {w}" for w in out.warn] or ["- none"])
    (od / "KEYS_GENERATED.md").write_text("\n".join(M) + "\n", encoding="utf-8")
    written.append("KEYS_GENERATED.md")
    removed = []
    for n in OWN:                                   # a body of an absent cohort must not survive from an earlier run
        if n not in written and (od / n).exists():
            (od / n).unlink()
            removed.append(n)
    return written, removed


# ============================================================================================ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generate the result values and table bodies of the ACORN manuscript")
    ap.add_argument("--brats", type=Path, help="folder of the outputs of the BraTS analysis (confirm_rule_c.py)")
    ap.add_argument("--lumiere", type=Path, help="folder of the outputs of the LUMIERE analysis (confirm_rule_c_lumiere.py)")
    ap.add_argument("--synth", type=Path, default=SYNTH_DEFAULT, help="output of the model (G) study")
    ap.add_argument("--no-synth", action="store_true", help="do not write synth.* and tabS_synth")
    ap.add_argument("--info", type=Path, default=None,
                    help=f"JSON object of info.* values (default {INFO_DEFAULT.relative_to(ROOT)} when it exists)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--runs", type=Path, default=RUNS_DEFAULT,
                    help="folder of the training runs (parameter count of the dedicated networks, from their log.txt)")
    ap.add_argument("--allow-dry-run", action="store_true",
                    help="read a dry-run, discovery or synthetic input; every value is marked; --out outside the repo")
    a = ap.parse_args(argv)
    out = Out()
    hyp = dict(HYP_TEXT)
    J = cells_b = L = None
    if a.brats:
        J, cells_b = load_brats(a.brats, out, a.allow_dry_run)
    if a.lumiere:
        L, lfmt, cells_l = load_lumiere(a.lumiere, out, a.allow_dry_run)
    od = a.out.resolve()
    if out.dry_cohorts and (od == ROOT or ROOT in od.parents):
        raise SystemExit(f"refused: a dry-run input is marked but --out {od} lies inside the repository {ROOT}; "
                         "write dry-run values outside it")
    brats_beta = None
    if J is not None:
        do_brats(J, cells_b, out, hyp)
        brats_beta = beta_from_cells(cells_b, Out(), "brats", "cells_coreg_cube.csv")
        summary_brats(J, out)                       # Table 2, first cohort
        derive_brats(J, cells_b, out)               # keys v6.brats.*
        requests_brats(J, out)                      # further keys used in the text
        if cells_b is not None:
            requests_brats2(J, cells_b, out)        # further keys (cross-checked against the per-setting table)
    if L is not None:
        do_lumiere(L, lfmt, cells_l, out, hyp, brats_beta)
        if lfmt == "full":
            summary_cohort2(L, out)                 # Table 2, second cohort
            derive_lum(L, out)                      # keys v6.lum.*
            requests_lum(L, out)                    # further keys used in the text
            dp = a.lumiere / "cl4_discovery_cells.json"
            disc = json.loads(dp.read_text(encoding="utf-8")) if dp.exists() else None
            if disc is not None:
                out.inputs.append(("CL4 discovery cells", dp, "", "", True))
            requests_lum2(L, cells_l, disc, out)    # further keys (cross-checked against the per-setting tables)
    if a.runs is not None:
        request_params(a.runs, out)                 # v6.sys.dedicated.params from the run logs
    if not a.no_synth:
        if a.synth.exists():
            do_synth(a.synth, out)
        else:
            out.warn.append(f"{a.synth} not found: synth.* and tabS_synth not written")
    if a.info is not None:
        if not a.info.exists():
            raise SystemExit(f"--info {a.info}: not found")
        do_info(a.info, out)
    elif INFO_DEFAULT.exists():
        do_info(INFO_DEFAULT, out)
    elif INFO_V5.exists():
        do_info(INFO_V5, out)
    else:
        out.warn.append(f"{INFO_DEFAULT.relative_to(ROOT)} (or {INFO_V5.relative_to(ROOT)}) not found: no info.* key written")
    static_check(out)
    written, removed = write_all(out, od, [Path(sys.argv[0]).name] + (argv if argv is not None else sys.argv[1:]))
    print(f"[fill_results_v6] {len(out.keys)} keys, {len(out.met)} statement switches, {len(out.tables)} table bodies "
          f"-> {od}" + (f" (DRY RUN: {', '.join(sorted(out.dry_cohorts))})" if out.dry_cohorts else ""))
    if removed:
        print("  removed stale outputs of an earlier run: " + ", ".join(removed))
    for w in out.warn:
        print("  WARNING " + w)
    if out.unavailable:
        print(f"  {len(out.unavailable)} values not available (listed in KEYS_GENERATED.md)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
