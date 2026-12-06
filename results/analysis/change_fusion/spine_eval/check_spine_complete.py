#!/usr/bin/env python3
"""Completeness of the test-role evaluations before the BraTS test-set analysis (spine_eval/; Python 3.6+).

Opens NO evaluation table and no summary JSON. It uses: the run list (spine_runs.yaml); names, sizes and modification
times of the expected tables and summaries and of each run's ckpt_best.pt (stat only); the structure records that the
jobs wrote (records/*.json: counts, names of subsets / regions / outputs, hashes); names of every other file of this
role under runs/; and, with --sacct-file, a saved job-accounting listing.
For each run and protocol it prints one line of structure and PASS or FAIL. Exit code 0: every listed call is complete
and consistent (with --tier 1: the six systems only).

A table without a summary counts as complete when its record says so and every structure test passes: the evaluator
writes the table whole, by one rename, and frozen/confirm_rule_c.py never opens a summary.

usage: python3 check_spine_complete.py [--root PROJECT] [--tier 1] [--expect-cases 291] [--sacct-file FILE]
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTOS = ("coreg", "unaligned")
DS, SPLIT = "brats2024_gli", "test"
FAMS = ("t1n", "t1c", "t2w", "t2f")
REGIONS = ["ET", "TC", "WT"]


def runs(path):
    out = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            name, tier = line.split(":")
            out.append((name.strip(), int(tier)))
    return out


def expected_subsets(run):
    """(number of subsets the table must hold, the dedicated network's own subset or None)."""
    if "_ded_" not in run:
        return 15, None
    own = run.split("_ded_")[1].split("-")
    if any(f not in FAMS for f in own) or len(set(own)) != len(own):
        return None, None
    return 2 ** (len(FAMS) - len(own)), "+".join(f for f in FAMS if f in own)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(HERE.parents[3]))
    ap.add_argument("--records", default=str(HERE / "records"))
    ap.add_argument("--tier", type=int, default=2, help="1 = the six systems only; 2 = all 27 runs")
    ap.add_argument("--expect-cases", type=int, default=291)
    ap.add_argument("--sacct-file", default=None, help="saved output of sacct -X -n -P -o JobID,JobName,State,ExitCode")
    a = ap.parse_args(argv)
    root, recdir, nc = Path(a.root), Path(a.records), a.expect_cases
    bad, lines, sha_cases, codes, no_summary = 0, [], {}, {}, []
    listed = runs(HERE / "spine_runs.yaml")
    for run, tier in listed:
        if tier > a.tier:
            continue
        ck = root / "runs" / run / "ckpt_best.pt"
        ns, own = expected_subsets(run)
        for p in PROTOS:
            tag = "%s_%s_%s" % (DS, SPLIT, p)
            tab = root / "runs" / run / "eval_kfam" / (tag + "_cases.csv")
            summ = root / "runs" / run / "eval_kfam" / (tag + "_summary.json")
            why = []
            if not tab.is_file():
                why.append("no table")
            rec = None
            rp = recdir / ("%s__%s.json" % (run, p))
            if rp.is_file():
                rec = json.loads(rp.read_text())
            else:
                why.append("no structure record")
            if tab.is_file() and rec:
                st = tab.stat()
                rc = str(rec.get("evaluator_rc"))
                if summ.is_file():
                    if rc not in ("0", "summary_present"):
                        why.append("evaluator rc %s" % rc)
                else:
                    if rc == "0" or rc == "summary_present":
                        why.append("the record names a summary that is not there")
                    else:
                        no_summary.append("%s/%s" % (run, p))       # judged by the structure tests below
                if st.st_size == 0:
                    why.append("empty table")
                if rec.get("size_bytes") != st.st_size:
                    why.append("size differs from the record")
                if not (ck.is_file() and st.st_mtime > ck.stat().st_mtime):
                    why.append("not newer than ckpt_best.pt")
                if rec.get("key_columns_missing"):
                    why.append("key columns missing %s" % rec.get("key_columns_missing"))
                if len(rec.get("fields_per_line") or {}) != 1 or str(rec.get("n_columns")) not in (rec.get("fields_per_line") or {}):
                    why.append("field count not constant")
                if not rec.get("ends_with_newline"):
                    why.append("no final line break")
                if rec.get("splits") != [SPLIT] or rec.get("protocols") != [p] or rec.get("exp_ids") != [run] \
                        or rec.get("datasets") != [DS]:
                    why.append("split / protocol / run / dataset columns")
                if rec.get("n_cases") != nc:
                    why.append("examinations %s, expected %d" % (rec.get("n_cases"), nc))
                outs = rec.get("outputs") or []
                if ns is None:
                    why.append("run name not understood")
                else:
                    if rec.get("n_subsets") != ns or len(rec.get("subsets") or []) != ns:
                        why.append("subsets %s (names %s), expected %d" % (rec.get("n_subsets"), len(rec.get("subsets") or []), ns))
                    if rec.get("n_case_subset_pairs") != nc * ns:
                        why.append("examination-subset pairs %s, expected %d" % (rec.get("n_case_subset_pairs"), nc * ns))
                    if own is not None and own not in (rec.get("subsets") or []):
                        why.append("the network's own subset %s has no rows" % own)
                    if rec.get("rows_per_case") != {str(ns * 3 * len(outs)): nc}:
                        why.append("rows per examination %s, expected %d each" % (rec.get("rows_per_case"), ns * 3 * len(outs)))
                    if rec.get("rows_per_case_subset_pair") != {str(3 * len(outs)): nc * ns}:
                        why.append("rows per examination and subset %s" % rec.get("rows_per_case_subset_pair"))
                if rec.get("regions") != REGIONS:
                    why.append("regions %s" % rec.get("regions"))
                if "fused" not in outs:
                    why.append("no fused rows")
                if rec.get("conditions") not in ([], [""]):
                    why.append("condition column not empty")
                sha_cases.setdefault(rec.get("case_ids_sha256"), []).append("%s/%s" % (run, p))
                codes.setdefault(rec.get("code_sha256"), []).append("%s/%s" % (run, p))
            bad += 1 if why else 0
            lines.append("%-4s %-40s %-9s rows %-8s examinations %-4s subsets %-3s regions %s outputs %s%s%s" % (
                "FAIL" if why else "PASS", run, p, (rec or {}).get("n_rows"), (rec or {}).get("n_cases"),
                (rec or {}).get("n_subsets"), len((rec or {}).get("regions") or []), ",".join((rec or {}).get("outputs") or []),
                "  (table complete, no summary)" if ("%s/%s" % (run, p)) in no_summary and not why else "",
                ("  <- " + "; ".join(why)) if why else ""))
    print("\n".join(lines))
    names = {r for r, _ in listed}
    expected = {"%s_%s_%s_%s" % (DS, SPLIT, p, k) for p in PROTOS for k in ("cases.csv", "summary.json")}
    stray = sorted(str(f.relative_to(root)) for f in (root / "runs").glob("*/eval_kfam/*")
                   if ("_%s_" % SPLIT) in f.name and (f.parents[1].name not in names or f.name not in expected))
    if stray:                                              # names only; nothing opened
        bad += 1
        print("FAIL files of this role that spine_runs.yaml does not list (names only):")
        for f in stray:
            print("   " + f)
    else:
        print("PASS no other file of this role lies under runs/*/eval_kfam (names only)")
    if len(sha_cases) > 1:
        bad += 1
        print("FAIL the tables do not all hold the same set of examinations: %d different sets" % len(sha_cases))
    elif sha_cases:
        print("PASS every table holds the same set of examinations (one sha256 of the sorted identifiers)")
    if len(codes) > 1 or None in codes or "" in codes:
        bad += 1
        print("FAIL the records do not all name one code fingerprint: %s" % sorted(str(k)[:12] for k in codes))
    elif codes:
        print("PASS one code fingerprint in every record: %s" % list(codes)[0])
    if a.sacct_file:
        notok = [l for l in Path(a.sacct_file).read_text().splitlines()
                 if "an-spine-" in l and not ("COMPLETED" in l and l.rstrip().endswith("0:0"))]
        print("job accounting: %d an-spine jobs not COMPLETED 0:0" % len(notok))
        for l in notok:
            print("  " + l)
    print("OVERALL %s (%d problem%s)" % ("PASS" if not bad else "FAIL", bad, "" if bad == 1 else "s"))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
