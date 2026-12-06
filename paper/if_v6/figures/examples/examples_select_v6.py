"""Choose the three pairs of the figure of visual examples, once, from reference volumes only.

    python -I -B examples_select_v6.py                        # choose; writes the private selection; prints counts only
    python -I -B examples_select_v6.py --half-case formula    # the same, resolving a half case by the written formula
    python -I -B examples_select_v6.py --show-summary         # re-print the id-free summary of the stored selection

Selection: the pool is the 168 pairs of consecutive examinations of the 102 test-role patients of BraTS 2024 GLI; a
pair is eligible when the reference ET volume is at least 1.0 mL at both visits (E1); the eligible pairs are sorted by
the reference change d = V2^(1/3) - V1^(1/3) (ties: identifier of the earlier examination) and the pairs at the
positions round(p (n - 1) / 10), p = 1, 5, 9 (10th, 50th and 90th percentile) are chosen. A chosen pair that cannot be
drawn for a technical reason that involves no model output is replaced by the next higher position.

Reads: the split manifest (test role), meta.json of the test-role examinations of the pool (reference ET volumes,
``targets_ml``), and, for the chosen pairs only, every cached file of the six examinations (to check that they can be
drawn: every file can be read, the grid is axial with square in-plane pixels of one size at both visits, the brain mask
and the reference whole tumour are not empty). Reads no model output. Writes, only into the private folder
(mode 700): select/selection.json (identifiers, positions, reference volumes and changes), select/exams.txt (the six
examinations, one per line, for the prediction job), select/commit_salt.hex and logs/SELECT_SUMMARY.txt (id-free). A
second run is refused: the choice is made once.

Positions: Python's round of p (n - 1) / 10, written as floor((p (n - 1) + 5) / 10). The two differ when
p (n - 1) / 10 lies exactly halfway between two integers and the lower one is even (for the median this can happen
whenever n is even). In that case the script stops BEFORE anything is written and prints, for each position, the two
values; it then runs only with an explicit choice: --half-case formula (the written formula) or --half-case python
(Python's round, half to even). Without a half case the option changes nothing.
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
import json  # noqa: E402
from typing import Any, Dict, List, Optional, Sequence  # noqa: E402

import numpy as np  # noqa: E402

import examples_common_v6 as C  # noqa: E402


def emit_summary(js: Dict[str, Any]) -> None:
    C.emit("pool: {p} pairs of {q} patients (consecutive examinations of the test role; {e} test-role examinations)",
           p=js["n_pairs"], q=js["n_patients"], e=js["n_exams_test"])
    C.emit("meta.json disagreeing with the manifest on the patient: {g}; on the role: {r} (informative)",
           g=js["n_meta_group_diff"], r=js["n_meta_role_diff"])
    C.emit("E1 (reference ET volume at least 1.0 mL at both visits): {n} pairs eligible, {f} not", n=js["n_eligible"],
           f=js["n_pairs"] - js["n_eligible"])
    C.emit("positions (0-based, sorted by the reference change d ascending): {a}, {b}, {c} of {n}",
           a=js["positions_by_rule"][0], b=js["positions_by_rule"][1], c=js["positions_by_rule"][2],
           n=js["n_eligible"])
    C.emit("half cases where the written formula and Python's round differ: {k}; choice applied: {r}",
           k=3 - sum(js["positions_agree"]), r=js["half_case"])
    C.emit("pairs replaced because they could not be drawn: {r}; positions used: {a}, {b}, {c}",
           r=js["n_replaced"], a=js["positions"][0], b=js["positions"][1], c=js["positions"][2])
    C.emit("sha256 of the private salt and the sorted chosen identifiers: {h}", h=js["sha256_salted_ids"])


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Choose the three pairs of the figure of visual examples, once.")
    C.add_root_args(ap)
    ap.add_argument("--show-summary", action="store_true", help="re-print the id-free summary of the stored choice")
    ap.add_argument("--half-case", choices=("stop", "formula", "python"), default="stop",
                    help="choice for a position that lies exactly halfway (default: stop)")
    a = ap.parse_args(argv)
    roots = C.roots_from(a)
    C.set_process_limits()
    if a.show_summary:
        C.check_private(roots, create=False)
        js = C.read_private_json(roots, roots.selection_json)
        C.register_forbidden(js["exams"])
        emit_summary(js["summary"])
        return 0
    # nothing is created before the refusal check of an existing selection
    if roots.private.exists():
        C.check_private(roots, create=False)
        if roots.selection_json.exists() or roots.exams_list.exists() or any(roots.select_dir.iterdir()):
            raise C.Refuse("a selection exists already; the choice is made once (use --show-summary)")

    # ---- the pool (168 pairs of 102 patients, as confirm_rule_c.py forms them)
    ids, group, pairs = C.test_pairs(roots)
    C.register_forbidden(ids)
    # ---- E1 on the reference only (meta.json targets_ml = the evaluator's vol_gt_ml)
    vol: Dict[str, float] = {}
    n_gdiff = n_rdiff = 0
    for e in sorted({x for p in pairs for x in p[:2]}):
        m = C.read_meta(roots, e)
        n_gdiff += int(m.get("group_id") is not None and str(m["group_id"]) != group[e])
        n_rdiff += int(m.get("split") is not None and m["split"] != "test")
        vol[e] = C.reference_volume(m, C.REGION)
    elig = [p for p in pairs if vol[p[0]] >= C.ET_MIN_ML and vol[p[1]] >= C.ET_MIN_ML]
    n = len(elig)
    if n < C.N_MIN:
        C.emit("E1 leaves {n} pairs, fewer than {m}", n=n, m=C.N_MIN)
        raise C.Stop("fewer than 30 eligible pairs (nothing written)")
    # ---- statistic, order (ties: identifier of the earlier examination), positions
    d = {(p[0], p[1]): float(np.cbrt(vol[p[1]]) - np.cbrt(vol[p[0]])) for p in elig}
    order = sorted(elig, key=lambda p: (d[(p[0], p[1])], p[0]))
    form, pyr, agree = C.positions(n)
    if not all(agree) and a.half_case == "stop":
        for k in range(3):
            C.emit("position {k} (p = {p}): written formula {f}; Python's round (half to even) {r}", k=k + 1,
                   p=C.P_NUMS[k], f=form[k], r=pyr[k])
        raise C.Stop("a half case where the two wordings of the position differ (run again with --half-case "
                     "formula or --half-case python); nothing written")
    pos = pyr if (a.half_case == "python") else form
    if len(set(pos)) != 3:
        raise C.Stop("the three positions are not distinct")
    # ---- can the chosen pairs be drawn (no model output involved)? A pair that cannot is replaced by the next higher
    # position: a file that cannot be read, or a grid the display cannot use (C.exam_drawable, C.pair_drawable)
    chosen: List[Dict[str, Any]] = []
    taken = set()
    n_replaced = 0
    for slot, p0 in zip(C.SLOTS, pos):
        q = p0
        while True:
            if q >= n:
                raise C.Stop("no pair that can be drawn at or above a chosen position")
            if q in taken:
                q += 1
                continue
            e1, e2, _ = order[q]
            if C.pair_drawable(roots, e1, e2):
                break
            n_replaced += 1
            C.emit("slot {s}: the pair at its position cannot be drawn (a file cannot be read, or a grid is not axial "
                   "with square pixels of one size at both visits); the next higher position is tried", s=slot)
            q += 1
        taken.add(q)
        e1, e2, _ = order[q]
        chosen.append({"slot": slot, "position": q, "position_by_rule": p0, "visit1": e1, "visit2": e2,
                       "ref_et_ml_visit1": vol[e1], "ref_et_ml_visit2": vol[e2], "d_cube": d[(e1, e2)]})
    exams = [x for c in chosen for x in (c["visit1"], c["visit2"])]
    if len(set(exams)) != 6:
        raise C.Stop("two chosen pairs share an examination (nothing written)")
    # ---- write (private) and print (id-free)
    C.check_private(roots, create=True)
    salt = os.urandom(C.SALT_BYTES)
    summary = {"n_exams_test": len(ids), "n_pairs": len(pairs), "n_patients": len({g for _, _, g in pairs}),
               "n_meta_group_diff": n_gdiff, "n_meta_role_diff": n_rdiff, "n_eligible": n,
               "positions": [c["position"] for c in chosen], "positions_by_rule": pos, "positions_formula": form,
               "positions_python_round": pyr, "positions_agree": agree, "half_case": a.half_case,
               "n_replaced": n_replaced, "sha256_salted_ids": C.salted_hash(exams, salt)}
    js = {"summary": summary, "pairs": chosen, "exams": exams, "note": "no model output was read by the selection"}
    C.write_private(roots, roots.salt_file, salt.hex() + "\n")
    C.write_private(roots, roots.exams_list, "".join(e + "\n" for e in exams))
    C.write_private(roots, roots.selection_json, json.dumps(js, indent=1))
    C.reset_log()
    C.emit("selection written to the private folder; pairs 1 to 3 = positions 10, 50, 90 %")
    emit_summary(summary)
    C.write_summary(roots, "SELECT")
    return 0


if __name__ == "__main__":
    sys.exit(C.run_main(main, sys.argv[1:]))
