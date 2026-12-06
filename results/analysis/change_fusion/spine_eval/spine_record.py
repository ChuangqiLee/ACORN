#!/usr/bin/env python
"""Structure record of one test-role evaluation table (spine_eval/).

Called by inner_eval_spine.sh right after an evaluator call, in the same job. It tokenises the table the call wrote and
stores COUNTS of its rows and of its key columns (examination, subset, region, output, split, protocol, run), the number
of fields per line, the sha256 of the file and the sha256 of the sorted examination identifiers. It reads no column that
holds a volume, an overlap or an error, prints no identifier and no result value, and never opens the summary
JSON of the call (that file holds aggregates). The record shows that a table is complete without opening it before
the test-set analysis.

usage: python -I -B spine_record.py <cases.csv> <record.json> <exp_id> <protocol> <rc of the call> <wall seconds> <code sha256>
exit code: 0 the record was written (also when the table is missing; the record then says so); 1 an error.
"""
import csv
import hashlib
import json
import os
import socket
import sys
import time
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
KEYS = ("case_id", "subset_idx", "input_mode", "region", "output", "split", "protocol", "exp_id", "dataset", "condition")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv) -> int:
    if len(argv) != 8:
        print(__doc__)
        return 1
    table, out, exp, proto, rc, wall = Path(argv[1]), Path(argv[2]), argv[3], argv[4], argv[5], argv[6]
    rec = {"exp_id": exp, "protocol": proto, "evaluator_rc": rc, "wall_s": wall, "table": str(table), "code_sha256": argv[7],
           "slurm_restart_count": os.environ.get("SLURM_RESTART_COUNT"),
           "written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "host": socket.gethostname(),
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "table_exists": table.is_file()}
    if table.is_file():
        ck = table.parents[1] / "ckpt_best.pt"
        st = table.stat()
        rec.update({"size_bytes": st.st_size, "sha256": sha256(table), "mtime": st.st_mtime,
                    "newer_than_ckpt_best": bool(ck.is_file() and st.st_mtime > ck.stat().st_mtime),
                    "summary_exists": Path(str(table)[:-len("_cases.csv")] + "_summary.json").is_file()})
        with open(table, "rb") as f:
            f.seek(max(0, st.st_size - 1))
            rec["ends_with_newline"] = f.read(1) == b"\n"
        with open(table, newline="") as f:
            rd = csv.reader(f)
            header = next(rd)
            idx = {k: header.index(k) for k in KEYS if k in header}
            rec["n_columns"], rec["key_columns_missing"] = len(header), [k for k in KEYS if k not in header]
            cnt = {k: Counter() for k in idx}
            nfields, n_rows, per_case_subset = Counter(), 0, Counter()
            for row in rd:
                n_rows += 1
                nfields[len(row)] += 1
                if len(row) != len(header):
                    continue
                for k, i in idx.items():
                    cnt[k][row[i]] += 1
                if "case_id" in idx and "subset_idx" in idx:
                    per_case_subset[(row[idx["case_id"]], row[idx["subset_idx"]])] += 1
        cases = sorted(cnt["case_id"]) if "case_id" in cnt else []
        rows_per_case = Counter(cnt["case_id"].values()) if "case_id" in cnt else Counter()
        rec.update({
            "n_rows": n_rows, "fields_per_line": {str(k): v for k, v in sorted(nfields.items())},
            "n_cases": len(cases), "case_ids_sha256": hashlib.sha256("\n".join(cases).encode()).hexdigest(),
            "rows_per_case": {str(k): v for k, v in sorted(rows_per_case.items())},
            "n_subsets": len(cnt.get("subset_idx", ())), "subsets": sorted(cnt.get("input_mode", ())),
            "rows_per_subset": sorted(set(cnt.get("subset_idx", Counter()).values())),
            "n_case_subset_pairs": len(per_case_subset),
            "rows_per_case_subset_pair": {str(k): v for k, v in sorted(Counter(per_case_subset.values()).items())},
            "regions": sorted(cnt.get("region", ())), "outputs": sorted(cnt.get("output", ())),
            "splits": sorted(cnt.get("split", ())), "protocols": sorted(cnt.get("protocol", ())),
            "exp_ids": sorted(cnt.get("exp_id", ())), "datasets": sorted(cnt.get("dataset", ())),
            "conditions": sorted(cnt.get("condition", ()))})
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    tmp.write_text(json.dumps(rec, indent=1, sort_keys=True))
    os.replace(tmp, out)
    with open(out.parent / "attempts.tsv", "a") as f:      # one line per call, never overwritten
        f.write("\t".join(str(x) for x in (rec["written"], exp, proto, rec["slurm_job_id"], rec["slurm_restart_count"], rc,
                                            rec["table_exists"], rec.get("sha256"), argv[7])) + "\n")
    print("[spine-record] %s %s: table %s, rows %s, examinations %s, subsets %s, fields per line %s" % (
        exp, proto, "present" if rec["table_exists"] else "MISSING", rec.get("n_rows"), rec.get("n_cases"),
        rec.get("n_subsets"), rec.get("fields_per_line")))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except Exception as ex:  # the message of an error can quote a line of the table: print its type only
        print("[spine-record] stopped: %s" % type(ex).__name__)
        sys.exit(1)
