"""LUMIERE inventory and pair list from FILE AND FOLDER NAMES ONLY.

No file is opened except the archive listing (ARCHIVE_LISTING.txt, the `unzip -l` listing of the imaging archive)
and the outputs written here. The unpacked image tree is walked with os.scandir (names only). The names of the
automated segmentation files are taken from the archive listing (they are not extracted and not opened).

Outputs
  inventory_by_name.csv                    one row per study date
  ../frozen/lumiere_pairs.json             pair list (set S, set N, pairs that include the first date, others)
  logs/inventory_counts.json               counts of dates, sequences and pairs

Run: python -I -B build_inventory.py
"""
import csv
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("ACORN_WORK", "/tmp/acorn_work")
DATA = os.path.join(WORK, "public_data/lumiere/Imaging")
LISTING = os.path.join(WORK, "public_data/lumiere_download/ARCHIVE_LISTING.txt")
FROZEN = os.path.normpath(os.path.join(HERE, "..", "frozen"))
OUT_CSV = os.path.join(HERE, "inventory_by_name.csv")
OUT_PAIRS = os.path.join(FROZEN, "lumiere_pairs.json")
OUT_COUNTS = os.path.join(HERE, "logs", "inventory_counts.json")

#: sequence mapping: contrast-enhanced T1 -> t1c, T1 -> t1n, T2 -> t2w, FLAIR -> t2f (K-family order t1n t1c t2w t2f)
FAMILIES = ("t1n", "t1c", "t2w", "t2f")
NATIVE = {"t1n": "T1.nii.gz", "t1c": "CT1.nii.gz", "t2w": "T2.nii.gz", "t2f": "FLAIR.nii.gz"}
COREG_DBT = {f: f"DeepBraTumIA-segmentation/atlas/skull_strip/{s}_skull_strip.nii.gz"
             for f, s in (("t1n", "t1"), ("t1c", "ct1"), ("t2w", "t2"), ("t2f", "flair"))}
COREG_HDG = {f: f"HD-GLIO-AUTO-segmentation/registered/{s}_r2s_bet_reg.nii.gz"
             for f, s in (("t1n", "T1"), ("t1c", "CT1"), ("t2w", "T2"), ("t2f", "FLAIR"))}
SEG_DBT = "DeepBraTumIA-segmentation/atlas/segmentation/seg_mask.nii.gz"
SEG_HDG = "HD-GLIO-AUTO-segmentation/registered/segmentation.nii.gz"
PAT = re.compile(r"^Patient-(\d{3})$")
WEEK = re.compile(r"^week-(\d{3})(?:-(\d))?$")


def date():
    return subprocess.run(["date"], capture_output=True, text=True).stdout.strip()


def listing_names():
    names = set()
    with open(LISTING) as fh:
        for line in fh:
            p = line.split(None, 3)
            if len(p) == 4 and p[3].startswith("Imaging/"):
                names.add(p[3].rstrip("\n"))
    return names


def main():
    stamp = date()
    names = listing_names()
    rows = []
    for pd_ in sorted(os.scandir(DATA), key=lambda e: e.name):
        m = PAT.match(pd_.name)
        if not (pd_.is_dir() and m):
            raise SystemExit(f"unexpected entry {pd_.name}")
        dates = []
        for wd in os.scandir(pd_.path):
            w = WEEK.match(wd.name)
            if not (wd.is_dir() and w):
                raise SystemExit(f"unexpected entry {pd_.name}/{wd.name}")
            # order: week index, then the dataset's suffix (no suffix = 0)
            dates.append((int(w.group(1)), int(w.group(2) or 0), wd.name, wd.path))
        dates.sort()
        if len({(a, b) for a, b, _, _ in dates}) != len(dates):
            raise SystemExit(f"{pd_.name}: two folders share week and suffix")
        for k, (wk, sfx, nm, path) in enumerate(dates):
            rel = f"Imaging/{pd_.name}/{nm}/"
            on_disk = {e.name for e in os.scandir(path)}
            r = {"patient": pd_.name, "date": nm, "week": wk, "suffix": sfx, "order": k, "n_dates_patient": len(dates),
                 "first_date": int(k == 0)}
            for f in FAMILIES:
                r[f"native_{f}"] = int(NATIVE[f] in on_disk)
                assert (rel + NATIVE[f] in names) == bool(r[f"native_{f}"]), (rel, f)
            for f in FAMILIES:
                p = os.path.join(path, COREG_DBT[f])
                r[f"coreg_dbt_{f}"] = int(os.path.exists(p))
                assert (rel + COREG_DBT[f] in names) == bool(r[f"coreg_dbt_{f}"]), (rel, f)
            for f in FAMILIES:
                p = os.path.join(path, COREG_HDG[f])
                r[f"coreg_hdg_{f}"] = int(os.path.exists(p))
                assert (rel + COREG_HDG[f] in names) == bool(r[f"coreg_hdg_{f}"]), (rel, f)
            r["n_native"] = sum(r[f"native_{f}"] for f in FAMILIES)
            r["native_set"] = "+".join(f for f in FAMILIES if r[f"native_{f}"])
            r["coreg_dbt_all4"] = int(all(r[f"coreg_dbt_{f}"] for f in FAMILIES))
            r["coreg_hdg_all4"] = int(all(r[f"coreg_hdg_{f}"] for f in FAMILIES))
            # names only, from the archive listing (not extracted, not opened)
            r["seg_dbt_listed"] = int(rel + SEG_DBT in names)
            r["seg_hdg_listed"] = int(rel + SEG_HDG in names)
            rows.append(r)
    cols = list(rows[0])
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    # ---------------------------------------------------------------- pairs
    by_pat = defaultdict(list)
    for r in rows:
        by_pat[r["patient"]].append(r)
    S, N, FIRST, NEITHER = [], [], [], []

    def visit(r):
        return {"date": r["date"], "week": r["week"], "suffix": r["suffix"], "order": r["order"],
                "sequences": [f for f in FAMILIES if r[f"native_{f}"]],
                "coreg_dbt_all4": bool(r["coreg_dbt_all4"]), "coreg_hdg_all4": bool(r["coreg_hdg_all4"])}

    for p, rs in sorted(by_pat.items()):
        for a, b in zip(rs[:-1], rs[1:]):
            full_a, full_b = a["n_native"] == 4, b["n_native"] == 4
            e = {"patient": p, "date_1": a["date"], "date_2": b["date"], "visit_1": visit(a), "visit_2": visit(b)}
            if full_a and full_b:
                e["kind"] = "both_full"
            elif full_a != full_b:
                e["kind"] = "one_incomplete"
                inc = b if full_a else a
                e["incomplete_visit"] = 2 if full_a else 1
                e["missing_at_incomplete"] = [f for f in FAMILIES if not inc[f"native_{f}"]]
            else:
                e["kind"] = "both_incomplete"
            e["coreg_dbt_both"] = bool(a["coreg_dbt_all4"] and b["coreg_dbt_all4"])
            e["coreg_hdg_both"] = bool(a["coreg_hdg_all4"] and b["coreg_hdg_all4"])
            if a["first_date"]:
                FIRST.append(e)
            elif e["kind"] == "both_full":
                S.append(e)
            elif e["kind"] == "one_incomplete":
                N.append(e)
            else:
                NEITHER.append(e)
    pats_S = sorted({e["patient"] for e in S})
    counts = {
        "date_stamp": stamp,
        "patients": len(by_pat), "dates": len(rows),
        "dates_per_patient": dict(sorted(Counter(len(v) for v in by_pat.values()).items())),
        "dates_by_n_native_sequences": dict(sorted(Counter(r["n_native"] for r in rows).items())),
        "dates_by_native_set": dict(Counter(r["native_set"] for r in rows).most_common()),
        "native_files": {f: sum(r[f"native_{f}"] for r in rows) for f in FAMILIES},
        "dates_coreg_dbt_all4": sum(r["coreg_dbt_all4"] for r in rows),
        "dates_coreg_hdg_all4": sum(r["coreg_hdg_all4"] for r in rows),
        "dates_coreg_dbt_partial": sum(1 for r in rows if 0 < sum(r[f"coreg_dbt_{f}"] for f in FAMILIES) < 4),
        "dates_seg_dbt_listed": sum(r["seg_dbt_listed"] for r in rows),
        "dates_seg_hdg_listed": sum(r["seg_hdg_listed"] for r in rows),
        "dates_all4_native_without_coreg_dbt": sum(1 for r in rows if r["n_native"] == 4 and not r["coreg_dbt_all4"]),
        "dates_coreg_dbt_without_all4_native": sum(1 for r in rows if r["n_native"] < 4 and r["coreg_dbt_all4"]),
        "first_date_week": dict(sorted(Counter(r["week"] for r in rows if r["first_date"]).items())),
        "first_date_n_native": dict(sorted(Counter(r["n_native"] for r in rows if r["first_date"]).items())),
        "suffix_counts": dict(sorted(Counter(r["suffix"] for r in rows).items())),
        "consecutive_pairs": len(S) + len(N) + len(FIRST) + len(NEITHER),
        "set_S_pairs": len(S), "set_S_patients": len(pats_S),
        "set_S_pairs_coreg_dbt_both": sum(e["coreg_dbt_both"] for e in S),
        "set_N_pairs": len(N), "set_N_patients": len({e["patient"] for e in N}),
        "set_N_incomplete_first_or_second": dict(Counter(e["incomplete_visit"] for e in N)),
        "set_N_missing_sets": dict(Counter("+".join(e["missing_at_incomplete"]) for e in N).most_common()),
        "first_date_pairs": len(FIRST), "first_date_pairs_by_kind": dict(Counter(e["kind"] for e in FIRST)),
        "other_pairs_both_incomplete": len(NEITHER),
    }
    rec = {
        "what": "LUMIERE pair list built from file and folder names and week indices alone. No image, "
                "segmentation, table or model output was opened to build it.",
        "built": stamp, "builder": os.path.abspath(__file__),
        "rule": {"visit": "study date of a patient; ordered by week index, then by the dataset's folder suffix "
                          "(week-WWW = suffix 0, week-WWW-K = suffix K)",
                 "pairs": "consecutive dates of a patient",
                 "first_date": "the first date of each patient (pre-operative) is not paired; pairs that include it "
                               "are listed in 'first_date_pairs' (reported separately, no verdict)",
                 "set_S": "consecutive pairs (not including the first date) with all four sequences at both dates",
                 "set_N": "consecutive pairs (not including the first date) in which exactly one date lacks at least "
                          "one sequence and the other has all four",
                 "sequence_mapping": {"CT1": "t1c", "T1": "t1n", "T2": "t2w", "FLAIR": "t2f"},
                 "sequence_presence": "native file <date>/{T1,CT1,T2,FLAIR}.nii.gz exists"},
        "counts": counts,
        "set_S": S, "set_N": N, "first_date_pairs": FIRST, "other_pairs_both_incomplete": NEITHER,
    }
    with open(OUT_PAIRS, "w") as fh:
        json.dump(rec, fh, indent=1)
    with open(OUT_COUNTS, "w") as fh:
        json.dump(counts, fh, indent=1)
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    sys.exit(main())
