"""BraTS 2024 GLI c1 evaluation on ONE time point per patient = the first time point of each patient in the
calibration list. 'First' = first occurrence of the patient (group_id) in the case order of the c1 degradation list
data/splits/public_multimodal/brats2024_gli_c1_degradations_v2.json (calib role); checked to equal the lowest case id
of the patient in the split manifest brats2024_gli_v2.json. Calibration role only (no test list written).

    python -I make_c1_onetimepoint.py      -> results/analysis/kfam/c1_onetimepoint_brats_calib.json
"""
import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SP = ROOT / "data" / "splits" / "public_multimodal"
C1 = SP / "brats2024_gli_c1_degradations_v2.json"
MAN = SP / "brats2024_gli_v2.json"
OUT = ROOT / "results" / "analysis" / "kfam" / "c1_onetimepoint_brats_calib.json"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    man = json.loads(MAN.read_text())
    grp = {c["case_id"]: c["group_id"] for c in man["cases"] if c["split"] == "calib"}
    c1 = json.loads(C1.read_text())["cases"]["calib"]
    assert set(c1) == set(grp), "c1 calib list and manifest calib role differ"
    first = {}
    for cid in c1:                                   # list order
        first.setdefault(grp[cid], cid)
    lowest = {}
    for cid, g in grp.items():
        lowest[g] = min(lowest.get(g, cid), cid)
    assert first == lowest, "first-in-list differs from lowest case id"
    ids = sorted(first.values())
    body = "\n".join(ids)
    rec = {"rule": "BraTS 2024 GLI c1 on one time point per patient = the first "
                   "time point of each patient (group_id) in the calibration list (case order of the c1 list; "
                   "equals the lowest case id per patient in the manifest)",
           "dataset": "brats2024_gli", "role": "calib", "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
           "sources": {str(C1.relative_to(ROOT)): sha(C1), str(MAN.relative_to(ROOT)): sha(MAN)},
           "n_cases_role": len(grp), "n_patients": len(first), "n_cases": len(ids),
           "case_ids": ids, "case_ids_sha256": hashlib.sha256(body.encode()).hexdigest(),
           "case_ids_sha256_definition": "sha256 of the sorted case ids joined by newline, no trailing newline"}
    OUT.write_text(json.dumps(rec, indent=1) + "\n")
    print(OUT, len(ids), rec["case_ids_sha256"], "file sha256", sha(OUT))


if __name__ == "__main__":
    main()
