"""Fixed in-training validation subsets, drawn ONCE per dataset with seed 20261108 from the v2 val split: BraTS 2024
GLI 30 cases from 30 distinct patients (one random time point per drawn patient); the other datasets the code supports
have their own sizes in N. Writes results/analysis/kfam/val_subsets_v2.json (case ids in val-split order);
make_k_configs.py copies them into every K config as train.val_case_ids.

    python3 results/analysis/kfam/jobs/make_val_subsets.py      (refuses to overwrite an existing file)

``--amendment4`` writes val_subsets_v3.json for another supported dataset (same procedure and seed, v3 split); the
BraTS 2024 GLI entry is copied unchanged from val_subsets_v2.json.

    python3 results/analysis/kfam/jobs/make_val_subsets.py --amendment4
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "results" / "analysis" / "kfam" / "val_subsets_v2.json"
SEED = 20261108
N = {"brats2024_gli": 30, "msd_task01": 24, "isles2022": None}  # None = every val case
A4 = "--amendment4" in sys.argv
#: split version per dataset; --amendment4 moves msd_task01 to v3 and keeps the other entries of val_subsets_v2.json
VERSION = {"brats2024_gli": "v2", "msd_task01": "v3" if A4 else "v2", "isles2022": "v2"}
V2_OUT = OUT
if A4:
    OUT = ROOT / "results" / "analysis" / "kfam" / "val_subsets_v3.json"

if OUT.exists() and "--force" not in sys.argv:
    sys.exit(f"{OUT} exists (drawn once); not overwritten")
res = {"seed": SEED, "rule": "n cases from n distinct groups of the v2 val split, "
                             "numpy default_rng([20261108, sum of the dataset-name bytes]); "
                             "groups drawn uniformly without replacement, then one case per drawn group",
       "datasets": {}}
if A4:
    V2 = json.loads(V2_OUT.read_text())
    assert V2["seed"] == SEED and V2["rule"] == res["rule"]
    res["amendment4"] = ("msd_task01 re-drawn from the v3 val role (duplicates dropped) "
                         "with the procedure and seed above; brats2024_gli and isles2022 copied unchanged from "
                         "results/analysis/kfam/val_subsets_v2.json")
    res["copied_from"] = {"path": "results/analysis/kfam/val_subsets_v2.json",
                          "sha256": hashlib.sha256(V2_OUT.read_bytes()).hexdigest()}
for ds, n in N.items():
    if A4 and VERSION[ds] == "v2":
        res["datasets"][ds] = V2["datasets"][ds]
        print(f"{ds}: copied unchanged from {V2_OUT.name}")
        continue
    mp = ROOT / "data" / "splits" / "public_multimodal" / f"{ds}_{VERSION[ds]}.json"
    man = json.loads(mp.read_text())
    val = list(man["splits"]["val"])
    grp = {c["case_id"]: c["group_id"] for c in man["cases"]}
    groups = sorted({grp[c] for c in val})
    rng = np.random.default_rng([SEED, sum(ds.encode())])
    if n is None or n >= len(val):
        sel = list(val)
    else:
        if n > len(groups):
            raise SystemExit(f"{ds}: {n} cases from distinct groups but only {len(groups)} groups")
        pick = [groups[i] for i in rng.choice(len(groups), size=n, replace=False)]
        sel = []
        for g in pick:
            members = sorted(c for c in val if grp[c] == g)
            sel.append(members[int(rng.integers(len(members)))])
        order = {c: i for i, c in enumerate(val)}
        sel = sorted(sel, key=order.get)
    assert len(set(grp[c] for c in sel)) == len(sel)
    res["datasets"][ds] = {"manifest": str(mp.relative_to(ROOT)), "manifest_sha256": hashlib.sha256(mp.read_bytes()).hexdigest(),
                           "n_val_cases": len(val), "n_val_groups": len(groups), "n": len(sel), "case_ids": sel,
                           "group_ids": [grp[c] for c in sel]}
    print(f"{ds}: {len(sel)} of {len(val)} val cases ({len(groups)} groups)")
OUT.write_text(json.dumps(res, indent=1))
print(f"wrote {OUT}")
