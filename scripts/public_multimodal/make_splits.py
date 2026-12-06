"""Fixed, seeded 70/10/20 train/val/test splits by group (patient/subject) for a public multi-source dataset.

    python -I scripts/public_multimodal/make_splits.py --dataset brats2024_gli --root EXTRACTED_DIR
        [--seed 20261108] [--out data/splits/public_multimodal] [--archive-log results/.../<ds>_extract.json]

Groups (``group_id``: the BraTS patient) are sorted, permuted with
``numpy.random.default_rng(seed)`` and cut at round(0.7 G) and round(0.7 G) + round(0.1 G); every case follows its
group. The manifest (``<out>/<dataset>_v1.json``) stores the case records (relative paths), the split lists, the seed,
a sha256 of the sorted group list and a note that the test split is for reporting only. Refuses to overwrite an existing manifest unless the new
split is identical (``--force`` to rewrite anyway).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))

import numpy as np  # noqa: E402

from anvs.data.public_multimodal.specs import discover_cases, get_spec  # noqa: E402

RATIOS = (0.7, 0.1, 0.2)


def assign(groups, seed: int):
    g = sorted(set(groups))
    perm = np.random.default_rng(seed).permutation(len(g))
    n_tr = int(round(RATIOS[0] * len(g)))
    n_va = int(round(RATIOS[1] * len(g)))
    order = [g[i] for i in perm]
    return {"train": sorted(order[:n_tr]), "val": sorted(order[n_tr:n_tr + n_va]), "test": sorted(order[n_tr + n_va:])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--seed", type=int, default=20261108)
    ap.add_argument("--out", default=str(_ROOT / "data/splits/public_multimodal"))
    ap.add_argument("--archive-log", action="append", default=[])
    ap.add_argument("--version", default="v1")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    spec = get_spec(a.dataset)
    cases = discover_cases(a.dataset, a.root)
    groups = [c["group_id"] for c in cases]
    gs = assign(groups, a.seed)
    g2s = {g: s for s, lst in gs.items() for g in lst}
    splits = {s: sorted(c["case_id"] for c in cases if g2s[c["group_id"]] == s) for s in gs}
    for c in cases:
        c["split"] = g2s[c["group_id"]]
    archives = []
    for p in a.archive_log:
        r = json.loads(Path(p).read_text())
        archives.append({k: r.get(k) for k in ("archive", "size_bytes", "sha256", "md5")})
    man = {
        "dataset": a.dataset, "version": a.version, "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "families": list(spec.families), "regions": {k: list(v) for k, v in spec.regions.items()},
        "class_names": {str(k): v for k, v in spec.class_names.items()}, "label_grid": spec.label_grid,
        "group_by": spec.group_by, "licence": spec.licence, "source": spec.source,
        "data_root": str(Path(a.root).resolve()), "archives": archives,
        "seed": a.seed, "ratios": dict(zip(("train", "val", "test"), RATIOS)),
        "method": "sorted unique group ids -> numpy.random.default_rng(seed).permutation -> cut at round(0.7G), "
                  "round(0.7G)+round(0.1G); cases follow their group",
        "group_list_sha256": hashlib.sha256("\n".join(sorted(set(groups))).encode()).hexdigest(),
        "counts": {s: {"cases": len(splits[s]), "groups": len(gs[s])} for s in gs},
        "reading_rule": "the test split is used for reporting only",
        "splits": splits, "group_splits": gs, "cases": cases,
    }
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{a.dataset}_{a.version}.json"
    if path.exists() and not a.force:
        old = json.loads(path.read_text())
        if old.get("splits") != splits:
            print(f"{path} exists with a different split; refusing (use --force)", file=sys.stderr)
            return 2
        print(f"{path} exists and is identical; not rewritten")
        return 0
    path.write_text(json.dumps(man, indent=1))
    print(json.dumps({"path": str(path), "counts": man["counts"], "group_list_sha256": man["group_list_sha256"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
