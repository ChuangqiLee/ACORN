"""Plan of the c1 (degraded-acquisition) evaluation of one K run (used by inner_eval_calib.sh).

    python c1_plan.py <exp>     prints 'SKIP <reason>' or one line per degradation level: '<level> <subset spec>'

Rules: primary seed 2026 only; dedicated networks whose inputs contain neither t1c nor t2f are skipped; per level only
the subsets containing a degraded family (the families re-sliced by that level in the per-case degradation list,
identical for every calib case; checked); subset spec = evaluate_kfam --subsets syntax ('+'-joined names, ','-separated).
"""
import itertools
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[4]
SP = ROOT / "data" / "splits" / "public_multimodal"
FAMS = {"brats2024_gli": ("t1n", "t1c", "t2w", "t2f"), "msd_task01": ("t1n", "t1c", "t2w", "t2f")}
PRIMARY_SEED = 2026


def dataset_of(exp):
    for d in ("brats2024_gli", "msd_task01", "isles2022"):
        if exp.startswith(f"K_{d}_"):
            return d
    raise ValueError(exp)


def config(exp):
    for p in (ROOT / "runs" / exp / "config.yaml", ROOT / "configs" / "exp" / f"{exp}.yaml"):
        if p.exists():
            return yaml.safe_load(p.read_text())
    raise FileNotFoundError(exp)


def levels(ds):
    rec = json.loads((SP / f"{ds}_c1_degradations_v2.json").read_text())
    lv = None
    for cid, c in rec["cases"]["calib"].items():
        x = [(k["level"], tuple(sorted(k["kwargs"]))) for k in sorted(c["conditions"], key=lambda k: k["k"])]
        assert lv is None or x == lv, cid
        lv = x
    assert len(lv) == 18 and len({l for l, _ in lv}) == 18
    return lv


def plan(exp):
    ds = dataset_of(exp)
    if ds not in FAMS:
        return "no c1 protocol for " + ds, []
    cfg = config(exp)
    seed = int((cfg.get("train") or {}).get("seed"))
    if seed != PRIMARY_SEED:
        return f"seed {seed} is not the primary seed {PRIMARY_SEED}", []
    inp = (cfg.get("data") or {}).get("input_families")
    if inp and not ({"t1c", "t2f"} & set(inp)):
        return f"dedicated inputs {'+'.join(inp)} contain neither t1c nor t2f", []
    fams = FAMS[ds]
    subs = [s for r in range(1, len(fams) + 1) for s in itertools.combinations(fams, r)]
    out = []
    for lvl, deg in levels(ds):
        sel = [s for s in subs if set(s) & set(deg)]
        out.append((lvl, ",".join("+".join(s) for s in sel), len(sel)))
    return None, out


if __name__ == "__main__":
    why, rows = plan(sys.argv[1])
    if why:
        print("SKIP " + why)
    for lvl, spec, n in rows:
        print(f"{lvl} {spec}")
