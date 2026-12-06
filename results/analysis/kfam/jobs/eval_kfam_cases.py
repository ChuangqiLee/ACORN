"""anvs.evaluate_kfam restricted to a given case list (BraTS c1 on one time point per patient), without changing the
engine: the K dataset already accepts ``data.case_ids``; this wrapper injects it into the dcfg that
``evaluate_kfam.evaluate`` passes to ``train.kfam_build_dataset`` and records the list (path, sha256, n) in the summary.

    python -u eval_kfam_cases.py --case-list <json with case_ids> -- <evaluate_kfam arguments>
"""
import json
import hashlib
import sys
from pathlib import Path


def main():
    argv = sys.argv[1:]
    assert argv[0] == "--case-list" and argv[2] == "--", "usage: --case-list FILE -- <evaluate_kfam args>"
    lp = Path(argv[1]).resolve()
    rest = argv[3:]
    rec = json.loads(lp.read_text())
    ids = list(rec["case_ids"])
    assert "--max-cases" not in rest
    from anvs import evaluate_kfam as EK
    from anvs import train as T
    orig = T.kfam_build_dataset

    def build(dcfg, split, train, log=None):
        assert split == rec.get("role", split), (split, rec.get("role"))
        ds = orig(dict(dcfg, case_ids=ids), split, train, log)
        got = set(getattr(ds, "case_ids", ids))
        assert got == set(ids), f"case list not applied: {len(got)} vs {len(ids)}"
        return ds

    T.kfam_build_dataset = build
    out = {}
    orig_eval = EK.evaluate

    def ev(*a, **k):
        s = orig_eval(*a, **k)
        out["s"] = s
        return s

    EK.evaluate = ev
    rc = EK.main(rest)
    s = out.get("s")
    if s is not None:   # locate the summary the evaluator wrote and add the case-list record
        a = dict(zip(rest[::1], rest[1::1]))
        od = Path(a.get("--out-dir") or (Path(T.resolve_path(a["--run"])) / "eval_kfam"))
        tag = f"{s['dataset']}_{s['split']}_{s['protocol']}" + (f"_c{s['condition']}" if s.get("condition") is not None else "")
        p = od / f"{tag}_summary.json"
        d = json.loads(p.read_text())
        d["case_list"] = {"path": str(lp), "file_sha256": hashlib.sha256(lp.read_bytes()).hexdigest(),
                          "case_ids_sha256": rec.get("case_ids_sha256"), "n_cases": len(ids), "rule": rec.get("rule")}
        from anvs.runlog import atomic_write_json
        atomic_write_json(str(p), d)
    return rc


if __name__ == "__main__":
    sys.exit(main())
