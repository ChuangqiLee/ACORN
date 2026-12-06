"""Build ``results/summary.json`` (results summary for a dashboard) from every ``runs/*/eval/*_cases.csv``.

    python -m anvs.aggregate [--include-smoke] [--out results/summary.json] [--reset]

* Methods = experiment ids (``exp_id`` column of the case CSVs). Name and family come from ``state/experiments.json``
  (family ``baseline`` -> ``baseline``, ``novel`` -> ``ours``, ``ablation`` -> ``ablation``); ``--primary`` names the
  primary ``ours`` method. Unknown ids fall back to the run's ``config.yaml``.
* When several runs evaluated the same exp id on the same cohort/split, the most recent CSV wins.
* Datasets = ``<cohort>_<split>`` for the ``ref`` output and ``<cohort>_<split>_aux`` for the ``aux`` output
  (the second sequence on its own grid). Largest-connected-component post-processed rows (``ref_lcc`` / ``aux_lcc``)
  become the variants ``<cohort>_<split>_lcc`` / ``<cohort>_<split>_aux_lcc``, listed after their raw dataset.
  ``latent`` / ``occ`` rows are not leaderboard datasets; occupancy volumes (``vol_pred_ml`` of the occ row) go to
  ``per_case`` as ``volume_ml_occ`` on the ref dataset.
* Cells: mean, std, bootstrap 95 % CI of the mean (2000x, seed 2026), median/q1/q3, n.
* ``per_case``: dice, hd95, volume_ml (binary prediction) and ``ground_truth`` volume_ml rows.
* ``pvalues``: for every (dataset, metric) the best baseline (by mean, metric direction from ``anvs.metrics``) is
  compared with every other method on the common cases by a two-sided paired Wilcoxon signed-rank test (exact McNemar
  test for the binary ``detected``); p values are Holm-adjusted across the comparisons of that (dataset, metric).
  ``p`` is adjusted, ``p_raw`` unadjusted.
* CIs are patient-clustered bootstraps when the case CSV has repeated ``patient_id`` values (longitudinal cohorts).
* Case CSVs written by other tools (no ``output``/``exp_id`` columns, ``target`` T1|T2) are accepted: ``target`` T1 ->
  ``ref``, T2 -> ``aux``; exp id from the run's config/status.
* ``rve_ref`` / ``abs_err_ref_ml``: volume error against ``vol_ref_ml`` (reference volume); taken from the CSV or
  recomputed from ``vol_pred_ml`` and ``vol_ref_ml`` for CSVs without these columns. Only datasets with a reference
  volume get these cells.
* ``--reset`` writes an empty-but-valid summary.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .evaluate import bootstrap_ci, ref_volume_errors
from .metrics import HIGHER_IS_BETTER
from .runlog import atomic_write_json, now_iso

PROJECT_ROOT = Path(os.environ.get("AN_ROOT", Path(__file__).resolve().parents[2]))
LEADER_METRICS: List[Tuple[str, str, str, str]] = [  # id, name (second-language slot), name, unit
    ("dice", "Dice", "Dice", ""), ("hd95", "HD95", "HD95", "mm"), ("assd", "ASSD", "ASSD", "mm"),
    ("hd95_inplane", "In-plane HD95", "In-plane HD95", "mm"),
    ("bdice", "Boundary Dice (in-plane)", "Boundary Dice (in-plane)", ""),
    ("rve", "Relative volume error", "Relative volume error", ""),
    ("abs_vol_err_ml", "Absolute volume error", "Absolute volume error", "mL"),
    ("rve_ref", "Relative volume error vs reference volume", "Relative volume error vs reference volume", ""),
    ("abs_err_ref_ml", "Absolute volume error vs reference volume", "Absolute volume error vs reference volume", "mL"),
    ("detected", "Detection rate", "Detection rate", ""), ("fp_components", "FP components", "FP components", "")]
PER_CASE_METRICS = ("dice", "hd95")
# reference-volume metrics (vs vol_ref_ml) are errors, lower is better; not in anvs.metrics (not mask metrics).
HIB = dict(HIGHER_IS_BETTER, rve_ref=False, abs_err_ref_ml=False)
FAMILY_MAP = {"baseline": "baseline", "novel": "ours", "ours": "ours", "ablation": "ablation"}


def empty_summary() -> Dict[str, Any]:
    return {"updated": now_iso(), "datasets": [], "metrics": [], "methods": [], "cells": [], "per_case": [],
            "pvalues": []}


def _f(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def holm(pvals: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p values (same order as the input)."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[i]))
        adj[i] = run
    return adj


def paired_mcnemar(a: Dict[str, float], b: Dict[str, float]) -> Tuple[Optional[float], int]:
    """Exact (binomial) McNemar test on paired binary outcomes."""
    from scipy.stats import binomtest

    keys = [k for k in a if k in b and a[k] is not None and b[k] is not None]
    if len(keys) < 2:
        return None, len(keys)
    n01 = sum(1 for k in keys if a[k] < 0.5 <= b[k])
    n10 = sum(1 for k in keys if b[k] < 0.5 <= a[k])
    if n01 + n10 == 0:
        return 1.0, len(keys)
    return float(binomtest(n10, n01 + n10, 0.5).pvalue), len(keys)


def paired_wilcoxon(a: Dict[str, float], b: Dict[str, float]) -> Tuple[Optional[float], int]:
    from scipy.stats import wilcoxon

    keys = [k for k in a if k in b and a[k] is not None and b[k] is not None]
    if len(keys) < 2:
        return None, len(keys)
    x = np.array([a[k] for k in keys], float)
    y = np.array([b[k] for k in keys], float)
    if np.allclose(x - y, 0):
        return 1.0, len(keys)
    try:
        return float(wilcoxon(x, y, zero_method="wilcox", alternative="two-sided").pvalue), len(keys)
    except ValueError:
        return 1.0, len(keys)


def _load_experiments(root: Path) -> Dict[str, dict]:
    try:
        with open(root / "state" / "experiments.json", encoding="utf-8") as fh:
            d = json.load(fh)
        return {e["id"]: e for e in d.get("experiments", []) if isinstance(e, dict) and e.get("id")}
    except (OSError, ValueError, KeyError):
        return {}


def _run_cfg(run_dir: Path) -> dict:
    try:
        import yaml

        with open(run_dir / "config.yaml", encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    except Exception:
        return {}


#: case-CSV ``output`` -> (dataset-id suffix, is aux grid, is LCC post-processed)
DATASET_OUTPUTS: Dict[str, Tuple[str, bool, bool]] = {"ref": ("", False, False), "aux": ("_aux", True, False),
                                                      "ref_lcc": ("_lcc", False, True),
                                                      "aux_lcc": ("_aux_lcc", True, True)}


def _pretty(cohort: str, split: str, seq: str, aux: bool, lcc: bool = False) -> Tuple[str, str]:
    grid_en = f"{seq} grid" if seq else ("aux grid" if aux else "ref grid")
    if lcc:
        grid_en += ", LCC post-processing"
    name = f"{cohort} {split} ({grid_en})"
    return name, name


def collect(root: Path, include_smoke: bool = False) -> Dict[Tuple[str, str], Tuple[float, Path, List[dict]]]:
    """Latest case CSV per (exp_id, cohort_split) → (mtime, csv path, rows)."""
    best: Dict[Tuple[str, str], Tuple[float, Path, List[dict]]] = {}
    runs = root / "runs"
    if not runs.is_dir():
        return best
    for rd in sorted(runs.iterdir()):
        if not rd.is_dir() or rd.name.startswith(".") or (rd.name.endswith("_smoke") and not include_smoke):
            continue
        for cp in sorted((rd / "eval").glob("*_cases.csv")) if (rd / "eval").is_dir() else []:
            try:
                with open(cp, newline="", encoding="utf-8") as fh:
                    rows = list(csv.DictReader(fh))
            except OSError:
                continue
            if not rows:
                continue
            exp_id = rows[0].get("exp_id") or _run_cfg(rd).get("exp_id") or rd.name
            tag = cp.name[: -len("_cases.csv")]
            if "output" not in rows[0]:  # foreign layout (no output column)
                for r in rows:
                    t = str(r.get("target", "T1")).upper()
                    r["output"] = "aux" if t.startswith("T2") else "ref"
                    r.setdefault("seq", t)
            for r in rows:
                r["exp_id"] = r.get("exp_id") or exp_id
                if not r.get("cohort") or not r.get("split"):
                    try:
                        from .evaluate import parse_eval_target

                        r["cohort"], r["split"] = parse_eval_target(tag)
                    except ValueError:
                        r["cohort"], r["split"] = tag, ""
            mt = cp.stat().st_mtime
            k = (exp_id, tag)
            if k not in best or mt > best[k][0]:
                for r in rows:
                    r["_run_dir"] = str(rd)
                best[k] = (mt, cp, rows)
    return best


def build_summary(root: Path = PROJECT_ROOT, include_smoke: bool = False, primary: str = "T0_tandem_full"
                  ) -> Dict[str, Any]:
    exps = _load_experiments(root)
    found = collect(root, include_smoke)
    if not found:
        return empty_summary()
    # values[(dataset, method)][metric][case] = value
    values: Dict[Tuple[str, str], Dict[str, Dict[str, Optional[float]]]] = {}
    ds_info: Dict[str, Dict[str, Any]] = {}
    gt_vol: Dict[str, Dict[str, float]] = {}
    occ_vol: Dict[Tuple[str, str], Dict[str, float]] = {}
    methods: Dict[str, Dict[str, Any]] = {}
    for (exp_id, tag), (_, cp, rows) in found.items():
        e = exps.get(exp_id)
        if e is None:
            rc = _run_cfg(Path(rows[0]["_run_dir"]))
            e = {"name": rc.get("name") or exp_id, "family": rc.get("family", "ablation")}
        methods[exp_id] = {"id": exp_id, "name": e.get("name") or exp_id,
                           "family": FAMILY_MAP.get(str(e.get("family", "")).lower(), "ablation"),
                           "is_primary": exp_id == primary}
        for r in rows:
            out = r.get("output")
            if out == "occ":
                v = _f(r.get("vol_pred_ml"))
                if v is not None:
                    occ_vol.setdefault((tag, exp_id), {})[r["case_id"]] = v
                continue
            if out not in DATASET_OUTPUTS:
                continue
            suffix, is_aux, is_lcc = DATASET_OUTPUTS[out]
            ds = f"{tag}{suffix}"
            info = ds_info.setdefault(ds, {"cohort": r.get("cohort", ""), "split": r.get("split", ""),
                                           "aux": is_aux, "lcc": is_lcc, "output": out, "seqs": {},
                                           "cases": set()})
            info["seqs"][r.get("seq", "")] = info["seqs"].get(r.get("seq", ""), 0) + 1
            info["cases"].add(r["case_id"])
            d = values.setdefault((ds, exp_id), {})
            if r.get("patient_id"):
                d.setdefault("_pid", {})[r["case_id"]] = r["patient_id"]
            if _f(r.get("rve_ref")) is None and _f(r.get("abs_err_ref_ml")) is None:  # older / foreign CSVs
                r["rve_ref"], r["abs_err_ref_ml"] = ref_volume_errors(_f(r.get("vol_pred_ml")), _f(r.get("vol_ref_ml")))
            for m, *_ in LEADER_METRICS:
                d.setdefault(m, {})[r["case_id"]] = _f(r.get(m))
            d.setdefault("volume_ml", {})[r["case_id"]] = _f(r.get("vol_pred_ml"))
            g = _f(r.get("vol_gt_ml"))
            if g is not None:
                gt_vol.setdefault(ds, {}).setdefault(r["case_id"], g)
    order = sorted(ds_info, key=lambda d: (ds_info[d]["aux"], ds_info[d]["lcc"], d))
    datasets = []
    for ds in order:
        inf = ds_info[ds]
        seq = max(inf["seqs"], key=inf["seqs"].get) if inf["seqs"] else ""
        zh, en = _pretty(inf["cohort"], inf["split"], seq, inf["aux"], inf["lcc"])
        datasets.append({"id": ds, "name_zh": zh, "name_en": en, "n": len(inf["cases"]), "cohort": inf["cohort"],
                         "split": inf["split"], "output": inf["output"],
                         "postprocess": "largest_connected_component" if inf["lcc"] else "none"})
    metrics = [{"id": m, "name_zh": zh, "name_en": en, "higher_is_better": bool(HIB.get(m, True)),
                "unit": u} for m, zh, en, u in LEADER_METRICS]
    cells, per_case, pvalues = [], [], []
    for (ds, mid), d in sorted(values.items()):
        for m, *_ in LEADER_METRICS:
            items = [(cid, v) for cid, v in d.get(m, {}).items() if v is not None]
            arr = np.array([v for _, v in items], float)
            if arr.size == 0:
                continue
            pid = d.get("_pid", {})
            cl = [pid.get(cid, "") for cid, _ in items]
            use_cl = all(cl) and len(set(cl)) < len(cl)
            lo, hi = bootstrap_ci(arr, clusters=cl if use_cl else None)
            cells.append({"method": mid, "dataset": ds, "metric": m, "mean": float(arr.mean()),
                          "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0, "ci_low": lo, "ci_high": hi,
                          "median": float(np.median(arr)), "q1": float(np.percentile(arr, 25)),
                          "q3": float(np.percentile(arr, 75)), "n": int(arr.size)})
        for m in PER_CASE_METRICS + ("volume_ml",):
            for cid, v in sorted(d.get(m, {}).items()):
                if v is not None:
                    per_case.append({"method": mid, "dataset": ds, "case_id": cid, "metric": m, "value": v})
    for ds, g in gt_vol.items():
        for cid, v in sorted(g.items()):
            per_case.append({"method": "ground_truth", "dataset": ds, "case_id": cid, "metric": "volume_ml",
                             "value": v})
    for (tag, mid), g in occ_vol.items():
        for cid, v in sorted(g.items()):
            per_case.append({"method": mid, "dataset": tag, "case_id": cid, "metric": "volume_ml_occ", "value": v})
    cell_ix = {(c["method"], c["dataset"], c["metric"]): c for c in cells}
    for ds in order:
        for m, *_ in LEADER_METRICS:
            hib = bool(HIB.get(m, True))
            base = [mid for mid, mm in methods.items() if mm["family"] == "baseline" and (mid, ds, m) in cell_ix]
            if not base:
                continue
            bb = (max if hib else min)(base, key=lambda x: cell_ix[(x, ds, m)]["mean"])
            others = [mid for mid in methods if mid != bb and (mid, ds, m) in cell_ix]
            raw = []
            for mid in others:
                test = paired_mcnemar if m == "detected" else paired_wilcoxon
                p, n = test(values[(ds, mid)].get(m, {}), values[(ds, bb)].get(m, {}))
                raw.append((mid, p, n))
            valid = [(mid, p, n) for mid, p, n in raw if p is not None]
            adj = holm([p for _, p, _ in valid]) if valid else []
            for (mid, p, n), pa in zip(valid, adj):
                pvalues.append({"method_a": mid, "method_b": bb, "dataset": ds, "metric": m, "p": pa, "p_raw": p,
                                "n": n, "test": "mcnemar_exact" if m == "detected" else "wilcoxon_paired_two_sided",
                                "correction": "holm"})
    meth = sorted(methods.values(), key=lambda x: ({"ours": 0, "ablation": 1, "baseline": 2}[x["family"]],
                                                   not x["is_primary"], x["id"]))
    return {"updated": now_iso(), "datasets": datasets, "metrics": metrics, "methods": meth, "cells": cells,
            "per_case": per_case, "pvalues": pvalues}


def validate_summary(s: Dict[str, Any]) -> None:
    """Assert the summary schema (types and cross references)."""
    for k in ("updated", "datasets", "metrics", "methods", "cells", "per_case", "pvalues"):
        assert k in s, f"summary missing {k}"
    ds = {d["id"] for d in s["datasets"]}
    me = {m["id"] for m in s["methods"]}
    mt = {m["id"] for m in s["metrics"]}
    for d in s["datasets"]:
        assert {"id", "name_zh", "name_en", "n"} <= set(d)
    for m in s["methods"]:
        assert m["family"] in ("baseline", "ours", "ablation") and isinstance(m["is_primary"], bool)
    for c in s["cells"]:
        assert c["method"] in me and c["dataset"] in ds and c["metric"] in mt, c
        assert all(k in c for k in ("mean", "std", "ci_low", "ci_high", "n"))
    for r in s["per_case"]:
        assert (r["method"] in me or r["method"] == "ground_truth") and {"dataset", "case_id", "metric",
                                                                          "value"} <= set(r)
    for p in s["pvalues"]:
        assert p["method_a"] in me and p["method_b"] in me and 0.0 <= p["p"] <= 1.0
    json.dumps(s, allow_nan=False)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Aggregate run evaluations into results/summary.json")
    ap.add_argument("--root", default=str(PROJECT_ROOT))
    ap.add_argument("--out", default=None, help="default <root>/results/summary.json")
    ap.add_argument("--include-smoke", action="store_true", help="also use runs/*_smoke")
    ap.add_argument("--primary", default="T0_tandem_full")
    ap.add_argument("--reset", action="store_true", help="write an empty-but-valid summary")
    a = ap.parse_args(argv)
    root = Path(a.root)
    out = Path(a.out) if a.out else root / "results" / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    s = empty_summary() if a.reset else build_summary(root, a.include_smoke, a.primary)
    validate_summary(s)
    atomic_write_json(str(out), s, indent=None)
    print(f"[aggregate] wrote {out}: {len(s['datasets'])} datasets, {len(s['methods'])} methods, "
          f"{len(s['cells'])} cells, {len(s['per_case'])} per-case rows, {len(s['pvalues'])} p values", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
