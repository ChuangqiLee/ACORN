"""LUMIERE inference wrapper: per-examination readings of a K-family run on the LUMIERE cache.

    python infer_lumiere.py --run runs/K_brats2024_gli_acorn_k --protocol coreg --device cuda --amp fp16 \
        [--shard i/n] [--cases <case_id> ...] [--cache-root DIR] [--out-dir DIR]
    python infer_lumiere.py --run runs/K_brats2024_gli_acorn_k --merge --protocol coreg      # join the shards
    python infer_lumiere.py --run runs/K_... --parity --device cuda --amp fp16               # BraTS parity check

No existing file is changed: the wrapper builds the K-family dataset (``anvs.train.kfam_build_dataset`` ->
``KFamDataset``, dataset 'brats2024_gli', protocol 'coreg' = nothing re-sliced, the run's own data block) on the
LUMIERE cache root and calls the evaluator's own functions ``anvs.evaluate_kfam.subset_plan``, ``predict_subsets`` and
``item_rows`` (src/anvs/evaluate_kfam.py) exactly as ``evaluate_kfam.evaluate`` does, with three differences:
  1. the subsets are those of the sequences PRESENT at the date (``meta.json lumiere.real_available``; 15 when all
     four exist, 2^n - 1 otherwise), full available set first, then ``enumerate_subsets`` order;
  2. dates whose t1c is a placeholder (no t1c at the date, as_stored only) are loaded with ``withhold=['t1c']``; t1c is
     never in an evaluated subset (tests/test_infer.py: outputs of subsets without t1c do not depend on t1c's image);
  3. NO REFERENCE: the label in the cache is an all-zero placeholder, the distance metrics are not computed (a
     metrics 'pool' computes only ``pred_empty`` with the evaluator's definition ``not mask.any()``), and the
     reference columns (dice, hd95, assd, detected, fp_components, gt_empty, vol_gt_ml, abs_vol_err_ml, rve,
     ln_ratio_gt, vol_ssn_covered) are not written.
Readings written per row (one row per date x subset x region x output): ``vol_pred_ml`` (voxel count of sigmoid >
0.5 on the reference grid x voxel volume, mL), ``pred_empty``, ``vol_soft_ml``, ``ln_ratio_full``, ``gt20_full``,
``nest_violation_ml``, ``occ`` rows for ACORN-K, plus the K-family identification and condition columns and
LUMIERE columns (patient, date, week, suffix, order, first_date, protocol_lumiere, real_available, t1c_placeholder,
label_placeholder). Output: runs/<run>/eval_lumiere/<protocol>/lumiere_<protocol>[_shard<i>of<n>]_cases.csv and
``..._summary.json``. Outputs are written under eval_lumiere/, never under eval_kfam/ (the K analysis never sees them).

Parity check (--parity): the same wrapper on BraTS-GLI-00060-100 / -101 (validation role) exported to the LUMIERE
layout (tests/test_build_cache.py; cache equal to the BraTS K cache) must reproduce the stored K-family validation
readings of those cases (runs/<run>/eval_kfam/brats2024_gli_val_coreg_cases.csv, read through the guarded loader
analysis_k.load_eval_file) for every subset and region: for every fused row the same pred_empty and a vol_pred_ml
within less than half a voxel (0.0005 mL on the 1 mm grid, i.e. the same voxel count), the same keys on both sides
(exact float equality is not required: parsing the stored text file gives one-ulp differences). The float
differences are recorded. Agreement is expected only on the device and precision of the stored evaluation
(P100, fp16; jobs/eval_val_p100.sbatch); on another device the agreement is reported, not judged.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lumiere_guard  # noqa: E402

PROJ = HERE.parents[3]
if str(PROJ / "src") not in sys.path:
    sys.path.insert(0, str(PROJ / "src"))

import numpy as np  # noqa: E402

WORK = Path(os.environ.get("ACORN_WORK", "/tmp/acorn_work"))
CACHE_ROOT = WORK / "public_data/lumiere/cache_kfam"
PARITY_ROOT = WORK / "lumiere_build_tests/brats_export/cache"
PARITY_MAP = {"LUMIERE_Patient-B060_week-000": "BraTS-GLI-00060-100",
              "LUMIERE_Patient-B060_week-001": "BraTS-GLI-00060-101"}
DS = "brats2024_gli"
FAMILIES = ("t1n", "t1c", "t2w", "t2f")
REF_COLS = ("dice", "hd95", "assd", "detected", "fp_components", "gt_empty", "vol_gt_ml", "abs_vol_err_ml", "rve",
            "ln_ratio_gt", "vol_ssn_covered")
LUMIERE_COLS = ("lumiere_patient", "lumiere_date", "week", "suffix", "order", "first_date", "protocol_lumiere",
                "real_available", "t1c_placeholder", "label_placeholder", "cache_case_id")
RUNS11 = ("acorn_k", "acorn_k_s2", "rfnet_k", "rfnet_k_s2", "mmformer_k", "mmformer_k_s2", "hemis_k", "hemis_k_s2",
          "unet_k", "unet_k_s2", "dynunet_k")
# the dedicated networks (one per subset, ded_<subset with '-'>) and the full-set-only control, read under protocol
# coreg only
RUNS_L7 = ("unet_k_full",) + tuple("ded_" + "-".join(c) for k in (1, 2, 3, 4)
                                   for c in itertools.combinations(FAMILIES, k))


def date_stamp() -> str:
    return subprocess.run(["date"], capture_output=True, text=True).stdout.strip()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


class NoReferencePool:
    """Stands in for the evaluator's metrics pool: computes ONLY ``pred_empty`` (= ``not mask.any()``, the definition
    of ``evaluate_kfam._metrics``); nothing is compared with the (placeholder) label."""

    @staticmethod
    def map(fn, args, chunksize=1):  # noqa: ARG004 -- same signature as concurrent.futures
        return [{"pred_empty": float(not np.asarray(a[0], bool).any())} for a in args]


def case_metas(root: Path) -> Dict[str, Dict[str, Any]]:
    out = {}
    d = root / DS
    for c in sorted(p for p in d.iterdir() if p.is_dir() and not p.name.startswith("_")):
        mp = c / "meta.json"
        if mp.exists():
            m = json.loads(mp.read_text())
            if m.get("status") == "ok" and (m.get("lumiere") or {}).get("complete"):
                out[c.name] = m
    return out


def build_ds(cfg: Dict[str, Any], root: Path, ids: Sequence[str], withhold_t1c: bool):
    from anvs import train as T

    dcfg = dict(cfg.get("data") or {})
    dcfg["protocol"] = "coreg"
    dcfg["cache_root"] = str(root)
    dcfg.pop("tensor_crop", None)
    dcfg.pop("max_cases", None)
    dcfg.pop("allow_test", None)
    if withhold_t1c:
        dcfg["withhold"] = ["t1c"]
    return T.kfam_build_dataset(dcfg, list(ids), False)


def clean_rows(rows: List[Dict[str, Any]], m: Dict[str, Any], protocol: str) -> List[Dict[str, Any]]:
    L = m["lumiere"]
    ph = bool(L["t1c_placeholder"])
    out = []
    for r in rows:
        r = {k: v for k, v in r.items() if k not in REF_COLS}
        r["dataset"] = "lumiere"
        r["split"] = "lumiere"
        r["subject_key"] = f"lumiere:{r.get('group_id')}"
        if ph:
            r["input_layout"] = str(r.get("input_layout", "")).replace("t1c=withheld", "t1c=absent")
            r["cond_t1c_present"] = 0
            for k in ("thickness_mm", "orientation", "tilt_deg", "spacing_z", "registration"):
                r[f"cond_t1c_{k}"] = None
        r.update(lumiere_patient=L["patient"], lumiere_date=L["date"], week=L["week"], suffix=L["suffix"],
                 order=L["order"], first_date=L["first_date"], protocol_lumiere=protocol,
                 real_available="+".join(L["real_available"]), t1c_placeholder=int(ph), label_placeholder=1,
                 cache_case_id=m["case_id"])
        out.append(r)
    return out


def write_rows(path: Path, rows: List[Dict[str, Any]]) -> List[str]:
    from anvs import evaluate_kfam as E

    cols = [c for c in E.columns(FAMILIES, rows) if c not in REF_COLS] + list(LUMIERE_COLS)
    seen = set()
    cols = [c for c in cols if not (c in seen or seen.add(c))]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:  # formatting of evaluate_kfam.write_csv
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None or (isinstance(r.get(k), float) and not math.isfinite(r[k]))
                            else r.get(k)) for k in cols})
    os.replace(tmp, path)
    return cols


def run_inference(run_dir: Path, protocol: str, cache_root: Path, device: str, amp: str, ids: Optional[Sequence[str]],
                  shard: str, workers: int, ssn_k: int, out_dir: Optional[Path], tag_extra: str = "",
                  model=None, cfg=None) -> Dict[str, Any]:
    import torch

    from anvs import evaluate_kfam as E
    from anvs import train as T

    t0 = time.time()
    dev = torch.device(device)
    if model is None:
        model, cfg, _ = T.load_model_from_run(run_dir, "best", dev)
    if amp != "config":
        cfg = dict(cfg, train=dict(cfg.get("train") or {}, amp=amp != "off",
                                   amp_dtype=amp if amp in ("bf16", "fp16") else "bf16"))
    model.to(dev).eval()
    root = cache_root / protocol
    metas = case_metas(root)
    cids = sorted(metas) if not ids else [c for c in ids if c in metas]
    if ids and len(cids) != len(ids):
        raise FileNotFoundError(f"cases not in the cache: {sorted(set(ids) - set(cids))[:5]}")
    i, n = (int(v) for v in shard.split("/"))
    cids = cids[i::n]
    groups = {False: [c for c in cids if not metas[c]["lumiere"]["t1c_placeholder"]],
              True: [c for c in cids if metas[c]["lumiere"]["t1c_placeholder"]]}
    ident = {"run_id": run_dir.name, "exp_id": cfg.get("exp_id"), "model": (cfg.get("model") or {}).get("name"),
             "seed": (cfg.get("train") or {}).get("seed"), "split": "lumiere", "ckpt": "best", "dataset": "lumiere"}
    rows: List[Dict[str, Any]] = []
    per_date_s: List[float] = []
    for wh, gids in groups.items():
        if not gids:
            continue
        ds = build_ds(cfg, root, gids, wh)
        loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=int(workers),
                                             collate_fn=T.list_collate, worker_init_fn=T._worker_init)
        for batch in loader:
            t1 = time.time()
            s = batch[0]
            cid = s["case_id"]
            m = metas[cid]
            fams = E.sample_families(s)
            real = tuple(m["lumiere"]["real_available"])
            assert set(real) <= set(E.available(s)), (cid, real, E.available(s))
            plan = E.subset_plan(fams, real, "all")
            assert all("t1c" not in S for S in plan) or "t1c" in real
            recs = [(S, r) for S, r in E.predict_subsets(model, s, cfg, dev, plan, ssn_k=ssn_k) if r is not None]
            regions = E.region_names(cfg, model, recs[0][1]["prob"].shape[0])
            rr = E.item_rows(s, recs, regions, ident, pool=NoReferencePool())
            rows.extend(clean_rows(rr, m, protocol))
            per_date_s.append(time.time() - t1)
    od = out_dir or (run_dir / "eval_lumiere" / protocol)
    tag = f"lumiere_{protocol}{tag_extra}" + ("" if shard == "0/1" else f"_shard{i}of{n}")
    cols = write_rows(od / f"{tag}_cases.csv", rows)
    ck = run_dir / "ckpt_best.pt"
    summ = {"date_stamp": date_stamp(), "run_id": run_dir.name, "protocol": protocol, "shard": shard,
            "n_dates": len(cids), "n_dates_t1c_placeholder": len(groups[True]), "n_rows": len(rows),
            "columns": cols, "reference_columns_written": [c for c in REF_COLS if c in cols], "ssn_k": ssn_k,
            "device": str(dev), "amp": amp, "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
            "torch": torch.__version__, "wall_s": round(time.time() - t0, 1),
            "seconds_per_date": [round(v, 2) for v in per_date_s],
            "ckpt_best": {"path": str(ck), "sha256": sha256_file(ck) if ck.exists() else None,
                          "mtime": os.path.getmtime(ck) if ck.exists() else None},
            "cache_root": str(root),
            "code_sha256": {p.name: sha256_file(p) for p in (Path(__file__), PROJ / "src/anvs/evaluate_kfam.py",
                                                            PROJ / "src/anvs/data/public_multimodal/kfam_dataset.py",
                                                            PROJ / "src/anvs/data/public_multimodal/cache.py")},
            "guard": lumiere_guard.counts()}
    (od / f"{tag}_summary.json").write_text(json.dumps(summ, indent=1))
    print(f"[infer_lumiere] {run_dir.name} {protocol} {shard}: {len(cids)} dates, {len(rows)} rows, "
          f"{summ['wall_s']} s -> {od}", flush=True)
    return summ


def merge(run_dir: Path, protocol: str) -> Dict[str, Any]:
    od = run_dir / "eval_lumiere" / protocol
    parts = sorted(od.glob(f"lumiere_{protocol}_shard*of*_cases.csv"))
    if not parts:
        raise FileNotFoundError(f"no shards in {od}")
    ns = {int(p.name.split("of")[-1].split("_")[0]) for p in parts}
    if len(ns) != 1 or len(parts) != ns.pop():
        raise RuntimeError(f"incomplete shard set: {[p.name for p in parts]}")
    rows, hdr = [], None
    for p in parts:
        with open(p, newline="") as fh:
            r = csv.DictReader(fh)
            hdr = hdr or r.fieldnames
            if r.fieldnames != hdr:
                raise RuntimeError(f"{p}: columns differ")
            rows.extend(r)
    out = od / f"lumiere_{protocol}_cases.csv"
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=hdr)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, out)
    rec = {"date_stamp": date_stamp(), "parts": [p.name for p in parts], "n_rows": len(rows),
           "n_dates": len({r["cache_case_id"] for r in rows}), "sha256": sha256_file(out)}
    (od / f"lumiere_{protocol}_merge.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))
    return rec


def parity_subsets(cfg: Dict[str, Any]) -> List[tuple]:
    """The subsets whose readings the parity check compares: the 15 subsets of the four families; for a dedicated
    network (``data.input_families``) the subsets that contain its input, because the evaluator runs a dedicated
    network once on its own input and writes its rows for every S containing it (``evaluate_kfam.predict_subsets``),
    and the wrapper calls the same function. 15 for every run that is not a dedicated network."""
    from anvs import evaluate_kfam as E

    ded = E.input_families_of(cfg)
    return [S for S in E.enumerate_subsets(FAMILIES) if ded is None or set(ded) <= set(S)]


PARITY_TOL_ML = 0.0005   # half a voxel on the 1 mm grid of the BraTS parity cases
PARITY_VOXEL_ML = 0.001  # BraTS 1 mm grid: 0.001 mL per voxel
PARITY_CRITERION = ("for every compared row (fused rows, 2 cases x the 15 subsets (for a dedicated network the subsets "
                    "containing its input) x 3 regions) the same pred_empty value and |vol_pred_ml(wrapper) - "
                    "vol_pred_ml(stored)| < 0.0005 mL (half a voxel on the 1 mm grid of the BraTS parity cases, i.e. "
                    "the same number of voxels above threshold), with the same keys on both sides, none missing, none "
                    "extra, and the expected number of keys; the float difference is recorded (bit-identical count, "
                    "largest absolute difference in mL and voxels, median and largest relative difference)")


def parity_criterion(mine: Dict[tuple, tuple], stored: Dict[tuple, tuple], n_subsets: int) -> Dict[str, Any]:
    """Parity criterion: for every compared row (fused rows, 2 cases x n_subsets x 3 regions) the same pred_empty
    value and |vol_pred_ml(wrapper) - vol_pred_ml(stored)| < PARITY_TOL_ML (0.0005 mL, half a voxel on the 1 mm
    grid), the same keys on both sides (none missing, none extra) and the expected number of keys. A difference of half a voxel or
    more fails. The number of bit-identical volumes is recorded (``vol_pred_ml_equal``)."""
    keys = sorted(stored)
    both = [k for k in keys if k in mine]
    miss = [k for k in keys if k not in mine]
    extra = sorted(k for k in mine if k not in stored)
    eq_v = sum(1 for k in both if mine[k][0] == stored[k][0])
    eq_e = sum(1 for k in both if mine[k][1] == stored[k][1])
    within = sum(1 for k in both if abs(mine[k][0] - stored[k][0]) < PARITY_TOL_ML)
    ok = (len(keys) == 2 * n_subsets * 3 and not miss and not extra and eq_e == len(keys) and within == len(keys))
    return {"n_keys": len(keys), "n_keys_expected": 2 * n_subsets * 3, "n_missing": len(miss), "n_extra": len(extra),
            "vol_pred_ml_equal": eq_v, "vol_pred_ml_within_half_voxel": within, "pred_empty_equal": eq_e,
            "tolerance_ml": PARITY_TOL_ML, "pass": ok}


def parity(run_dir: Path, device: str, amp: str, workers: int, out_dir: Path, strict: bool) -> Dict[str, Any]:
    """BraTS parity check (see the module docstring). Returns the record; strict = the criterion of
    ``parity_criterion`` is required (exit 3 in ``main`` otherwise)."""
    import torch

    from anvs import train as T

    sys.path.insert(0, str(PROJ / "results/analysis/kfam"))
    import analysis_k as AK  # the guarded loader (test-role paths refused; manifest role checks)

    model, cfg, _ = T.load_model_from_run(run_dir, "best", torch.device(device))  # as run_inference would load it
    subs = parity_subsets(cfg)
    summ = run_inference(run_dir, "coreg", PARITY_ROOT, device, amp, list(PARITY_MAP), "0/1", workers, 0, out_dir,
                         tag_extra=f"_parity_{run_dir.name}", model=model, cfg=cfg)
    mine = {}
    with open(out_dir / f"lumiere_coreg_parity_{run_dir.name}_cases.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["output"] == "fused":
                mine[(PARITY_MAP[r["cache_case_id"]], r["input_mode"], r["region"])] = (float(r["vol_pred_ml"]),
                                                                                         float(r["pred_empty"]))
    f = run_dir / "eval_kfam" / "brats2024_gli_val_coreg_cases.csv"
    d = AK.load_eval_file(str(f))
    d = d[d["case_id"].isin(list(PARITY_MAP.values()))]
    stored = {(r.case_id, r.input_mode, r.region): (float(r.vol_pred_ml), float(r.pred_empty)) for r in d.itertuples()}
    keys = sorted(stored)
    pc = parity_criterion(mine, stored, len(subs))
    dv = [abs(mine[k][0] - stored[k][0]) for k in keys if k in mine]
    vox = PARITY_VOXEL_ML  # BraTS 1 mm grid: 0.001 mL per voxel
    rel = [abs(mine[k][0] - stored[k][0]) / max(stored[k][0], 1e-9) for k in keys if k in mine and stored[k][0] > 0]
    ok = pc["pass"]
    rec = {"date_stamp": date_stamp(), "run": run_dir.name, "device": summ["device"], "gpu": summ["gpu"],
           "amp": amp, "stored_file": str(f), "stored_file_sha256": sha256_file(f),
           **{k: v for k, v in pc.items() if k != "pass"},
           "subsets_compared": ["+".join(S) for S in subs],
           "max_abs_diff_ml": max(dv) if dv else None, "max_abs_diff_voxels": (max(dv) / vox) if dv else None,
           "median_rel_diff": float(np.median(rel)) if rel else None, "max_rel_diff": max(rel) if rel else None,
           "criterion": PARITY_CRITERION,
           "strict": strict, "pass": ok, "analysis_k_files": AK.STATE["files"],
           "analysis_k_warnings": AK.STATE["warnings"]}
    (out_dir / f"parity_{run_dir.name}.json").write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps({k: v for k, v in rec.items() if k != "analysis_k_files"}, indent=1, default=str), flush=True)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--protocol", default="coreg", choices=("coreg", "as_stored", "coreg_hdg"))
    ap.add_argument("--cache-root", default=str(CACHE_ROOT))
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--amp", default="fp16", choices=("config", "bf16", "fp16", "off"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--ssn-k", type=int, default=0)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--parity", action="store_true")
    ap.add_argument("--parity-out", default=str(HERE / "logs" / "parity"))
    ap.add_argument("--open-log", default=str(lumiere_guard.LOG))
    a = ap.parse_args(argv)
    lumiere_guard.LOG = a.open_log
    lumiere_guard.install(f"infer_lumiere.py {Path(a.run).name} {a.protocol}")
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "4")
    from anvs import train as T

    run = T.resolve_path(a.run)
    if a.merge:
        merge(run, a.protocol)
        return 0
    if a.parity:
        od = Path(a.parity_out)
        od.mkdir(parents=True, exist_ok=True)
        rec = parity(run, a.device, a.amp, a.workers, od, strict=True)
        return 0 if rec["pass"] else 3
    run_inference(run, a.protocol, Path(a.cache_root), a.device, a.amp, a.cases, a.shard, a.workers, a.ssn_k,
                  Path(a.out_dir) if a.out_dir else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
