"""Tests of infer_lumiere.py on CPU (container: bash results/analysis/kfam/jobs/ctr.sh 'python <this file> [runs]').

Needs tests/test_build_cache.py to have written the BraTS-export cache and the synthetic cache. No LUMIERE file.

I1  sample equivalence: the samples the wrapper builds from the BraTS-export LUMIERE-layout cache equal, tensor for
    tensor, the samples the K-family evaluator builds from the BraTS K cache (KFamDataset 'val', same case): every
    source image, affine, voxel map, the resampled stack (tensor models) and the reference grid (labels differ by
    design: placeholder). Runs: one native-grid (acorn_k) and one common-grid (unet_k) configuration.
I2  wrapper = evaluator on the same device: per subset and region, vol_pred_ml and pred_empty of the wrapper on the
    LUMIERE-layout cache equal those of evaluate_kfam.predict_subsets + item_rows on the BraTS K cache (all 15 subsets,
    fused rows, occ rows for ACORN-K), exact equality.
I3  stored readings: the same CPU readings against the stored K-family validation readings (P100 fp16) of the case,
    read through analysis_k.load_eval_file: agreement reported (exact equality is required only on the stored
    device / precision, by the parity check of jobs/parity_lumiere.sbatch).
I4  placeholder t1c: for every subset without t1c, the probability maps with the real t1c image and with t1c zeroed
    and withheld are identical (native-grid and common-grid model): a placeholder t1c is never read.
I5  end to end on the synthetic as_stored cache (off-grid families with header-geometry maps, a date without t1c):
    the wrapper runs, writes 15 subsets at the four-sequence date and 7 at the three-sequence date, no subset with
    t1c at the placeholder date, no reference column, LUMIERE columns present.
Writes logs/test_infer.json.
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import lumiere_guard  # noqa: E402

lumiere_guard.LOG = str(HERE / "logs" / "opened_files_tests.txt")
lumiere_guard.install("tests/test_infer.py")
import infer_lumiere as IL  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from anvs import evaluate_kfam as E  # noqa: E402
from anvs import train as T  # noqa: E402

sys.path.insert(0, str(IL.PROJ / "results/analysis/kfam"))
import analysis_k as AK  # noqa: E402

TMP = IL.WORK / "lumiere_build_tests"
RESULTS = {}
CASE_L, CASE_B = "LUMIERE_Patient-B060_week-000", "BraTS-GLI-00060-100"


def check(name, cond, detail=""):
    RESULTS[name] = {"pass": bool(cond), "detail": detail}
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)
    return bool(cond)


def stock_sample(cfg, cid):
    dcfg = dict(cfg["data"])
    dcfg["protocol"] = "coreg"
    dcfg.pop("tensor_crop", None)
    ds = T.kfam_build_dataset(dcfg, "val", False)
    return ds[ds.index_of(cid)]


def eq_tensor(a, b):
    if a is None or b is None:
        return a is None and b is None
    a, b = torch.as_tensor(a), torch.as_tensor(b)
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b)


def test_run(exp, n_subsets):
    dev = torch.device("cpu")
    run = IL.PROJ / "runs" / exp
    model, cfg, _ = T.load_model_from_run(run, "best", dev)
    cfg = dict(cfg, train=dict(cfg.get("train") or {}, amp=False))
    ok = True
    # ---- I1
    a = stock_sample(cfg, CASE_B)
    ds = IL.build_ds(cfg, IL.PARITY_ROOT / "coreg", [CASE_L], False)
    b = ds[0]
    same = all(eq_tensor(a["sources"][f]["image"], b["sources"][f]["image"]) and
               np.allclose(np.asarray(a["sources"][f]["affine"]), np.asarray(b["sources"][f]["affine"]), atol=0) and
               eq_tensor(a["src_to_ref"][f], b["src_to_ref"][f]) for f in IL.FAMILIES)
    same &= eq_tensor(a.get("image"), b.get("image"))
    same &= eq_tensor(a["ref"]["spacing"], b["ref"]["spacing"]) and a["ref_family"] == b["ref_family"]
    same &= tuple(a["ref"]["region_masks"].shape) == tuple(b["ref"]["region_masks"].shape)
    ok &= check(f"I1 {exp}: wrapper sample == evaluator sample (images, affines, maps, stack, grid)", same,
                f"mode {cfg['data'].get('mode')}; placeholder label all zero: {not bool(b['ref']['region_masks'].any())}")
    # ---- I2: evaluator path on the BraTS sample vs wrapper on the LUMIERE-layout cache
    fams = E.sample_families(a)
    plan = E.subset_plan(fams, E.available(a), "all")[:n_subsets]
    t0 = time.time()
    recs = [(S, r) for S, r in E.predict_subsets(model, a, cfg, dev, plan, ssn_k=0) if r is not None]
    regions = E.region_names(cfg, model, recs[0][1]["prob"].shape[0])
    ident = {"run_id": exp, "exp_id": cfg.get("exp_id"), "model": cfg["model"]["name"], "seed": 0, "split": "val",
             "ckpt": "best", "dataset": "brats2024_gli"}
    rows_ev = E.item_rows(a, recs, regions, ident, pool=None)
    t_ev = time.time() - t0
    od = TMP / "infer_test" / exp
    t0 = time.time()
    if n_subsets >= 15:
        IL.run_inference(run, "coreg", IL.PARITY_ROOT, "cpu", "off", [CASE_L], "0/1", 0, 0, od, model=model, cfg=cfg)
        p = od / "lumiere_coreg_cases.csv"
        with open(p, newline="") as fh:
            rows_w = list(csv.DictReader(fh))
        hdr = list(rows_w[0])
    else:  # a reduced subset list (CPU budget): same functions as run_inference, the plan cut to n_subsets
        recs_w = [(S, r) for S, r in E.predict_subsets(model, b, cfg, dev, plan, ssn_k=0) if r is not None]
        rr = E.item_rows(b, recs_w, regions, ident, pool=IL.NoReferencePool())
        rows_w = IL.clean_rows(rr, json.loads((IL.PARITY_ROOT / "coreg" / IL.DS / CASE_L / "meta.json").read_text()),
                               "coreg")
        hdr = list(rows_w[0])
    t_w = time.time() - t0
    key = lambda r: (r["input_mode"], r["region"], r["output"])  # noqa: E731
    ev = {key(r): (float(r["vol_pred_ml"]), float(r["pred_empty"])) for r in rows_ev}
    wr = {key(r): (float(r["vol_pred_ml"]), float(r["pred_empty"])) for r in rows_w}
    ok &= check(f"I2 {exp}: wrapper readings == evaluator readings on CPU ({len(plan)} subsets x 3 regions x outputs)",
                set(ev) == set(wr) and all(ev[k] == wr[k] for k in ev),
                f"{len(ev)} keys; evaluator {t_ev:.0f} s, wrapper {t_w:.0f} s")
    ok &= check(f"I2 {exp}: no reference column in the wrapper rows", not (set(hdr) & set(IL.REF_COLS)),
                f"{sorted(set(hdr) & set(IL.REF_COLS))}")
    # ---- I3: against the stored P100 fp16 readings (informational)
    d = AK.load_eval_file(str(run / "eval_kfam" / "brats2024_gli_val_coreg_cases.csv"))
    d = d[d["case_id"] == CASE_B]
    st = {(r.input_mode, r.region, "fused"): float(r.vol_pred_ml) for r in d.itertuples()}
    common = [k for k in wr if k in st]
    eq = sum(wr[k][0] == st[k] for k in common)
    dv = [abs(wr[k][0] - st[k]) * 1000 for k in common]
    rel = [abs(wr[k][0] - st[k]) / st[k] for k in common if st[k] > 0]
    RESULTS[f"I3 {exp}: CPU fp32 vs stored P100 fp16 readings (informational)"] = {
        "pass": True, "detail": f"{eq}/{len(common)} equal; max |diff| {max(dv):.0f} voxels; "
                                f"median rel diff {np.median(rel):.2e}; max rel diff {max(rel):.2e}"}
    print("INFO I3", exp, RESULTS[f"I3 {exp}: CPU fp32 vs stored P100 fp16 readings (informational)"]["detail"])
    # ---- I4: placeholder t1c is never read
    nt = [S for S in E.subset_plan(fams, E.available(a), "all") if "t1c" not in S]
    a0 = stock_sample(cfg, CASE_B)
    a0["sources"]["t1c"]["image"] = torch.zeros_like(a0["sources"]["t1c"]["image"])
    a0["meta"]["withhold"] = ["t1c"]
    chans = list(a0["meta"].get("input_families") or fams)
    if a0.get("image") is not None and "t1c" in chans:  # a dedicated network without t1c has no t1c channel
        a0["image"][chans.index("t1c")].zero_()
    pr1 = {S: r["prob"] for S, r in E.predict_subsets(model, a, cfg, dev, nt, ssn_k=0) if r is not None}
    pr0 = {S: r["prob"] for S, r in E.predict_subsets(model, a0, cfg, dev, nt, ssn_k=0) if r is not None}
    ok &= check(f"I4 {exp}: subsets without t1c ignore the t1c image (real vs zero + withheld, {len(nt)} subsets)",
                set(pr1) == set(pr0) and all(np.array_equal(pr1[S], pr0[S]) for S in pr1))
    return ok


def test_synthetic_e2e(exp):
    root = TMP / "synthetic" / "cache"
    od = TMP / "infer_test" / f"synthetic_{exp}"
    run = IL.PROJ / "runs" / exp
    IL.run_inference(run, "as_stored", root, "cpu", "off", None, "0/1", 0, 0, od)
    with open(od / "lumiere_as_stored_cases.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    by = {}
    for r in rows:
        by.setdefault(r["lumiere_date"], set()).add(r["input_mode"])
    ok = check(f"I5 {exp}: synthetic as_stored end to end: 15 subsets at the 4-sequence date, 7 at the date without t1c",
               len(by.get("week-005", ())) == 15 and len(by.get("week-009-1", ())) == 7 and
               not any("t1c" in s for s in by.get("week-009-1", ())), f"{ {k: len(v) for k, v in by.items()} }")
    hdr = set(rows[0])
    ok &= check(f"I5 {exp}: no reference column; LUMIERE columns present",
                not (hdr & set(IL.REF_COLS)) and set(IL.LUMIERE_COLS) <= hdr)
    ph = [r for r in rows if r["lumiere_date"] == "week-009-1"]
    ok &= check(f"I5 {exp}: placeholder date flagged, t1c recorded absent",
                len(ph) > 0 and all(r["t1c_placeholder"] == "1" and r["cond_t1c_present"] == "0" and
                                    "t1c=withheld" not in r["input_layout"] and r["ref_present"] == "0" for r in ph)
                and all(r["label_placeholder"] == "1" for r in rows))
    vals = [float(r["vol_pred_ml"]) for r in rows]
    ok &= check(f"I5 {exp}: readings finite and non-negative", all(np.isfinite(vals)) and min(vals) >= 0)
    return ok


def main():
    stamp = subprocess.run(["date"], capture_output=True, text=True).stdout.strip()
    torch.set_num_threads(4)
    args = sys.argv[1:] or ["unet_k:15", "acorn_k:15"]
    res = {}
    syn = [a.split("=", 1)[1] for a in args if a.startswith("synthetic=")]  # 'synthetic=<run>': I5 only
    for spec in [a for a in args if not a.startswith("synthetic=")]:
        exp, n = (spec.split(":") + ["15"])[:2]
        exp = exp if exp.startswith("K_") else f"K_brats2024_gli_{exp}"
        try:
            res[exp] = test_run(exp, int(n))
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            res[exp] = False
            RESULTS[f"{exp} crashed"] = {"pass": False, "detail": traceback.format_exc()[-1500:]}
    for exp in (syn or ["unet_k"]):
        exp = exp if exp.startswith("K_") else f"K_brats2024_gli_{exp}"
        try:
            res[f"synthetic {exp}"] = test_synthetic_e2e(exp)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            res[f"synthetic {exp}"] = False
            RESULTS[f"synthetic {exp} crashed"] = {"pass": False, "detail": traceback.format_exc()[-1500:]}
    out = {"date_stamp": stamp, "args": args, "all_pass": all(res.values()) and all(v["pass"] for v in RESULTS.values()),
           "checks": RESULTS, "analysis_k_files": AK.STATE["files"], "analysis_k_warnings": AK.STATE["warnings"],
           "guard": lumiere_guard.counts()}
    tag = "_".join(a.replace(":", "-") for a in args)
    (HERE / "logs" / f"test_infer_{tag}.json").write_text(json.dumps(out, indent=1, default=str))
    print("ALL PASS" if out["all_pass"] else "FAILURES")
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
