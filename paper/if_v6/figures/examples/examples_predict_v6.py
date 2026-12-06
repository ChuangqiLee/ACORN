"""Segmentations of ACORN-K (run K_brats2024_gli_acorn_k, seed 2026, ckpt_best) for the six examinations of the figure
of visual examples. Runs only inside the Slurm job examples_predict_v6.sbatch (one GPU), with the settings of the
test-set evaluations (results/analysis/change_fusion/spine_eval/eval_spine_p100.sbatch and inner_eval_spine.sh).

    python -u -B examples_predict_v6.py --root $ACORN_REPO --private $PRIV --cache $CACHE      (inside the job only)

The evaluator's own functions do every step (imported from anvs.evaluate_kfam and anvs.train; nothing re-implemented):
  * test-role guard ``_check_test_allowed('test', True)`` (src/anvs/evaluate_kfam.py);
  * model ``T.load_model_from_run(run, 'best', device)`` (src/anvs/train.py) and the autocast override of
    ``--amp fp16`` exactly as ``evaluate`` writes it (the evaluations ran with --amp fp16, inner_eval_spine.sh);
  * data ``T.kfam_build_dataset(dcfg, 'test', False)`` with the run's data block, protocol coreg, allow_test, tensor_crop
    removed (as in evaluate_kfam.py), plus ``case_ids`` = the six examinations (a key of the data block that
    KFamDataset forwards, src/anvs/data/public_multimodal/kfam_dataset.py; it filters the role's list in the manifest's
    order and changes nothing else of an item: an evaluation item uses no random draw, and protocol coreg degrades
    nothing);
  * prediction ``predict_subsets(model, s, cfg, dev, plan, ssn_k=16)`` over the plan of ALL subsets in the evaluator's
    order (``subset_plan(..., 'all')``: full set first), so the network runs exactly as in the evaluation; the records
    of the two subsets of the figure are kept;
  * masks = ``rec['prob'] > 0.5`` per region, on the reference grid (the label grid);
  * volumes = ``item_rows`` of the two records (vol_pred_ml = voxel count x ``_voxel_ml``), output 'fused'.
Writes only into the private folder: pred/pair<k>_visit<v>_<full|reduced>.npz (compressed uint8 masks WT, TC, ET, the
reference affine, spacing and voxel volume), pred/pred_vols.json, pred/PRED_INDEX.json (sha256 of every npz) and
logs/PREDICT_SUMMARY.txt (id-free). Nothing under runs/ is written. Prints counts, versions and sha256 sums only.
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "2")
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse  # noqa: E402
import contextlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from typing import Any, Dict, List, Optional, Sequence  # noqa: E402

import numpy as np  # noqa: E402

import examples_common_v6 as C  # noqa: E402

AMP = "fp16"          # inner_eval_spine.sh (AMP=fp16, --amp $AMP)
SSN_K = 16            # inner_eval_spine.sh (--ssn-k 16)
CKPT = "best"         # evaluate_kfam.py default; the evaluations do not change it


@contextlib.contextmanager
def quiet():
    """The evaluator's own printing goes to a buffer that is counted and dropped (it could name an examination)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        yield buf


def lit_version(v: str) -> C.Lit:
    """A version or device string, reduced to safe characters (it may hold a fraction such as 2.5.1)."""
    return C.Lit(re.sub(r"[^A-Za-z0-9 ._+()-]", "_", str(v))[:80])


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="ACORN-K segmentations of the six examinations (inside the Slurm job).")
    C.add_root_args(ap)
    ap.add_argument("--rehearsal", action="store_true",
                    help="test mode on synthetic data only: CPU allowed, any device; refused on the default paths")
    a = ap.parse_args(argv)
    roots = C.roots_from(a)
    C.set_process_limits()
    t_all = time.time()
    if not os.environ.get("SLURM_JOB_ID"):
        raise C.Refuse("not running under Slurm (submit examples_predict_v6.sbatch)")
    if a.rehearsal and (roots.root.resolve() == C.DEFAULT_PROJECT.resolve()
                        or str(roots.private).startswith(str(C.DEFAULT_WORK))
                        or str(roots.cache).startswith(str(C.DEFAULT_WORK))):
        raise C.Refuse("the rehearsal flag is refused on the default paths")
    C.check_private(roots, create=False)
    sel = C.read_private_json(roots, roots.selection_json)
    exams: List[str] = list(sel["exams"])
    listed = [x.strip() for x in roots.exams_list.read_text(encoding="utf-8").splitlines() if x.strip()]
    if listed != exams or len(set(exams)) != 6:
        raise C.Stop("the private list of examinations differs from the stored selection")
    C.register_forbidden(exams)
    if any(roots.pred_dir.iterdir()):
        raise C.Refuse("pred/ in the private folder is not empty; nothing is overwritten (clear it by hand)")
    C.reset_log()
    C.emit("== prediction job {j}", j=re.sub(r"[^A-Za-z0-9_]", "_", str(os.environ.get("SLURM_JOB_ID"))))
    try:
        return _predict(a, roots, sel, exams, t_all)
    except BaseException as e:  # noqa: BLE001 - the summary records the stop (label or type only), then re-raises
        tail = ("STOP: " + e.label) if isinstance(e, (C.Stop, C.Refuse)) else ("STOPPED: error " + C.safe_type_name(e))
        try:
            if not C.find_identifier(tail):
                C._LOG.append(tail)
            C.write_summary(roots, "PREDICT", append=True)
        except BaseException:  # noqa: BLE001
            pass
        C.reset_log()
        raise


def _predict(a, roots: C.Roots, sel: Dict[str, Any], exams: List[str], t_all: float) -> int:
    # ---- the evaluator, from the project's src (PYTHONPATH as in the evaluations)
    with quiet():
        import anvs.evaluate_kfam as E
        from anvs import train as T
    src = (roots.root / "src").resolve()
    if not (C._inside(Path(E.__file__), src) and C._inside(Path(T.__file__), src)):
        raise C.Stop("the evaluator is not loaded from the project's src folder")
    torch = E.torch
    C.emit("evaluator: anvs.evaluate_kfam from the project's src; python {p}; torch {t}",
           p=lit_version(sys.version.split()[0]), t=lit_version(torch.__version__))
    fp = os.environ.get("EX_CODE_FP_MATCH", "unavailable")
    C.emit("code fingerprint of the evaluator and data classes equal to the evaluation record: {m}",
           m=fp if fp in ("yes", "no", "unavailable") else "unavailable")

    # ---- device: the GPU type of the evaluations (P100, fp16 autocast)
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        gname = str(torch.cuda.get_device_name(0))
    elif a.rehearsal:
        dev = torch.device("cpu")
        gname = "cpu (rehearsal)"
    else:
        raise C.Stop("CUDA is not available")
    if not a.rehearsal and "P100" not in gname:
        raise C.Stop("the GPU is not a P100 (the test-set evaluations ran on P100 GPUs)")
    C.emit("device {d}: {g}", d=dev.type, g=lit_version(gname))

    # ---- run, checkpoint, test-role guard
    run_dir = roots.run_dir(C.RUN_MAIN)
    ck = run_dir / f"ckpt_{CKPT}.pt"
    if not ck.is_file():
        raise C.Stop("ckpt_best.pt of the run is missing")
    C.emit("checkpoint sha256 {h}", h=C.sha256_file(ck))
    with quiet():
        E._check_test_allowed("test", True)
        model, cfg, _ = T.load_model_from_run(run_dir, CKPT, dev)
    seed = (cfg.get("train") or {}).get("seed")
    if seed is None or int(seed) != C.SEED_MAIN:
        raise C.Stop("the run's seed is not 2026")
    # as evaluate_kfam.py (amp 'fp16'), then the model on the device in eval mode
    cfg = dict(cfg, train=dict(cfg.get("train") or {}, amp=AMP != "off",
                               amp_dtype=AMP if AMP in ("bf16", "fp16") else "bf16"))
    model.to(dev).eval()
    dcfg = dict(cfg.get("data") or {})
    if dcfg.get("dataset") != C.DATASET:
        raise C.Stop("the run was not trained on BraTS 2024 GLI")
    dcfg["protocol"] = "coreg"
    dcfg["allow_test"] = True
    for k in ("tensor_crop",):
        dcfg.pop(k, None)
    dcfg["case_ids"] = list(exams)
    with quiet():
        ds = T.kfam_build_dataset(dcfg, "test", False)
    if sorted(getattr(ds, "case_ids", [])) != sorted(exams) or len(ds) != 6:
        raise C.Stop("the evaluator's dataset does not hold exactly the six examinations")
    if getattr(ds, "protocol", None) != "coreg" or getattr(ds, "train", True):
        raise C.Stop("the evaluator's dataset is not the evaluation dataset of protocol coreg")
    if Path(getattr(ds, "root", "")).resolve() != (roots.cache / C.DATASET).resolve():
        raise C.Stop("the evaluator's cache folder is not the cache named by --cache")
    run_id = run_dir.name
    ident = {"run_id": run_id, "exp_id": cfg.get("exp_id"), "model": (cfg.get("model") or {}).get("name"),
             "seed": seed, "split": "test", "ckpt": CKPT, "dataset": dcfg.get("dataset")}   # as evaluate_kfam.py
    C.emit("model {m} of the run of seed {s}; autocast {a}; SSN draws per subset {k}; protocol coreg",
           m=lit_version(str(ident["model"])), s=int(seed), a=AMP, k=SSN_K)

    # ---- inference, one examination at a time, in the dataset's order
    where = {}
    for c in sel["pairs"]:
        where[c["visit1"]] = (int(c["slot"]), 1)
        where[c["visit2"]] = (int(c["slot"]), 2)
    vols: Dict[str, Any] = {}
    index: Dict[str, str] = {}
    n_subsets_total = 0
    n_eval_lines = 0
    for i in range(len(ds)):
        with quiet() as buf:
            s = ds[i]
            cid = s.get("case_id")
            fams = E.sample_families(s)
            plan = E.subset_plan(fams, E.available(s), "all")
            keep: Dict[str, Any] = {}
            for S, rec in E.predict_subsets(model, s, cfg, dev, plan, ssn_k=SSN_K):
                if rec is None:
                    continue
                n_subsets_total += 1
                mode = "+".join(S)
                if mode in (C.FULL, C.REDUCED):
                    keep[mode] = rec
            if set(keep) != {C.FULL, C.REDUCED} or "+".join(plan[0]) != C.FULL:
                raise C.Stop("an examination lacks the full set or the subset without t1c")
            recs = [(tuple(C.FULL.split("+")), keep[C.FULL]), (tuple(C.REDUCED.split("+")), keep[C.REDUCED])]
            regions = E.region_names(cfg, model, recs[0][1]["prob"].shape[0])
            if list(regions) != list(C.REGIONS):
                raise C.Stop("the model's regions are not WT, TC, ET")
            rows = E.item_rows(s, recs, regions, ident, lcc=False, pool=None)
            vv = E._voxel_ml(s)
        n_eval_lines += len(buf.getvalue().splitlines())
        if cid not in where:
            raise C.Stop("the dataset returned an examination that was not selected")
        slot, visit = where[cid]
        ref = s["ref"]
        aff = np.asarray(torch.as_tensor(ref["affine"]).cpu().numpy(), np.float64)
        spacing = np.asarray(torch.as_tensor(ref["spacing"]).cpu().numpy(), np.float64)
        rm = (ref["region_masks"] if ref.get("region_masks") is not None else ref["mask"]).cpu().numpy() > 0
        vexam: Dict[str, Any] = {}
        for config, mode in C.CONFIGS:
            prob = keep[mode]["prob"]
            masks = {r: (prob[c] > 0.5) for c, r in enumerate(regions)}
            rws = {r["region"]: r for r in rows if r["output"] == "fused" and r["input_mode"] == mode}
            if set(rws) != set(C.REGIONS):
                raise C.Stop("the evaluator's rows lack a region of a configuration")
            vexam[config] = {}
            for c, r in enumerate(regions):
                m = masks[r]
                if m.shape != rm[c].shape:
                    raise C.Stop("a predicted mask is not on the reference grid")
                v_rows = float(rws[r]["vol_pred_ml"])
                if not abs(float(m.sum()) * vv - v_rows) <= 1e-9:          # NaN fails
                    raise C.Stop("a saved mask and the evaluator's row disagree on the volume")
                vexam[config][r] = {"vol_pred_ml": v_rows, "vol_gt_ml": float(rws[r]["vol_gt_ml"]),
                                    "pred_empty": float(rws[r]["pred_empty"])}
            buf2 = io.BytesIO()
            np.savez_compressed(buf2, WT=masks["WT"].astype(np.uint8), TC=masks["TC"].astype(np.uint8),
                                ET=masks["ET"].astype(np.uint8), affine=aff, spacing=spacing,
                                voxel_ml=np.array(vv, np.float64), shape=np.array(masks["WT"].shape))
            path = roots.pred_file(slot, visit, config)
            C.write_private(roots, path, buf2.getvalue())
            index[path.name] = C.sha256_file(path)
        vols[f"pair{slot}_visit{visit}"] = vexam
        del keep, recs, rows, s
    if len(index) != 12 or len(vols) != 6:
        raise C.Stop("not every examination and configuration was written")
    C.write_private(roots, roots.pred_vols, json.dumps(vols, indent=1))
    C.write_private(roots, roots.pred_index, json.dumps({"files": index, "run": run_id, "seed": int(seed),
                                                         "amp": AMP, "ssn_k": SSN_K, "device": gname}, indent=1))
    C.emit("examinations predicted: {n} of 6; subsets run per examination: {k} (all, as the evaluation); mask files {f}",
           n=len(vols), k=n_subsets_total // max(len(vols), 1), f=len(index))
    C.emit("lines printed by the evaluator (dropped): {n}", n=n_eval_lines)
    C.emit("wall time {s} s; result: PASS (masks and volumes in pred/ of the private folder)", s=int(time.time() - t_all))
    C.write_summary(roots, "PREDICT", append=True)
    C.reset_log()
    return 0


if __name__ == "__main__":
    sys.exit(C.run_main(main, sys.argv[1:]))
