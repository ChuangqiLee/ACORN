"""Engine runs and the K-source evaluator on the synthetic K dataset.

``anvs.train.train`` (2 epochs x 2 iterations, validation each epoch through ``anvs.evaluate_kfam.validate``) for
ACORN-K (CXD subset student), ACORN-K no-CXD (uniform subset dropout), U-Net-K (uniform subset dropout), HeMIS-K,
RFNet-K, mmFormer-K and a dedicated subset U-Net, then ``anvs.evaluate_kfam.evaluate`` on the fake val split.

Run: python -I tests/test_eval_kfam.py   (or pytest; about 1-2 min on CPU)
"""
from __future__ import annotations

import csv
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "tests"), str(ROOT / "src")):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import torch  # noqa: E402
import yaml  # noqa: E402

from anvs import evaluate_kfam as EK  # noqa: E402
from anvs import train as T  # noqa: E402

torch.set_num_threads(4)
FAKE = str(ROOT / "tests" / "kfam_fake.py") + ":build_dataset"
KER = [[1, 3, 3], [1, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3]]
STR = [[1, 2, 2], [1, 2, 2], [2, 2, 2], [2, 2, 2]]


def _has_monai():
    try:
        import monai  # noqa: F401
        return True
    except ImportError:
        return False


PATCH = [8, 32, 32] if _has_monai() else [16, 48, 48]  # without MONAI: no sliding window (patch >= volume)


def _tiny_tandem(layout, **kw):
    fams = ["t1n", "t1c", "t2w", "t2f"] if layout == "k4" else ["dwi", "adc", "flair"]
    p = dict(families=fams, ref_family="t1c" if layout == "k4" else "dwi",
             regions=["WT", "TC", "ET"] if layout == "k4" else ["lesion"], channels=[8, 8, 16, 16, 16],
             blocks=[1, 1, 1, 1, 1], wsa_z="nearest", sas_state=4, ssn_rank=4, conv3d_from_level=1,
             tp_gate="spacing", deep_supervision=True, fusion_gate="reliability", checkpoint=True)
    p.update(kw)
    return {"name": "tandem_k", "params": p}


XD = {"p": 1.0, "weight": 0.5, "modes": ["subset"], "loss": "bce_dice", "vol_weight": 0.5, "vol_eps_ml": 0.1,
      "vol_roi_dilate": [1, 3, 3], "hinge_weight": 0.5, "hinge_margin": 0.05}


def cases(layout="k4"):
    k = 4 if layout == "k4" else 3
    R = 3 if layout == "k4" else 1
    ncls = 4 if layout == "k4" else 2
    regions = ["WT", "TC", "ET"] if layout == "k4" else ["lesion"]
    small = [4, 8, 8, 8, 8]
    tdata = {"mode": "kfam_resampled", "patch": PATCH}
    mm = {"name": "dice_ce_mmfusion_k", "params": {}}
    return {
        "acorn_k": {"model": _tiny_tandem(layout), "loss": {"name": "tandem_k", "params": {"ssn_samples": 4,
                                                                                            "pole_weight": 2.0}},
                    "train": {"xinput_distill": XD}, "extra_imports": ["anvs.models.tandem.tandem_k"]},
        "acorn_k_nocxd": {"model": _tiny_tandem(layout, subset_dropout="uniform"),
                          "loss": {"name": "tandem_k", "params": {"ssn_samples": 4}},
                          "extra_imports": ["anvs.models.tandem.tandem_k"]},
        "unet_k": {"model": {"name": "unet3d_aniso", "params": {"in_channels": k, "features": small, "kernels": KER,
                                                                 "pools": STR, "out_channels": R}},
                   "loss": {"name": "dice_ce_regions", "params": {}}, "data": dict(tdata, subset_dropout="uniform"),
                   "extra_imports": ["anvs.losses_regions"]},
        "hemis_k": {"model": {"name": "hemis_unet", "params": {"in_channels": k, "features": small, "kernels": KER,
                                                                "pools": STR, "out_channels": R}},
                    "loss": {"name": "dice_ce_mmfusion_k", "params": {"sep_weight": 0.0, "ds_weight": 0.0}},
                    "data": tdata, "extra_imports": ["anvs.models.baselines.hemis", "anvs.losses_regions"]},
        "rfnet_k": {"model": {"name": "rfnet", "params": {"in_channels": k, "features": small, "kernels": KER,
                                                           "strides": STR, "num_regions": ncls, "attn_hidden": 8,
                                                           "out_channels": R, "prm_target": "class_map"}},
                    "loss": mm, "data": tdata, "extra_imports": ["anvs.models.baselines.rfnet", "anvs.losses_regions"]},
        "mmformer_k": {"model": {"name": "mmformer", "params": {
            "in_channels": k, "features": small, "kernels": KER, "strides": STR, "token_dim": 16, "mlp_dim": 32,
            "heads": 2, "depth": 1, "dropout": 0.1, "pos_grid": [PATCH[0] // 4, PATCH[1] // 16, PATCH[2] // 16],
            "out_channels": R}}, "loss": mm, "data": tdata,
            "extra_imports": ["anvs.models.baselines.mmformer", "anvs.losses_regions"]},
        "ded_k": {"model": {"name": "unet3d_aniso", "params": {"in_channels": 2, "features": small, "kernels": KER,
                                                                "pools": STR, "out_channels": R}},
                  "loss": {"name": "dice_ce_regions", "params": {}},
                  "data": dict(tdata, input_families=["t1c", "t2f"] if layout == "k4" else ["dwi", "flair"]),
                  "extra_imports": ["anvs.losses_regions"]},
    }, regions


def run(name, over, layout, workdir):
    cfgd = {"base": str(ROOT / "configs" / "base_public.yaml"), "exp_id": f"KT_{layout}_{name}",
            "data": {"dataset": f"fake_{layout}", "kfam_builder": FAKE, "num_workers": 0, "batch_size": 2,
                     "fake_kfam": {"layout": layout, "n_cases": {"train": 4, "val": 3, "test": 2},
                                   "missing": {1: ["t2w"]} if layout == "k4" else None,
                                   "no_et_cases": [2]},
                     "regions": ["WT", "TC", "ET"] if layout == "k4" else ["lesion"]},
            "train": {"epochs": 2, "iters_per_epoch": 2, "val_every": 1, "warmup_epochs": 0, "log_every": 1,
                      "amp": False, "lr": 1e-3, "early_stop_patience": 0}}
    cfgd = T.deep_merge(cfgd, over)
    p = Path(workdir) / f"{cfgd['exp_id']}.yaml"
    p.write_text(yaml.safe_dump(cfgd, sort_keys=False))
    cfg = T.load_config(p)
    rd = Path(workdir) / "runs" / cfg["exp_id"]
    rc = T.train(cfg, rd)
    log = (rd / "log.txt").read_text()
    assert rc == 0, log[-4000:]
    return rd, log


def _check_run(rd, log, name, layout, regions):
    mets = [json.loads(x) for x in (rd / "metrics.jsonl").read_text().splitlines()]
    names = {m.get("name") for m in mets}
    assert "val_dice" in names or any(str(n).endswith("dice") for n in names), names
    vals = [m for m in mets if m.get("split") == "val" and m.get("name") == "dice"]
    assert vals and all(math.isfinite(float(m["value"])) for m in vals), vals
    if name == "acorn_k":
        ap = [m for m in mets if m.get("name") == "xd_mode"]
        assert ap and all(float(m["value"]) in (0.0, 3.0) for m in ap) and any(float(m["value"]) == 3.0 for m in ap)
    assert (rd / "ckpt_best.pt").exists()


def _eval_and_check(rd, name, layout, regions, workdir):
    summ = EK.evaluate(rd, "val", workers=0, ssn_k=4, lcc=True, device="cpu")
    od = rd / "eval_kfam"
    csvs = list(od.glob("*_cases.csv"))
    assert len(csvs) == 1, csvs
    rows = list(csv.DictReader(open(csvs[0])))
    fams = ("t1n", "t1c", "t2w", "t2f") if layout == "k4" else ("dwi", "adc", "flair")
    R = len(regions)
    n_items = 3
    tandem = name.startswith("acorn")
    outputs = {"fused", "fused_lcc"} | ({"occ"} if tandem else set())
    # case 1 of the k4 fake lacks t2w: 7 subsets instead of 15
    n_sub = [15, 7, 15] if layout == "k4" else [7, 7, 7]
    if name == "ded_k":
        need = {"t1c", "t2f"} if layout == "k4" else {"dwi", "flair"}
        n_sub = [sum(1 for s in EK.subset_plan(fams, [f for f in fams if not (layout == "k4" and i == 1 and f == "t2w")],
                                                "all") if need <= set(s)) for i in range(n_items)]
    assert len(rows) == sum(n_sub) * R * len(outputs), (len(rows), n_sub, R, outputs)
    cols = set(rows[0])
    for c in EK.BASE_COLUMNS + EK.MISC_COLUMNS + [f"cond_{f}_thickness_mm" for f in fams]:
        assert c in cols, c
    for r in rows:
        assert r["grid"] == "ref" and r["input_mode"] == "+".join(sorted(r["input_mode"].split("+"),
                                                                           key=fams.index))
        if int(r["n_sources"]) == len([f for f in fams if f"cond_{f}_present" in r and r[f"cond_{f}_present"] == "1"]) \
                and r["output"] != "occ":
            assert float(r["ln_ratio_full"]) == 0.0 and r["gt20_full"] == "0"
        if r["gt_empty"] in ("1", "1.0"):
            assert r["dice"] == "" and r["hd95"] == ""  # no metric without a reference
        assert r["subject_key"].startswith(f"fake_{layout}:")
    if tandem:
        fr = [r for r in rows if r["output"] == "fused"]
        assert all(r["vol_ssn_lo90"] != "" and r["vol_ssn_covered"] in ("0.0", "1.0") for r in fr)
        assert any(r["input_layout"].count("withheld") > 0 for r in fr)
    else:
        assert any("zeros" in r["input_layout"] for r in rows) or name == "ded_k"
    if layout == "k4":
        assert any(r["nest_violation_ml"] != "" for r in rows if r["region"] in ("TC", "ET"))
    assert summ["entries"] and {"metrics", "n", "gt20_full_rate"} <= set(summ["entries"][-1]) | {"gt20_full_rate"}
    sj = list(od.glob("*_summary.json"))
    assert len(sj) == 1 and json.loads(sj[0].read_text())["n_rows"] == len(rows)
    # test split refused without --allow-test
    try:
        EK.evaluate(rd, "test", workers=0, device="cpu")
    except PermissionError:
        pass
    else:
        raise AssertionError("test split must be refused without allow_test")


def test_engine_and_evaluator_k4_and_k3():
    with tempfile.TemporaryDirectory() as td:
        for layout in ("k4", "k3"):
            cs, regions = cases(layout)
            for name, over in cs.items():
                if layout == "k3" and name in ("acorn_k_nocxd", "hemis_k"):
                    continue  # K = 3 covered by the other methods
                rd, log = run(name, over, layout, td)
                _check_run(rd, log, name, layout, regions)
                _eval_and_check(rd, name, layout, regions, td)
                print(f"  ok {layout} {name}")


def test_validate_metric_is_the_mean_over_subsets():
    import kfam_fake as KF
    import test_tandem_k as TK

    m = TK.model("k4").eval()
    ds = KF.FakeKFamDataset(layout="k4", n_cases=2, split="val")
    cfg = {"data": {"regions": ["WT", "TC", "ET"]}, "train": {"amp": False}}
    res, first = EK.validate(m, ds, cfg, torch.device("cpu"))
    from anvs import metrics as M
    per = {}
    for i in range(2):
        s = ds[i]
        for S, rec in EK.predict_subsets(m, s, cfg, torch.device("cpu"), EK.subset_plan(s["families"], s["families"])):
            for c in range(3):
                gt = s["ref"]["region_masks"][c].numpy() > 0
                if gt.any():
                    per.setdefault(S, {}).setdefault(c, []).append(M.dice(rec["prob"][c] > 0.5, gt))
    import numpy as np
    exp = np.mean([np.mean([np.mean(v) for v in d.values()]) for d in per.values()])
    assert abs(res["dice"] - exp) < 1e-9 and res["n_subsets"] == 15.0
    assert first is not None and first[0].shape == first[1].shape
    for k in ("dice_full", "dice_WT", "dice_TC", "dice_ET", "hd95", "dice_singles", "dice_min_subset", "dice_rot"):
        assert k in res, k


def test_fixed_validation_subset():
    """train.val_case_ids: validation uses exactly those cases (in that order), recorded in <run>/val_subset.json."""
    import kfam_fake as KF
    import test_tandem_k as TK

    ids = ["fake_k4_10002", "fake_k4_10000"]
    ds = KF.FakeKFamDataset(layout="k4", n_cases=3, split="val")
    cfg = {"data": {"regions": ["WT", "TC", "ET"]}, "train": {"amp": False, "val_case_ids": ids}}
    assert EK.validation_indices(ds, cfg, None) == [2, 0]
    assert EK.validation_indices(ds, cfg, 1) == [2]  # --smoke keeps the first max_cases
    m = TK.model("k4").eval()
    _, first = EK.validate(m, ds, cfg, torch.device("cpu"), max_cases=2)
    assert first[3] == "fake_k4_10002"
    try:
        EK.validation_indices(ds, {"train": {"val_case_ids": ["nope"]}}, None)
    except ValueError:
        pass
    else:
        raise AssertionError("unknown val case must raise")
    with tempfile.TemporaryDirectory() as td:
        cs, _ = cases("k4")
        rd, log = run("unet_k", T.deep_merge(cs["unet_k"], {"train": {"val_case_ids": ids, "val_seed": 20261108,
                                                                     "val_max_cases": 2}}), "k4", td)
        vs = json.loads((rd / "val_subset.json").read_text())
        assert vs["case_ids"] == ids and vs["indices"] == [2, 0] and vs["seed"] == 20261108
        assert "fixed subset of 2/3 val cases" in log


def _run_all() -> int:
    bad = 0
    for k, v in sorted(globals().items()):
        if k.startswith("test_") and callable(v):
            try:
                v()
                print(f"PASS {k}")
            except Exception as e:  # noqa: BLE001
                bad += 1
                import traceback
                traceback.print_exc()
                print(f"FAIL {k}: {e!r}")
    print("ALL PASSED" if bad == 0 else f"{bad} FAILED")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(_run_all())
