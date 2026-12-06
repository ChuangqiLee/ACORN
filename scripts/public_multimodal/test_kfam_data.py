"""Tests of the K-family data layer.

    OMP_NUM_THREADS=1 python -I scripts/public_multimodal/test_kfam_data.py [-k name]
    (or with pytest). Needs the caches under $ANVS_KFAM_CACHE (default $ACORN_WORK/public_data/cache_kfam); the
    cache tests read train / calib / val cases only (never a test-split label).
"""
from __future__ import annotations

import json
import math
import sys
import time
import traceback
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)

from anvs.data.public_multimodal import subsets as S  # noqa: E402
from anvs.data.public_multimodal.cache import cache_root, reorient_zyx  # noqa: E402
from anvs.data.public_multimodal.dataset import PublicMultiSourceDataset  # noqa: E402
from anvs.data.public_multimodal.geometry import degrade_source, resample_to_grid, slice_normal  # noqa: E402
from anvs.data.public_multimodal.kfam_dataset import (KFamDataset, apply_withhold, build_dataset,  # noqa: E402
                                                       check_kfam_sample, resample_sources_to_ref, resample_to_ref)
from anvs.data.public_multimodal.protocols import (anchored_offset, c1_conditions, mismatch_draw,  # noqa: E402
                                                   plan as protocol_plan)

NOAUG = {"p_flip_lr": 0.0, "p_rotate": 0.0, "p_scale": 0.0, "p_gamma": 0.0, "p_contrast": 0.0, "p_brightness": 0.0,
         "p_bezier": 0.0, "p_noise": 0.0}
STRONG_AUG = {"p_flip_lr": 1.0, "p_rotate": 1.0, "p_scale": 1.0, "rot_deg": 15.0, "p_gamma": 0.0, "p_contrast": 0.0,
              "p_brightness": 0.0, "p_bezier": 0.0, "p_noise": 0.0}


def _dice(a, b) -> float:
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    d = a.sum() + b.sum()
    return 1.0 if d == 0 else float(2 * (a & b).sum() / d)


def _chi2_uniform(counts: np.ndarray) -> float:
    from scipy.stats import chisquare

    return float(chisquare(counts).pvalue)


# ====================================================================================================================
# 1. Subset codes and laws
# ====================================================================================================================
def test_subset_codes():
    fams = ("t1n", "t1c", "t2w", "t2f")
    subs = S.enumerate_subsets(fams)
    assert len(subs) == 15 and len(S.enumerate_subsets(("dwi", "adc", "flair"))) == 7
    codes = [S.subset_code(s, fams) for s in subs]
    assert sorted(codes) == list(range(1, 16))
    for s in subs:
        assert S.subset_from_code(S.subset_code(s, fams), fams) == s
    assert S.subset_bits(("t1c", "t2f"), fams) == "0101" and S.subset_code(("t1c", "t2f"), fams) == 10
    assert subs[0] == ("t1n",) and subs[-1] == fams  # by size, then canonical


def test_uniform_laws():
    n = 100_000
    for K in (3, 4):
        avail = np.ones(K, bool)
        rng = np.random.default_rng(1)
        cu = np.zeros(1 << K, int)
        cw = np.zeros(1 << K, int)
        for _ in range(n):
            m = S.draw_uniform_subset(avail, rng)
            cu[int(sum(1 << k for k in np.flatnonzero(m)))] += 1
            w = S.draw_withheld(avail, rng)
            cw[int(sum(1 << k for k in np.flatnonzero(w)))] += 1
        assert cu[0] == 0 and cw[0] == 0 and cw[-1] == 0, "never empty / withheld never the full set"
        assert _chi2_uniform(cu[1:]) > 1e-3, cu
        assert _chi2_uniform(cw[1:-1]) > 1e-3, cw
    # n = 2: withheld = {a} or {b}, 1/2 each
    rng = np.random.default_rng(2)
    av = np.array([True, False, True, False])
    w = np.array([S.draw_withheld(av, rng) for _ in range(20000)])
    assert np.all(w.sum(1) == 1) and abs(w[:, 0].mean() - 0.5) < 0.02 and not w[:, 1].any()
    # partial availability: uniform over the 2^n - 1 subsets of the available families only
    av3 = np.array([True, True, False, True])
    cnt = {}
    for _ in range(35000):
        m = tuple(S.draw_uniform_subset(av3, rng))
        assert not m[2] and any(m)
        cnt[m] = cnt.get(m, 0) + 1
    assert len(cnt) == 7 and _chi2_uniform(np.array(list(cnt.values()))) > 1e-3
    # one available family: returned as is; withheld empty
    one = np.array([False, True, False, False])
    assert np.array_equal(S.draw_uniform_subset(one, rng), one) and not S.draw_withheld(one, rng).any()


def test_torch_numpy_law_equal():
    from anvs.models.baselines.mmfusion_common import draw_training_subset

    torch.manual_seed(0)
    av = torch.tensor([[True, True, False, True]] * 4000)
    t = draw_training_subset(av)
    rng = np.random.default_rng(3)
    nmp = np.array([S.draw_uniform_subset(av[0].numpy(), rng) for _ in range(4000)])
    code = lambda m: (m.astype(int) * (1 << np.arange(m.shape[1]))).sum(1)  # noqa: E731
    ct = np.bincount(code(t.numpy()), minlength=16)
    cn = np.bincount(code(nmp), minlength=16)
    assert set(np.flatnonzero(ct)) == set(np.flatnonzero(cn)) and len(np.flatnonzero(ct)) == 7
    from scipy.stats import chi2_contingency

    assert chi2_contingency(np.stack([ct[ct > 0], cn[cn > 0]])).pvalue > 1e-3


# ====================================================================================================================
# 2. Labels, regions, volumes
# ====================================================================================================================
def test_region_conventions():
    lab = np.array([0, 1, 2, 3, 4], np.uint8)
    b = S.region_masks(lab, {"ET": (3,), "TC": (1, 3), "WT": (1, 2, 3), "RC": (4,)})  # BraTS 2024
    assert b["ET"].tolist() == [0, 0, 0, 1, 0] and b["TC"].tolist() == [0, 1, 0, 1, 0] and b["WT"].tolist() == [0, 1, 1, 1, 0]
    m = S.region_masks(lab[:4], {"ET": (3,), "TC": (2, 3), "WT": (1, 2, 3)})  # other label convention
    assert m["TC"].tolist() == [0, 0, 1, 1] and m["WT"].tolist() == [0, 1, 1, 1]
    ds = KFamDataset("msd_task01", "val", max_cases=1)
    s = ds[0]
    cm = s["ref"]["class_map"][0].numpy()
    rm = s["ref"]["region_masks"].numpy()
    assert np.array_equal(rm[0], np.isin(cm, (1, 2, 3))) and np.array_equal(rm[1], np.isin(cm, (2, 3)))
    assert np.array_equal(rm[2], cm == 3) and torch.equal(s["ref"]["mask"][0], s["ref"]["region_masks"][0])


def test_targets_equal_inventory():
    import csv

    for name, cols in (("msd_task01", {"ET": "vol_ET_ml", "TC": "vol_TC_ml", "WT": "vol_WT_ml"}),
                       ("brats2024_gli", {"ET": "vol_ET_ml", "TC": "vol_TC_ml", "WT": "vol_WT_ml", "RC": "vol_RC_ml"}),
                       ("isles2022", {"lesion": "vol_lesion_ml"})):
        inv = {r["case_id"]: r for r in csv.DictReader(open(_ROOT / f"results/analysis/public_data/inventory/{name}_cases.csv"))}
        ds = KFamDataset(name, "val", max_cases=5)
        for cid in ds.case_ids:
            m = json.loads((cache_root() / name / cid / "meta.json").read_text())
            for r, c in cols.items():
                assert abs(m["targets_ml"][r] - float(inv[cid][c])) < 0.01, (cid, r)
        man = json.loads((cache_root() / name / "manifest.json").read_text())
        assert man["counts"]["label_preserved"] == man["counts"]["cached"] == man["counts"]["inventory_match"]


# ====================================================================================================================
# 3. Contract on real samples (every mode / protocol)
# ====================================================================================================================
def test_contract_all_modes():
    from anvs.contracts import validate_sample

    cfgs = [("msd_task01", "train", dict(mode="kfam_native", train=True)),
            ("msd_task01", "val", dict(mode="kfam_resampled")),
            ("brats2024_gli", "train", dict(mode="kfam_resampled", train=True)),
            ("brats2024_gli", "val", dict(mode="kfam_native", protocol="unaligned")),
            ("brats2024_gli", "calib", dict(mode="kfam_resampled", protocol="c1", condition="t1c_7mm_tilt10")),
            ("isles2022", "train", dict(mode="kfam_native", train=True)),
            ("isles2022", "val", dict(mode="kfam_resampled")),
            ("isles2022", "calib", dict(mode="kfam_native", protocol="flair5"))]
    for name, split, kw in cfgs:
        ds = KFamDataset(name, split, max_cases=2, **kw)
        for i in range(len(ds)):
            s = ds[i]
            validate_sample(s)
            check_kfam_sample(s)
            assert s["ref"] is s["sources"][s["ref_family"]] and s["aux"] is None and s["side"] == 0
            if kw["mode"] == "kfam_resampled":
                assert s["image"].shape == (len(s["families"]),) + tuple(s["ref"]["image"].shape[1:])
            else:
                assert s["image"] is None
            assert set(s["meta"]["conditions"]) == set(s["sources"])
            for c in s["meta"]["conditions"].values():
                assert {"thickness_mm", "orientation", "tilt_deg", "gap_mm", "profile", "exact_reslice", "spacing",
                        "registration"} <= set(c)


def test_split_roles_and_refusals():
    try:
        KFamDataset("isles2022", "test")
        raise AssertionError("test split must be refused")
    except PermissionError:
        pass
    ds = KFamDataset("isles2022", "test", allow_test=True, max_cases=1)  # allowed only explicitly (no data read here)
    assert len(ds) == 1
    try:
        KFamDataset("msd_task01", "val", protocol="c1")
        raise AssertionError("c1 is defined for calib/test only")
    except ValueError:
        pass
    try:
        KFamDataset("msd_task01", "train", protocol="thick5", train=True)
        raise AssertionError("training refuses evaluation protocols")
    except ValueError:
        pass
    for k in ("seq_dropout_p", "fixed_drop"):
        try:
            build_dataset({"dataset": "msd_task01", k: 0.5}, "train", True)
            raise AssertionError(f"{k} must be refused")
        except ValueError:
            pass
    try:
        build_dataset({"dataset": "msd_task01", "bogus_key": 1}, "train", True)
        raise AssertionError("unknown keys must raise")
    except ValueError:
        pass
    d = build_dataset({"dataset": "msd_task01", "mode": "kfam_resampled", "patch": [112, 112, 112],
                       "subset_dropout": "uniform", "max_cases": 2}, "train", True)
    assert d.train and d.mode == "kfam_resampled"
    man = json.loads((_ROOT / "data/splits/public_multimodal/msd_task01_v2.json").read_text())
    for role in ("train", "calib", "val"):
        assert len(KFamDataset("msd_task01", role)) == len(man["splits"][role])


def test_c1_exposure():
    ds = KFamDataset("msd_task01", "calib", protocol="c1", max_cases=2)
    assert len(ds) == 36
    cid = ds.case_ids[0]
    conds = ds.conditions(cid)
    assert len(conds) == 18 and conds == c1_conditions("msd_task01", cid)
    s = ds.get(cid, 13)
    assert s["meta"]["condition"] == conds[13]["level"] and s["meta"]["condition_k"] == 13
    assert set(s["meta"]["conditions"]["t2f"]) and s["meta"]["conditions"]["t2f"]["thickness_mm"] == conds[13]["thickness_mm"]
    # reference degraded (D-b): resampled copy on the reference grid + the genuine thick grid in ref_native
    assert "t1c" in conds[13]["sources"]
    rn = s["ref_native"]
    assert rn is not None and rn["image"].shape[1] < s["ref"]["image"].shape[1]
    assert s["meta"]["conditions"]["t1c"]["resampled_to_ref"] is True
    back = resample_to_ref(rn["image"][0], s["ref_native_to_ref"].numpy(), s["ref"]["image"].shape[1:])
    assert torch.allclose(back, s["ref"]["image"][0], atol=1e-5)
    s2 = ds.get(cid, 0)  # t2f only: reference untouched
    assert s2["ref_native"] is None and "resampled_to_ref" not in s2["meta"]["conditions"]["t1c"]


# ====================================================================================================================
# 4. Geometry
# ====================================================================================================================
def _sphere(shape, centre_xyz, r):
    z, y, x = np.indices(shape)
    return ((x - centre_xyz[0]) ** 2 + (y - centre_xyz[1]) ** 2 + (z - centre_xyz[2]) ** 2 <= r * r).astype(np.float32)


def test_degrade_warp_back_sphere():
    shape = (72, 80, 76)
    A = np.eye(4)
    A[:3, 3] = (-37.0, -40.0, -30.0)
    ball = _sphere(shape, (38, 40, 36), 16.0)
    worst = 1.0
    for orient in ("native", "axial", "coronal", "sagittal"):
        for tilt in (0.0, 10.0, 20.0):
            for t in (3.0, 5.0):
                d = degrade_source(ball, A, thickness_mm=t, orientation=orient, tilt_deg=tilt, offset_mm=0.7, mask=ball)
                to_thin = np.linalg.inv(A) @ d["affine"]
                back = resample_to_ref(torch.from_numpy(d["occ"]), to_thin, shape).numpy() > 0.5
                dc = _dice(back, ball > 0)
                worst = min(worst, dc)
                assert dc > 0.95, (orient, tilt, t, dc)
                assert d["exact_reslice"] == (tilt == 0.0)
    print(f"    worst sphere Dice {worst:.4f}")


def test_exact_reslice_is_permutation():
    rng = np.random.default_rng(0)
    img = rng.normal(size=(20, 24, 28)).astype(np.float32)
    A = np.eye(4)
    for orient, perm in (("native", lambda a: a), ("sagittal", lambda a: a.transpose(2, 0, 1)),
                         ("coronal", lambda a: a.transpose(1, 0, 2))):
        d = degrade_source(img, A, thickness_mm=1.0, orientation=orient, offset_mm=0.0)
        assert d["exact_reslice"]
        exp = perm(img)
        assert d["image"].shape == exp.shape, (orient, d["image"].shape, exp.shape)
        assert np.allclose(d["image"], exp, atol=1e-6), orient


def test_anchored_offset_matches_native_grid():
    """Slabs of a C1 condition on the cached (reoriented + cropped) grid sit on the same world planes as on the
    released grid (BraTS: LAS -> RAS flip)."""
    for name in ("brats2024_gli", "msd_task01"):
        ds = KFamDataset(name, "calib", protocol="c1", max_cases=1)
        cid = ds.case_ids[0]
        raw = PublicMultiSourceDataset(name, json.loads((_ROOT / f"data/splits/public_multimodal/{name}_v2.json")
                                                        .read_text())["data_root"],
                                       manifest=_ROOT / f"data/splits/public_multimodal/{name}_v2.json", split="calib")
        nat = raw.load(cid, subset=("t2f",))["sources"]["t2f"]
        from anvs.data.common import load_npz

        c = load_npz(cache_root() / name / cid / "t2f.npz")
        for cond in (c1_conditions(name, cid)[4], c1_conditions(name, cid)[5]):  # 7 mm tilt 0 / 10
            kw = cond["kwargs"]["t2f"]
            dn = degrade_source(nat["image"], nat["affine"], **kw)
            kw2 = dict(kw, offset_mm=anchored_offset(c["orig_affine"], tuple(c["orig_shape_zyx"]), c["affine"],
                                                      c["image"].shape, kw))
            dc = degrade_source(np.asarray(c["image"], np.float32), c["affine"], **kw2)
            un, uc = slice_normal(dn["affine"]), slice_normal(dc["affine"])
            wn = np.sort((dn["affine"][:3, 3] @ un) + np.arange(dn["image"].shape[0]) * (dn["affine"][:3, 2] @ un))
            wc = (dc["affine"][:3, 3] @ un) + np.arange(dc["image"].shape[0]) * (dc["affine"][:3, 2] @ un)
            # every cached slab centre is one of the native slab centres (same world planes)
            dist = np.abs(wc[:, None] - wn[None, :]).min(axis=1)
            assert dist.max() < 1e-3, (name, cond["level"], dist.max())
            assert abs(abs(float(un @ uc)) - 1) < 1e-9


def _no_aug_ds(name, mode="kfam_native", mismatch=False, aug=None):
    return KFamDataset(name, "train", mode=mode, train=True, max_cases=4, aug_params=aug or NOAUG,
                       mismatch_aug=({"p_sample": 1.0, "p_family": 1.0} if mismatch else False))


def test_src_to_ref_after_crop_world_corners():
    """Without spatial augmentation src_to_ref = inv(A_ref) M A_f exactly (M = registration world map)."""
    torch.manual_seed(0)
    ds = _no_aug_ds("isles2022")
    for i in range(len(ds)):
        s = ds[i]
        cid = s["case_id"]
        reg = json.loads((cache_root() / "isles2022" / cid / "src_to_ref.json").read_text())["flair"]
        M = np.asarray(reg["world_rigid"]) if s["meta"]["conditions"]["flair"]["registration"] == "rigid" else np.eye(4)
        A_r, A_f = s["ref"]["affine"].numpy(), s["sources"]["flair"]["affine"].numpy()
        Zf, Hf, Wf = s["sources"]["flair"]["image"].shape[1:]
        corners = np.array([[x, y, z, 1.0] for x in (0, Wf - 1) for y in (0, Hf - 1) for z in (0, Zf - 1)]).T
        p_world_ref = M @ A_f @ corners
        p_via_map = A_r @ s["src_to_ref"]["flair"].numpy() @ corners
        assert np.abs(p_world_ref - p_via_map).max() < 1e-6
        assert torch.equal(s["src_to_ref"]["adc"], torch.eye(4, dtype=torch.float64))
    ds = _no_aug_ds("brats2024_gli")
    s = ds[0]
    for f in s["families"]:  # D-c: same-grid families keep the identity after the crop
        assert torch.equal(s["src_to_ref"][f], torch.eye(4, dtype=torch.float64))
        assert s["sources"][f]["image"].shape == s["ref"]["image"].shape


def _content_dice(s, f) -> float:
    on_ref = resample_to_ref(s["sources"][f]["image"][0].abs().gt(0).float(), s["src_to_ref"][f].numpy(),
                             s["ref"]["image"].shape[1:]).numpy() > 0.5
    fov = resample_to_ref(torch.ones_like(s["sources"][f]["image"][0]), s["src_to_ref"][f].numpy(),
                          s["ref"]["image"].shape[1:]).numpy() > 0.99
    ref_nz = s["ref"]["image"][0].numpy() != 0
    return _dice(on_ref & fov, ref_nz & fov)


def test_src_to_ref_after_augmentation_content():
    """After crop + in-plane flip/rotation/scale (+ mismatch re-slicing) every family still lands on the reference
    anatomy: brain-mask Dice of the family mapped through src_to_ref vs the reference, inside the family FOV."""
    torch.manual_seed(1)
    worst = {}
    for name, mm in (("isles2022", False), ("brats2024_gli", True), ("msd_task01", True)):
        ds = KFamDataset(name, "train", mode="kfam_native", train=True, max_cases=4, aug_params=STRONG_AUG,
                         mismatch_aug=({"p_sample": 1.0, "p_family": 1.0} if mm else False))
        for i in range(len(ds)):
            s = ds[i]
            assert s["meta"]["aug"]["flip_lr"] and s["meta"]["aug"]["rot_deg"] != 0
            for f in s["sources"]:
                if f == s["ref_family"]:
                    continue
                dc = _content_dice(s, f)
                worst[name] = min(worst.get(name, 1.0), dc)
                assert dc > 0.85, (name, s["case_id"], f, dc, s["meta"]["mismatch"])
    print("    worst content Dice", {k: round(v, 3) for k, v in worst.items()})


def test_spatial_aug_label_consistency():
    """Region masks and the class map are warped with the reference image (nearest vs bilinear+0.5 agree)."""
    torch.manual_seed(2)
    ds = KFamDataset("msd_task01", "train", train=True, max_cases=3, aug_params=STRONG_AUG, mismatch_aug=False)
    for i in range(len(ds)):
        s = ds[i]
        cm = s["ref"]["class_map"][0].numpy()
        wt = s["ref"]["region_masks"][0].numpy()
        if wt.sum() > 50:
            assert _dice(wt > 0, np.isin(cm, (1, 2, 3))) > 0.95


def test_isles_adc_identity():
    for cid_dir in sorted((cache_root() / "isles2022").glob("sub-*"))[:300]:
        s2r = json.loads((cid_dir / "src_to_ref.json").read_text())
        assert s2r["adc"]["same_grid_as_ref"] is True and np.allclose(s2r["adc"]["affine_only"], np.eye(4))
    s = KFamDataset("isles2022", "val", max_cases=1)[0]
    assert torch.equal(s["src_to_ref"]["adc"], torch.eye(4, dtype=torch.float64))
    assert s["sources"]["adc"]["image"].shape == s["ref"]["image"].shape


# ====================================================================================================================
# 5. Resampled stack and parity
# ====================================================================================================================
def test_resampled_stack():
    ds = KFamDataset("brats2024_gli", "val", mode="kfam_resampled", max_cases=1)
    s = ds[0]
    for k, f in enumerate(s["families"]):  # coreg: identity maps -> exact copies
        assert torch.equal(s["image"][k], s["sources"][f]["image"][0])
        assert s["image"][k].max() > s["image"][k].min()
    w = apply_withhold(s, ("t1c", "t2w"))
    assert float(w["image"][1].abs().max()) == 0 and float(w["image"][2].abs().max()) == 0
    assert torch.equal(w["image"][0], s["image"][0]) and w["meta"]["subset"] == ("t1n", "t2f")
    assert "t1c" in w["sources"] and w["ref"] is s["ref"]  # withheld, not deleted
    assert float(s["image"][1].abs().max()) > 0  # the original sample is untouched
    ds2 = KFamDataset("brats2024_gli", "val", mode="kfam_resampled", max_cases=1, withhold=("t2f",))
    s2 = ds2[0]
    assert float(s2["image"][3].abs().max()) == 0 and s2["meta"]["withhold"] == ["t2f"]
    si = KFamDataset("isles2022", "val", mode="kfam_resampled", max_cases=2)
    for i in range(len(si)):
        x = si[i]
        for k in range(3):
            assert x["image"][k].max() > x["image"][k].min()
    sm = KFamDataset("isles2022", "val", mode="kfam_resampled", max_cases=1, outside_fov_fill="min")[0]
    x0 = si[0]
    assert sm["image"].shape == x0["image"].shape and float(sm["image"].min()) < 0 <= float(x0["image"][2].max())
    dd = KFamDataset("brats2024_gli", "val", mode="kfam_resampled", max_cases=1, input_families=("t2f",))[0]
    assert dd["image"].shape[0] == 1 and torch.equal(dd["image"][0], s["image"][3])


def test_resample_parity_scipy():
    """Torch ``resample_to_ref`` (engine path) == scipy ``geometry.resample_to_grid`` on a FLAIR -> DWI map."""
    s = KFamDataset("isles2022", "val", max_cases=1, mode="kfam_native")[0]
    fl = s["sources"]["flair"]
    m = s["src_to_ref"]["flair"].numpy()
    shp = tuple(s["ref"]["image"].shape[1:])
    t = resample_to_ref(fl["image"][0], m, shp).numpy()
    # scipy: src grid = flair voxels, dst grid = ref voxels; with affines A_src = I, A_dst = m^-1 ... use world form
    A_ref = s["ref"]["affine"].numpy()
    A_src = A_ref @ m  # flair voxel -> (ref-registered) world
    sp = resample_to_grid(fl["image"][0].numpy(), A_src, A_ref, shp, order=1)
    inner = np.zeros(shp, bool)
    inner[2:-2, 2:-2, 2:-2] = True
    rng = float(np.abs(sp).max())
    assert np.abs(t - sp)[inner].max() < 1e-3 * max(rng, 1.0), np.abs(t - sp)[inner].max()


# ====================================================================================================================
# 6. Protocols, mismatch, determinism
# ====================================================================================================================
def test_protocol_plans():
    fams = ("t1n", "t1c", "t2w", "t2f")
    p1 = protocol_plan("thick5", "msd_task01", "BRATS_001", fams, "t1c")
    p2 = protocol_plan("thick5", "msd_task01", "BRATS_001", fams, "t1c")
    assert p1 == p2 and "t1c" not in p1["kwargs"] and set(p1["kwargs"]) == {"t1n", "t2w", "t2f"}
    assert all(kw["thickness_mm"] == 5.0 and kw["tilt_deg"] == 0.0 and 0 <= kw["offset_mm"] < 5 for kw in p1["kwargs"].values())
    u = protocol_plan("unaligned", "brats2024_gli", "x", fams, "t1c")["kwargs"]
    assert u["t1n"]["orientation"] == "sagittal" and u["t2w"]["tilt_deg"] == 10.0 and u["t2f"]["thickness_mm"] == 6.0
    rng = np.random.default_rng(0)
    for _ in range(2000):
        mp = mismatch_draw(rng, fams, "t1c")
        assert "t1c" not in mp
        for kw in mp.values():
            assert 2.0 <= kw["thickness_mm"] <= 7.0 and 0.0 <= kw["tilt_deg"] <= 20.0
            assert 0 <= kw["offset_mm"] < kw["thickness_mm"] + kw["gap_mm"] + 1e-9


def test_eval_determinism():
    ds = KFamDataset("brats2024_gli", "calib", mode="kfam_resampled", protocol="unaligned", max_cases=1)
    a, b = ds[0], ds[0]
    assert torch.equal(a["image"], b["image"]) and a["meta"]["conditions"] == b["meta"]["conditions"]
    assert not a["meta"]["conditions"]["t2w"]["exact_reslice"] and a["meta"]["conditions"]["t1n"]["exact_reslice"]


def test_training_crop_shapes():
    torch.manual_seed(3)
    ds = KFamDataset("brats2024_gli", "train", train=True, max_cases=6)
    for i in range(len(ds)):
        s = ds[i]
        Z, H, W = s["ref"]["image"].shape[1:]
        assert 32 <= Z <= 48 and (H, W) == (160, 160)
    di = KFamDataset("isles2022", "train", train=True, max_cases=6)
    for i in range(len(di)):
        s = di[i]
        Z, H, W = s["ref"]["image"].shape[1:]
        assert H % 16 == 0 and W % 16 == 0 and (Z <= 40)


# ====================================================================================================================
def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    sel = argv[argv.index("-k") + 1] if "-k" in argv else ""
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_") and callable(v) and sel in k]
    fails = 0
    for k, fn in tests:
        t0 = time.time()
        try:
            fn()
            print(f"PASS {k} ({time.time() - t0:.1f}s)", flush=True)
        except Exception:  # noqa: BLE001
            fails += 1
            print(f"FAIL {k} ({time.time() - t0:.1f}s)\n{traceback.format_exc()}", flush=True)
    print(f"{len(tests) - fails}/{len(tests)} passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
