"""K-channel tensor baselines (HeMIS-K, RFNet-K, mmFormer-K, U-Net-K, DynUNet-K) and the K tensor engine path.

Run (repository root):  python -I tests/test_baselines_k.py        or   python -m pytest -q tests/test_baselines_k.py
(DynUNet checks need MONAI and are skipped without it.)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "tests"), str(ROOT / "src")):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import kfam_fake as KF  # noqa: E402
from anvs import losses as L  # noqa: E402
from anvs import train as T  # noqa: E402
import anvs.losses_regions  # noqa: E402,F401  (registers dice_ce_regions / dice_ce_mmfusion_k)
import anvs.models.baselines.hemis  # noqa: E402,F401
import anvs.models.baselines.mmformer  # noqa: E402,F401
import anvs.models.baselines.rfnet  # noqa: E402,F401
from anvs.models.baselines.mmfusion_common import draw_training_subset  # noqa: E402
from anvs.models import build_model  # noqa: E402

torch.set_num_threads(4)
KER = [[1, 3, 3], [1, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3]]
STR = [[1, 2, 2], [1, 2, 2], [2, 2, 2], [2, 2, 2]]


def _has_monai() -> bool:
    try:
        import monai  # noqa: F401
        return True
    except ImportError:
        return False


def _kcfg(model, loss, k=4, regions=("WT", "TC", "ET"), patch=(8, 32, 32), sd="none", extra=None):
    d = {"dataset": "fake_k4", "mode": "kfam_resampled", "patch": list(patch), "p_fg": 0.67, "subset_dropout": sd,
         "regions": list(regions)}
    d.update(extra or {})
    return {"model": model, "loss": loss, "data": d, "train": {}}


def _batch(layout="k4", n=2, **kw):
    ds = KF.FakeKFamDataset(layout=layout, mode="kfam_resampled", n_cases=n, **kw)
    return [ds[i] for i in range(n)]


def _models(k, R, n_cls):
    small = [4, 8, 8, 8, 8]
    out = {
        "unet3d_aniso": {"in_channels": k, "features": small, "kernels": KER, "pools": STR, "out_channels": R},
        "hemis_unet": {"in_channels": k, "features": small, "kernels": KER, "pools": STR, "out_channels": R},
        "rfnet": {"in_channels": k, "features": small, "kernels": KER, "strides": STR, "num_regions": n_cls,
                  "attn_hidden": 8, "out_channels": R, "prm_target": "class_map"},
        "mmformer": {"in_channels": k, "features": small, "kernels": KER, "strides": STR, "token_dim": 16,
                     "mlp_dim": 32, "heads": 2, "depth": 1, "dropout": 0.0, "pos_grid": [2, 2, 2], "out_channels": R},
    }
    if _has_monai():
        out["dynunet"] = {"in_channels": k, "spacing": [1.0, 1.0, 1.0], "plan_patch": [8, 32, 32], "max_pools": 3,
                          "filters": [4, 8, 8, 8], "out_channels": R}
    return out


LOSS_OF = {"unet3d_aniso": "dice_ce_regions", "dynunet": "dice_ce_regions", "hemis_unet": "dice_ce_mmfusion_k",
           "rfnet": "dice_ce_mmfusion_k", "mmformer": "dice_ce_mmfusion_k"}


def test_forward_backward_k4_r3_and_k3_r1():
    for layout, k, R, n_cls, regions in (("k4", 4, 3, 4, ("WT", "TC", "ET")), ("k3", 3, 1, 2, ("lesion",))):
        batch = _batch(layout)
        for name, params in _models(k, R, n_cls).items():
            torch.manual_seed(0)
            m = build_model({"name": name, "params": params}).train()
            cfg = _kcfg({"name": name, "params": params}, {"name": LOSS_OF[name], "params": {}}, k, regions,
                        sd="uniform" if name in ("unet3d_aniso", "dynunet") else "none")
            x, lb = T.tensor_batch(batch, cfg, T._divisor(m, cfg), True, np.random.default_rng(1))
            assert x.shape[1] == k, (name, x.shape)
            out = m(x)
            assert out["ref_logits"].shape[:2] == (2, R), (name, out["ref_logits"].shape)
            loss, parts = L.compute(out, lb, cfg)
            assert torch.isfinite(loss), (name, parts)
            loss.backward()
            g = sum(float(p.grad.abs().sum()) for p in m.parameters() if p.grad is not None)
            assert g > 0, name
            if name == "rfnet":
                assert "prm_loss" in parts and len(out["mm_prm_logits"]) == 5
                assert out["mm_prm_logits"][0].shape[1] == n_cls
            if name == "mmformer":
                assert "ds_loss" in parts and out["mm_ds_logits"][0].shape[1] == R
            if name in ("hemis_unet", "rfnet", "mmformer"):
                assert len(out.get("mm_sep_logits") or [None] * k) == k


def test_rfnet_prm_class_map_n_reg_4_and_5():
    for n_cls in (4, 5):
        p = _models(4, 3, n_cls)["rfnet"]
        torch.manual_seed(0)
        m = build_model({"name": "rfnet", "params": p}).train()
        batch = _batch("k4")
        if n_cls == 5:  # BraTS-like class map with an RC class 4 (trained as negative)
            for s in batch:
                cm = s["ref"]["class_map"].clone()
                cm[0, 0, :2, :2] = 4
                s["ref"]["class_map"] = cm
        cfg = _kcfg({"name": "rfnet", "params": p}, {"name": "dice_ce_mmfusion_k", "params": {}})
        x, lb = T.tensor_batch(batch, cfg, T._divisor(m, cfg), True, np.random.default_rng(2))
        out = m(x)
        loss, parts = L.compute(out, lb, cfg)
        assert torch.isfinite(loss) and parts["prm_loss"] > 0
        bad = dict(p, prm_target="binary", num_regions=4)
        try:
            build_model({"name": "rfnet", "params": bad})
        except ValueError:
            pass
        else:
            raise AssertionError("binary PRM with 4 regions must raise")


def test_mmformer_token_count_is_K_times_N():
    for k in (3, 4):
        p = _models(k, 1, 2)["mmformer"]
        m = build_model({"name": "mmformer", "params": p}).eval()
        seen = {}
        def _hook(mod, args):
            seen["tok"] = tuple(args[0].shape)  # returns None: inputs unchanged

        h = m.net.inter.register_forward_pre_hook(_hook)
        with torch.no_grad():
            m(torch.randn(1, k, 8, 32, 32))
        h.remove()
        assert seen["tok"] == (1, k * 2 * 2 * 2, 16), seen


def test_out_channels_of_unet_and_dynunet():
    for R in (1, 3):
        m = build_model({"name": "unet3d_aniso", "params": {"in_channels": 4, "features": [4, 8, 8, 8, 8],
                                                             "out_channels": R}})
        assert m(torch.randn(1, 4, 8, 32, 32))["ref_logits"].shape[1] == R
        if _has_monai():
            m = build_model({"name": "dynunet", "params": {"in_channels": 4, "spacing": [1, 1, 1],
                                                           "plan_patch": [8, 32, 32], "max_pools": 3,
                                                           "filters": [4, 8, 8, 8], "out_channels": R}})
            assert m(torch.randn(1, 4, 8, 32, 32))["ref_logits"].shape[1] == R


def _chi2_uniform(counts):
    c = np.asarray(counts, float)
    e = c.sum() / c.size
    return float(((c - e) ** 2 / e).sum())


# chi-square 0.999 quantiles: df 6 -> 22.46, df 14 -> 36.12
CHI2_999 = {6: 22.46, 14: 36.12}


def test_uniform_subset_law_numpy_and_torch():
    for K in (3, 4):
        n_sub = 2 ** K - 1
        rng = np.random.default_rng(0)
        cnt = np.zeros(n_sub + 1, int)
        for _ in range(100_000):
            keep = T.kfam_draw_subset([True] * K, rng)
            code = sum(1 << k for k, v in enumerate(keep) if v)
            assert code > 0
            cnt[code] += 1
        assert cnt[0] == 0 and _chi2_uniform(cnt[1:]) < CHI2_999[n_sub - 1], cnt
        torch.manual_seed(0)
        tc = np.zeros(n_sub + 1, int)
        av = torch.ones(5000, K, dtype=torch.bool)
        for _ in range(4):
            m = draw_training_subset(av)
            codes = (m.long() * (2 ** torch.arange(K))).sum(1)
            tc += np.bincount(codes.numpy(), minlength=n_sub + 1)
        assert tc[0] == 0 and _chi2_uniform(tc[1:]) < CHI2_999[n_sub - 1], tc
    # unavailable families are never drawn; one available family is kept
    rng = np.random.default_rng(1)
    for _ in range(200):
        keep = T.kfam_draw_subset([True, False, True, False], rng)
        assert any(keep) and not keep[1] and not keep[3]
    assert T.kfam_draw_subset([False, True, False, False], rng) == [False, True, False, False]


def test_kfam_tensor_batch_crop_dropout_refusals():
    batch = _batch("k4", missing={1: ["t2w"]})
    cfg = _kcfg({"name": "x"}, {"name": "dice_ce_regions"}, patch=(6, 24, 24), sd="uniform")
    # the cropped labels are the crop of the full labels at the same offset (image channel 1 = t1c is exact on the
    # reference grid: locate the crop by matching it)
    x, lb = T.tensor_batch(batch, cfg, (1, 8, 8), True, np.random.default_rng(3))
    assert x.shape[-3:] == (6, 24, 24)
    for s, s2, xi in zip(batch, lb, x):
        assert "sources" not in s2 and "image" not in s2
        rm, rm2 = s["ref"]["region_masks"], s2["ref"]["region_masks"]
        assert rm2.shape == (3, 6, 24, 24) and rm2.dtype == torch.uint8
        assert torch.equal(s2["ref"]["mask"], rm2[:1]) and s2["ref"]["class_map"].shape == (1, 6, 24, 24)
        full = s["image"]
        hit = None
        for z in range(full.shape[1] - 5):
            for y in range(full.shape[2] - 23):
                for xx in range(full.shape[3] - 23):
                    c = full[:, z:z + 6, y:y + 24, xx:xx + 24]
                    nz = xi.flatten(1).ne(0).any(1)
                    if torch.equal(c[nz], xi[nz]):
                        hit = (z, y, xx)
                        break
                if hit:
                    break
            if hit:
                break
        assert hit is not None
        z, y, xx = hit
        assert torch.equal(rm[:, z:z + 6, y:y + 24, xx:xx + 24], rm2)
    # uniform subset dropout never empties a sample and never re-activates the absent family (t2w of case 1)
    rng = np.random.default_rng(4)
    seen = set()
    for _ in range(300):
        x, _ = T.tensor_batch(batch, dict(cfg, data=dict(cfg["data"], patch=None)), (1, 8, 8), True, rng)
        nz = x.flatten(2).ne(0).any(-1)
        assert bool(nz.any(1).all())
        assert not bool(nz[1, 2])
        seen.add(tuple(nz[0].tolist()))
    assert len(seen) == 15
    # evaluation: no dropout, withheld families zeroed
    b2 = [dict(batch[0], meta=dict(batch[0]["meta"], withhold=["t1c", "t2f"]))]
    x, _ = T.tensor_batch(b2, cfg, (1, 8, 8), False)
    assert x.flatten(2).ne(0).any(-1)[0].tolist() == [True, False, True, False]
    # dedicated networks: data.input_families keeps those channels (also when the dataset already did it)
    cfg_d = _kcfg({"name": "x"}, {"name": "dice_ce_regions"}, extra={"input_families": ["t2f", "t1n"]})
    x, _ = T.tensor_batch(batch, cfg_d, (1, 8, 8), False)
    assert x.shape[1] == 2 and torch.equal(x[0, 0, :, :40, :40], batch[0]["image"][0])
    b3 = _batch("k4", input_families=["t1n", "t2f"])
    x3, _ = T.tensor_batch(b3, cfg_d, (1, 8, 8), False)
    assert x3.shape[1] == 2
    for bad in ({"seq_dropout_p": 0.5}, {"fixed_drop": "aux"}, {"subset_dropout": "half"}):
        c = _kcfg({"name": "x"}, {"name": "dice_ce_regions"}, extra=bad)
        try:
            T.tensor_batch(batch, c, (1, 8, 8), True, np.random.default_rng(0))
        except ValueError:
            continue
        raise AssertionError(f"{bad} must be refused in kfam_resampled")


def test_dice_ce_regions_R1_equals_dice_ce_and_per_region_mean():
    torch.manual_seed(0)
    batch = _batch("k3")
    lg = torch.randn(2, 1, 10, 40, 40)
    cfg = {"loss": {"name": "dice_ce_regions", "params": {"aux_weight": 1.0}}, "data": {"regions": ["lesion"]}}
    a, pa = L.compute({"ref_logits": lg}, batch, cfg)
    b, pb = L.compute({"ref_logits": lg, "aux_logits": None}, batch, {"loss": {"name": "dice_ce", "params": {}}})
    assert torch.equal(a, b), (float(a), float(b))
    batch4 = _batch("k4")
    lg4 = torch.randn(2, 3, 10, 40, 40)
    c4 = {"loss": {"name": "dice_ce_regions", "params": {}}, "data": {"regions": ["WT", "TC", "ET"]}}
    t, parts = L.compute({"ref_logits": lg4}, batch4, c4)
    per = []
    for c in range(3):
        sub = [dict(s, ref=dict(s["ref"], mask=s["ref"]["region_masks"][c:c + 1])) for s in batch4]
        v, _ = L.compute({"ref_logits": lg4[:, c:c + 1], "aux_logits": None}, sub,
                         {"loss": {"name": "dice_ce", "params": {}}})
        per.append(v)
    assert torch.allclose(t, torch.stack(per).mean(), atol=1e-6)
    assert set(parts) >= {"dice_WT", "dice_TC", "dice_ET", "seg"}
    try:
        L.compute({"ref_logits": lg4}, batch4, {"loss": {"name": "dice_ce_regions", "params": {"oops": 1}}})
    except ValueError:
        pass
    else:
        raise AssertionError("unknown loss params must raise")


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
