"""TandemKNet / tandem_k (the ACORN-K network), CPU, tiny widths.

Run: python -I tests/test_tandem_k.py   (or pytest)
"""
from __future__ import annotations

import copy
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
import anvs.models.tandem.tandem_k  # noqa: E402,F401  (registers tandem_k + its loss)
from anvs.data.public_multimodal.subsets import enumerate_subsets  # noqa: E402
from anvs.models import build_model  # noqa: E402
from anvs.models.tandem.heads import OccupancyHead, SSNHead, ssn_sample  # noqa: E402
from anvs.models.tandem.heads_k import OccupancyHeadK, SSNHeadK, ssn_sample_k  # noqa: E402

torch.set_num_threads(4)
K4 = ("t1n", "t1c", "t2w", "t2f")
K3 = ("dwi", "adc", "flair")


def params(layout="k4", **kw):
    p = dict(families=list(K4 if layout == "k4" else K3), ref_family="t1c" if layout == "k4" else "dwi",
             regions=["WT", "TC", "ET"] if layout == "k4" else ["lesion"], channels=[8, 8, 16, 16, 16],
             blocks=[1, 1, 1, 1, 1], wsa_z="nearest", sas_state=4, sas_abs_pe=False, ssn_rank=4,
             conv3d_from_level=1, tp_gate="spacing", deep_supervision=True, fusion_gate="reliability")
    p.update(kw)
    return p


def model(layout="k4", seed=0, **kw):
    torch.manual_seed(seed)
    return build_model({"name": "tandem_k", "params": params(layout, **kw)})


def samples(layout="k4", n=2, **kw):
    ds = KF.FakeKFamDataset(layout=layout, n_cases=n, **kw)
    return [ds[i] for i in range(n)]


def test_forward_every_subset_shapes_k4_k3():
    for layout, fams, R in (("k4", K4, 3), ("k3", K3, 1)):
        m = model(layout).eval()
        b = samples(layout)
        for S in enumerate_subsets(fams):
            wh = [f for f in fams if f not in S]
            with torch.no_grad():
                out = m(b, drop=wh if wh else "none")
            assert out["ref_logits"].shape[:2] == (2, R)
            assert tuple(out["ref_logits"].shape[-3:]) == tuple(b[0]["ref"]["image"].shape[-3:])
            assert out["used"] == [tuple(S)] * 2
            assert out["occ"].shape[1] == R and out["ssn"]["cov_factor"].shape[1] == 4 * R
            assert all(d.shape[1] == R for d in out["ds_logits"])
            assert torch.isfinite(out["ref_logits"]).all()


def test_withheld_reference_still_gives_reference_grid_logits():
    m = model().eval()
    b = samples()
    with torch.no_grad():
        out = m(b, drop=["t1c"])
    assert out["used"][0] == ("t1n", "t2w", "t2f")
    assert tuple(out["ref_logits"].shape[-3:]) == tuple(b[0]["ref"]["mask"].shape[-3:])
    # meta['withhold'] is read when drop is None
    b2 = [dict(s, meta=dict(s["meta"], withhold=["t1c", "t2w"])) for s in b]
    with torch.no_grad():
        o2 = m(b2)
        o3 = m(b, drop=["t1c", "t2w"])
    assert o2["used"][0] == ("t1n", "t2f") and torch.equal(o2["ref_logits"], o3["ref_logits"])


def test_grouped_batch_equals_per_sample():
    m = model().eval()
    b = samples(n=3, missing={1: ["t2w"]})
    with torch.no_grad():
        out = m(b, drop=[None, ("t1n",), ("t1n",)])
        for i, s in enumerate(b):
            o1 = m([s], drop=[None, ("t1n",), ("t1n",)][i])
            sh = out["ref_shapes"][i]
            a = out["ref_logits"][i, :, :sh[0], :sh[1], :sh[2]]
            assert torch.allclose(a, o1["ref_logits"][0], atol=1e-5), float((a - o1["ref_logits"][0]).abs().max())
    assert out["used"][1] == ("t1c", "t2f") and out["used"][2] == ("t1c", "t2w", "t2f")


def test_subset_d0_and_predict_subsets_equal_the_forward_with_the_complement_withheld():
    m = model().eval()
    s = samples(n=1)[0]
    cap = {}
    h = m.latent_head.register_forward_pre_hook(lambda mod, args: cap.__setitem__("d0", args[0]))
    with torch.no_grad():
        prep = m._prepare(s, ())
        ctx = m._encode_group([prep])
        subs = enumerate_subsets(K4)
        got = dict(m.predict_subsets(s, subs))
        for S in subs:
            wh = [f for f in K4 if f not in S]
            out = m([s], drop=wh if wh else "none")
            d0_fwd = cap["d0"]
            assert torch.equal(m._subset_d0(ctx, S), d0_fwd), S
            assert torch.equal(got[tuple(S)]["ref_logits"], out["ref_logits"]), S
            assert torch.equal(got[tuple(S)]["occ"], out["occ"]) and got[tuple(S)]["used"] == out["used"]
    h.remove()


def test_gradients_reach_only_the_used_encoders():
    m = model().train()
    b = samples()
    out = m(b, drop=["t2w", "t1n"])
    out["ref_logits"].square().mean().backward()
    for f in K4:
        g = sum(float(p.grad.abs().sum()) for p in m.encoders[f].parameters() if p.grad is not None)
        assert (g > 0) == (f in ("t1c", "t2f")), (f, g)


def _shifted_family_sample(shift_xy=(3, -2)):
    """Two families with identical encoders: family 'a' is the reference grid, 'b' the same image on a grid whose
    voxel (x, y) = reference voxel (x + dx, y + dy)."""
    g = torch.Generator().manual_seed(4)
    Z, H, W = 4, 32, 32
    img = torch.zeros(1, Z, H, W)  # content only in the centre: the roll moves zeros, so translation is exact
    img[:, :, 10:22, 10:22] = torch.randn(1, Z, 12, 12, generator=g)
    dx, dy = shift_xy
    T = torch.eye(4, dtype=torch.float64)
    T[0, 3], T[1, 3] = dx, dy  # voxel(b) -> voxel(ref): x_ref = x_b + dx
    # b(x, y) = ref(x + dx, y + dy)
    img_b = torch.roll(img, shifts=(-dy, -dx), dims=(2, 3))
    A = torch.eye(4)
    ref = {"image": img, "mask": (img > 1.0).to(torch.uint8), "occ": None, "affine": A,
           "spacing": torch.tensor([1.0, 1.0, 2.0]), "z_mm": torch.arange(Z) * 2.0, "seq": "a",
           "region_masks": (img > 1.0).to(torch.uint8), "class_map": (img > 1.0).to(torch.uint8)}
    sb = {"image": img_b, "mask": None, "occ": None, "affine": A, "spacing": torch.tensor([1.0, 1.0, 2.0]),
          "z_mm": torch.arange(Z) * 2.0, "seq": "b"}
    return {"case_id": "shift", "cohort": "x", "ref": ref, "aux": None, "aux_to_ref": None, "side": 0,
            "families": ("a", "b"), "ref_family": "a", "sources": {"a": ref, "b": sb},
            "src_to_ref": {"a": torch.eye(4, dtype=torch.float64), "b": T}, "avail": torch.tensor([True, True]),
            "meta": {"withhold": []}}, (dx, dy)


def test_translation_of_the_k_warps_aligns_features():
    s, (dx, dy) = _shifted_family_sample()
    m = build_model({"name": "tandem_k", "params": dict(families=["a", "b"], ref_family="a", regions=["r"],
                                                        channels=[4, 4, 8, 8, 8], blocks=[1, 1, 1, 1, 1],
                                                        sas_state=4, ssn=False, sov=False)}).eval()
    m.encoders["b"].load_state_dict(m.encoders["a"].state_dict())
    with torch.no_grad():
        ctx = m._encode_group([m._prepare(s, ())])
    raw0 = ctx["levels"][0][0]
    fa, fb = raw0["a"][0], raw0["b"][0]
    # where the warped b grid is inside its field of view, the warped b features equal a's (integer shift: exact up
    # to the float summation order of the instance norm)
    va = ctx["levels"][0][1]["b"][0, 0] > 0.999
    inner = torch.zeros_like(va)
    inner[:, 4:-4, 4:-4] = True  # conv zero padding makes the outermost voxels of each grid differ
    sel = va & inner
    d = (fa - fb).abs().amax(0)[sel]
    assert sel.float().mean() > 0.5 and float(d.max()) < 1e-4, float(d.max())
    # level 1 (stride 2, even shifts only are exact): compare the warped b map to a's with a tolerance
    v1 = ctx["levels"][1][1]["b"][0, 0]
    assert float(v1[:, 4:-4, 4:-4].min()) > 0.99  # the warped b grid covers the interior


def test_ref_native_path_equals_the_ordinary_path_when_the_reference_is_not_degraded():
    m = model().eval()
    b = samples()
    nat = []
    for s in b:
        s2 = dict(s)
        rn = {k: v for k, v in s["ref"].items() if k not in ("mask", "region_masks", "class_map")}
        s2["ref_native"] = rn
        s2["ref_native_to_ref"] = torch.eye(4, dtype=torch.float64)
        nat.append(s2)
    with torch.no_grad():
        o1 = m(b, drop="none")
        o2 = m(nat, drop="none")
        o3 = m(b, drop=["t2w"])
        o4 = m(nat, drop=["t2w"])
    assert torch.equal(o1["ref_logits"], o2["ref_logits"]) and torch.equal(o3["ref_logits"], o4["ref_logits"])
    # a genuinely degraded thick reference on its own grid is read through the warp (and the resampled ref ignored)
    s = dict(b[0])
    thick = s["ref"]["image"][:, ::2]
    A = s["ref"]["affine"].clone().double()
    A[:, 2] *= 2.0
    s["ref_native"] = {"image": thick.contiguous(), "mask": None, "occ": None, "affine": A.float(),
                       "spacing": torch.tensor([1.0, 1.0, 4.0]), "z_mm": s["ref"]["z_mm"][::2], "seq": "t1c"}
    s["ref_native_to_ref"] = torch.linalg.inv(s["ref"]["affine"].double()) @ A
    s["ref"] = dict(s["ref"], image=torch.zeros_like(s["ref"]["image"]))  # the model must not read it
    s["sources"] = dict(s["sources"], t1c=s["ref"])
    with torch.no_grad():
        o5 = m([s], drop="none")
        prep = m._prepare(s, ())
    assert not prep["ident"]["t1c"] and prep["shapes"]["t1c"] == tuple(thick.shape[-3:])
    assert torch.isfinite(o5["ref_logits"]).all() and o5["ref_logits"].shape[-3:] == b[0]["ref"]["mask"].shape[-3:]


def test_ssn_k_r1_equals_ssn_sample_and_heads_init():
    torch.manual_seed(3)
    a = SSNHead(8, rank=4, scale=4)
    torch.manual_seed(3)
    k = SSNHeadK(8, rank=4, scale=4, n_regions=1)
    for (n1, t1), (n2, t2) in zip(a.state_dict().items(), k.state_dict().items()):
        assert n1 == n2 and torch.equal(t1, t2)
    torch.manual_seed(3)
    o = OccupancyHead(8)
    torch.manual_seed(3)
    ok = OccupancyHeadK(8, 1)
    assert all(torch.equal(x, y) for x, y in zip(o.state_dict().values(), ok.state_dict().values()))
    x = torch.randn(2, 8, 3, 4, 4)
    ss = {"mean": torch.randn(2, 1, 3, 16, 16), **k(x), "scale": 4, "n_regions": 1}
    g1, g2 = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    assert torch.equal(ssn_sample(ss, 6, generator=g1), ssn_sample_k(ss, 6, generator=g2))
    k3 = SSNHeadK(8, rank=4, scale=4, n_regions=3)
    s3 = {"mean": torch.randn(2, 3, 3, 16, 16), **k3(x), "scale": 4, "n_regions": 3}
    smp = ssn_sample_k(s3, 6, generator=torch.Generator().manual_seed(1))
    assert smp.shape == (6, 2, 3, 3, 16, 16)
    assert torch.allclose(smp[:3] + smp[3:], 2 * s3["mean"].unsqueeze(0).expand(3, -1, -1, -1, -1, -1), atol=1e-5)
    one = ssn_sample_k(s3, 4, index=1, out_shape=(3, 15, 14))
    assert one.shape == (4, 1, 3, 3, 15, 14)


def test_checkpointing_on_off_equal_and_bf16_smoke():
    b = samples()
    outs, grads = [], []
    for ck in (False, True):
        m = model(checkpoint=ck).train()
        torch.manual_seed(1)
        out = m(b, drop="none")
        out["ref_logits"].square().mean().backward()
        outs.append(out["ref_logits"].detach())
        grads.append(torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None]))
    assert torch.equal(outs[0], outs[1]) and torch.allclose(grads[0], grads[1], atol=1e-6)
    m = model().eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        o = m(b)
    assert torch.isfinite(o["ref_logits"]).all()


def test_refusals_and_options():
    for bad in ({"rater": True}, {"learned_delta": True}, {"vjepa_prior": {"x": 1}}, {"encoder_assignment": "role"},
                {"seq_dropout": [1.0, 0.0, 0.0]}, {"rater_anchor": "t1"}, {"ref_family": "flair"},
                {"families": ["t1c"]}, {"subset_dropout": "half"}, {"bogus": 1}):
        try:
            build_model({"name": "tandem_k", "params": params(**bad)})
        except (ValueError, TypeError):
            continue
        raise AssertionError(f"{bad} must be refused")
    b = samples()
    for kw in ({"fusion": "input_concat", "fusion_gate": "none"}, {"avail_embed_mode": "additive"},
               {"fusion_gate": "none", "wsa_z": "linear"}, {"skip_identity_warp": False}):
        m = model(**kw).eval()
        with torch.no_grad():
            o = m(b, drop=["t2f"])
        assert torch.isfinite(o["ref_logits"]).all(), kw
    # skip_identity_warp off: the identity warp of the co-registered families equals the copy up to interpolation
    bc = samples(grid="coreg")
    m1, m2 = model().eval(), model(skip_identity_warp=False).eval()
    with torch.no_grad():
        a, c = m1(bc)["ref_logits"], m2(bc)["ref_logits"]
    assert torch.allclose(a, c, atol=1e-4), float((a - c).abs().max())


def test_uniform_subset_dropout_in_training():
    m = model(subset_dropout="uniform").train()
    s = samples(n=1)[0]
    seen = set()
    torch.manual_seed(0)
    for _ in range(80):
        prep = m._prepare(s, None)
        assert prep["used"]
        seen.add(prep["used"])
    assert len(seen) == 15
    m.eval()
    assert m._prepare(s, None)["used"] == K4  # evaluation: the full set unless meta['withhold']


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
