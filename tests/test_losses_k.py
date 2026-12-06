"""The tandem_k loss of ACORN-K.

Run: python -I tests/test_losses_k.py   (or pytest)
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

import torch  # noqa: E402

import kfam_fake as KF  # noqa: E402
import test_tandem_k as TK  # noqa: E402
from anvs import losses as L  # noqa: E402
from anvs import losses_tandem_k as LK  # noqa: E402

torch.set_num_threads(4)
P = {"pole_weight": 2.0, "pole_slices": 1, "occ_mid_weight": 0.2, "ssn_samples": 8, "occ_gate_weight": 0.3,
     "dice_weight": 1.0, "ce_weight": 1.0, "smooth": 1.0, "ds_weights": [0.5, 0.25], "w_occ": 1.0, "w_ssn": 1.0}


def _out(layout="k3", **kw):
    m = TK.model(layout).train()
    b = TK.samples(layout, **kw)
    torch.manual_seed(2)
    with torch.no_grad():
        out = m(b, drop="none")
    return out, b


def test_r1_terms_equal_the_tandem_terms():
    out, b = _out("k3")
    # the same tensors through the two-source 'tandem' loss: no raters, no aux grid, latent = ref logits
    out_vs = dict(out, latent_logits=out["ref_logits"], aux_logits=None, rater=None, aux_to_ref_eff=None)
    b_vs = [dict(s, aux=None) for s in b]
    for zc in (None, [0, 10]):
        bb = [dict(s, meta=dict(s["meta"], z_crop=zc)) for s in b]
        bv = [dict(s, meta=dict(s["meta"], z_crop=zc)) for s in b_vs]
        torch.manual_seed(5)
        lk, pk = L.compute(out, bb, {"loss": {"name": "tandem_k", "params": dict(P, aux_weight=1.0)}})
        torch.manual_seed(5)
        lv, pv = L.compute(out_vs, bv, {"loss": {"name": "tandem", "params": dict(P, w_consistency=0.2,
                                                                                    lambda_D=0.1)}})
        for k in ("seg_ref", "ds_seg_s2", "ds_seg_s4", "ds_seg", "occ", "occ_gate", "ssn_nll", "loss"):
            assert pk[k] == pv[k], (k, pk[k], pv[k])
        assert torch.equal(lk, lv)
        assert pk["dice_lesion"] == pv["dice_ref"] and pk["ce_lesion"] == pv["ce_ref"]


def test_per_region_means_and_pole_weights_per_region():
    out, b = _out("k4")
    cfg = {"loss": {"name": "tandem_k", "params": dict(P, w_occ=0.0, w_ssn=0.0, occ_gate_weight=0.0,
                                                       ds_weights=[0.0, 0.0])}}
    tot, parts = L.compute(out, b, cfg)
    per = []
    for c, r in enumerate(("WT", "TC", "ET")):
        o1 = dict(out, ref_logits=out["ref_logits"][:, c:c + 1], regions=(r,), occ_logits=None, ssn=None,
                  ds_logits=None)
        b1 = [dict(s, ref=dict(s["ref"], region_masks=s["ref"]["region_masks"][c:c + 1])) for s in b]
        t1, p1 = L.compute(o1, b1, cfg)
        assert p1[f"ce_{r}"] == parts[f"ce_{r}"] and p1[f"dice_{r}"] == parts[f"dice_{r}"]
        per.append(t1)
    assert torch.allclose(tot, torch.stack(per).mean(), atol=1e-6)
    # the pole weights act on each region's own poles (the ET ring is shorter in z than WT): BCE parts change
    cfg1 = {"loss": {"name": "tandem_k", "params": dict(cfg["loss"]["params"], pole_weight=1.0)}}
    _, q = L.compute(out, b, cfg1)
    for r in ("WT", "TC", "ET"):
        assert q[f"dice_{r}"] == parts[f"dice_{r}"] and q[f"ce_{r}"] != parts[f"ce_{r}"]
    w = {"loss": {"name": "tandem_k", "params": dict(cfg["loss"]["params"], region_weights=[2, 1, 1])}}
    tw, _ = L.compute(out, b, w)
    assert torch.allclose(tw, (2 * per[0] + per[1] + per[2]) / 4, atol=1e-6)


def test_finite_with_empty_et_and_unknown_keys_raise():
    out, b = _out("k4", no_et_cases=[0, 1])
    assert all(float(s["ref"]["region_masks"][2].sum()) == 0 for s in b)
    tot, parts = L.compute(out, b, {"loss": {"name": "tandem_k", "params": P}})
    assert math.isfinite(float(tot)) and "dice_ET" in parts
    tot.requires_grad_(False)
    try:
        L.compute(out, b, {"loss": {"name": "tandem_k", "params": {"w_consistency": 0.2}}})
    except ValueError:
        pass
    else:
        raise AssertionError("tandem-only key must raise")


def test_ref_seg_loss_equals_the_seg_part_and_grad_flows():
    m = TK.model("k4").train()
    b = TK.samples("k4")
    out = m(b, drop="none")
    cfg = {"loss": {"name": "tandem_k", "params": P}}
    _, parts = L.compute(out, b, cfg)
    s = LK.ref_seg_loss(out, b, cfg)
    assert abs(float(s) - parts["seg_ref"]) < 1e-6
    from anvs import distill as XD
    s2 = XD.ref_seg_loss(out, b, cfg, idx=[1])
    s1 = LK.ref_seg_loss(out, b, cfg, idx=[1])
    assert torch.equal(s1, s2)
    s.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in m.latent_head.parameters())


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
