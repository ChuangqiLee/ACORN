"""FusionBlockK, the K-source fusion block of ACORN-K on the reference grid.

Run: python -I tests/test_fusion_block_k.py   (or pytest)
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "tests"), str(ROOT / "src")):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import torch  # noqa: E402

from anvs.models.tandem.wsa import FusionBlock  # noqa: E402
from anvs.models.tandem.wsa_k import FusionBlockK, subset_code, subset_from_code  # noqa: E402

torch.set_num_threads(2)
FAMS = ("a", "b", "c", "d")
C = 6


def _inputs(fams, present, seed=0, B=2, shape=(3, 5, 6), zoff=True):
    g = torch.Generator().manual_seed(seed)
    feats = {f: (torch.randn(B, C, *shape, generator=g) if f in present else None) for f in fams}
    valid = {f: (torch.rand(B, 1, *shape, generator=g) if f in present else None) for f in fams}
    zo = {f: (torch.rand(B, 1, *shape, generator=g) * 0.5 if (f in present and zoff) else None) for f in fams}
    return feats, valid, zo


def _codes(fams, present, B=2):
    return torch.full((B,), subset_code(fams, present), dtype=torch.long)


def _randomise(block, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in block.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.3)


def _slot(x, v, a):
    return x * v + a.view(1, -1, 1, 1, 1) * (1.0 - v)


def test_init_base_is_present_mean_for_both_gates():
    for present in (("a", "c"), ("a", "b", "d"), FAMS):
        feats, valid, zo = _inputs(FAMS, present)
        outs = {}
        for gate in ("none", "reliability"):
            torch.manual_seed(0)
            blk = FusionBlockK(C, FAMS, zoff_channel=True, gate=gate)
            with torch.no_grad():
                blk.proj.weight.zero_()  # isolate the base: out = base + sigmoid(0) * 0
                for f in FAMS:
                    blk.absent[f].copy_(torch.randn(C))
            outs[gate] = blk(feats, valid, _codes(FAMS, present), zo)
            mean = sum(_slot(feats[f], valid[f], blk.absent[f]) for f in present) / len(present)
            assert torch.allclose(outs[gate], mean, atol=1e-6), gate
        # with identical random projections the two gates agree at init (reliability convs are zero)
        torch.manual_seed(0)
        b1 = FusionBlockK(C, FAMS, zoff_channel=True, gate="none")
        torch.manual_seed(0)
        b2 = FusionBlockK(C, FAMS, zoff_channel=True, gate="reliability")
        b2.load_state_dict({**b2.state_dict(), **b1.state_dict()})
        y1, y2 = b1(feats, valid, _codes(FAMS, present), zo), b2(feats, valid, _codes(FAMS, present), zo)
        assert torch.allclose(y1, y2, atol=1e-6)


def test_one_present_family_gets_weight_one_exactly():
    feats, valid, zo = _inputs(FAMS, ("c",))
    blk = FusionBlockK(C, FAMS, zoff_channel=True)
    _randomise(blk)
    with torch.no_grad():
        blk.proj.weight.zero_()
        blk.proj.bias.zero_()
    y = blk(feats, valid, _codes(FAMS, ("c",)), zo)
    v = valid["c"]
    sl = feats["c"] * v + blk.absent["c"].view(1, -1, 1, 1, 1) * (1.0 - v)
    # out = slot + sigmoid(g) * v_ with v_ = 0 here, so out must be the slot itself
    assert torch.equal(y, sl)


def test_absent_families_get_no_gradient_through_r():
    present = ("a", "d")
    feats, valid, zo = _inputs(FAMS, present)
    blk = FusionBlockK(C, FAMS, zoff_channel=True)
    _randomise(blk)
    blk(feats, valid, _codes(FAMS, present), zo).square().sum().backward()
    for f in FAMS:
        gw = blk.rel[f].weight.grad
        if f in present:
            assert gw is not None and float(gw.abs().sum()) > 0
        else:
            assert gw is None or float(gw.abs().sum()) == 0.0
    # absent slots still receive the absent-embedding gradient through the projection
    assert blk.absent["b"].grad is not None and float(blk.absent["b"].grad.abs().sum()) > 0


def _permuted_block(blk, perm_fams):
    """Same block with the families in another canonical order (weights re-laid out accordingly)."""
    K = len(blk.families)
    nb = FusionBlockK(C, perm_fams, zoff_channel=blk.zoff_channel, gate=blk.gate,
                      avail_embed_mode=blk.embed_mode)
    old = list(blk.families)
    src = [old.index(f) for f in perm_fams]  # new position k <- old position src[k]
    with torch.no_grad():
        W = blk.proj.weight
        cols = []
        for k in range(K):
            cols.append(W[:, blk.col_slot(src[k])])
        for k in range(K):
            cols.append(W[:, blk.col_valid(src[k]):blk.col_valid(src[k]) + 1])
        if blk.zoff_channel:
            for k in range(K):
                cols.append(W[:, blk.col_zoff(src[k]):blk.col_zoff(src[k]) + 1])
        cols.append(W[:, blk.col_embed()])
        nb.proj.weight.copy_(torch.cat(cols, 1))
        nb.proj.bias.copy_(blk.proj.bias)
        for f in perm_fams:
            nb.absent[f].copy_(blk.absent[f])
            nb.rel[f].load_state_dict(blk.rel[f].state_dict())
        # embedding rows: new code c' (bits over perm_fams) <- old code of the same family set
        for c_new in range(1, 2 ** K):
            fs = subset_from_code(perm_fams, c_new)
            c_old = subset_code(old, fs)
            nb.avail.weight[c_new - 1].copy_(blk.avail.weight[c_old - 1])
    return nb


def test_family_permutation_equivariance():
    blk = FusionBlockK(C, FAMS, zoff_channel=True)
    _randomise(blk, 3)
    for perm in (("d", "a", "c", "b"), ("b", "c", "d", "a")):
        nb = _permuted_block(blk, perm)
        for present in (("a",), ("b", "d"), ("a", "b", "c"), FAMS):
            feats, valid, zo = _inputs(FAMS, present, seed=7)
            y1 = blk(feats, valid, _codes(FAMS, present), zo)
            y2 = nb(feats, valid, _codes(perm, present), zo)
            assert torch.allclose(y1, y2, atol=1e-5), (perm, present, float((y1 - y2).abs().max()))


def test_embedding_index_is_code_minus_one_and_additive_mode():
    blk = FusionBlockK(C, FAMS)
    codes = torch.tensor([1, 5, 15, 8])
    assert torch.equal(blk.embed(codes), blk.avail.weight[codes - 1])
    assert blk.avail.num_embeddings == 15
    add = FusionBlockK(C, FAMS, avail_embed_mode="additive")
    assert add.avail.num_embeddings == 4
    e = add.embed(torch.tensor([5]))  # families a and c
    assert torch.allclose(e[0], add.avail.weight[0] + add.avail.weight[2])
    for bad in (0, 16):
        try:
            blk.embed(torch.tensor([bad]))
        except ValueError:
            continue
        raise AssertionError("invalid code must raise")
    assert [subset_code(FAMS, s) for s in (("a",), ("b", "d"), FAMS)] == [1, 10, 15]
    assert subset_from_code(FAMS, 10) == ("b", "d")


def test_k2_block_mapped_from_vs_fusionblock_gives_the_dual_output():
    torch.manual_seed(0)
    vs = FusionBlock(C, use_avail_embed=True, zoff_channel=True, gate="reliability")
    _randomise(vs, 5)
    fam = ("t1", "t2")
    kb = FusionBlockK(C, fam, zoff_channel=True, gate="reliability")
    with torch.no_grad():
        W = vs.proj.weight  # two-source layout: [slot_t1, slot_t2, valid_t1, valid_t2, zoff(aux), embed(3 rows)]
        z = torch.zeros_like(W[:, :1])
        # the single two-source zoff channel carries the aux (t2) offset; the ref (t1) has none
        kb.proj.weight.copy_(torch.cat([W[:, :2 * C], W[:, 2 * C:2 * C + 2], z, W[:, 2 * C + 2:2 * C + 3],
                                        W[:, 2 * C + 3:]], 1))
        kb.proj.bias.copy_(vs.proj.bias)
        for f in fam:
            kb.absent[f].copy_(vs.absent[f])
            kb.rel[f].load_state_dict(vs.rel[f].state_dict())
        # two-source avail index 0 = both, 1 = t1 only, 2 = t2 only; K codes: t1 = 1, t2 = 2, both = 3
        kb.avail.weight.copy_(vs.avail.weight[[1, 2, 0]])
    g = torch.Generator().manual_seed(9)
    x1, x2 = torch.randn(2, C, 3, 5, 6, generator=g), torch.randn(2, C, 3, 5, 6, generator=g)
    v1, v2 = torch.ones(2, 1, 3, 5, 6), torch.rand(2, 1, 3, 5, 6, generator=g)
    zo = torch.rand(2, 1, 3, 5, 6, generator=g) * 0.5
    y_vs = vs({"t1": x1, "t2": x2}, {"t1": v1, "t2": v2}, torch.zeros(2, dtype=torch.long), zo)
    y_k = kb({"t1": x1, "t2": x2}, {"t1": v1, "t2": v2}, torch.full((2,), 3, dtype=torch.long),
             {"t1": None, "t2": zo})
    assert torch.allclose(y_vs, y_k, atol=1e-5), float((y_vs - y_k).abs().max())


def test_bf16_autocast_cpu():
    feats, valid, zo = _inputs(FAMS, ("a", "b", "d"))
    blk = FusionBlockK(C, FAMS, zoff_channel=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = blk(feats, valid, _codes(FAMS, ("a", "b", "d")), zo)
    assert torch.isfinite(y.float()).all()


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
