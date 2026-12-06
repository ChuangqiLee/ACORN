"""Write configs/exp/K_<dataset>_<method>.yaml for the K-family experiments. The shared training budget is in
configs/base_public.yaml; only model / loss / data specifics are set here.

    python3 results/analysis/kfam/jobs/make_k_configs.py [--force] [--only K_<ds>_<method> ...] [--out DIR]

(--out writes into another directory, e.g. to diff a regeneration against configs/exp; --only restricts the ids.)

Methods per dataset (seed 2026 unless suffixed): acorn_k (ACORN-K: TandemKNet with cross-input distillation),
unet_k (dropout 3D U-Net), dynunet_k, hemis_k, rfnet_k, mmformer_k; second seeds (_s2, 2027) for acorn_k, unet_k,
hemis_k, rfnet_k, mmformer_k; unet_k_full = unet_k trained on the full set only (data.subset_dropout: none),
everything else identical; dedicated subset U-Nets (one per non-empty subset, 10 000 iterations, small widths).
The generator also defines further variants and datasets; only the BraTS 2024 GLI configs are shipped in configs/exp.
BraTS 2024 GLI uses split v2 and the fixed validation subset of val_subsets_v2.json.
"""
import argparse
import itertools
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "configs" / "exp"
DS = {
    "brats2024_gli": {"families": ["t1n", "t1c", "t2w", "t2f"], "ref": "t1c", "regions": ["WT", "TC", "ET"],
                      "n_cls": 5, "epochs": 80, "patch": [112, 112, 112], "spacing": [1.0, 1.0, 1.0],
                      "tensor_crop": [144, 144, 144], "protocols": ["coreg", "thick5", "unaligned"]},
    "msd_task01": {"families": ["t1n", "t1c", "t2w", "t2f"], "ref": "t1c", "regions": ["WT", "TC", "ET"],
                   "n_cls": 4, "epochs": 80, "patch": [112, 112, 112], "spacing": [1.0, 1.0, 1.0],
                   "tensor_crop": [144, 144, 144], "protocols": ["coreg", "thick5", "unaligned"]},
    "isles2022": {"families": ["dwi", "adc", "flair"], "ref": "dwi", "regions": ["lesion"], "n_cls": 2,
                  "epochs": 40, "patch": [64, 128, 128], "spacing": [2.0, 2.0, 2.0],
                  # tensor_crop = patch: the dataset pads images AND labels symmetrically to the patch before
                  # augmentation (as BraTS)
                  "tensor_crop": [64, 128, 128],
                  "protocols": ["native"]},
}
K3 = [[3, 3, 3]] * 5
S2 = [[2, 2, 2]] * 4
TANDEM_BODY = dict(channels=[32, 64, 128, 256, 320], blocks=[1, 2, 2, 3, 4], tp_conv=True, decoder_convs=2,
                   fusion="wsa", wsa_z="nearest", avail_embed=True, avail_embed_mode="subset", sas="ssm",
                   sas_levels=[3, 4], sas_depth=1, sas_state=16, sas_expand=1.0, sas_spacing_aware=True,
                   sas_discretization="zoh", sas_abs_pe=False, s_ref=6.5, sas_chunk=16, dt_min=0.02, dt_max=0.5,
                   sov=True, ssn=True, ssn_rank=10, ssn_scale=4, side=False, index_order="xyz", checkpoint=True,
                   conv3d_from_level=1, tp_gate="spacing", deep_supervision=True, fusion_gate="reliability",
                   subset_dropout="none", skip_identity_warp=True)
TANDEM_LOSS = dict(w_ref=1.0, dice_weight=1.0, ce_weight=1.0, smooth=1.0, w_occ=1.0, occ_interior=0.9, occ_margin=0.0,
                   occ_mid_weight=0.2, w_ssn=1.0, ssn_samples=16, ds_weights=[0.5, 0.25], pole_weight=2.0,
                   pole_slices=1)
CXD = dict(p=0.75, weight=0.5, modes=["subset"], loss="bce_dice", vol_weight=0.5, vol_eps_ml=0.1,
           vol_roi_dilate=[1, 3, 3], hinge_weight=0.5, hinge_margin=0.05)
SEEDS = {"": 2026, "_s2": 2027, "_s3": 2028}
#: full-set-only control runs
AMENDMENT2 = ("unet_k_full",)
#: fixed in-training validation subsets, drawn once (make_val_subsets.py)
VALSUB_PATH = "results/analysis/kfam/val_subsets_v2.json"
VALSUB = json.loads((ROOT / VALSUB_PATH).read_text())
#: split version and validation subset per dataset (BraTS 2024 GLI: v2 / val_subsets_v2.json)
SPLIT_VERSION = {"brats2024_gli": "v2", "msd_task01": "v3", "isles2022": "v3"}
VALSUB_PATHS = {"brats2024_gli": VALSUB_PATH, "msd_task01": "results/analysis/kfam/val_subsets_v3.json",
                "isles2022": VALSUB_PATH}
VALSUBS = {ds: json.loads((ROOT / p).read_text()) for ds, p in VALSUB_PATHS.items()}


class _NoAlias(yaml.SafeDumper):
    def ignore_aliases(self, data):
        return True


def _family(method):
    if method.startswith("acorn_k_nocxd") or method.startswith("acorn_k_concat"):
        return "ablation"
    return "novel" if method.startswith("acorn_k") else "baseline"


def common(ds, d, method, seed, hyp):
    return {"base": "configs/base_public.yaml", "exp_id": f"K_{ds}_{method}", "name": f"{method} on {ds} (seed {seed})",
            "family": _family(method), "parent_id": None, "hypothesis_en": hyp, "hypothesis_zh": "",
            "data": {"dataset": ds, "split_version": SPLIT_VERSION[ds], "regions": d["regions"]},
            "train": {"epochs": d["epochs"], "seed": seed, "val_every": 4, "early_stop_patience": 20,
                      "val_max_cases": VALSUBS[ds]["datasets"][ds]["n"], "val_seed": VALSUBS[ds]["seed"],
                      "val_subset_source": VALSUB_PATHS[ds], "val_case_ids": VALSUBS[ds]["datasets"][ds]["case_ids"]},
            "eval": {"protocols": d["protocols"], "ssn_samples": 16}}


def tandem(ds, d, method, seed, **over):
    p = dict(TANDEM_BODY, families=d["families"], ref_family=d["ref"], regions=d["regions"])
    p.update(over.pop("params", {}))
    c = common(ds, d, method, seed, over.pop("hyp"))
    c["extra_imports"] = ["anvs.models.tandem.tandem_k"]
    c["model"] = {"name": "tandem_k", "params": p}
    c["loss"] = {"name": "tandem_k", "params": dict(TANDEM_LOSS)}
    c["data"].update(mode="kfam_native", num_workers=8)
    if over.pop("cxd", True):
        c["train"]["xinput_distill"] = dict(CXD)
    return c


def tensor(ds, d, method, seed, model, loss, hyp, subset_dropout="none", input_families=None, epochs=None):
    c = common(ds, d, method, seed, hyp)
    c["extra_imports"] = ["anvs.losses_regions"] + ([f"anvs.models.baselines.{model['name'].split('_')[0]}"]
                                                     if model["name"] in ("hemis_unet", "rfnet", "mmformer") else [])
    c["model"] = model
    c["loss"] = loss
    c["data"].update(mode="kfam_resampled", patch=d["patch"], subset_dropout=subset_dropout, num_workers=16)
    if d["tensor_crop"]:
        c["data"]["tensor_crop"] = d["tensor_crop"]
    if input_families:
        c["data"]["input_families"] = list(input_families)
    if epochs:
        c["train"]["epochs"] = epochs
    return c


def methods(ds, d):
    K, R = len(d["families"]), len(d["regions"])
    pg = [p // 16 for p in d["patch"]]
    out = {}
    hyp = ("ACORN-K: native-grid K-family TANDEM backbone (one encoder per family, pairwise WSA warps onto the "
           "reference grid, FusionBlockK) trained with cross-input distillation generalised to K: "
           "teacher = all available families, student withholds a uniform non-empty proper subset (p 0.75)")
    for sfx in ("", "_s2") + (("_s3",) if ds == "brats2024_gli" else ()):
        out[f"acorn_k{sfx}"] = tandem(ds, d, f"acorn_k{sfx}", SEEDS[sfx], hyp=hyp)
    out["acorn_k_nocxd"] = tandem(ds, d, "acorn_k_nocxd", 2026, cxd=False, params={"subset_dropout": "uniform"},
                                  hyp="Ablation: ACORN-K without the cross-input distillation student, uniform subset "
                                      "dropout over the 2^n - 1 non-empty subsets instead")
    out["acorn_k_concat"] = tandem(ds, d, "acorn_k_concat", 2026, params={"fusion": "input_concat",
                                                                           "fusion_gate": "none"},
                                   hyp="Ablation: every family resampled onto the reference grid at the input "
                                       "(input_concat, shared encoder); everything else as acorn_k")
    unet = {"name": "unet3d_aniso", "params": {"in_channels": K, "out_channels": R,
                                               "features": [32, 64, 128, 256, 320], "kernels": K3, "pools": S2,
                                               "dropout": 0.0}}
    for sfx in ("", "_s2"):
        out[f"unet_k{sfx}"] = tensor(ds, d, f"unet_k{sfx}", SEEDS[sfx], unet, {"name": "dice_ce_regions", "params": {}},
                                     "Dropout 3D U-Net (K channels resampled onto the reference grid, uniform subset "
                                     "dropout, one sigmoid per region)", subset_dropout="uniform")
    # full-set-only control = unet_k without subset dropout (full set every step); withheld families are zeroed only
    # at evaluation (evaluate_kfam.predict_subsets), exactly as for unet_k
    out["unet_k_full"] = tensor(ds, d, "unet_k_full", 2026, unet, {"name": "dice_ce_regions", "params": {}},
                                "Full-set-only 3D U-Net: no subset dropout in training; withheld families zeroed only "
                                "at evaluation", subset_dropout="none")
    out["unet_k_full"]["name"] = f"unet_k_full on {ds} (seed 2026)"
    out["dynunet_k"] = tensor(ds, d, "dynunet_k", 2026,
                              {"name": "dynunet", "params": {"in_channels": K, "out_channels": R,
                                                             "spacing": d["spacing"], "plan_patch": d["patch"],
                                                             "max_pools": 5, "filters": [32, 64, 128, 256, 320, 320],
                                                             "res_block": False, "deep_supervision": False}},
                              {"name": "dice_ce_regions", "params": {}},
                              "nnU-Net-like DynUNet (plan from the dataset spacing), uniform subset dropout; uniform "
                              "budget (AdamW 3e-4)", subset_dropout="uniform")
    for sfx in ("", "_s2"):
        out[f"hemis_k{sfx}"] = tensor(
            ds, d, f"hemis_k{sfx}", SEEDS[sfx],
            {"name": "hemis_unet", "params": {"in_channels": K, "out_channels": R,
                                              "features": [32, 64, 128, 256, 320], "kernels": K3, "pools": S2}},
            {"name": "dice_ce_mmfusion_k", "params": {"sep_weight": 0.0, "ds_weight": 0.0}},
            "HeMIS (U-HeMIS) with its native uniform random-subset regime over the 2^K - 1 subsets")
        out[f"rfnet_k{sfx}"] = tensor(
            ds, d, f"rfnet_k{sfx}", SEEDS[sfx],
            {"name": "rfnet", "params": {"in_channels": K, "out_channels": R, "features": [16, 32, 64, 128, 256],
                                         "kernels": K3, "strides": S2, "num_regions": d["n_cls"], "attn_hidden": 128,
                                         "prm_target": "class_map"}},
            {"name": "dice_ce_mmfusion_k", "params": {"sep_weight": 1.0, "ds_weight": 1.0, "prm_weight": 1.0}},
            "RFNet (region-aware fusion; PRM over the dataset classes) with its native random-subset regime")
        out[f"mmformer_k{sfx}"] = tensor(
            ds, d, f"mmformer_k{sfx}", SEEDS[sfx],
            {"name": "mmformer", "params": {"in_channels": K, "out_channels": R, "features": [16, 32, 64, 128, 128],
                                            "kernels": K3, "strides": S2, "token_dim": 512, "mlp_dim": 4096,
                                            "heads": 8, "depth": 1, "dropout": 0.1, "pos_grid": pg}},
            {"name": "dice_ce_mmfusion_k", "params": {"sep_weight": 1.0, "ds_weight": 1.0}},
            "mmFormer (K x N tokens in the inter-modal transformer) with its native random-subset regime")
    if ds in ("brats2024_gli", "isles2022"):  # dedicated subset models
        fams = d["families"]
        for r in range(1, K + 1):
            for S in itertools.combinations(fams, r):
                nm = "ded_" + "-".join(S)
                out[nm] = tensor(ds, d, nm, 2026,
                                 {"name": "unet3d_aniso", "params": {"in_channels": len(S), "out_channels": R,
                                                                     "features": [16, 32, 64, 128, 256],
                                                                     "kernels": K3, "pools": S2, "dropout": 0.0}},
                                 {"name": "dice_ce_regions", "params": {}},
                                 f"Dedicated subset model: small 3D U-Net trained on {'+'.join(S)} only "
                                 f"(10 000 iterations, informativeness I(s, r))", input_families=S, epochs=20)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these config ids")
    ap.add_argument("--out", default=str(OUT), help="output directory (default configs/exp)")
    a = ap.parse_args()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for ds, d in DS.items():
        for m, c in methods(ds, d).items():
            if a.only is not None and f"K_{ds}_{m}" not in a.only:
                continue
            p = out_dir / f"K_{ds}_{m}.yaml"
            if p.exists() and not a.force:
                continue
            hdr = (f"# K_{ds}_{m} -- generated by results/analysis/kfam/jobs/make_k_configs.py.\n# Uniform budget in configs/base_public.yaml; "
                   f"selection = val_dice (mean over all subsets of the mean-region Dice) on the FIXED validation subset "
                   f"(train.val_case_ids,\n# {VALSUB_PATHS[ds]}), validation every 4 epochs = 2 000 iterations, early stop "
                   f"after 20 epochs = 5 validations without improvement.\n")
            p.write_text(hdr + yaml.dump(c, Dumper=_NoAlias, sort_keys=False, default_flow_style=None, width=120))
            n += 1
    print(f"wrote {n} configs to {out_dir}")


if __name__ == "__main__":
    main()
