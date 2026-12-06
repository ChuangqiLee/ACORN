"""Inference on arbitrary NIfTI images at any spacing.

    python -m anvs.infer --run runs/<id> --image T1c.nii.gz [--aux T2.nii.gz] --out out/prefix
                         [--ref-seq T1c] [--aux-seq T2] [--register] [--side L|R|unknown] [--tta] [--ckpt best|last]

Preprocessing is exactly the cache pipeline (``anvs.data.cache.process_volume``: RAS reorientation with the slice axis
last, 0.7 mm in-plane resampling, Otsu head crop, robust z-score), so a model sees the same input distribution as in
training. ``--image`` fills the sample's ``ref`` slot (use the sequence the model was trained with as ref, e.g. the T2
for a ``t2`` model); ``--aux`` fills ``aux``. ``aux_to_ref`` comes from the stored world affines, or from
``anvs.data.degrade.register_rigid`` with ``--register``.

Outputs (all on the ORIGINAL grid of the respective input, NIfTI with the input's affine):
``<prefix>_ref_mask.nii.gz``, ``<prefix>_ref_prob.nii.gz``, ``<prefix>_aux_mask.nii.gz`` (model aux output, or the ref
prediction mapped through ``aux_to_ref`` for single-output models), ``<prefix>_latent_mask.nii.gz`` and
``<prefix>_occ.nii.gz`` (occupancy in [0, 1]) when the model returns them, and ``<prefix>_volumes.json`` with binary
volumes (mL, original grids), the occupancy volume (Σ occ · voxel volume on the cached grid) and, for SSN models,
K-sample volume mean and 90 % interval (raw, not conformally calibrated).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

SIDE_CODES = {"unknown": 0, "l": 1, "left": 1, "r": 2, "right": 2}


def _seqdict(c: Dict[str, Any], seq: str) -> Dict[str, Any]:
    import torch

    return {"image": torch.from_numpy(np.asarray(c["image"], np.float32))[None], "mask": None, "occ": None,
            "affine": torch.from_numpy(np.asarray(c["affine"], np.float64)).float(),
            "spacing": torch.from_numpy(np.asarray(c["spacing"], np.float64)).float(),
            "z_mm": torch.from_numpy(np.asarray(c["z_mm"], np.float64)).float(), "seq": seq,
            "orig_affine": np.asarray(c["orig_affine"], np.float64),
            "orig_shape": tuple(int(s) for s in c["orig_shape"])}


def build_sample(image: str, aux: Optional[str] = None, ref_seq: str = "T1c", aux_seq: str = "T2",
                 register: bool = False, side: int = 0) -> Dict[str, Any]:
    """Preprocess one (pair of) NIfTI file(s) into a contract sample dict (no labels)."""
    import torch

    from .contracts import validate_sample
    from .data.cache import process_volume  # identical preprocessing to the training cache

    cr = process_volume(str(image), None, ref_seq)
    s: Dict[str, Any] = {"case_id": Path(image).name.split(".")[0], "cohort": "infer", "ref": _seqdict(cr, ref_seq),
                         "aux": None, "aux_to_ref": None, "side": int(side),
                         "meta": {"image_path": str(image), "aux_path": None if aux is None else str(aux)}}
    if aux:
        ca = process_volume(str(aux), None, aux_seq)
        s["aux"] = _seqdict(ca, aux_seq)
        a2r = np.linalg.inv(np.asarray(cr["affine"], np.float64)) @ np.asarray(ca["affine"], np.float64)
        if register:
            from .data.degrade import register_rigid

            a2r, info = register_rigid(np.asarray(ca["image"], np.float32), np.asarray(cr["image"], np.float32),
                                       ca["affine"], cr["affine"], ref_head=cr.get("head"), return_info=True)
            s["meta"]["registration"] = {k: v for k, v in info.items() if k != "rigid_matrix"}
        s["aux_to_ref"] = torch.from_numpy(np.asarray(a2r, np.float64)).float()
    validate_sample(s)
    return s


def run_inference(run_dir: str, image: str, out_prefix: str, aux: Optional[str] = None, ref_seq: str = "T1c",
                  aux_seq: str = "T2", register: bool = False, side: str = "unknown", tta: bool = False,
                  ckpt: str = "best", device: Optional[str] = None) -> Dict[str, Any]:
    import nibabel as nib
    import torch

    from .evaluate import resample_prob_to_grid, spacing_of, ssn_volumes
    from .runlog import atomic_write_json
    from .train import load_model_from_run, predict_case

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, cfg, state = load_model_from_run(run_dir, ckpt, dev)
    s = build_sample(image, aux, ref_seq, aux_seq, register, SIDE_CODES.get(str(side).lower(), 0))
    probs, out = predict_case(model, s, cfg, dev, tta=tta)
    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)) or ".", exist_ok=True)
    res: Dict[str, Any] = {"run": str(run_dir), "exp_id": cfg.get("exp_id"), "ckpt_epoch": state.get("epoch"),
                           "image": str(image), "aux": aux, "tta": tta, "files": {}, "volumes_ml": {}}

    def write(name: str, arr: np.ndarray, affine: np.ndarray, dtype: Any) -> None:
        p = f"{out_prefix}_{name}.nii.gz"
        nib.save(nib.Nifti1Image(arr.astype(dtype), affine), p)
        res["files"][name] = p

    ref, A_ref = s["ref"], s["ref"]["affine"].numpy().astype(np.float64)
    o2c_ref = np.linalg.inv(A_ref) @ ref["orig_affine"]
    vox_orig_ref = float(np.prod(spacing_of(ref["orig_affine"]))) / 1000.0
    pr = resample_prob_to_grid(probs["ref"], o2c_ref, ref["orig_shape"])
    write("ref_prob", pr, ref["orig_affine"], np.float32)
    write("ref_mask", pr > 0.5, ref["orig_affine"], np.uint8)
    res["volumes_ml"]["ref_binary"] = float((pr > 0.5).sum()) * vox_orig_ref
    if probs.get("latent") is not None:
        pl = resample_prob_to_grid(probs["latent"], o2c_ref, ref["orig_shape"]) > 0.5
        write("latent_mask", pl, ref["orig_affine"], np.uint8)
        res["volumes_ml"]["latent_binary"] = float(pl.sum()) * vox_orig_ref
    if probs.get("occ") is not None:
        po = resample_prob_to_grid(probs["occ"], o2c_ref, ref["orig_shape"])
        write("occ", po, ref["orig_affine"], np.float32)
        res["volumes_ml"]["occupancy"] = float(probs["occ"].sum()) * float(np.prod(ref["spacing"].numpy())) / 1000.0
    if s.get("aux") is not None:
        ax = s["aux"]
        o2c_aux = np.linalg.inv(ax["affine"].numpy().astype(np.float64)) @ ax["orig_affine"]
        if probs.get("aux") is not None:
            pa, derived = resample_prob_to_grid(probs["aux"], o2c_aux, ax["orig_shape"]), False
        else:
            pa = resample_prob_to_grid(probs["ref"], s["aux_to_ref"].numpy().astype(np.float64) @ o2c_aux,
                                       ax["orig_shape"])
            derived = True
        write("aux_mask", pa > 0.5, ax["orig_affine"], np.uint8)
        res["volumes_ml"]["aux_binary"] = float((pa > 0.5).sum()) * float(np.prod(spacing_of(ax["orig_affine"]))) / 1e3
        res["aux_derived_from_ref"] = derived
    if out.get("ssn") is not None:
        with torch.no_grad():
            v = ssn_volumes(model, out, int((cfg.get("eval") or {}).get("ssn_samples", 16)),
                            ref["image"].shape[-3:], float(np.prod(ref["spacing"].numpy())) / 1000.0)
        if v is not None:
            res["volumes_ml"]["ssn"] = {"mean": float(v.mean()), "lo90": float(np.percentile(v, 5)),
                                        "hi90": float(np.percentile(v, 95)), "k": int(v.size),
                                        "note": "raw SSN interval (not conformally calibrated)"}
    if "registration" in s["meta"]:
        res["registration"] = s["meta"]["registration"]
    atomic_write_json(f"{out_prefix}_volumes.json", res)
    res["files"]["volumes"] = f"{out_prefix}_volumes.json"
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Segment NIfTI image(s) with a trained run.")
    ap.add_argument("--run", required=True)
    ap.add_argument("--image", required=True, help="reference-slot image (NIfTI)")
    ap.add_argument("--aux", default=None, help="second sequence (NIfTI), own grid")
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--ref-seq", default="T1c")
    ap.add_argument("--aux-seq", default="T2")
    ap.add_argument("--register", action="store_true", help="rigid aux->ref registration (SimpleITK)")
    ap.add_argument("--side", default="unknown", choices=["unknown", "L", "R", "l", "r", "left", "right"])
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--ckpt", default="best", choices=["best", "last"])
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    res = run_inference(a.run, a.image, a.out, a.aux, a.ref_seq, a.aux_seq, a.register, a.side, a.tta, a.ckpt,
                        a.device)
    print(f"[infer] volumes (mL): {res['volumes_ml']}; files: {sorted(res['files'])}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
