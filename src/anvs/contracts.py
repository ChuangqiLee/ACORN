"""Shared data/model contracts. Keep this file stable; extend, do not break.

Sample dict (one case):
  {'case_id': str, 'cohort': str,
   'ref': SeqDict, 'aux': SeqDict | None, 'aux_to_ref': Tensor[4,4] | None,
   'side': int (0 unknown, 1 L, 2 R), 'meta': dict}
SeqDict:
  {'image': FloatTensor[1,Z,H,W], 'mask': ByteTensor[1,Z,H,W] | None, 'occ': FloatTensor[1,Z,H,W] | None,
   'affine': Tensor[4,4] (voxel->world, RAS mm, of THIS cached grid), 'spacing': Tensor[3] (x,y,z mm),
   'z_mm': Tensor[Z] (physical slice positions along the slice normal, mm), 'seq': str}
Model output dict:
  {'ref_logits': Tensor[B,1,Z,H,W], 'aux_logits': Tensor[B,1,Z',H',W'] | None,
   'latent_logits': Tensor | None, 'occ': Tensor[B,1,Z,H,W] | None, 'ssn': dict | None}
Batches are python lists of sample dicts (variable shapes); helper `stack_ref(batch)` pads/stacks `ref` tensors when shapes agree.

K-family extension (public multi-source datasets; additive): a K
sample keeps every key above (so `validate_sample` still passes) and adds
  'families'   : tuple of K family names, canonical order = bit order of every subset mask / code
  'ref_family' : the family whose grid carries the label and every output (t1c for BraTS)
  'sources'    : {family: SeqDict}  every family present on disk, each on its own grid (mask None except the reference)
  'src_to_ref' : {family: float64 [4,4]}  voxel(family, xyz) -> voxel(ref, xyz) incl. registration / crop / augmentation;
                 identity for the reference family
  'avail'      : bool [K]  present on disk and loaded
  'ref'        : = sources[ref_family]; ref['mask'] = [1,Z,H,W] channel-0 region (WT / lesion), ref['region_masks'] uint8
                 [R,Z,H,W] in config region order, ref['class_map'] uint8 [1,Z,H,W]
  'aux' = None, 'aux_to_ref' = None, 'side' = 0
  'image'      : (tensor models, data.mode kfam_resampled) float32 [K,Z,H,W] on the reference grid (absent / withheld = 0,
                 outside a family's FOV = that family's minimum)
  'meta'       : dataset, group_id, protocol, withhold (families not to use), subset, conditions, targets_ml, ...
Families are withheld, never deleted, so the reference grid exists even when its image is not used.
`validate_kfam_sample` checks the extension; `validate_sample` is unchanged.
"""
from __future__ import annotations
from typing import Any, Dict, List, Optional

SEQ_TYPES = ("T1c", "T1w_IR", "T1", "T2", "hrT2", "T1c_IAC", "T2_IAC", "T2_FLAIR", "other")
SIDE_UNKNOWN, SIDE_LEFT, SIDE_RIGHT = 0, 1, 2

REQUIRED_SEQ_KEYS = ("image", "mask", "occ", "affine", "spacing", "z_mm", "seq")
REQUIRED_SAMPLE_KEYS = ("case_id", "cohort", "ref", "aux", "aux_to_ref", "side", "meta")
OUTPUT_KEYS = ("ref_logits", "aux_logits", "latent_logits", "occ", "ssn")


def validate_sample(s: Dict[str, Any]) -> None:
    for k in REQUIRED_SAMPLE_KEYS:
        assert k in s, f"sample missing key {k}"
    for part in ("ref", "aux"):
        d = s[part]
        if d is None:
            continue
        for k in REQUIRED_SEQ_KEYS:
            assert k in d, f"{part} missing key {k}"
        assert d["image"].ndim == 4 and d["image"].shape[0] == 1, "image must be [1,Z,H,W]"
        if d["mask"] is not None:
            assert tuple(d["mask"].shape) == tuple(d["image"].shape), "mask/image shape mismatch"
        assert d["z_mm"].shape[0] == d["image"].shape[1], "z_mm must have one entry per slice"


def validate_kfam_sample(s: Dict[str, Any], atol: float = 1e-6) -> None:
    """Checks of the K-family extension: unique families containing ``ref_family``; ``sources`` a subset of
    ``families`` with a ``src_to_ref`` entry each; identity reference map; ``region_masks`` of shape [R] + reference
    grid; ``avail`` consistent with ``sources``; ``image`` (when present) [K] (or ``meta['input_families']``) +
    reference grid."""
    import numpy as np

    fams = tuple(s["families"])
    assert len(fams) >= 1 and len(set(fams)) == len(fams), f"families must be unique, got {fams}"
    rf = s["ref_family"]
    assert rf in fams, f"ref_family {rf!r} not in {fams}"
    src = s["sources"]
    assert set(src) <= set(fams), f"sources {sorted(src)} not a subset of {fams}"
    s2r = s["src_to_ref"]
    for f in src:
        assert f in s2r, f"source {f} has no src_to_ref entry"
        assert tuple(np.asarray(s2r[f]).shape) == (4, 4), f"src_to_ref[{f}] must be 4x4"
    if rf in s2r:
        assert np.allclose(np.asarray(s2r[rf], dtype=np.float64), np.eye(4), atol=atol), "reference map must be identity"
    ref = s["ref"]
    assert ref is not None, "K sample needs a 'ref' SeqDict (the reference grid)"
    if rf in src:
        assert src[rf] is ref, "ref must be sources[ref_family] (the same dict)"
    shp = None
    for k in ("image", "mask", "region_masks"):
        if ref.get(k) is not None:
            shp = tuple(ref[k].shape[-3:])
            break
    assert shp is not None, "reference grid undefined (no image / mask / region_masks)"
    rm = ref.get("region_masks")
    if rm is not None:
        assert rm.ndim == 4 and tuple(rm.shape[-3:]) == shp, f"region_masks {tuple(rm.shape)} vs grid {shp}"
    av = s.get("avail")
    if av is not None:
        a = [bool(v) for v in np.asarray(av).reshape(-1)]
        assert len(a) == len(fams), f"avail has {len(a)} entries for {len(fams)} families"
        for f, v in zip(fams, a):
            assert v == (f in src), f"avail[{f}]={v} inconsistent with sources"
    img = s.get("image")
    if img is not None and getattr(img, "ndim", 0) == 4:
        chans = tuple((s.get("meta") or {}).get("input_families") or fams)  # dedicated networks: those channels only
        assert img.shape[0] == len(chans) and tuple(img.shape[-3:]) == shp, \
            f"image {tuple(img.shape)} must be [{len(chans)} channels {chans}] + reference grid {shp}"


def validate_output(o: Dict[str, Any]) -> None:
    assert "ref_logits" in o and o["ref_logits"].ndim == 5, "ref_logits must be [B,1,Z,H,W]"
    for k in OUTPUT_KEYS:
        o.setdefault(k, None)
