"""Acquisition student for the cross-input self-distillation (optional ``acq_*`` keys of ``train.xinput_distill``).

A second student type of the cross-input self-distillation (``train.xinput_distill``, :mod:`anvs.distill`,
:func:`anvs.train._xd_student_step`). On a student pass (probability ``p``), with probability ``acq_p`` the student is an
ACQUISITION student instead of the subset student: the same examination with one or more AVAILABLE sources re-sliced
by the degradation operators (:func:`anvs.data.public_multimodal.geometry.degrade_source`, i.e.
:func:`anvs.data.degrade.simulate_thick_slices` + :func:`anvs.data.degrade.thick_affine`, the operators of the
two-source dataset's thick-slice degradation and of the K-family mismatch augmentation) to a slab thickness drawn from
``acq_thickness_mm``, optionally a new orientation / tilt (thin sources only) and always a random slab offset. Every
re-sliced source keeps its OWN grid and affine (native-grid reading: nothing is resampled onto the reference grid
before the encoder), and WSA warps it onto the reference grid. The teacher is the normal pass on the native acquisition
(the batch as delivered by the dataset); the student loss is ``L_sup(student) + weight * D + vol_weight * L_vol`` and
the hinge ``hinge_weight * relu(L_seg(native full) - sg(L_seg(student)) - margin)``, the same terms as for the subset
student (stop-gradient on the teacher).

Re-slicing the REFERENCE family (the ``drop='ref'`` semantics): the reference grid stays the native label grid (canvas:
shape, affine, spacing, z_mm, labels, occupancy targets), the thick reference is carried as ``sample['ref_native']``
(SeqDict on its own grid) + ``sample['ref_native_to_ref']`` (float64 voxel map onto the canvas), and the canvas image is
replaced by the degraded reference resampled onto it (trilinear; NOT read by ``tandem`` / ``tandem_k``, which read
``ref_native`` on its own grid). Re-slicing the two-source aux: new ``aux`` SeqDict (image, mask = exact slab occupancy
> 0.5) and ``aux_to_ref`` composed with the new-voxel -> old-voxel map; its teacher ``aux_logits`` target lives on the
old grid and is not distilled. K-family non-reference family ``f``: new ``sources[f]`` and ``src_to_ref[f]`` composed
likewise. Families listed together in ``acq_groups`` (e.g. two maps from one acquisition) are re-sliced with one draw.

Plan per sample (:func:`draw_acq_plan`; numpy RNG): units = the available sources (two-source: ref, aux; K: the groups
and the remaining present families); a unit is eligible when some ``acq_thickness_mm`` value exceeds its current slice
spacing; with ``acq_both_sources_p`` every eligible unit is re-sliced, otherwise one (uniform); per unit thickness
uniform over the eligible values, orientation (``acq_orientations`` / ``acq_orientation_p``) and tilt (``acq_p_tilt``,
``acq_tilt_deg``, random sign) only when the unit's largest voxel spacing is <= ``acq_thin_mm`` (else native, no tilt),
profile uniform over ``acq_profiles``, slab offset U[0, thickness). A unit whose volume is too short for the slabs keeps
its grid; a sample with no re-sliced unit is not an acquisition student.

Where the variants are built: :class:`AcqVariantView` wraps the training dataset (only when ``acq_p > 0``) and attaches
``sample['_acq']`` (the student variant, CPU, built in the loader workers from an RNG seeded by the worker's torch seed,
the item index and a call counter, so the torch RNG stream of the dataset is untouched); ``anvs.train`` pops it before
moving the batch to the GPU. :func:`acq_student_step` builds the variants on the fly (main process) when none are given.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from . import distill as XD

#: ``xd_mode`` code of an acquisition-student pass (1 ref, 2 aux, 3 subset: :data:`anvs.distill.MODE_CODE_K`)
ACQ_MODE_CODE = 4.0


# ====================================================================================================================
# helpers
# ====================================================================================================================
def acq_enabled(xd: Optional[Dict[str, Any]]) -> bool:
    return xd is not None and float(xd.get("acq_p", 0.0)) > 0.0


def _np64(t: Any) -> np.ndarray:
    if torch.is_tensor(t):
        return t.detach().to("cpu", torch.float64).numpy()
    return np.asarray(t, np.float64)


def _spacing(affine: np.ndarray) -> np.ndarray:
    return np.sqrt((np.asarray(affine, np.float64)[:3, :3] ** 2).sum(axis=0))


def _img3(t: Any) -> np.ndarray:
    a = t.detach().to("cpu", torch.float32).numpy() if torch.is_tensor(t) else np.asarray(t, np.float32)
    return np.ascontiguousarray(a.reshape(a.shape[-3:]), np.float32)


def _seqdict(image: np.ndarray, affine: np.ndarray, z_mm: np.ndarray, seq: Any, mask: Optional[np.ndarray] = None
             ) -> Dict[str, Any]:
    return {"image": torch.from_numpy(np.ascontiguousarray(image, np.float32))[None].contiguous(),
            "mask": None if mask is None else torch.from_numpy(np.ascontiguousarray(mask, np.uint8))[None].contiguous(),
            "occ": None, "affine": torch.as_tensor(np.asarray(affine, np.float64), dtype=torch.float64),
            "spacing": torch.as_tensor(_spacing(affine), dtype=torch.float32),
            "z_mm": torch.as_tensor(np.asarray(z_mm, np.float64), dtype=torch.float32), "seq": seq}


def _is_kfam(sample: Dict[str, Any]) -> bool:
    return "sources" in sample


def _acquisition(sample: Dict[str, Any], key: str) -> Optional[Dict[str, Any]]:
    """The SeqDict of the acquisition behind source ``key`` (two-source: 'ref' | 'aux'; K: a family): the reference's genuine
    grid is ``ref_native`` when the sample already carries one."""
    if _is_kfam(sample):
        if key == sample.get("ref_family") and sample.get("ref_native") is not None:
            return sample["ref_native"]
        return (sample.get("sources") or {}).get(key)
    if key == "ref" and sample.get("ref_native") is not None:
        return sample["ref_native"]
    return sample.get(key)


def acq_units(sample: Dict[str, Any], acq: Dict[str, Any]) -> List[Tuple[str, Tuple[str, ...]]]:
    """``[(unit name, member source keys)]`` of the available sources of a sample (canonical order)."""
    if _is_kfam(sample):
        fams = tuple(sample.get("families") or tuple(sample.get("sources") or ()))
        present = XD.present_families(sample)
        units: List[Tuple[str, Tuple[str, ...]]] = []
        used: set = set()
        for g in acq.get("acq_groups") or []:
            m = tuple(f for f in fams if f in g and f in present)
            if m:
                units.append(("+".join(m), m))
                used |= set(m)
        units += [(f, (f,)) for f in present if f not in used]
        order = {f: i for i, f in enumerate(fams)}
        return sorted(units, key=lambda u: min(order[f] for f in u[1]))
    out = []
    for k in ("ref", "aux"):
        a = _acquisition(sample, k)
        if a is not None and a.get("image") is not None:
            out.append((k, (k,)))
    return out


def draw_acq_plan(sample: Dict[str, Any], acq: Dict[str, Any], rng: np.random.Generator
                  ) -> Optional[List[Dict[str, Any]]]:
    """Random re-slicing plan of one sample (module docstring), or ``None`` when no source is eligible."""
    elig = []
    for name, members in acq_units(sample, acq):
        sps = [_spacing(_np64(_acquisition(sample, f)["affine"])) for f in members]
        sz = max(float(s[2]) for s in sps)
        cand = [t for t in acq["acq_thickness_mm"] if t > sz + 1e-3]
        if cand:
            elig.append((name, members, cand, max(float(s.max()) for s in sps) <= acq["acq_thin_mm"] + 1e-6))
    if not elig:
        return None
    if rng.random() < acq["acq_both_sources_p"]:
        chosen = elig
    else:
        chosen = [elig[int(rng.integers(len(elig)))]]
    orients, op = acq["acq_orientations"], acq.get("acq_orientation_p")
    plan = []
    for name, members, cand, thin in chosen:
        t = float(cand[int(rng.integers(len(cand)))])
        orient, tilt = "native", 0.0
        if thin:
            orient = str(orients[int(rng.choice(len(orients), p=op))]) if len(orients) > 1 else str(orients[0])
            if acq["acq_p_tilt"] > 0.0 and rng.random() < acq["acq_p_tilt"]:
                lo, hi = acq["acq_tilt_deg"]
                tilt = float(rng.uniform(lo, hi)) * (1.0 if rng.random() < 0.5 else -1.0)
        prof = str(acq["acq_profiles"][int(rng.integers(len(acq["acq_profiles"])))])
        plan.append({"unit": name, "members": list(members), "thickness_mm": t, "orientation": orient,
                     "tilt_deg": tilt, "profile": prof, "offset_mm": float(rng.uniform(0.0, t))})
    return plan


def _degrade(img: np.ndarray, affine: np.ndarray, u: Dict[str, Any], acq: Dict[str, Any], fill_min: bool,
             mask: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """``degrade_source`` of one source; outside the source's field of view (oblique re-slices) the result holds the
    source minimum (two-source convention, ``fill_min``) or 0 (K-family convention). Raises ValueError when too short."""
    from .data.public_multimodal.geometry import degrade_source

    mn = float(img.min()) if fill_min else 0.0
    d = degrade_source(img - mn if mn != 0.0 else img, affine, thickness_mm=u["thickness_mm"],
                       orientation=u["orientation"], tilt_deg=u["tilt_deg"], offset_mm=u["offset_mm"],
                       profile=u["profile"], mask=mask, thin_mm=acq.get("acq_reslice_mm"))
    if d["image"].shape[0] < 1:
        raise ValueError("no slab")
    if mn != 0.0:
        d["image"] = d["image"] + np.float32(mn)
    return d


def _resample_canvas(img_d: np.ndarray, to_ref: np.ndarray, shape: Sequence[int], fill_min: bool) -> torch.Tensor:
    """The degraded reference resampled onto the canvas (trilinear, align-corners voxel centres) ``[1, Z, H, W]``."""
    from .train import resample_to_grid

    mn = float(img_d.min()) if fill_min else 0.0
    x = torch.from_numpy(np.ascontiguousarray(img_d - mn, np.float32))[None]
    out = resample_to_grid(x, torch.as_tensor(np.linalg.inv(to_ref), dtype=torch.float32), shape)
    return (out + mn if mn != 0.0 else out).contiguous()


def apply_acq_plan(sample: Dict[str, Any], plan: Sequence[Dict[str, Any]], acq: Dict[str, Any]
                   ) -> Optional[Dict[str, Any]]:
    """The acquisition-student sample of ``plan`` (a new dict; ``sample`` and its tensors are never modified), or
    ``None`` when no unit could be re-sliced. ``meta['acq']`` records the realised units."""
    kf = _is_kfam(sample)
    out = dict(sample)
    if kf:
        out["sources"] = dict(sample["sources"])
        out["src_to_ref"] = dict(sample.get("src_to_ref") or {})
        rf = sample["ref_family"]
    else:
        rf = "ref"
    done: List[Dict[str, Any]] = []
    failed: List[str] = []
    for u in plan:
        ok_members = []
        for f in u["members"]:
            src = _acquisition(sample, f)
            A = _np64(src["affine"])
            m = src.get("mask") if (not kf and f == "aux") else None
            try:
                d = _degrade(_img3(src["image"]), A, u, acq, fill_min=not kf,
                             mask=None if m is None else _img3(m))
            except ValueError:
                failed.append(f)
                continue
            new_aff = np.asarray(d["affine"], np.float64)
            vox = np.linalg.inv(A) @ new_aff  # new voxel -> old voxel (same world)
            if f == rf:  # reference: canvas kept, the thick reference on its own grid
                prev = sample.get("ref_native_to_ref") if sample.get("ref_native") is not None else None
                to_ref = (_np64(prev) @ vox) if prev is not None else vox
                canvas = dict(sample["sources"][rf] if kf else sample["ref"])
                shp = tuple(int(v) for v in (canvas.get("image") if canvas.get("image") is not None
                                             else canvas["mask"]).shape[-3:])
                canvas["image"] = _resample_canvas(d["image"], to_ref, shp, fill_min=not kf)
                out["ref_native"] = _seqdict(d["image"], new_aff, d["z_mm"], src.get("seq", f))
                out["ref_native_to_ref"] = torch.as_tensor(to_ref, dtype=torch.float64)
                if kf:
                    out["sources"][rf] = canvas
                out["ref"] = canvas
            elif kf:
                s2r = (sample.get("src_to_ref") or {}).get(f)
                s2r = _np64(s2r) if s2r is not None else np.linalg.inv(_np64(sample["ref"]["affine"])) @ A
                out["sources"][f] = _seqdict(d["image"], new_aff, d["z_mm"], src.get("seq", f))
                out["src_to_ref"][f] = torch.as_tensor(s2r @ vox, dtype=torch.float64)
            else:  # two-source aux
                out["aux"] = _seqdict(d["image"], new_aff, d["z_mm"], src.get("seq"), mask=d["mask"] if m is not None
                                      else None)
                a2r = sample.get("aux_to_ref")
                if a2r is not None:
                    out["aux_to_ref"] = torch.as_tensor(_np64(a2r) @ vox, dtype=a2r.dtype if torch.is_tensor(a2r)
                                                        else torch.float32)
            ok_members.append(f)
        if ok_members:
            done.append(dict(u, members=ok_members, exact_reslice=bool(d["exact_reslice"])))
    if not done:
        return None
    meta = dict(sample.get("meta") or {})
    meta["acq"] = {"units": done, "failed": failed}
    out["meta"] = meta
    return out


def build_variant(sample: Dict[str, Any], acq: Dict[str, Any], rng: np.random.Generator) -> Optional[Dict[str, Any]]:
    plan = draw_acq_plan(sample, acq, rng)
    return None if plan is None else apply_acq_plan(sample, plan, acq)


def aux_regridded(variant: Dict[str, Any]) -> bool:
    """True when the two-source aux of an acquisition student lives on a new grid (its teacher aux target is not distilled)."""
    units = ((variant.get("meta") or {}).get("acq") or {}).get("units") or []
    return any("aux" in u["members"] for u in units)


class AcqVariantView(torch.utils.data.Dataset):
    """Training-dataset view that attaches the acquisition-student variant ``sample['_acq']`` (None when no source is
    eligible). The plan RNG is ``default_rng([torch.initial_seed(), index, call counter])`` of the process that builds
    the sample (a loader worker), so the dataset's own torch RNG stream is unchanged."""

    def __init__(self, ds: torch.utils.data.Dataset, xd: Dict[str, Any]) -> None:
        self.ds = ds
        self.acq = {k: v for k, v in xd.items() if k.startswith("acq_")}
        self._calls = 0

    def __len__(self) -> int:
        return len(self.ds)  # type: ignore[arg-type]

    def __getitem__(self, i: int) -> Dict[str, Any]:
        s = self.ds[i]
        self._calls += 1
        rng = np.random.default_rng([int(torch.initial_seed()) % (2 ** 63), int(i), self._calls])
        s = dict(s)
        s["_acq"] = build_variant(s, self.acq, rng)
        return s


# ====================================================================================================================
# the training step
# ====================================================================================================================
def acq_stats(variants: Sequence[Dict[str, Any]], ref_key: Optional[str] = None) -> Dict[str, float]:
    """Logged plan statistics of the student samples: ``acq_thickness`` (mean slab thickness over the re-sliced
    units), ``acq_n`` (samples), ``acq_units`` (re-sliced units per sample), ``acq_oblique`` (fraction of units with a
    new orientation or a tilt) and ``acq_ref`` (fraction of units containing the reference family)."""
    units = [u for v in variants for u in (v.get("meta") or {}).get("acq", {}).get("units", [])]
    if not units:
        return {"acq_n": float(len(variants))}
    refs = []
    for v in variants:
        rk = v.get("ref_family", "ref") if ref_key is None else ref_key
        refs += [float(rk in u["members"]) for u in (v.get("meta") or {}).get("acq", {}).get("units", [])]
    return {"acq_thickness": float(np.mean([u["thickness_mm"] for u in units])), "acq_n": float(len(variants)),
            "acq_units": float(len(units)) / max(len(variants), 1),
            "acq_oblique": float(np.mean([float(u["orientation"] != "native" or u["tilt_deg"] != 0.0) for u in units])),
            "acq_ref": float(np.mean(refs)) if refs else 0.0}


def acq_student_step(model: torch.nn.Module, lb: List[Dict[str, Any]], targets: Dict[str, Any], xd: Dict[str, Any],
                     cfg: Dict[str, Any], device: torch.device, dtype: torch.dtype, amp: bool, scaler: Any,
                     parts: Dict[str, Any], rl: Any, step: int, L: Any,
                     variants: Optional[Sequence[Optional[Dict[str, Any]]]] = None,
                     latent_targets: Optional[Dict[int, List[torch.Tensor]]] = None,
                     predictor: Optional[torch.nn.Module] = None, teacher_seg: Optional[float] = None,
                     rng: Optional[np.random.Generator] = None) -> float:
    """One acquisition-student pass (called by :func:`anvs.train._xd_student_step` after its two draws).

    ``variants[i]`` is the acquisition variant of ``lb[i]`` (None: not an acquisition student); without ``variants``
    they are built here from CPU copies of ``lb`` with ``rng``. ``teacher_seg`` = the teacher's ``seg_ref``-only loss
    on exactly the samples with a variant (computed by the training loop before the teacher backward). Back-propagates
    ``L_sup + weight * D + vol_weight * L_vol`` (+ ``latent.weight * L_lat`` with the latent term) and, when the native
    full pass is worse than the student by more than the margin, the hinge (full pass re-run on the labelled native
    samples).
    Parts: ``xd_applied``, ``xd_mode`` (4), ``xd_acq_applied``, ``xd_acq_seg``, ``xd_acq_loss`` (D), ``xd_acq_vol``,
    ``xd_acq_hinge`` / ``xd_acq_hinge_on`` (and the generic ``xd_hinge`` / ``xd_hinge_on``), ``acq_thickness``,
    ``acq_n``, ``acq_units``, ``acq_oblique``, ``acq_ref``. Returns the float student loss (0.0 when not applied)."""
    from .train import model_forward, to_device

    acq = {k: v for k, v in xd.items() if k.startswith("acq_")}
    lat = xd.get("latent")
    vol_w = float(xd.get("vol_weight", 0.0))
    hinge_w = float(xd.get("hinge_weight", 0.0))
    hinge_m = float(xd.get("hinge_margin", 0.0))
    parts["xd_acq_applied"] = 0.0
    if variants is None:
        r = rng if rng is not None else np.random.default_rng()
        variants = [build_variant(to_device(s, torch.device("cpu")), acq, r) for s in lb]
    idx = [i for i, v in enumerate(variants) if v is not None]
    if not idx:
        return 0.0
    sub = [to_device(variants[i], device) for i in idx]
    tg = XD.select(targets, idx)
    if tg.get("aux_logits") is not None:  # a re-sliced aux lives on a new grid: its teacher target is not distilled
        tg["aux_logits"] = [None if aux_regridded(variants[i]) else t for i, t in zip(idx, tg["aux_logits"])]
    lat_l: Optional[torch.Tensor] = None
    lat_parts: Dict[int, torch.Tensor] = {}
    lat_diag: Dict[str, float] = {}
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=amp):
        out_s, _ = model_forward(model, sub, cfg, train=True, drop="none",
                                 return_latent=lat["levels"] if lat is not None else None)
        seg, _ = L.compute(out_s, sub, cfg)
        d = XD.distill_loss(out_s, tg)
        loss_s = seg if d is None else seg + xd["weight"] * d
        if lat is not None:
            lat_sel = XD.select_latents(latent_targets, idx)
            fg_m = XD.latent_fg_masks(tg, lat_sel)
            lat_l, lat_parts = XD.latent_loss(out_s, lat_sel, predictor, lat["loss"], fg_masks=fg_m, diag=lat_diag)
            loss_s = loss_s + lat["weight"] * lat_l
    vol_l: Optional[torch.Tensor] = None
    if vol_w > 0:
        vol_l, _ = XD.soft_volume_loss(out_s, tg, sub, eps_ml=float(XD.xd_opt(xd, "vol_eps_ml")),
                                       dilate_zyx=XD.xd_opt(xd, "vol_roi_dilate"), thr=float(XD.xd_opt(xd, "vol_roi_thr")))
        if vol_l is not None:
            loss_s = loss_s + vol_w * vol_l
    if not torch.isfinite(loss_s):
        rl.log(f"non-finite acquisition-student loss at step {step}; student pass skipped")
        return 0.0
    ls_t: Optional[torch.Tensor] = None
    if hinge_w > 0 and teacher_seg is not None:
        with torch.no_grad():
            ls_t = XD.ref_seg_loss(out_s, sub, cfg)
    scaler.scale(loss_s).backward()
    parts.update(xd_applied=1.0, xd_mode=ACQ_MODE_CODE, xd_acq_applied=1.0, xd_acq_seg=float(seg.detach()),
                 xd_acq_loss=float(d.detach()) if d is not None else 0.0)
    parts.update(acq_stats([variants[i] for i in idx]))
    if lat_l is not None:
        parts["xd_acq_latent"] = float(lat_l.detach())
        for lv, v in lat_parts.items():
            parts[f"xd_acq_latent_l{lv}"] = float(v.detach())
    total_s = float(loss_s.detach())
    if vol_l is not None:
        parts["xd_acq_vol"] = float(vol_l.detach())
    if hinge_w > 0:
        parts.update(xd_acq_hinge=0.0, xd_acq_hinge_on=0.0)
    if ls_t is not None and teacher_seg is not None and float(teacher_seg) > float(ls_t) + hinge_m:
        del out_s, loss_s
        lab = [lb[i] for i in idx if (lb[i].get("ref") or {}).get("mask") is not None]  # NATIVE samples
        if lab:
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=amp):
                out_d, _ = model_forward(model, lab, cfg, train=True, drop="none")
            ld = XD.ref_seg_loss(out_d, lab, cfg)
            if ld is not None and torch.isfinite(ld):
                lh = XD.fusion_hinge(ld, ls_t, hinge_m)
                parts.update(xd_hinge_on=1.0, xd_hinge=float(lh.detach()), xd_acq_hinge_on=1.0,
                             xd_acq_hinge=float(lh.detach()))
                if float(lh.detach()) > 0:
                    scaler.scale(hinge_w * lh).backward()
                    total_s += hinge_w * float(lh.detach())
    return total_s
