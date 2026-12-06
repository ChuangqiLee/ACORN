"""Cross-input self-distillation (``train.xinput_distill``), part of the ACORN-K training recipe.

Per training step (see :func:`anvs.train.train`):

1. teacher = the normal forward on every available input (two-source models: no internal sequence dropout, the config
   sets ``model.params.seq_dropout: [1.0, 0.0, 0.0]``); its standard loss is back-propagated as usual and
   :func:`teacher_targets` keeps ``sigmoid(logits).detach()`` of ``ref_logits`` / ``aux_logits`` / ``latent_logits``;
2. with probability ``p`` a student mode is drawn uniformly from ``modes``, the model runs again on the samples that
   have at least two inputs with part of the input withheld, and ``L_s = compute(out_s) + weight * D`` is
   back-propagated (gradients accumulate); ``D`` = :func:`distill_loss`, BCE + soft Dice of the student logits against
   the teacher probabilities;
3. one optimizer step.

Student modes: ``'subset'`` (K-family models such as ACORN-K, ``xd_mode`` 3) withholds, per sample, a uniform non-empty
proper subset of the present families (:func:`draw_withheld`, numpy draws from the student RNG; only called for that
mode, so the two-source modes consume exactly the same draws); two-source (ref/aux) models: ``'ref'`` = ref image
dropped (aux-only input), ``'aux'`` = aux dropped (ref-only input), run with ``drop=mode``. :func:`has_both` counts the
present families of a K sample (>= 2); :func:`distill_loss` / :func:`soft_volume_loss` average over the R region
channels when R > 1 (the R = 1 code paths are unchanged); :func:`ref_seg_loss` dispatches to
:mod:`anvs.losses_tandem_k` for the ``tandem_k`` / ``tandem_k_evidential`` losses.

Config: ``{"p": 0.5, "weight": 0.5, "modes": ["ref", "aux"], "loss": "bce_dice"}``; absent/null = disabled.

Volume and fusion terms (all off unless given): ``vol_weight`` adds ``vol_weight * L_vol`` to the student loss,
:func:`soft_volume_loss` = the batch mean of ``|log((V_S + eps) / (V_T + eps))|`` with ``V = sum_ROI p * voxel_mL`` on the
ref grid (ROI = teacher ``p_T > vol_roi_thr`` dilated by ``vol_roi_dilate`` (z, y, x) voxels, eps = ``vol_eps_ml``);
``hinge_weight`` adds ``hinge_weight * relu(L_seg(full) - sg(L_seg(student)) - hinge_margin)`` (:func:`fusion_hinge`,
:func:`ref_seg_loss` = the ``seg_ref`` term alone on the labelled samples): the fusion of all inputs must not be worse
than the subset it was given. These keys live in :data:`T6_DEFAULTS` (not in :data:`DEFAULTS`): :func:`xd_config`
fills and validates them only when given, so a config without them yields exactly the base dict; readers use
:func:`xd_opt`.

Optional latent term: ``latent: {"weight": 0.5, "levels": [3, 4], "loss": "cos"}`` adds a latent prediction term to
the student loss. The teacher and the student passes run with ``return_latent=levels`` (``out['latent_feats'][l]``:
the fused ref-grid features of level ``l`` the decoder reads); :func:`teacher_latents` keeps the teacher's detached
features, a per-level predictor ``h_l`` (:class:`LatentPredictor`: 1x1 conv -> GroupNorm -> GELU -> 1x1 conv, hidden
``C_l``; owned by the training state, optimised with the default group, saved in the checkpoints) maps the student
features onto them and :func:`latent_loss` gives ``L_lat = sum_l mean_voxels(1 - cos(h_l(s_l), sg(t_l)))``
(``loss: mse``: the target-energy normalised squared error ``sum ||h_l(s_l) - sg(t_l)||^2 / sum ||sg(t_l)||^2``, see
:func:`latent_loss`). The student loss becomes ``compute(out_s) + weight * D + latent.weight * L_lat``. Without
``latent`` the recipe above is unchanged.

``latent.predictor``: ``'residual'`` (default) = ``h_l(x) = x + head_l(x)`` with the last 1x1 conv zero-initialised,
so a fresh ``h_l`` is the identity and ``L_lat`` starts at the true student-teacher gap (zero when student == teacher,
also for the fresh predictor); ``'plain'`` = the bare conv-GN-GELU-conv head with PyTorch's default random init.
Diagnostic (no gradient): :func:`latent_fg_masks` marks the level cells within a 1-cell dilation of the teacher's
ref-probability > 0.5 region and the student step logs ``xd_latent_fg_l<l>`` (the per-cell loss on those cells only)
and ``xd_latent_fgfrac_l<l>``; the loss itself stays the unweighted voxel mean.

Optional acquisition student: the ``acq_*`` keys (:data:`ACQ_DEFAULTS`, validated by :func:`acq_config`) enable the
student of :mod:`anvs.acq_student`: on a student pass, with probability ``acq_p`` the student is the same examination
with one or more available sources re-sliced (thickness, orientation / tilt, slab offset; native-grid reading) instead
of a withheld subset. They appear in the validated dict only when configured; without them (or with ``acq_p: 0``)
everything above is unchanged, draw for draw.

Optional divergence / supervision variants (:mod:`anvs.cpld`): the keys :data:`CPLD_KEYS` (``divergence``
bce_dice | bce, ``student_sup`` full | proper | none, ``vol_term`` log | cbrt | none) are validated by
:func:`anvs.cpld.cpld_options` (imported only when one of them is given) and stored as ``c['cpld']`` only when one
differs from its default; absent or at their defaults the validated dict is exactly the one above.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

KEYS = ("ref_logits", "aux_logits", "latent_logits")
SHAPE_KEY = {"ref_logits": "ref_shapes", "aux_logits": "aux_shapes", "latent_logits": "ref_shapes"}
MODE_CODE = {"ref": 1.0, "aux": 2.0}  # logged as ``xd_mode`` (0 = no student pass)
#: the two-source codes plus the K-family student mode (``'subset'``: a uniform non-empty proper subset withheld per sample)
MODE_CODE_K = dict(MODE_CODE, subset=3.0)
#: losses whose segmentation term ``ref_seg_loss`` takes from :mod:`anvs.losses_tandem_k`
K_LOSSES = ("tandem_k", "tandem_k_evidential")
DEFAULTS: Dict[str, Any] = {"p": 0.5, "weight": 0.5, "modes": ["ref", "aux"], "loss": "bce_dice"}
#: volume / fusion-hinge options (kept apart from DEFAULTS: present in the validated dict only when configured)
T6_DEFAULTS: Dict[str, Any] = {"vol_weight": 0.0, "vol_eps_ml": 0.1, "vol_roi_dilate": [1, 3, 3], "vol_roi_thr": 0.05,
                               "hinge_weight": 0.0, "hinge_margin": 0.0}
#: acquisition student (:mod:`anvs.acq_student`); present in the validated dict only when at least one key is
#: configured (then every key is filled). ``acq_p`` 0 / absent = no acquisition student and no extra RNG draw.
ACQ_DEFAULTS: Dict[str, Any] = {
    "acq_p": 0.0,                 # P(acquisition student | student pass); the subset student keeps 1 - acq_p
    "acq_thickness_mm": [3.0, 3.6, 4.2, 4.8, 5.4, 6.0, 6.6, 7.2],  # uniform over the values > the source's slice spacing
    "acq_orientations": ["native"],  # slice orientation of a re-sliced thin source: native | axial | coronal | sagittal
    "acq_orientation_p": None,    # probabilities of acq_orientations (None = uniform)
    "acq_tilt_deg": [0.0, 0.0],   # |tilt| ~ U[lo, hi] with a random sign (thin sources only)
    "acq_p_tilt": 0.0,            # probability of a tilt
    "acq_both_sources_p": 0.5,    # P(every eligible source re-sliced); otherwise exactly one, uniform
    "acq_profiles": ["box"],      # slice profiles (anvs.data.degrade.PROFILES), uniform
    "acq_groups": None,           # K-family: families re-sliced together with one draw (e.g. [[a, b]]); others alone
    "acq_thin_mm": 1.5,           # orientation change / tilt only when the source's largest voxel spacing <= this (mm)
    "acq_reslice_mm": None,       # spacing of the intermediate thin grid of an oblique re-slice (None: smallest spacing)
}
ACQ_ORIENTATIONS = ("native", "axial", "coronal", "sagittal")
ACQ_PROFILES = ("box", "gauss", "trapezoid")  # = anvs.data.degrade.PROFILES (not imported: it sets thread env vars)
#: divergence / supervision options (:mod:`anvs.cpld`; defaults bce_dice / full / log = the recipe above);
#: ``c['cpld']`` only when non-default
CPLD_KEYS = ("divergence", "student_sup", "vol_term")
LATENT_DEFAULTS: Dict[str, Any] = {"weight": 0.5, "levels": [3, 4], "loss": "cos", "predictor": "residual"}
LATENT_LOSSES = ("cos", "mse")
PREDICTOR_KINDS = ("residual", "plain")


def xd_config(tcfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Validated ``train.xinput_distill`` (defaults filled) or ``None`` when the option is absent."""
    raw = (tcfg or {}).get("xinput_distill")
    if not raw:
        return None
    unknown = sorted(set(raw) - set(DEFAULTS) - set(T6_DEFAULTS) - set(ACQ_DEFAULTS) - set(CPLD_KEYS) - {"latent"})
    if unknown:
        raise ValueError(f"unknown train.xinput_distill keys {unknown}; "
                         f"known: {sorted(DEFAULTS) + sorted(T6_DEFAULTS) + ['latent'] + sorted(ACQ_DEFAULTS)}"
                         f" + {list(CPLD_KEYS)}")
    raw = dict(raw)
    lat = raw.pop("latent", None)
    t6 = {k: raw.pop(k) for k in T6_DEFAULTS if k in raw}
    acq = {k: raw.pop(k) for k in ACQ_DEFAULTS if k in raw}  # acquisition-student keys only when given
    cp = {k: raw.pop(k) for k in CPLD_KEYS if k in raw}  # anvs.cpld keys only when given
    c = dict(DEFAULTS, **raw)
    c["p"], c["weight"], c["modes"] = float(c["p"]), float(c["weight"]), [str(m) for m in c["modes"]]
    if not 0.0 <= c["p"] <= 1.0 or c["weight"] < 0:
        raise ValueError(f"train.xinput_distill needs 0 <= p <= 1 and weight >= 0, got {raw}")
    if not c["modes"] or any(m not in MODE_CODE_K for m in c["modes"]):
        raise ValueError(f"train.xinput_distill.modes must be a non-empty subset of ['ref', 'aux'] (two-source) "
                         f"or ['subset'] (K-family), got {c['modes']}")
    if c["loss"] != "bce_dice":
        raise ValueError(f"train.xinput_distill.loss must be 'bce_dice', got {c['loss']!r}")
    if lat:  # latent term; key absent/null/{} -> the base dict, unchanged
        c["latent"] = latent_config(lat)
    c.update(t6_config(t6))  # volume / hinge keys only when given
    if acq:  # acquisition student (all acq_* keys filled when any is given)
        c.update(acq_config(acq))
    if cp:  # anvs.cpld options; stored only when one differs from its default
        from .cpld import cpld_options
        o = cpld_options(cp)
        if o is not None:
            if float(c.get("acq_p", 0.0)) > 0.0:
                raise ValueError("the options divergence / student_sup / vol_term are not implemented for the "
                                 "acquisition student (acq_p > 0)")
            c["cpld"] = o
    return c


def acq_config(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Validated acquisition-student keys (:data:`ACQ_DEFAULTS` filled)."""
    unknown = sorted(set(raw) - set(ACQ_DEFAULTS))
    if unknown:
        raise ValueError(f"unknown acquisition-student keys {unknown}; known: {sorted(ACQ_DEFAULTS)}")
    c = dict(ACQ_DEFAULTS, **raw)

    def prob(k: str) -> float:
        v = float(c[k])
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"train.xinput_distill.{k} must be in [0, 1], got {c[k]!r}")
        return v

    for k in ("acq_p", "acq_p_tilt", "acq_both_sources_p"):
        c[k] = prob(k)
    th = c["acq_thickness_mm"]
    th = list(th) if isinstance(th, (list, tuple)) else [th]
    if not th or any(isinstance(t, bool) or not float(t) > 0.0 for t in th):
        raise ValueError(f"train.xinput_distill.acq_thickness_mm must be a non-empty list of thicknesses > 0 mm, got {th!r}")
    c["acq_thickness_mm"] = [float(t) for t in th]
    o = c["acq_orientations"]
    o = [str(v) for v in (o if isinstance(o, (list, tuple)) else [o])]
    if not o or any(v not in ACQ_ORIENTATIONS for v in o):
        raise ValueError(f"train.xinput_distill.acq_orientations must be a non-empty subset of {ACQ_ORIENTATIONS}, got {o!r}")
    c["acq_orientations"] = o
    op = c["acq_orientation_p"]
    if op is not None:
        op = [float(v) for v in op]
        if len(op) != len(o) or any(v < 0 for v in op) or not sum(op) > 0:
            raise ValueError(f"train.xinput_distill.acq_orientation_p must give one probability >= 0 per orientation "
                             f"(sum > 0), got {c['acq_orientation_p']!r} for {o}")
        tot = sum(op)
        op = [v / tot for v in op]
    c["acq_orientation_p"] = op
    td = c["acq_tilt_deg"]
    td = [float(v) for v in (td if isinstance(td, (list, tuple)) else [0.0, td])]
    if len(td) != 2 or not 0.0 <= td[0] <= td[1] < 90.0:
        raise ValueError(f"train.xinput_distill.acq_tilt_deg must be [lo, hi] with 0 <= lo <= hi < 90, got {c['acq_tilt_deg']!r}")
    c["acq_tilt_deg"] = td
    pr = c["acq_profiles"]
    pr = [str(v) for v in (pr if isinstance(pr, (list, tuple)) else [pr])]
    if not pr or any(v not in ACQ_PROFILES for v in pr):
        raise ValueError(f"train.xinput_distill.acq_profiles must be a non-empty subset of {ACQ_PROFILES}, got {pr!r}")
    c["acq_profiles"] = pr
    g = c["acq_groups"]
    if g is not None:
        if not isinstance(g, (list, tuple)) or any(not isinstance(x, (list, tuple)) or not x for x in g):
            raise ValueError(f"train.xinput_distill.acq_groups must be a list of non-empty family lists, got {g!r}")
        flat = [str(f) for x in g for f in x]
        if len(flat) != len(set(flat)):
            raise ValueError(f"train.xinput_distill.acq_groups: a family appears in two groups: {g!r}")
        g = [[str(f) for f in x] for x in g]
    c["acq_groups"] = g
    c["acq_thin_mm"] = float(c["acq_thin_mm"])
    if not c["acq_thin_mm"] > 0.0:
        raise ValueError(f"train.xinput_distill.acq_thin_mm must be > 0, got {c['acq_thin_mm']!r}")
    rm = c["acq_reslice_mm"]
    if rm is not None:
        rm = float(rm)
        if not rm > 0.0:
            raise ValueError(f"train.xinput_distill.acq_reslice_mm must be > 0 or null, got {c['acq_reslice_mm']!r}")
    c["acq_reslice_mm"] = rm
    return c


def t6_config(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Validated volume / hinge keys (only those given; no defaults filled)."""
    c: Dict[str, Any] = {}
    for k in ("vol_weight", "hinge_weight", "hinge_margin"):
        if k in raw:
            c[k] = float(raw[k])
            if not c[k] >= 0.0:
                raise ValueError(f"train.xinput_distill.{k} must be >= 0, got {raw[k]!r}")
    if "vol_eps_ml" in raw:
        c["vol_eps_ml"] = float(raw["vol_eps_ml"])
        if not c["vol_eps_ml"] > 0.0:
            raise ValueError(f"train.xinput_distill.vol_eps_ml must be > 0, got {raw['vol_eps_ml']!r}")
    if "vol_roi_thr" in raw:
        c["vol_roi_thr"] = float(raw["vol_roi_thr"])
        if not 0.0 < c["vol_roi_thr"] < 1.0:
            raise ValueError(f"train.xinput_distill.vol_roi_thr must be in (0, 1), got {raw['vol_roi_thr']!r}")
    if "vol_roi_dilate" in raw:
        d = raw["vol_roi_dilate"]
        ok = isinstance(d, (list, tuple)) and len(d) == 3 and all(
            not isinstance(v, bool) and isinstance(v, (int, float)) and float(v) == int(v) and int(v) >= 0 for v in d)
        if not ok:
            raise ValueError(f"train.xinput_distill.vol_roi_dilate must be 3 non-negative ints (z, y, x), got {d!r}")
        c["vol_roi_dilate"] = [int(v) for v in d]
    return c


def xd_opt(xd: Optional[Dict[str, Any]], key: str) -> Any:
    """A volume / hinge option of a validated xd dict, with the :data:`T6_DEFAULTS` value when it is not configured."""
    return (xd or {}).get(key, T6_DEFAULTS[key])


def latent_config(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Validated ``train.xinput_distill.latent`` with defaults filled."""
    if not isinstance(raw, dict):
        raise ValueError(f"train.xinput_distill.latent must be a mapping, got {raw!r}")
    unknown = sorted(set(raw) - set(LATENT_DEFAULTS))
    if unknown:
        raise ValueError(f"unknown train.xinput_distill.latent keys {unknown}; known: {sorted(LATENT_DEFAULTS)}")
    c = dict(LATENT_DEFAULTS, **raw)
    c["weight"], c["loss"] = float(c["weight"]), str(c["loss"])
    lv = c["levels"]
    c["levels"] = [int(v) for v in (lv if isinstance(lv, (list, tuple)) else [lv])]
    if c["weight"] < 0:
        raise ValueError(f"train.xinput_distill.latent.weight must be >= 0, got {c['weight']}")
    if not c["levels"] or len(set(c["levels"])) != len(c["levels"]) or min(c["levels"]) < 0:
        raise ValueError(f"train.xinput_distill.latent.levels must be distinct non-negative levels, got {lv!r}")
    if c["loss"] not in LATENT_LOSSES:
        raise ValueError(f"train.xinput_distill.latent.loss must be one of {LATENT_LOSSES}, got {c['loss']!r}")
    c["predictor"] = str(c["predictor"])
    if c["predictor"] not in PREDICTOR_KINDS:
        raise ValueError(f"train.xinput_distill.latent.predictor must be one of {PREDICTOR_KINDS}, "
                         f"got {c['predictor']!r}")
    return c


def _gn_groups(c: int, max_groups: int = 32) -> int:
    return next(g for g in range(min(max_groups, c), 0, -1) if c % g == 0)


class LatentPredictor(nn.Module):
    """Per-level predictors ``h_l``: head ``Conv3d(C_l, C_l, 1) -> GroupNorm(<=32 groups) -> GELU -> Conv3d(C_l, C_l, 1)``
    (hidden width ``C_l``), ``self.heads[str(l)]``. ``kind='residual'`` (default): ``h_l(x) = x + head_l(x)`` with the
    last conv's weight and bias zero-initialised (a fresh predictor is the identity map); ``kind='plain'``:
    ``h_l(x) = head_l(x)`` with the default init. :meth:`forward` maps one ``[N, C_l, Z, H, W]`` tensor of level ``l``.
    The state-dict keys are the same for both kinds."""

    def __init__(self, channels: Dict[int, int], kind: str = "residual") -> None:
        super().__init__()
        if kind not in PREDICTOR_KINDS:
            raise ValueError(f"LatentPredictor kind must be one of {PREDICTOR_KINDS}, got {kind!r}")
        self.kind = kind
        self.levels = tuple(int(lv) for lv in channels)
        self.heads = nn.ModuleDict({
            str(lv): nn.Sequential(nn.Conv3d(c, c, 1), nn.GroupNorm(_gn_groups(c), c), nn.GELU(), nn.Conv3d(c, c, 1))
            for lv, c in channels.items()})
        if kind == "residual":
            for h in self.heads.values():
                nn.init.zeros_(h[-1].weight)
                nn.init.zeros_(h[-1].bias)

    def forward(self, x: torch.Tensor, level: int) -> torch.Tensor:
        y = self.heads[str(int(level))](x)
        return x + y if self.kind == "residual" else y


def build_latent_predictor(model: nn.Module, lat: Dict[str, Any], seed: Optional[int] = None) -> LatentPredictor:
    """Predictors sized from the model's channel widths (``model.latent_channels(levels)``). With ``seed`` the
    initialisation draws from a forked CPU RNG, so the global torch RNG stream (data, dropout, ...) is the same as
    without the latent term (runs with and without it stay paired)."""
    if not hasattr(model, "latent_channels"):
        raise ValueError("train.xinput_distill.latent needs a model with latent_channels()/return_latent")
    ch = model.latent_channels(lat["levels"])
    kind = str(lat.get("predictor", "residual"))
    if seed is None:
        return LatentPredictor(ch, kind)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return LatentPredictor(ch, kind)


def _per_sample_latent(out: Dict[str, Any], level: int) -> List[torch.Tensor]:
    t = out["latent_feats"][level]
    shapes = out.get("latent_shapes", {}).get(level) or [tuple(t.shape[-3:])] * t.shape[0]
    return [t[i:i + 1, :, : sh[0], : sh[1], : sh[2]] for i, sh in enumerate(shapes)]


@torch.no_grad()
def teacher_latents(out: Dict[str, Any], levels: Sequence[int]) -> Dict[int, List[torch.Tensor]]:
    """Detached (stop-gradient) teacher features ``{l: [per-sample [1, C_l, Z, H_l, W_l]]}`` from ``out['latent_feats']``."""
    feats = out.get("latent_feats")
    if not isinstance(feats, dict):
        raise ValueError("teacher output has no 'latent_feats' (run the model with return_latent=levels)")
    return {int(lv): [t.detach() for t in _per_sample_latent(out, lv)] for lv in levels}


def select_latents(targets: Dict[int, List[torch.Tensor]], idx: List[int]) -> Dict[int, List[torch.Tensor]]:
    return {lv: [v[i] for i in idx] for lv, v in targets.items()}


@torch.no_grad()
def latent_fg_masks(prob_targets: Dict[str, List[Optional[torch.Tensor]]], lat_targets: Dict[int, List[torch.Tensor]],
                    thr: float = 0.5, dilate: int = 1) -> Optional[Dict[int, List[torch.Tensor]]]:
    """Diagnostic near-tumour masks on the latent level grids: per sample, the teacher's ref probability
    (``prob_targets['ref_logits']``, else ``'latent_logits'``; ``[1, Z, H, W]``) is zero-padded at the high end to a
    multiple of the level's in-plane stride ``s`` (the level grid is ``[Z, ceil(H/s), ceil(W/s)]``, Z stride 1),
    max-pooled to that grid, dilated by ``dilate`` cells (3-D max-pool) and thresholded at ``thr``. Returns
    ``{l: [per-sample bool [1, 1, Z, H_l, W_l]]}`` aligned with ``lat_targets``, or ``None`` without probabilities."""
    probs = prob_targets.get("ref_logits") or prob_targets.get("latent_logits")
    if not probs:
        return None
    masks: Dict[int, List[torch.Tensor]] = {}
    for lv, tg in lat_targets.items():
        if len(tg) != len(probs):
            return None
        cur: List[torch.Tensor] = []
        for pr, t in zip(probs, tg):
            zl, hl, wl = (int(v) for v in t.shape[-3:])
            if pr is None:
                cur.append(torch.zeros((1, 1, zl, hl, wl), dtype=torch.bool, device=t.device))
                continue
            s = 2 ** int(lv)
            x = pr.float().reshape(1, 1, *pr.shape[-3:])
            x = F.pad(x, (0, wl * s - x.shape[-1], 0, hl * s - x.shape[-2], 0, max(zl - x.shape[-3], 0)))
            x = F.max_pool3d(x[..., :zl, :, :], (1, s, s), (1, s, s))
            if dilate > 0:
                k = 2 * int(dilate) + 1
                x = F.max_pool3d(x, k, 1, int(dilate))
            cur.append((x > thr).to(t.device))
        masks[int(lv)] = cur
    return masks


def latent_loss(out_s: Dict[str, Any], targets: Dict[int, List[torch.Tensor]], predictor: Optional[nn.Module],
                loss: str = "cos", eps: float = 1e-6, fg_masks: Optional[Dict[int, List[torch.Tensor]]] = None,
                diag: Optional[Dict[str, float]] = None) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
    """``L_lat = sum_l L_l``. ``loss='cos'``: ``L_l`` = the voxel mean (pooled over the samples, each cropped to its own
    level grid) of ``1 - cos(h_l(s_l), t_l)`` over channels. ``loss='mse'``: the target-energy
    normalised squared error ``L_l = sum_vox ||h_l(s_l) - t_l||^2 / sum_vox ||t_l||^2`` (denominator detached), i.e.
    a relative error that is invariant to the overall feature scale (which grows ~5-20x during training); the raw
    channel-mean MSE is not scale-calibrated against the O(1) segmentation terms and is not offered.
    ``t_l`` are the detached teacher features of :func:`teacher_latents` (same samples, same order); ``h_l`` is applied
    per sample (GroupNorm statistics never see another sample's padding). ``predictor=None`` = identity.
    With ``fg_masks`` (:func:`latent_fg_masks`) and a ``diag`` dict, ``diag['fg_l<l>']`` (mean per-cell ``1 - cos``,
    or per-cell relative squared error, on the masked cells; absent when no cell is masked) and ``diag['fgfrac_l<l>']``
    are filled (no gradient; the loss is unchanged). Returns ``(L_lat, {l: L_l})`` (float32)."""
    if loss not in LATENT_LOSSES:
        raise ValueError(f"latent loss must be one of {LATENT_LOSSES}, got {loss!r}")
    per_level: Dict[int, torch.Tensor] = {}
    for lv, tg in targets.items():
        st = _per_sample_latent(out_s, lv)
        if len(st) != len(tg):
            raise ValueError(f"latent level {lv}: {len(st)} student vs {len(tg)} teacher samples")
        mk = None if fg_masks is None else fg_masks.get(int(lv))
        tot, nvox, den = None, 0, None
        fg_sum, fg_n = 0.0, 0
        for i, (s, t) in enumerate(zip(st, tg)):
            if tuple(s.shape) != tuple(t.shape):
                raise ValueError(f"latent level {lv}: student {tuple(s.shape)} vs teacher {tuple(t.shape)}")
            p = (s if predictor is None else predictor(s, lv)).float()
            t = t.float()
            if loss == "cos":
                vmap = 1.0 - F.cosine_similarity(p, t, dim=1, eps=eps)
                v = vmap.sum()
            else:
                vmap = (p - t).pow(2).sum(dim=1)
                v = vmap.sum()
                e = t.pow(2).sum().detach()
                den = e if den is None else den + e
            n = t.shape[0] * t.shape[2] * t.shape[3] * t.shape[4]
            tot, nvox = (v if tot is None else tot + v), nvox + n
            if mk is not None and diag is not None and i < len(mk):
                with torch.no_grad():
                    m = mk[i].reshape(vmap.shape)
                    k = int(m.sum())
                    if k:
                        fg_sum += float(vmap.detach()[m].sum())
                        fg_n += k
        if loss == "cos":
            per_level[lv] = tot / max(nvox, 1)
        else:
            per_level[lv] = tot / den.clamp_min(eps)
        if mk is not None and diag is not None:
            diag[f"fgfrac_l{lv}"] = fg_n / max(nvox, 1)
            if fg_n:
                v_fg = fg_sum / fg_n
                if loss == "mse":  # same normalisation as the loss (per-cell mean target energy)
                    v_fg = v_fg * nvox / max(float(den), eps)
                diag[f"fg_l{lv}"] = v_fg
    if not per_level:
        raise ValueError("latent_loss needs at least one level")
    return torch.stack(list(per_level.values())).sum(), per_level


def present_families(sample: Dict[str, Any]) -> Tuple[str, ...]:
    """K sample: the families (canonical order) with an image in ``sources`` and ``avail`` True."""
    fams = tuple(sample.get("families") or tuple(sample.get("sources") or ()))
    src = sample.get("sources") or {}
    av = sample.get("avail")
    a = [True] * len(fams) if av is None else [bool(v) for v in torch.as_tensor(av).reshape(-1).tolist()]
    return tuple(f for f, ok in zip(fams, a) if ok and (src.get(f) or {}).get("image") is not None)


def draw_withheld(sample: Dict[str, Any], rng: Any) -> Tuple[str, ...]:
    """K-family subset student: with the present set S (n = |S| >= 2), w ~ U{1 .. 2^n - 2} (numpy ``rng``)
    gives the withheld set W (bits of w over S, canonical order), a non-empty proper subset of S; the kept set S \\ W is
    then uniform over the 2^n - 2 non-empty proper subsets (n = 2: each single family with 1/2, as in the ref/aux modes).
    n < 2: nothing withheld (no draw)."""
    S = present_families(sample)
    n = len(S)
    if n < 2:
        return ()
    w = int(rng.integers(1, 2 ** n - 1))
    return tuple(f for j, f in enumerate(S) if (w >> j) & 1)


def has_both(sample: Dict[str, Any]) -> bool:
    """True when the sample carries both the ref and the aux image (K sample: >= 2 present families)."""
    if "sources" in sample:  # K-family sample (two-source ref/aux samples have no 'sources')
        return len(present_families(sample)) >= 2
    ref, aux = sample.get("ref"), sample.get("aux")
    return ref is not None and aux is not None and ref.get("image") is not None and aux.get("image") is not None


def _per_sample(out: Dict[str, Any], key: str) -> List[Optional[torch.Tensor]]:
    """``out[key]`` split into per-sample ``[1,Z,H,W]`` tensors cropped to each sample's own grid (None if absent)."""
    t = out.get(key)
    if not isinstance(t, torch.Tensor):
        return []
    shapes = out.get(SHAPE_KEY[key]) or [tuple(t.shape[-3:])] * t.shape[0]
    res: List[Optional[torch.Tensor]] = []
    for i, sh in enumerate(shapes):
        res.append(None if sh is None else t[i, :, : sh[0], : sh[1], : sh[2]])
    return res


@torch.no_grad()
def teacher_targets(out: Dict[str, Any]) -> Dict[str, List[Optional[torch.Tensor]]]:
    """Detached float32 teacher probabilities per output key, per sample (cropped to the sample grids)."""
    tg: Dict[str, List[Optional[torch.Tensor]]] = {}
    for k in KEYS:
        per = _per_sample(out, k)
        if per:
            tg[k] = [None if t is None else torch.sigmoid(t.detach().float()) for t in per]
    return tg


def select(targets: Dict[str, List[Optional[torch.Tensor]]], idx: List[int]) -> Dict[str, List[Optional[torch.Tensor]]]:
    return {k: [v[i] for i in idx] for k, v in targets.items()}


def distill_loss(out_s: Dict[str, Any], targets: Dict[str, List[Optional[torch.Tensor]]], smooth: float = 1.0
                 ) -> Optional[torch.Tensor]:
    """Mean over the keys present in both teacher and student (identical per-sample shapes) of
    ``mean-voxel BCE(student_logits, teacher_probs) + soft Dice(sigmoid(student_logits), teacher_probs)``
    (batch Dice and BCE over all voxels of the samples). ``None`` when no key matches."""
    terms = []
    for k, tg in targets.items():
        st = _per_sample(out_s, k)
        pairs = [(s, t) for s, t in zip(st, tg) if s is not None and t is not None and s.shape == t.shape]
        if not pairs or len(st) != len(tg):
            continue
        if pairs[0][0].shape[0] > 1:  # K-family R > 1 region channels: mean over regions of the per-region term
            terms.append(_distill_regions(pairs, smooth))
            continue
        bce = inter = denom = None
        nvox = 0
        for s, t in pairs:
            s = s.float()
            p = torch.sigmoid(s)
            b = F.binary_cross_entropy_with_logits(s, t, reduction="sum")
            i, d = (p * t).sum(), p.sum() + t.sum()
            bce, inter, denom = (b, i, d) if bce is None else (bce + b, inter + i, denom + d)
            nvox += t.numel()
        terms.append(bce / max(nvox, 1) + 1.0 - (2.0 * inter + smooth) / (denom + smooth))
    if not terms:
        return None
    return torch.stack(terms).mean()


def _distill_regions(pairs: List[Tuple[torch.Tensor, torch.Tensor]], smooth: float) -> torch.Tensor:
    """R > 1 (K-family): per region c the batch BCE (mean over voxels) + soft Dice of the student logits against the
    teacher probabilities, then the mean over regions."""
    R = int(pairs[0][0].shape[0])
    per = []
    for c in range(R):
        bce = inter = denom = None
        nvox = 0
        for s, t in pairs:
            sc = s[c].float()
            tc = t[c]
            p = torch.sigmoid(sc)
            b = F.binary_cross_entropy_with_logits(sc, tc, reduction="sum")
            i, d = (p * tc).sum(), p.sum() + tc.sum()
            bce, inter, denom = (b, i, d) if bce is None else (bce + b, inter + i, denom + d)
            nvox += tc.numel()
        per.append(bce / max(nvox, 1) + 1.0 - (2.0 * inter + smooth) / (denom + smooth))
    return torch.stack(per).mean()


# --------------------------------------------------------------------------------------------------------------------
# Log soft-volume consistency and the fusion no-worse-than-the-subset hinge
# --------------------------------------------------------------------------------------------------------------------
def _voxel_ml(sample: Dict[str, Any]) -> float:
    sp = torch.as_tensor(sample["ref"]["spacing"]).detach().to("cpu", torch.float64).flatten()[:3]
    return float(sp.prod()) / 1000.0


def soft_volume_loss(out_s: Dict[str, Any], targets: Dict[str, List[Optional[torch.Tensor]]],
                     batch: Sequence[Dict[str, Any]], eps_ml: float = 0.1,
                     dilate_zyx: Sequence[int] = (1, 3, 3), thr: float = 0.05
                     ) -> Tuple[Optional[torch.Tensor], List[torch.Tensor]]:
    """Log soft-volume consistency, float32 with autocast disabled.

    Per sample ``i`` (``targets`` = :func:`select`-ed teacher probabilities, ``batch`` the matching samples): ``p_T`` =
    ``targets['ref_logits'][i]`` (detached), ``p_S = sigmoid(student ref logits)`` on the same ref grid; ROI = ``p_T >
    thr`` dilated by ``dilate_zyx`` voxels (max-pool, no gradient); ``V = sum_ROI p * voxel_mL`` (voxel volume from
    ``batch[i]['ref']['spacing']``); ``L_i = |log((V_S + eps) / (V_T + eps))|`` (an empty ROI gives 0). Returns
    ``(mean_i L_i, [L_i])`` or ``(None, [])`` when no sample has a ref prediction."""
    st = _per_sample(out_s, "ref_logits")
    tg = targets.get("ref_logits") or []
    if not st or not tg:
        return None, []
    if len(st) != len(tg) or len(st) != len(batch):
        raise ValueError(f"soft_volume_loss: {len(st)} student / {len(tg)} teacher / {len(batch)} samples")
    dz, dy, dx = (int(v) for v in dilate_zyx)
    vals: List[torch.Tensor] = []
    dev_type = st[0].device.type if st[0] is not None else "cpu"
    with torch.autocast(device_type=dev_type, enabled=False):
        for s, t, smp in zip(st, tg, batch):
            if s is None or t is None:
                continue
            if tuple(s.shape) != tuple(t.shape):
                raise ValueError(f"soft_volume_loss: student {tuple(s.shape)} vs teacher {tuple(t.shape)}")
            if s.shape[0] > 1:  # K-family R > 1: mean over regions of the per-region log soft-volume ratio
                vals.append(_soft_volume_regions(s, t, _voxel_ml(smp), eps_ml, (dz, dy, dx), thr))
                continue
            p_t = t.detach().float()
            p_s = torch.sigmoid(s.float())
            with torch.no_grad():
                roi = F.max_pool3d((p_t > thr).float().reshape(1, 1, *p_t.shape[-3:]),
                                   kernel_size=(2 * dz + 1, 2 * dy + 1, 2 * dx + 1), stride=1,
                                   padding=(dz, dy, dx)).reshape(p_t.shape) > 0
                roi_f = roi.float()
            vv = _voxel_ml(smp)
            v_s = (p_s * roi_f).sum() * vv
            v_t = (p_t * roi_f).sum() * vv
            vals.append((torch.log(v_s + eps_ml) - torch.log(v_t + eps_ml)).abs())
    if not vals:
        return None, []
    return torch.stack(vals).mean(), vals


def _soft_volume_regions(s: torch.Tensor, t: torch.Tensor, vv: float, eps_ml: float, dil: Sequence[int],
                         thr: float) -> torch.Tensor:
    """R > 1: ``mean_c |log((V_S,c + eps) / (V_T,c + eps))|`` with ``V_c = sum_{ROI_c} p_c * voxel_mL`` and ROI_c = teacher
    ``p_c > thr`` dilated by ``dil`` (z, y, x); float32 (the caller disables autocast)."""
    dz, dy, dx = (int(v) for v in dil)
    p_t = t.detach().float()
    p_s = torch.sigmoid(s.float())
    with torch.no_grad():
        roi = F.max_pool3d((p_t > thr).float().unsqueeze(0), kernel_size=(2 * dz + 1, 2 * dy + 1, 2 * dx + 1),
                           stride=1, padding=(dz, dy, dx))[0] > 0
        roi_f = roi.float()
    v_s = (p_s * roi_f).flatten(1).sum(1) * vv
    v_t = (p_t * roi_f).flatten(1).sum(1) * vv
    return (torch.log(v_s + eps_ml) - torch.log(v_t + eps_ml)).abs().mean()


def ref_seg_loss(out: Dict[str, Any], batch: Sequence[Dict[str, Any]], cfg: Dict[str, Any],
                 idx: Optional[Sequence[int]] = None) -> Optional[torch.Tensor]:
    """The ``seg_ref`` term of the TANDEM loss alone (``dice_weight * Dice + ce_weight * BCE`` of ``ref_logits`` vs the
    labelled ref masks, batch Dice, the same masking and pole weights as ``seg_ref``) over the samples ``idx`` (all when
    None) of ``out`` / ``batch``; float32, autocast disabled. ``None`` when none of them is labelled."""
    if str(((cfg or {}).get("loss") or {}).get("name", "")) in K_LOSSES:  # K-family: mean over regions (additive)
        from . import losses_tandem_k as LK
        return LK.ref_seg_loss(out, batch, cfg, idx)
    from . import losses_tandem as LT

    p = LT._params(cfg)
    ref_logits: torch.Tensor = out["ref_logits"]
    shapes = out.get("ref_shapes") or [tuple(ref_logits.shape[-3:])] * ref_logits.shape[0]
    sel = list(range(len(batch))) if idx is None else [int(i) for i in idx]
    with torch.autocast(device_type=ref_logits.device.type, enabled=False):
        logits = [LT._crop(ref_logits[b], shapes[b]) for b in sel]
        sub = [batch[b] for b in sel]
        masks = [LT._mask(s, "ref") for s in sub]
        r = LT._dice_ce(logits, masks, p["smooth"], LT.ref_pole_weights(sub, masks, p))
    if r is None:
        return None
    return p["dice_weight"] * r[0] + p["ce_weight"] * r[1]


def fusion_hinge(ld: torch.Tensor, ls: Any, margin: float = 0.0) -> torch.Tensor:
    """``relu(L_seg(full) - sg(L_seg(student)) - margin)``: gradient into the full-input path only. A positive
    ``margin`` (e.g. 0.05) makes the hinge fire only on clear fusion failures, not on noise-level differences."""
    if isinstance(ls, torch.Tensor):
        ls = ls.detach().to(ld.dtype)
    return F.relu(ld - ls - float(margin))
