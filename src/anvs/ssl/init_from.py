"""``train.init_from`` / ``train.init_lr_mult`` (used by ``anvs.train`` only when set).

``train.init_from`` keys:

=================  ====================================================================================================
``ckpt``           checkpoint path (relative paths resolve against the project root), e.g.
                   ``runs/P7_ssl_mim_pretrain/ckpt_best.pt``
``weights``        state-dict key inside the checkpoint (``ema`` = the pretrained EMA weights; ``model`` = the raw weights)
``prefix``         wrapper prefix stripped from the source keys (default ``body.``; keys without it are kept as they are)
``exclude``        module names that are never loaded: a source key is dropped when its name (after stripping) equals an
                   entry or starts with ``<entry>.`` (default: recon_head, mask_token, latent_head, raters, occ_head,
                   ssn_head, ds_heads, side_film -- the segmentation heads stay randomly initialised)
``strict``         false (required: the heads are missing by design)
``min_body_match`` minimum fraction of the target's BODY parameters (every state-dict key outside ``exclude``) that must
                   be matched by name and shape (default 0.95; below it the run fails)
``manifest_sha256`` optional: must equal the checkpoint's ``manifest_sha256`` (the pretraining manifest)
=================  ====================================================================================================

``train.init_lr_mult`` (optional, e.g. 0.5): the initialised parameters form their own optimizer group whose LR lambda is
the default one times ``init_lr_mult`` for the first ``train.init_lr_epochs`` (default 5) epochs.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Set, Tuple

import torch

DEFAULT_EXCLUDE = ("recon_head", "mask_token", "latent_head", "raters", "occ_head", "ssn_head", "ds_heads", "side_film")
INIT_KEYS = ("ckpt", "weights", "prefix", "exclude", "strict", "min_body_match", "manifest_sha256")


def _excluded(name: str, exclude: Tuple[str, ...]) -> bool:
    return any(name == e or name.startswith(e + ".") for e in exclude)


def _resolve(p: str) -> Path:
    q = Path(p)
    if q.is_absolute():
        return q
    root = Path(os.environ.get("AN_ROOT", Path(__file__).resolve().parents[3]))
    return (root / q).resolve()


def map_state_dict(src: Mapping[str, torch.Tensor], target: Mapping[str, torch.Tensor], prefix: str = "body.",
                   exclude: Tuple[str, ...] = DEFAULT_EXCLUDE, min_body_match: float = 0.95
                   ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Map source keys onto ``target`` (strip ``prefix``, drop ``exclude``, keep name+shape matches). Returns
    (matched state dict, info with counts); raises when the body match is below ``min_body_match``."""
    mapped: Dict[str, torch.Tensor] = {}
    dropped = 0
    for k, v in src.items():
        n = k[len(prefix):] if prefix and k.startswith(prefix) else k
        if _excluded(n, exclude) or _excluded(k, exclude):
            dropped += 1
            continue
        mapped[n] = v
    matched = {k: v for k, v in mapped.items() if k in target and tuple(v.shape) == tuple(target[k].shape)}
    shape_mismatch = sorted(k for k, v in mapped.items() if k in target and tuple(v.shape) != tuple(target[k].shape))
    unexpected = sorted(k for k in mapped if k not in target)
    missing = sorted(k for k in target if k not in matched)
    body = [k for k in target if not _excluded(k, exclude)]
    body_matched = sum(k in matched for k in body)
    frac = body_matched / max(len(body), 1)
    info = {"matched": len(matched), "missing": len(missing), "unexpected": len(unexpected),
            "shape_mismatch": len(shape_mismatch), "dropped_excluded": dropped, "body_keys": len(body),
            "body_matched": body_matched, "body_match_frac": round(frac, 6),
            "missing_body_keys": [k for k in missing if not _excluded(k, exclude)][:20],
            "unexpected_keys": unexpected[:20], "shape_mismatch_keys": shape_mismatch[:20]}
    if frac < float(min_body_match):
        raise ValueError(f"init_from: only {body_matched}/{len(body)} body keys matched ({frac:.3f} < "
                         f"{min_body_match}); first missing: {info['missing_body_keys'][:5]}")
    return matched, info


def apply_init_from(model: torch.nn.Module, spec: Mapping[str, Any], log: Optional[Callable[[str], None]] = None,
                    load_weights: bool = True) -> Tuple[Dict[str, Any], Set[str]]:
    """Load ``spec['ckpt'][spec['weights']]`` into ``model`` (strict=False) after the key mapping. Returns (info,
    names of the initialised parameters). ``load_weights=False`` (resume) only computes the parameter names."""
    bad = sorted(set(spec) - set(INIT_KEYS))
    if bad:
        raise ValueError(f"train.init_from: unknown keys {bad}; allowed {list(INIT_KEYS)}")
    if bool(spec.get("strict", False)):
        raise ValueError("train.init_from.strict must be false (segmentation heads are not in the source)")
    path = _resolve(str(spec["ckpt"]))
    if not path.exists():
        raise FileNotFoundError(f"train.init_from.ckpt {path} does not exist")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    which = str(spec.get("weights", "ema"))
    if which not in ck or not isinstance(ck[which], Mapping):
        raise KeyError(f"{path} has no state dict '{which}' (keys: {sorted(k for k in ck if isinstance(k, str))})")
    want_sha = spec.get("manifest_sha256")
    if want_sha and ck.get("manifest_sha256") and str(ck["manifest_sha256"]) != str(want_sha):
        raise ValueError(f"init_from: checkpoint manifest {ck['manifest_sha256']} != expected {want_sha}")
    exclude = tuple(str(e) for e in (spec.get("exclude") or DEFAULT_EXCLUDE))
    target = model.state_dict()
    matched, info = map_state_dict(ck[which], target, prefix=str(spec.get("prefix", "body.")), exclude=exclude,
                                   min_body_match=float(spec.get("min_body_match", 0.95)))
    if load_weights:
        res = model.load_state_dict(matched, strict=False)
        assert not res.unexpected_keys, res.unexpected_keys
    info.update(ckpt=str(path), weights=which, source_it=ck.get("it"), source_epoch=ck.get("epoch"),
                source_manifest_sha256=ck.get("manifest_sha256"), loaded=bool(load_weights),
                exclude=list(exclude))
    pnames = {n for n, _ in model.named_parameters()}
    names = {k for k in matched if k in pnames}
    info["init_params"] = len(names)
    if log is not None:
        log(f"init_from {path} [{which}]: matched {info['matched']} / missing {info['missing']} / unexpected "
            f"{info['unexpected']} / shape mismatch {info['shape_mismatch']} keys; body {info['body_matched']}/"
            f"{info['body_keys']} ({100 * info['body_match_frac']:.1f} %); {len(names)} parameters initialised"
            f"{'' if load_weights else ' (resume: names only, weights come from ckpt_last)'}")
    return info, names


def init_lr_lambdas(base: Callable[[int], float], mult: float, n_steps: int) -> Callable[[int], float]:
    """LR lambda of the initialised group: ``base(s) * mult`` for ``s < n_steps``, then ``base(s)``."""
    def f(step: int) -> float:
        return base(step) * (float(mult) if step < n_steps else 1.0)
    return f


def init_group_regex(names: Set[str]) -> str:
    """Exact-name regex for ``train.param_groups`` (``re.search`` semantics, anchored)."""
    import re

    return "^(?:" + "|".join(re.escape(n) for n in sorted(names)) + ")$"


__all__: List[str] = ["DEFAULT_EXCLUDE", "map_state_dict", "apply_init_from", "init_lr_lambdas", "init_group_regex"]
