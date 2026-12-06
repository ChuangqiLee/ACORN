"""Loss dispatcher (binding API).

    loss, parts = anvs.losses.compute(out, batch, cfg)   # parts: dict of float tensors for logging

Dispatch by cfg['loss']['name'] (default 'dice_ce'). Generic losses live here. TANDEM-specific losses live in
anvs.losses_tandem and register through `register_loss('tandem', fn)`.
"""
from __future__ import annotations
import importlib
from typing import Callable, Dict, Tuple

_LOSSES: Dict[str, Callable] = {}


def register_loss(name: str):
    def deco(fn: Callable):
        _LOSSES[name] = fn
        return fn
    return deco


def _autoload():
    for mod in ("anvs.losses_generic", "anvs.losses_tandem"):
        try:
            importlib.import_module(mod)
        except ModuleNotFoundError as e:
            if mod.split(".")[-1] not in str(e):
                raise


def compute(out, batch, cfg) -> Tuple["torch.Tensor", Dict[str, float]]:
    _autoload()
    name = (cfg.get("loss") or {}).get("name", "dice_ce")
    if name not in _LOSSES:
        raise KeyError(f"unknown loss '{name}'. Known: {sorted(_LOSSES)}")
    return _LOSSES[name](out, batch, cfg)
