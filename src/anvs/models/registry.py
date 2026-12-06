"""Model registry (binding API).

    @register_model("name")
    def build(cfg: dict) -> torch.nn.Module: ...
    model = build_model({"name": "...", "params": {...}})

A model's forward takes a BATCH (python list of sample dicts, see anvs.contracts) OR, for simple baselines that opt in via
`model.expects_tensor = True`, a stacked tensor [B,C,Z,H,W] prepared by the training loop (ref image, plus aux resampled when
cfg.data.mode == 'dual_resampled'). Every forward returns the output dict of anvs.contracts.
"""
from __future__ import annotations
import importlib
from typing import Callable, Dict

_REGISTRY: Dict[str, Callable] = {}


def register_model(name: str):
    def deco(fn: Callable):
        if name in _REGISTRY and _REGISTRY[name] is not fn:
            raise KeyError(f"model '{name}' already registered")
        _REGISTRY[name] = fn
        return fn
    return deco


def _autoload() -> None:
    for mod in ("anvs.models.baselines", "anvs.models.tandem", "anvs.models.vjepa", "anvs.models.dino", "anvs.models.ivnext"):
        try:
            importlib.import_module(mod)
        except ModuleNotFoundError as e:  # sub-package not written yet
            if mod.split(".")[-1] not in str(e):
                raise
        except Exception as e:  # surface real import errors loudly but do not kill the registry
            print(f"[registry] warning: importing {mod} failed: {e!r}")


def list_models():
    _autoload()
    return sorted(_REGISTRY)


def build_model(cfg: dict):
    _autoload()
    name = cfg["name"]
    if name not in _REGISTRY:
        raise KeyError(f"unknown model '{name}'. Known: {sorted(_REGISTRY)}")
    return _REGISTRY[name](cfg.get("params", {}) or {})
