"""Frozen V-JEPA 2.1 video encoder with a segmentation decoder. Importing this package registers ``vjepa_seg`` in
``anvs.models.registry``.

The official V-JEPA code (a local clone, see ``backbone.VJEPA_REPO``) is imported lazily inside
``backbone.build_vjepa21_encoder``, so importing this package is cheap and never touches it.
"""
from . import vjepa_seg  # noqa: F401  (registration side effect)
from .backbone import BACKBONES, build_vjepa21_encoder, encode_clip, tokens_to_map  # noqa: F401

VJEPA_NAMES = ("vjepa_seg",)
