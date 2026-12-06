"""Frozen InternVideo-Next video encoder with a segmentation decoder. Importing this package registers ``ivnext_seg``
in ``anvs.models.registry``. The backbone is a plain-torch port of the official modeling code (no transformers /
flash_attn); weights are read from ``pretrained/internvideo_next/`` under the repository root (``$ACORN_REPO``)."""
from . import ivnext_seg  # noqa: F401  (registration side effect)
from .backbone import build_internvideo_next, intermediate_tokens, tokens_to_map  # noqa: F401

IVNEXT_NAMES = ("ivnext_seg",)
