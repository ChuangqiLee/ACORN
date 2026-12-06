"""Frozen DINOv2 / DINOv3 per-slice image encoders with a segmentation decoder. Importing this package registers
``dino_seg`` in ``anvs.models.registry``. The official DINOv2/DINOv3 code (local clones, see ``backbone.DINOV2_REPO`` /
``backbone.DINOV3_REPO``) is imported lazily inside ``backbone.build_dino_encoder``, so importing this package is cheap.
"""
from . import dino_seg  # noqa: F401  (registration side effect)
from .backbone import BACKBONES, build_dino_encoder, encode_slices, resample_tokens  # noqa: F401

DINO_NAMES = ("dino_seg",)
