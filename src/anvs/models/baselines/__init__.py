"""Baseline model zoo. Importing this package registers every baseline in ``anvs.models.registry``.

Registered (trainable, ``expects_tensor=True``): unet3d_aniso, segresnet, attention_unet, swin_unetr, unetr, mednext,
mednext_aniso, attn25d, dynunet. The missing-modality fusion baselines (``hemis_unet``, ``rfnet``, ``mmformer``) and the
evidential wrappers register when their modules are imported (configs list them in ``extra_imports``).
Reference only (not registered, needs the ground truth): ``sam2_ref.Sam2BoxRef``.
"""
from . import monai_nets, dynunet, attn25d  # noqa: F401  (registration side effects)
from ._common import TensorSegWrapper, sliding_window_logits  # noqa: F401

BASELINE_NAMES = ("unet3d_aniso", "segresnet", "attention_unet", "swin_unetr", "unetr", "mednext", "mednext_aniso",
                  "attn25d", "dynunet")
