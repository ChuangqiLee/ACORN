"""``dynunet``: MONAI DynUNet with an nnU-Net-style anisotropic plan.

``nnunet_like_plan(spacing_zhw, patch_zhw)`` re-implements the nnU-Net v2 3d_fullres topology heuristic
(``get_pool_and_conv_props``) closely enough for our grids:

* an axis is pooled at a stage only if its current spacing is <= 2x the current minimum spacing and its feature-map size
  stays >= 4 (``min_feature_map``) after pooling;
* an axis gets kernel 3 once its current spacing is <= 2x the minimum spacing (otherwise kernel 1, i.e. in-plane-only
  convolutions while the data are still strongly anisotropic);
* at most ``max_pools`` pooling stages (nnU-Net caps 3D networks at 5-6 poolings; ``max_pools=6`` here).

For spacing (Z,H,W) = (6.5, 0.7, 0.7) mm and patch 24x320x320 this yields

    kernels  (1,3,3) (1,3,3) (1,3,3) (3,3,3) (3,3,3) (3,3,3) (3,3,3)
    strides  1       (1,2,2) (1,2,2) (1,2,2) (2,2,2) (2,2,2) (1,2,2)

(bottleneck 6x5x5), filters 32-64-128-256-320-320-320, i.e. the plan nnU-Net produces for this kind of data. The input
must be divisible by the stride product (Z % 4, H/W % 64); the wrapper pads internally.
Deep supervision (nnU-Net default) is available with ``deep_supervision: true``: the full-resolution head is returned as
``ref_logits`` and the lower heads (upsampled to full resolution by MONAI) as ``out['deep_supervision']`` (list,
highest resolution first). The generic ``dice_ce`` loss ignores that key.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn

from ..registry import register_model
from ._common import TensorSegWrapper, check_params, stride_product


def nnunet_like_plan(spacing_zhw: Sequence[float] = (6.5, 0.7, 0.7), patch_zhw: Sequence[int] = (24, 320, 320),
                     max_pools: int = 6, min_feature_map: int = 4
                     ) -> Tuple[List[Tuple[int, int, int]], List[Tuple[int, int, int]]]:
    """Return (kernels, strides) per stage; strides[0] == (1,1,1)."""
    sp = [float(s) for s in spacing_zhw]
    sz = [int(s) for s in patch_zhw]
    kernels: List[Tuple[int, int, int]] = []
    strides: List[Tuple[int, int, int]] = [(1, 1, 1)]

    def kern(cur: List[float]) -> Tuple[int, int, int]:
        m = min(cur)
        return tuple(3 if c <= 2 * m else 1 for c in cur)  # type: ignore[return-value]

    kernels.append(kern(sp))
    for _ in range(max_pools):
        m = min(sp)
        st = tuple(2 if (s <= 2 * m and n // 2 >= min_feature_map) else 1 for s, n in zip(sp, sz))
        if all(v == 1 for v in st):
            break
        sp = [s * v for s, v in zip(sp, st)]
        sz = [n // v for n, v in zip(sz, st)]
        strides.append(st)  # type: ignore[arg-type]
        kernels.append(kern(sp))
    return kernels, strides


class _DynUNetDS(nn.Module):
    """DynUNet returning [main, *deep_supervision] as a dict for the wrapper."""

    def __init__(self, net: nn.Module, deep: bool) -> None:
        super().__init__()
        self.net = net
        self.deep = deep

    def forward(self, x: torch.Tensor) -> Any:
        y = self.net(x)
        if self.deep and self.training and y.ndim == 6:
            return {"logits": y[:, 0], "deep_supervision": [y[:, i] for i in range(1, y.shape[1])]}
        return y


@register_model("dynunet")
def build_dynunet(params: Dict[str, Any]) -> nn.Module:
    """params: in_channels=2, spacing=[6.5,0.7,0.7] (Z,H,W mm), plan_patch=[24,320,320], max_pools=6,
    filters=[32,64,128,256,320,320,320] (truncated/extended to the number of stages), res_block=False,
    deep_supervision=False, deep_supr_num=2, kernels/strides (explicit override), pad_mode, out_channels=1 (K-family:
    one sigmoid per region)."""
    keys = ("in_channels", "pad_mode", "spacing", "plan_patch", "max_pools", "filters", "res_block",
            "deep_supervision", "deep_supr_num", "kernels", "strides", "out_channels")
    check_params(params, keys, "dynunet")
    from monai.networks.nets import DynUNet

    cin = int(params.get("in_channels", 2))
    if "kernels" in params or "strides" in params:
        kernels = [tuple(int(v) for v in k) for k in params["kernels"]]
        strides = [tuple(int(v) for v in s) for s in params["strides"]]
    else:
        kernels, strides = nnunet_like_plan(params.get("spacing", [6.5, 0.7, 0.7]),
                                            params.get("plan_patch", [24, 320, 320]),
                                            int(params.get("max_pools", 6)))
    n = len(kernels)
    base = list(params.get("filters", [32, 64, 128, 256, 320, 320, 320]))
    filters = [min(320, 32 * 2 ** i) if i >= len(base) else int(base[i]) for i in range(n)]
    deep = bool(params.get("deep_supervision", False))
    net = DynUNet(spatial_dims=3, in_channels=cin, out_channels=int(params.get("out_channels", 1)),
                  kernel_size=kernels, strides=strides,
                  upsample_kernel_size=strides[1:], filters=filters, norm_name=("INSTANCE", {"affine": True}),
                  act_name=("leakyrelu", {"inplace": True, "negative_slope": 0.01}), deep_supervision=deep,
                  deep_supr_num=int(params.get("deep_supr_num", 2)), res_block=bool(params.get("res_block", False)))
    return TensorSegWrapper(_DynUNetDS(net, deep), cin, stride_product(strides), "dynunet",
                            spec={"kernels": [list(k) for k in kernels], "strides": [list(s) for s in strides],
                                  "filters": filters, "deep_supervision": deep},
                            pad_mode=params.get("pad_mode", "replicate"))


__all__ = ["nnunet_like_plan"]
