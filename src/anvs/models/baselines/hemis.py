"""``hemis_unet``: HeMIS (Havaei et al., MICCAI 2016) in its U-Net form (U-HeMIS, Dorent et al. 2019; the HeMIS
baseline of the RFNet and mmFormer papers), re-implemented here from the papers for anisotropic multi-family input.

* Back end: one encoder per modality, the anisotropic 3D U-Net encoder of this package
  (``unet3d_aniso`` stages: 2 x conv-IN-LeakyReLU, kernels (1,3,3) in stages 0-1, max-pool (1,2,2) x2 then (2,2,2) x2,
  features 32-64-128-256-320).
* Abstraction layer (the HeMIS fusion): at every level l, the first and second moments over the AVAILABLE modalities,
  mean_l = 1/|S| sum_{k in S} f_k,l and var_l = 1/(|S|-1) sum (f_k,l - mean_l)^2 (var := 0 when |S| = 1, as in the
  paper), concatenated channel-wise (2 C_l). A missing modality is simply not part of S.
* Front end: one shared U-Net decoder on the fused moments (transposed-conv up-sampling, concat with the fused skip,
  2 x conv-IN-LeakyReLU), 1x1 head to one logit.
* Training: the HeMIS random modality dropping, i.e. a uniform draw over the non-empty available subsets
  (:func:`mmfusion_common.draw_training_subset`); loss = the engine's ``dice_ce`` (HeMIS has no auxiliary term).
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import torch
import torch.nn as nn

from ..registry import register_model
from ._common import TensorSegWrapper, as_triple, check_params, stride_product
from .mmfusion_common import K_MOD, fusion_mask
from .monai_nets import _DoubleConv

_KEYS = ("in_channels", "features", "kernels", "pools", "pad_mode", "out_channels")


class HeMISUNet(nn.Module):
    """``k_mod`` modality encoders (default 2: two families) and ``out_channels`` region logits (default 1)."""

    def __init__(self, feats: Sequence[int], kernels: Sequence[Sequence[int]], pools: Sequence[Sequence[int]],
                 k_mod: int = K_MOD, out_channels: int = 1) -> None:
        super().__init__()
        self.feats, self.pools = list(feats), [as_triple(p) for p in pools]
        self.k = int(k_mod)
        self.enc = nn.ModuleList()
        for _ in range(self.k):
            stages = nn.ModuleList()
            cin = 1
            for f, k in zip(feats, kernels):
                stages.append(_DoubleConv(cin, f, k))
                cin = f
            self.enc.append(stages)
        self.pool = nn.ModuleList([nn.MaxPool3d(p, p) for p in self.pools])
        self.up, self.dec = nn.ModuleList(), nn.ModuleList()
        prev = 2 * feats[-1]  # fused bottleneck moments
        for i in range(len(feats) - 2, -1, -1):
            self.up.append(nn.ConvTranspose3d(prev, feats[i], self.pools[i], self.pools[i]))
            self.dec.append(_DoubleConv(feats[i] + 2 * feats[i], feats[i], kernels[i]))
            prev = feats[i]
        self.head = nn.Conv3d(feats[0], int(out_channels), 1)

    def encode(self, k: int, x: torch.Tensor) -> List[torch.Tensor]:
        outs = []
        for i, st in enumerate(self.enc[k]):
            if i > 0:
                x = self.pool[i - 1](x)
            x = st(x)
            outs.append(x)
        return outs

    @staticmethod
    def moments(fs: List[torch.Tensor], m: torch.Tensor) -> torch.Tensor:
        """HeMIS abstraction: [mean, var] over the modalities with m[b, k] = True. fs: K tensors [B,C,...]."""
        st = torch.stack(fs, 1).float()  # [B,K,C,...]
        w = m.to(st.dtype).view(m.shape[0], m.shape[1], *([1] * (st.ndim - 2)))
        n = w.sum(1)  # [B,1,...]
        mean = (st * w).sum(1) / n.clamp(min=1.0)
        var = (((st - mean.unsqueeze(1)) ** 2) * w).sum(1) / (n - 1.0).clamp(min=1.0)
        var = torch.where(n > 1.5, var, torch.zeros_like(var))
        return torch.cat([mean, var], 1).to(fs[0].dtype)

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        _, m = fusion_mask(x, self.training)
        # modalities outside the subset contribute nothing to the moments; their encoder is only run when some
        # sample of the batch uses that modality (the moment weights of the others are zero)
        feats = []
        for k in range(self.k):
            if bool(m[:, k].any()):
                feats.append(self.encode(k, x[:, k:k + 1]))
            else:
                feats.append(None)
        ref = next(f for f in feats if f is not None)
        fused = []
        for lvl in range(len(self.feats)):
            fl = [feats[k][lvl] if feats[k] is not None else torch.zeros_like(ref[lvl]) for k in range(self.k)]
            fused.append(self.moments(fl, m))
        d = fused[-1]
        for j, i in enumerate(range(len(self.feats) - 2, -1, -1)):
            d = self.up[j](d)
            d = self.dec[j](torch.cat([fused[i], d], 1))
        return {"logits": self.head(d)}


@register_model("hemis_unet")
def build_hemis_unet(params: Dict[str, Any]) -> nn.Module:
    """params: in_channels=2 ([T1 family, T2 family]; K-family: the number of modality channels k_mod >= 2),
    features, kernels, pools, pad_mode, out_channels=1 (K-family: one sigmoid per region)."""
    check_params(params, _KEYS, "hemis_unet")
    k = int(params.get("in_channels", 2))
    if k < 2:
        raise ValueError("hemis_unet needs in_channels >= 2 modality channels (e.g. [T1 family, T2 family])")
    feats = list(params.get("features", [32, 64, 128, 256, 320]))
    kernels = params.get("kernels", [[1, 3, 3], [1, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3]])
    pools = params.get("pools", [[1, 2, 2], [1, 2, 2], [2, 2, 2], [2, 2, 2]])
    net = HeMISUNet(feats, kernels, pools, k_mod=k, out_channels=int(params.get("out_channels", 1)))
    return TensorSegWrapper(net, k, stride_product(pools), "hemis_unet",
                            spec={"paper": "Havaei et al. MICCAI 2016 (U-HeMIS form)", "features": feats,
                                  "kernels": kernels, "pools": pools, "fusion": "mean+var over available modalities"},
                            pad_mode=params.get("pad_mode", "replicate"))
