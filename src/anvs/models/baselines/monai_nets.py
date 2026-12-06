"""MONAI-based baselines (U-Net, SegResNet, Attention U-Net, Swin UNETR, UNETR, MedNeXt).

Registered names (all ``expects_tensor=True``; input ``[B,C,Z,H,W]``, C = ``in_channels`` (1 or 2, order
``[ref, aux_resampled]``); output ``{'ref_logits': [B,1,Z,H,W], others None}``; any Z/H/W accepted, padded internally):

=================  ==================================================================================================
``unet3d_aniso``   Classic 3D U-Net (2x conv-IN-LeakyReLU per stage, max-pool down, transposed-conv up), 5 stages.
                   Kernels (1,3,3) in stages 0-1 and (3,3,3) below; pooling (1,2,2) after stages 0 and 1 (in-plane
                   only), then (2,2,2). Needs Z % 4, H/W % 16.
``segresnet``      MONAI ``SegResNetDS`` (the Auto3DSeg SegResNet) with ``resolution`` (Z,H,W) mm, which makes its
                   kernels/strides anisotropic until the spacing is ~isotropic; ``resolution: null`` gives the
                   isotropic SegResNet. Instance norm (batch 2 makes BatchNorm unreliable).
``attention_unet`` MONAI ``AttentionUnet`` with anisotropic strides (1,2,2),(1,2,2),(2,2,2),(2,2,2). MONAI uses one
                   kernel size for every layer, so kernels are isotropic 3 (documented compromise).
``swin_unetr``     MONAI ``SwinUNETR`` (v2 by default), window (2,7,7). MONAI's patch embedding is isotropic
                   (``patch_size`` is an int) and the stage merging halves every axis, so the network needs every axis
                   % 32: Z=24 is padded to 32 (documented compromise; padded slices are cropped from the output).
``unetr``          UNETR re-implemented with MONAI transformer/UNETR blocks and an anisotropic ViT patch (2,16,16)
                   (MONAI's UNETR hard-codes a 16^3 patch and a fixed ``img_size``). Learned positional embeddings are
                   defined on the grid of ``img_size`` (default 24x320x320 -> 12x20x20 tokens) and trilinearly
                   resampled for other input sizes. Decoder upsampling is (1,2,2) x3 then (2,2,2). Needs Z % 2, H/W % 16.
``mednext``        MONAI's port of MedNeXt (Roy et al., MICCAI 2023; Apache-2.0, ``monai.networks.nets.MedNeXt``)
                   in variant S/B/M/L. As published it down-samples isotropically (4x stride 2), so every axis % 16:
                   Z=24 is padded to 32.
``mednext_aniso``  Anisotropic variant: the same ConvNeXt-style MedNeXt blocks (depthwise conv -> GroupNorm -> 1x1
                   expand -> GELU -> 1x1 compress, residual; MedNeXt down/up blocks) re-implemented with anisotropic kernels (1,k,k) in
                   stages 0-1 and strides (1,2,2),(1,2,2),(2,2,2),(2,2,2). Needs Z % 4, H/W % 16.
=================  ==================================================================================================
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..registry import register_model
from ._common import GradCheckpoint, TensorSegWrapper, as_triple, check_params, lcm_triple, stride_product, wrap_checkpoint

_COMMON_KEYS = ("in_channels", "pad_mode")


def _in_ch(p: Dict[str, Any]) -> int:
    c = int(p.get("in_channels", 2))
    if c < 1:
        raise ValueError("in_channels must be >= 1")
    return c


# ----------------------------------------------------------------------------------------------------------------------
# anisotropic 3D U-Net
# ----------------------------------------------------------------------------------------------------------------------
class _DoubleConv(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: Sequence[int], dropout: float = 0.0) -> None:
        k3 = as_triple(k)
        pad = tuple(x // 2 for x in k3)
        layers: List[nn.Module] = [
            nn.Conv3d(cin, cout, k3, padding=pad, bias=False), nn.InstanceNorm3d(cout, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout3d(dropout))
        layers += [nn.Conv3d(cout, cout, k3, padding=pad, bias=False), nn.InstanceNorm3d(cout, affine=True),
                   nn.LeakyReLU(0.01, inplace=True)]
        super().__init__(*layers)


class AnisoUNet3D(nn.Module):
    """3D U-Net with per-stage kernels and pooling factors (Z,H,W)."""

    def __init__(self, in_channels: int, features: Sequence[int], kernels: Sequence[Sequence[int]],
                 pools: Sequence[Sequence[int]], dropout: float = 0.0, out_channels: int = 1) -> None:
        super().__init__()
        if not (len(features) == len(kernels) == len(pools) + 1):
            raise ValueError("need len(features) == len(kernels) == len(pools) + 1")
        self.pools = [as_triple(p) for p in pools]
        self.enc = nn.ModuleList()
        cin = in_channels
        for i, (f, k) in enumerate(zip(features, kernels)):
            self.enc.append(_DoubleConv(cin, f, k, dropout if i == len(features) - 1 else 0.0))
            cin = f
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in range(len(features) - 1, 0, -1):
            p = self.pools[i - 1]
            self.up.append(nn.ConvTranspose3d(features[i], features[i - 1], p, stride=p))
            self.dec.append(_DoubleConv(2 * features[i - 1], features[i - 1], kernels[i - 1]))
        self.head = nn.Conv3d(features[0], int(out_channels), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, blk in enumerate(self.enc):
            if i > 0:
                x = F.max_pool3d(x, self.pools[i - 1], self.pools[i - 1])
            x = blk(x)
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], dim=1))
        return self.head(x)


@register_model("unet3d_aniso")
def build_unet3d_aniso(params: Dict[str, Any]) -> nn.Module:
    """params: in_channels=2, features=[32,64,128,256,320], kernels, pools, dropout=0.0, pad_mode,
    out_channels=1 (K-family: one sigmoid per region)."""
    check_params(params, _COMMON_KEYS + ("features", "kernels", "pools", "dropout", "out_channels"), "unet3d_aniso")
    feats = list(params.get("features", [32, 64, 128, 256, 320]))
    kernels = params.get("kernels", [[1, 3, 3], [1, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3]])
    pools = params.get("pools", [[1, 2, 2], [1, 2, 2], [2, 2, 2], [2, 2, 2]])
    net = AnisoUNet3D(_in_ch(params), feats, kernels, pools, float(params.get("dropout", 0.0)),
                      out_channels=int(params.get("out_channels", 1)))
    return TensorSegWrapper(net, _in_ch(params), stride_product(pools), "unet3d_aniso",
                            spec={"features": feats, "kernels": kernels, "pools": pools},
                            pad_mode=params.get("pad_mode", "replicate"))


# ----------------------------------------------------------------------------------------------------------------------
# SegResNet (SegResNetDS, anisotropic via `resolution`)
# ----------------------------------------------------------------------------------------------------------------------
@register_model("segresnet")
def build_segresnet(params: Dict[str, Any]) -> nn.Module:
    """params: in_channels=2, init_filters=32, blocks_down=[1,2,2,4,4], resolution=[6.5,0.7,0.7] (Z,H,W mm) | null,
    norm='instance', act='relu', pad_mode."""
    from monai.networks.nets import SegResNetDS

    check_params(params, _COMMON_KEYS + ("init_filters", "blocks_down", "resolution", "norm", "act"), "segresnet")
    res = params.get("resolution", [6.5, 0.7, 0.7])
    net = SegResNetDS(spatial_dims=3, init_filters=int(params.get("init_filters", 32)), in_channels=_in_ch(params),
                      out_channels=1, act=params.get("act", "relu"), norm=params.get("norm", "instance"),
                      blocks_down=tuple(params.get("blocks_down", [1, 2, 2, 4, 4])), dsdepth=1,
                      resolution=tuple(float(r) for r in res) if res is not None else None)
    mult = tuple(int(v) for v in net.shape_factor())
    scales = None if net.anisotropic_scales is None else [[int(a) for a in s] for s in net.anisotropic_scales]
    return TensorSegWrapper(net, _in_ch(params), mult, "segresnet",
                            spec={"resolution_zhw": res, "anisotropic_scales": scales},
                            pad_mode=params.get("pad_mode", "replicate"))


# ----------------------------------------------------------------------------------------------------------------------
# Attention U-Net
# ----------------------------------------------------------------------------------------------------------------------
@register_model("attention_unet")
def build_attention_unet(params: Dict[str, Any]) -> nn.Module:
    """params: in_channels=2, channels=[32,64,128,256,320], strides=[[1,2,2],[1,2,2],[2,2,2],[2,2,2]],
    dropout=0.0, pad_mode."""
    from monai.networks.nets import AttentionUnet

    check_params(params, _COMMON_KEYS + ("channels", "strides", "dropout"), "attention_unet")
    ch = list(params.get("channels", [32, 64, 128, 256, 320]))
    strides = [tuple(int(v) for v in s) for s in params.get("strides", [[1, 2, 2], [1, 2, 2], [2, 2, 2], [2, 2, 2]])]
    if len(strides) != len(ch) - 1:
        raise ValueError("attention_unet: need len(strides) == len(channels) - 1")
    net = AttentionUnet(spatial_dims=3, in_channels=_in_ch(params), out_channels=1, channels=ch, strides=strides,
                        kernel_size=3, up_kernel_size=3, dropout=float(params.get("dropout", 0.0)))
    return TensorSegWrapper(net, _in_ch(params), stride_product(strides), "attention_unet",
                            spec={"channels": ch, "strides": strides, "kernel": "isotropic 3 (MONAI limitation)"},
                            pad_mode=params.get("pad_mode", "replicate"))


# ----------------------------------------------------------------------------------------------------------------------
# Swin UNETR
# ----------------------------------------------------------------------------------------------------------------------
@register_model("swin_unetr")
def build_swin_unetr(params: Dict[str, Any]) -> nn.Module:
    """params: in_channels=2, feature_size=48, window_size=[2,7,7], depths=[2,2,2,2], num_heads=[3,6,12,24],
    use_v2=True, use_checkpoint=False, drop_path=0.0, pad_mode."""
    from monai.networks.nets import SwinUNETR

    keys = ("feature_size", "window_size", "depths", "num_heads", "use_v2", "use_checkpoint", "drop_path")
    check_params(params, _COMMON_KEYS + keys, "swin_unetr")
    patch = 2  # MONAI: int only (isotropic)
    depths = tuple(params.get("depths", [2, 2, 2, 2]))
    net = SwinUNETR(in_channels=_in_ch(params), out_channels=1, patch_size=patch, depths=depths,
                    num_heads=tuple(params.get("num_heads", [3, 6, 12, 24])),
                    window_size=tuple(params.get("window_size", [2, 7, 7])),
                    feature_size=int(params.get("feature_size", 48)), use_v2=bool(params.get("use_v2", True)),
                    use_checkpoint=bool(params.get("use_checkpoint", False)),
                    dropout_path_rate=float(params.get("drop_path", 0.0)), spatial_dims=3)
    m = patch * 2 ** len(depths)  # 32: patch embedding + one merge per stage (decoder needs the last merge too)
    return TensorSegWrapper(net, _in_ch(params), (m, m, m), "swin_unetr",
                            spec={"patch_size": patch, "window_size": params.get("window_size", [2, 7, 7]),
                                  "compromise": "isotropic patch 2; Z padded to a multiple of 32 (24 -> 32)"},
                            pad_mode=params.get("pad_mode", "replicate"))


# ----------------------------------------------------------------------------------------------------------------------
# UNETR with anisotropic patch
# ----------------------------------------------------------------------------------------------------------------------
class AnisoUNETR(nn.Module):
    """UNETR (Hatamizadeh et al., WACV 2022) with an anisotropic ViT patch (pz,16,16).

    Hidden states of transformer layers 3/6/9/12 feed the MONAI UNETR decoder blocks; all decoder upsamplings are
    in-plane (1,2,2) except the last one, (pz,2,2), so the token grid (Z/pz, H/16, W/16) returns to full resolution.
    """

    def __init__(self, in_channels: int, img_size: Sequence[int] = (24, 320, 320), patch_z: int = 2,
                 feature_size: int = 16, hidden_size: int = 768, mlp_dim: int = 3072, num_heads: int = 12,
                 num_layers: int = 12, dropout: float = 0.0, norm_name: str = "instance") -> None:
        super().__init__()
        from monai.networks.blocks import UnetOutBlock, UnetrBasicBlock, UnetrPrUpBlock, UnetrUpBlock
        from monai.networks.blocks.transformerblock import TransformerBlock

        if patch_z not in (1, 2, 4):
            raise ValueError("patch_z must be 1, 2 or 4")
        if num_layers % 4:
            raise ValueError("num_layers must be a multiple of 4")
        self.patch = (patch_z, 16, 16)
        img = as_triple(img_size)
        self.base_grid = tuple(max(1, i // p) for i, p in zip(img, self.patch))
        self.hidden = hidden_size
        self.patch_embed = nn.Conv3d(in_channels, hidden_size, self.patch, stride=self.patch)
        n = self.base_grid[0] * self.base_grid[1] * self.base_grid[2]
        self.pos = nn.Parameter(torch.zeros(1, n, hidden_size))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(hidden_size, mlp_dim, num_heads, dropout, qkv_bias=False, use_flash_attention=True)
            for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_size)
        self.taps = [num_layers // 4 * i - 1 for i in (1, 2, 3)]
        up = (1, 2, 2)
        last = (patch_z, 2, 2)
        fs = feature_size
        kw = dict(spatial_dims=3, norm_name=norm_name)
        self.encoder1 = UnetrBasicBlock(in_channels=in_channels, out_channels=fs, kernel_size=3, stride=1,
                                        res_block=True, **kw)
        self.encoder2 = UnetrPrUpBlock(in_channels=hidden_size, out_channels=fs * 2, num_layer=2, kernel_size=3,
                                       stride=1, upsample_kernel_size=up, conv_block=True, res_block=True, **kw)
        self.encoder3 = UnetrPrUpBlock(in_channels=hidden_size, out_channels=fs * 4, num_layer=1, kernel_size=3,
                                       stride=1, upsample_kernel_size=up, conv_block=True, res_block=True, **kw)
        self.encoder4 = UnetrPrUpBlock(in_channels=hidden_size, out_channels=fs * 8, num_layer=0, kernel_size=3,
                                       stride=1, upsample_kernel_size=up, conv_block=True, res_block=True, **kw)
        self.decoder5 = UnetrUpBlock(in_channels=hidden_size, out_channels=fs * 8, kernel_size=3,
                                     upsample_kernel_size=up, res_block=True, **kw)
        self.decoder4 = UnetrUpBlock(in_channels=fs * 8, out_channels=fs * 4, kernel_size=3, upsample_kernel_size=up,
                                     res_block=True, **kw)
        self.decoder3 = UnetrUpBlock(in_channels=fs * 4, out_channels=fs * 2, kernel_size=3, upsample_kernel_size=up,
                                     res_block=True, **kw)
        self.decoder2 = UnetrUpBlock(in_channels=fs * 2, out_channels=fs, kernel_size=3, upsample_kernel_size=last,
                                     res_block=True, **kw)
        self.out = UnetOutBlock(spatial_dims=3, in_channels=fs, out_channels=1)

    def _pos(self, grid: Tuple[int, int, int]) -> torch.Tensor:
        if grid == self.base_grid:
            return self.pos
        p = self.pos.reshape(1, *self.base_grid, self.hidden).permute(0, 4, 1, 2, 3)
        p = F.interpolate(p.float(), size=grid, mode="trilinear", align_corners=False).to(self.pos.dtype)
        return p.permute(0, 2, 3, 4, 1).reshape(1, -1, self.hidden)

    def _to_grid(self, t: torch.Tensor, grid: Tuple[int, int, int]) -> torch.Tensor:
        return t.transpose(1, 2).reshape(t.shape[0], self.hidden, *grid)

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        tok = self.patch_embed(x_in)
        grid = tuple(int(g) for g in tok.shape[2:])
        x = self.drop(tok.flatten(2).transpose(1, 2) + self._pos(grid))  # type: ignore[arg-type]
        hs = []
        for blk in self.blocks:
            x = blk(x)
            hs.append(x)
        x = self.norm(x)
        enc1 = self.encoder1(x_in)
        enc2 = self.encoder2(self._to_grid(hs[self.taps[0]], grid))  # type: ignore[arg-type]
        enc3 = self.encoder3(self._to_grid(hs[self.taps[1]], grid))  # type: ignore[arg-type]
        enc4 = self.encoder4(self._to_grid(hs[self.taps[2]], grid))  # type: ignore[arg-type]
        dec4 = self._to_grid(x, grid)  # type: ignore[arg-type]
        dec3 = self.decoder5(dec4, enc4)
        dec2 = self.decoder4(dec3, enc3)
        dec1 = self.decoder3(dec2, enc2)
        return self.out(self.decoder2(dec1, enc1))


@register_model("unetr")
def build_unetr(params: Dict[str, Any]) -> nn.Module:
    """params: in_channels=2, img_size=[24,320,320] (positional-embedding grid), patch_z=2, feature_size=16,
    hidden_size=768, mlp_dim=3072, num_heads=12, num_layers=12, dropout=0.0, pad_mode."""
    keys = ("img_size", "patch_z", "feature_size", "hidden_size", "mlp_dim", "num_heads", "num_layers", "dropout")
    check_params(params, _COMMON_KEYS + keys, "unetr")
    pz = int(params.get("patch_z", 2))
    net = AnisoUNETR(_in_ch(params), img_size=params.get("img_size", [24, 320, 320]), patch_z=pz,
                     feature_size=int(params.get("feature_size", 16)), hidden_size=int(params.get("hidden_size", 768)),
                     mlp_dim=int(params.get("mlp_dim", 3072)), num_heads=int(params.get("num_heads", 12)),
                     num_layers=int(params.get("num_layers", 12)), dropout=float(params.get("dropout", 0.0)))
    return TensorSegWrapper(net, _in_ch(params), (pz, 16, 16), "unetr",
                            spec={"patch": [pz, 16, 16], "pos_grid": list(net.base_grid),
                                  "compromise": "re-implemented on MONAI blocks for an anisotropic patch; positional "
                                                "embeddings resampled for sizes other than img_size"},
                            pad_mode=params.get("pad_mode", "replicate"))


# ----------------------------------------------------------------------------------------------------------------------
# MedNeXt (MONAI port, isotropic as published) and an anisotropic re-implementation
# ----------------------------------------------------------------------------------------------------------------------
@register_model("mednext")
def build_mednext(params: Dict[str, Any]) -> nn.Module:
    """params: in_channels=2, variant='B' (S|B|M|L), kernel_size=3, grad_checkpoint=False, pad_mode. Uses
    ``monai.networks.nets.create_mednext`` (port of MIC-DKFZ MedNeXt v1, residual up/down blocks, GroupNorm).
    ``grad_checkpoint`` checkpoints every encoder/decoder stage and the bottleneck (MedNeXt-B at batch 2 x 24x320x320
    otherwise peaks at ~34 GiB on a 40 GB A100)."""
    from monai.networks.nets.mednext import create_mednext

    check_params(params, _COMMON_KEYS + ("variant", "kernel_size", "grad_checkpoint"), "mednext")
    variant = str(params.get("variant", "B")).upper()
    net = create_mednext(variant, spatial_dims=3, in_channels=_in_ch(params), out_channels=1,
                         kernel_size=int(params.get("kernel_size", 3)), deep_supervision=False)
    if bool(params.get("grad_checkpoint", False)):
        wrap_checkpoint(net.enc_stages)
        wrap_checkpoint(net.dec_stages)
        net.bottleneck = GradCheckpoint(net.bottleneck)
    return TensorSegWrapper(net, _in_ch(params), (16, 16, 16), "mednext",
                            spec={"variant": variant, "kernel_size": int(params.get("kernel_size", 3)),
                                  "source": "monai.networks.nets.MedNeXt (Apache-2.0 port of MIC-DKFZ MedNeXt v1)",
                                  "compromise": "isotropic stride-2 down-sampling as published; Z padded to % 16"},
                            pad_mode=params.get("pad_mode", "replicate"))


class _MNBlock(nn.Module):
    """MedNeXt block with anisotropic kernel; ``mode`` = 'same' | 'down' | 'up' (stride ``s``)."""

    def __init__(self, cin: int, cout: int, exp: int, k: Sequence[int], mode: str = "same",
                 s: Sequence[int] = (1, 1, 1)) -> None:
        super().__init__()
        k3, s3 = as_triple(k), as_triple(s)
        pad = tuple(v // 2 for v in k3)
        self.mode = mode
        if mode == "up":
            outpad = tuple(v - 1 for v in s3)
            self.dw = nn.ConvTranspose3d(cin, cin, k3, stride=s3, padding=pad, output_padding=outpad, groups=cin)
            self.res = nn.ConvTranspose3d(cin, cout, 1, stride=s3, output_padding=outpad)
        else:
            self.dw = nn.Conv3d(cin, cin, k3, stride=s3, padding=pad, groups=cin)
            self.res = (nn.Conv3d(cin, cout, 1, stride=s3) if (mode == "down" or cin != cout) else None)
        self.norm = nn.GroupNorm(cin, cin)
        self.pw1 = nn.Conv3d(cin, exp * cin, 1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv3d(exp * cin, cout, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.pw2(self.act(self.pw1(self.norm(self.dw(x)))))
        return y + (x if self.res is None else self.res(x))


class AnisoMedNeXt(nn.Module):
    """MedNeXt topology (stem, n blocks per level, residual down/up blocks, skip addition, 1x1 head)."""

    def __init__(self, in_channels: int, init_filters: int = 32, kernel: int = 3,
                 strides: Sequence[Sequence[int]] = ((1, 2, 2), (1, 2, 2), (2, 2, 2), (2, 2, 2)),
                 z_kernel_levels: int = 2, enc_exp: Sequence[int] = (2, 3, 4, 4), bott_exp: int = 4,
                 dec_exp: Sequence[int] = (4, 4, 3, 2), blocks: int = 2) -> None:
        super().__init__()
        L = len(strides)
        ch = [init_filters * 2 ** i for i in range(L + 1)]
        ks = [(1, kernel, kernel) if i < z_kernel_levels else (kernel,) * 3 for i in range(L + 1)]
        self.stem = nn.Conv3d(in_channels, ch[0], 1)
        self.enc = nn.ModuleList(
            [nn.Sequential(*[_MNBlock(ch[i], ch[i], enc_exp[i], ks[i]) for _ in range(blocks)]) for i in range(L)])
        self.down = nn.ModuleList([_MNBlock(ch[i], ch[i + 1], enc_exp[i], ks[i], "down", strides[i]) for i in range(L)])
        self.bott = nn.Sequential(*[_MNBlock(ch[L], ch[L], bott_exp, ks[L]) for _ in range(blocks)])
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for j, i in enumerate(range(L - 1, -1, -1)):
            self.up.append(_MNBlock(ch[i + 1], ch[i], dec_exp[j], ks[i + 1], "up", strides[i]))
            self.dec.append(nn.Sequential(*[_MNBlock(ch[i], ch[i], dec_exp[j], ks[i]) for _ in range(blocks)]))
        self.head = nn.Conv3d(ch[0], 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        skips = []
        for enc, down in zip(self.enc, self.down):
            x = enc(x)
            skips.append(x)
            x = down(x)
        x = self.bott(x)
        for up, dec in zip(self.up, self.dec):
            x = dec(up(x) + skips.pop())
        return self.head(x)


@register_model("mednext_aniso")
def build_mednext_aniso(params: Dict[str, Any]) -> nn.Module:
    """params: in_channels=2, init_filters=32, kernel=3, strides, z_kernel_levels=2, blocks=2,
    grad_checkpoint=False, pad_mode. Expansion ratios follow MedNeXt-B (2,3,4,4 | 4 | 4,4,3,2)."""
    keys = ("init_filters", "kernel", "strides", "z_kernel_levels", "blocks", "grad_checkpoint")
    check_params(params, _COMMON_KEYS + keys, "mednext_aniso")
    strides = [tuple(int(v) for v in s) for s in params.get("strides", [[1, 2, 2], [1, 2, 2], [2, 2, 2], [2, 2, 2]])]
    if len(strides) != 4:
        raise ValueError("mednext_aniso: 4 strides (MedNeXt-B expansion ratios are defined for 4 levels)")
    net = AnisoMedNeXt(_in_ch(params), int(params.get("init_filters", 32)), int(params.get("kernel", 3)), strides,
                       int(params.get("z_kernel_levels", 2)), blocks=int(params.get("blocks", 2)))
    if bool(params.get("grad_checkpoint", False)):
        wrap_checkpoint(net.enc)
        wrap_checkpoint(net.dec)
        net.bott = GradCheckpoint(net.bott)
    return TensorSegWrapper(net, _in_ch(params), stride_product(strides), "mednext_aniso",
                            spec={"strides": strides, "kernel": int(params.get("kernel", 3)),
                                  "note": "MedNeXt-B blocks re-implemented with anisotropic kernels/strides"},
                            pad_mode=params.get("pad_mode", "replicate"))


__all__ = ["AnisoUNet3D", "AnisoUNETR", "AnisoMedNeXt", "lcm_triple"]
