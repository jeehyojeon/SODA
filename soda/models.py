"""Backbone + 3 interchangeable heads.

The backbone (selectable; SODA uses ConvNeXt-Tiny without CBAM, ImageNet-pretrained
init, 224x224 input) is IDENTICAL across all conditions.  Only the final layer differs:

    'orig' / 'soft' : 1 logit  (sigmoid head)
    'beta'          : 2 outputs -> (alpha, beta) via softplus + 1e-4

The optional CBAM / ClassificationHead structure follows the authors' earlier
sperm-classification implementation.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

SOFTPLUS_EPS = 1e-4


# --------------------------------------------------------------------------- #
# CBAM (ported verbatim from the reference implementation)
# --------------------------------------------------------------------------- #
class ChannelAttention(nn.Module):
    def __init__(self, in_channels: int, reduction: int = 16) -> None:
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2,
                              bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(x))


class CBAM(nn.Module):
    def __init__(self, in_channels: int, reduction: int = 16,
                 kernel_size: int = 7) -> None:
        super().__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.channel_attention(x)
        x = x * self.spatial_attention(x)
        return x


# --------------------------------------------------------------------------- #
# Backbone factory
# --------------------------------------------------------------------------- #
# Each entry: name -> (constructor, weights-enum, in_channels of the feature map).
# All backbones expose a ``.features`` (or equivalent) that yields a (B, C, H, W)
# conv feature map, which feeds the CBAM head unchanged.  ``in_channels`` must be
# divisible by the CBAM reduction (16); every value below is (1024/1664/2048/
# 1280/768 all divisible by 16).
_BACKBONES = {
    "densenet121":        (tvm.densenet121,        tvm.DenseNet121_Weights,        1024),
    "densenet169":        (tvm.densenet169,        tvm.DenseNet169_Weights,        1664),
    "resnet50":           (tvm.resnet50,           tvm.ResNet50_Weights,           2048),
    "efficientnet_b0":    (tvm.efficientnet_b0,    tvm.EfficientNet_B0_Weights,    1280),
    "convnext_tiny":      (tvm.convnext_tiny,      tvm.ConvNeXt_Tiny_Weights,      768),
    "mobilenet_v3_small": (tvm.mobilenet_v3_small, tvm.MobileNet_V3_Small_Weights, 576),
    # VGG16 (Riordon 2019 baseline): .features conv stack outputs (B,512,7,7).
    "vgg16":              (tvm.vgg16,              tvm.VGG16_Weights,              512),
}


# timm ConvNeXt small-variant backbones (conv feature map, feed the CBAM head as
# a normal (B,C,H,W) map -- a pure backbone swap, nothing else changes).
_TIMM_CONV_BACKBONES = ("convnext_atto", "convnext_femto", "convnext_pico",
                        "convnext_nano")


class _TimmConvFeatures(nn.Module):
    """A timm conv backbone as a (B, C, H, W) feature extractor for the CBAM head.

    ``forward_features`` already returns a channels-first conv map, so the shared
    CBAM + avgpool + linear head attaches identically to the torchvision CNNs.
    """

    def __init__(self, name: str, pretrained: bool) -> None:
        super().__init__()
        import timm
        self.net = timm.create_model(
            name, pretrained=pretrained, num_classes=0, global_pool="")
        self.out_channels = self.net.num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net.forward_features(x)       # (B, C, H, W)


class _DeiTFeatures(nn.Module):
    """DeiT-Small (timm) as a (B, C, H, W) feature extractor for the CBAM head.

    A transformer emits a token sequence, not a conv map.  To keep the shared
    CBAM + avgpool + linear head IDENTICAL to the CNN backbones (a clean
    single-factor swap), we drop the [CLS] token and reshape the 14x14 patch
    tokens back to a (B, 384, 14, 14) spatial grid.
    """

    def __init__(self, pretrained: bool) -> None:
        super().__init__()
        import timm
        self.vit = timm.create_model(
            "deit_small_patch16_224", pretrained=pretrained,
            num_classes=0, global_pool="")
        self.embed_dim = 384

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.vit.forward_features(x)          # (B, 1+N, C) = [CLS] + patches
        f = f[:, 1:, :]                           # drop [CLS] -> (B, N, C)
        b, n, c = f.shape
        h = w = int(round(n ** 0.5))              # 196 -> 14x14
        return f.transpose(1, 2).reshape(b, c, h, w)


def _make_backbone(name: str, pretrained: bool) -> Tuple[nn.Module, int]:
    """Return (feature-extractor module -> (B,C,H,W), in_channels).

    The feature extractor drops the original global-pool + classifier so the
    shared CBAM + avgpool + linear head can be attached identically to every
    architecture (transformer tokens are reshaped to a spatial grid).
    """
    if name == "deit_small":
        feats = _DeiTFeatures(pretrained)
        return feats, feats.embed_dim
    if name in _TIMM_CONV_BACKBONES:
        feats = _TimmConvFeatures(name, pretrained)
        return feats, feats.out_channels
    if name not in _BACKBONES:
        raise ValueError(f"unknown backbone: {name}")
    ctor, weights_enum, in_channels = _BACKBONES[name]
    weights = weights_enum.IMAGENET1K_V1 if pretrained else None
    net = ctor(weights=weights)
    if name.startswith("densenet"):
        features: nn.Module = net.features
    elif name.startswith("resnet"):
        # everything except the trailing (avgpool, fc)
        features = nn.Sequential(*list(net.children())[:-2])
    else:  # efficientnet / convnext expose a `.features` conv stack
        features = net.features
    return features, in_channels


# --------------------------------------------------------------------------- #
# Heads
# --------------------------------------------------------------------------- #
class _HeadBase(nn.Module):
    """(optional CBAM) + global average pool + linear, shared trunk of every head."""

    def __init__(self, in_channels: int, out_features: int,
                 use_cbam: bool = True) -> None:
        super().__init__()
        self.use_cbam = use_cbam
        self.cbam = CBAM(in_channels) if use_cbam else None
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(in_channels, out_features)

    def _pool(self, x: torch.Tensor) -> torch.Tensor:
        if self.cbam is not None:
            x = self.cbam(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)


class SigmoidHead(_HeadBase):
    """1-logit head for 'orig' and 'soft'."""

    def __init__(self, in_channels: int, use_cbam: bool = True) -> None:
        super().__init__(in_channels, 1, use_cbam)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self._pool(x)).squeeze(1)  # raw logit (B,)


class BetaHead(_HeadBase):
    """2-output head for 'beta'; returns positive (alpha, beta)."""

    def __init__(self, in_channels: int, use_cbam: bool = True) -> None:
        super().__init__(in_channels, 2, use_cbam)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raw = self.classifier(self._pool(x))                # (B, 2)
        params = F.softplus(raw) + SOFTPLUS_EPS
        alpha, beta = params[:, 0], params[:, 1]
        return alpha, beta


# --------------------------------------------------------------------------- #
# Full model
# --------------------------------------------------------------------------- #
class SpermClassifier(nn.Module):
    """DenseNet-121 + CBAM backbone with a condition-specific head.

    Parameters
    ----------
    condition:
        One of {'orig', 'soft', 'beta'}.  Selects the head; the backbone is
        identical otherwise.
    pretrained:
        Use ImageNet-pretrained backbone weights (shared init for all
        conditions).
    backbone:
        Backbone architecture key (see ``_BACKBONES``).  Default 'densenet121'
        is the headline model; the others are backbone-ablation variants.
    use_cbam:
        Include the CBAM attention block in the head.  Default True is the
        headline model; False is the 'no_cbam' ablation.
    """

    def __init__(self, condition: str, pretrained: bool = True,
                 backbone: str = "densenet121", use_cbam: bool = True) -> None:
        super().__init__()
        if condition not in ("orig", "soft", "bce", "beta"):
            raise ValueError(f"unknown condition: {condition}")
        self.condition = condition

        self.backbone, in_channels = _make_backbone(backbone, pretrained)

        if condition == "beta":
            self.head: nn.Module = BetaHead(in_channels, use_cbam=use_cbam)
        else:
            self.head = SigmoidHead(in_channels, use_cbam=use_cbam)

    def forward(self, x: torch.Tensor):
        feats = self.backbone(x)
        return self.head(feats)
