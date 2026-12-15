"""EfficientNet-B0 + CBAM for Sperm Morphology Classification (Varzaneh et al. 2026).

Reimplemented from "Interpretable Sperm Morphology Classification via
Attention-Guided Deep Learning" (Asghari Varzaneh, Khoshkangini, Ebner & Johansson;
PMLR 306, ICML 2026; arXiv:2606.20438) -- NO public code is released, so this
follows Sec. 2.2-2.4 / Fig. 1 of the paper directly: an ImageNet-pretrained
EfficientNet-B0 backbone -> standard CBAM (Woo et al. 2018; sequential
channel-then-spatial attention, the paper's Eq. 3-4) applied to the 1,280-channel
final feature map -> global-average-pool -> Dropout(0.2) + Linear head (this is
torchvision's stock EfficientNet-B0 classifier, which is what Fig. 1's
"Feature Maps -> FC Layer" reduces to once the pooling step implicit in the figure
is made explicit). The paper never states a CBAM reduction ratio (there is no repo
to check against, unlike killic2025), so Woo et al.'s own default, ratio=16, is
used.

Trains a single sigmoid logit (hard-binary BCE on our majority label y) via the
shared ``common.train_generic`` protocol -- IDENTICAL optimiser / epoch budget /
early-stop / seeded augmentation to every other baseline -- so only the
architecture (not the training recipe) differs, matching the same-protocol
fairness convention used for ``killic2025``/``vgg16``/``shmc_net``. Point output.

Not reproduced (out of scope for an end-to-end net comparison): the paper's own
freeze-then-unfreeze two-stage schedule, AdamW + cosine-annealing optimiser,
MixUp / label-smoothing regularisation (used only for its small HuSHem dataset),
and the Grad-CAM++ explainability visualisation.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

import common

KIND = "train"
CONDITION = "varzaneh2026"


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, ratio: int = 16) -> None:
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.shared_mlp = nn.Sequential(
            nn.Conv2d(channels, channels // ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // ratio, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.shared_mlp(self.avg_pool(x))
        max_out = self.shared_mlp(self.max_pool(x))
        return x * self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2,
                              bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = self.conv(torch.cat([avg_out, max_out], dim=1))
        return x * self.sigmoid(out)


class CBAMBlock(nn.Module):
    def __init__(self, channels: int, ratio: int = 16) -> None:
        super().__init__()
        self.channel_attention = ChannelAttention(channels, ratio)
        self.spatial_attention = SpatialAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_attention(x)      # F'  = Mc(F)  (x) F   (paper Eq. 3)
        x = self.spatial_attention(x)      # F'' = Ms(F') (x) F'  (paper Eq. 4)
        return x


class EfficientNetCBAMSpermNet(nn.Module):
    """EfficientNet-B0 -> CBAM -> GAP -> Dropout/Linear -> 1 sigmoid logit."""

    FEATURE_DIM = 1280

    def __init__(self, pretrained: bool = True, cbam_ratio: int = 16) -> None:
        super().__init__()
        weights = tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = tvm.efficientnet_b0(weights=weights)
        self.features = backbone.features                  # -> (B, 1280, H, W)
        self.cbam = CBAMBlock(self.FEATURE_DIM, ratio=cbam_ratio)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(self.FEATURE_DIM, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.features(x)
        feats = self.cbam(feats)
        pooled = self.avgpool(feats).flatten(1)
        return self.classifier(pooled).squeeze(1)           # raw logit (B,)


def train_seed(cfg, seed, device):
    _, datasets = common.build_datasets(cfg)

    def build():
        return EfficientNetCBAMSpermNet(pretrained=cfg.pretrained)

    def compute_loss(model, batch, dev):
        x = batch["x"].to(dev); y = batch["y"].to(dev)
        return F.binary_cross_entropy_with_logits(model(x), y)

    def predict(model, loader, dev):
        model.eval()
        scores, idxs = [], []
        with torch.no_grad():
            for b in loader:
                scores.append(torch.sigmoid(model(b["x"].to(dev))).cpu().numpy())
                idxs.append(b["idx"].numpy())
        return common.order_preds(np.concatenate(idxs), score=np.concatenate(scores))

    _, preds, _ = common.train_generic(build, compute_loss, predict,
                                       seed, datasets, cfg, device,
                                       condition=CONDITION)
    return common.make_rows(datasets, preds, CONDITION, seed)
