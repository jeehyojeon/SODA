"""CBAM-Enhanced ResNet50 for Sperm Morphology Classification (Kilic et al. 2025).

Ported from github.com/safaktotales/Sperm-Classification-with-CBAM-and-Deep-Feature-Engineering
(``enhanced_cbam_model.py`` -- ``ResNetCBAMSpermNet``): ResNet50 backbone -> CBAM
(channel attention w/ shared-MLP avg+max pooling, then spatial attention,
reduction ratio 8) applied to the layer4 feature map -> GAP and GMP pooled in
PARALLEL and concatenated (4096-d) -> a 3-layer BatchNorm/Dropout/Linear/ReLU
classifier.  The original paper trains a 3-way softmax (Normal/Abnormal/
Non-sperm, SMIDS dataset, reporting 96.3% accuracy) with a two-stage
frozen-backbone-then-fine-tune schedule.  Here the final layer is collapsed to a
single sigmoid logit (hard-binary BCE on our majority label y) and training
reuses the shared ``common.train_generic`` protocol -- IDENTICAL optimiser /
epoch budget / early-stop / seeded augmentation to every other baseline -- so
only the architecture (not the training recipe) differs, matching the
same-protocol fairness convention used for ``vgg16``/``shmc_net``.  Point output.

Not reproduced (out of scope for an end-to-end net comparison): the paper's
downstream Deep Feature Engineering stage (PCA/Chi2/RF feature selection feeding
SVM/kNN/RF classifiers on the pooled features) and its Grad-CAM/t-SNE analysis.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

import common

KIND = "train"
CONDITION = "killic2025"


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, ratio: int = 8) -> None:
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
    def __init__(self, channels: int, ratio: int = 8) -> None:
        super().__init__()
        self.channel_attention = ChannelAttention(channels, ratio)
        self.spatial_attention = SpatialAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class ResNetCBAMSpermNet(nn.Module):
    """ResNet50 + CBAM, dual GAP/GMP pooling concat, deep MLP -> 1 sigmoid logit."""

    FEATURE_DIM = 2048

    def __init__(self, pretrained: bool = True, cbam_ratio: int = 8) -> None:
        super().__init__()
        weights = tvm.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = tvm.resnet50(weights=weights)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu,
                                  backbone.maxpool)
        self.layer1, self.layer2 = backbone.layer1, backbone.layer2
        self.layer3, self.layer4 = backbone.layer3, backbone.layer4

        self.cbam = CBAMBlock(self.FEATURE_DIM, ratio=cbam_ratio)
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.global_max_pool = nn.AdaptiveMaxPool2d(1)

        self.classifier = nn.Sequential(
            nn.BatchNorm1d(self.FEATURE_DIM * 2),
            nn.Dropout(0.5),
            nn.Linear(self.FEATURE_DIM * 2, 1024),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(1024),
            nn.Dropout(0.4),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),
            nn.Linear(512, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x)
        feats = self.layer4(x)
        feats = self.cbam(feats)
        gap = self.global_avg_pool(feats).flatten(1)
        gmp = self.global_max_pool(feats).flatten(1)
        combined = torch.cat([gap, gmp], dim=1)
        return self.classifier(combined).squeeze(1)   # raw logit (B,)


def train_seed(cfg, seed, device):
    _, datasets = common.build_datasets(cfg)

    def build():
        return ResNetCBAMSpermNet(pretrained=cfg.pretrained)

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
