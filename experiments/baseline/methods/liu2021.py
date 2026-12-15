"""AlexNet + BatchNorm transfer learning (Liu et al., Appl. Sci. 2021, 11:5369).

Reimplemented from "Automatic Microscopy Analysis with Transfer Learning for
Classification of Human Sperm" (no public code). The paper modifies a pretrained
AlexNet by redesigning its classifier: the stock 3-layer FC head is replaced with
FC(9216->1024) -> BatchNorm1d -> ReLU -> Dropout(0.5) -> FC(1024->256) ->
BatchNorm1d -> ReLU -> Dropout(0.5) -> FC(256->K) (paper's Table 1 / Fig. 4b).
Distinct from ``vgg16.py`` (Riordon et al. 2019): that paper's contribution is
just "apply a stock pretrained CNN", so it reuses the suite's shared
backbone-registry + generic single-Linear head; Liu et al.'s actual contribution
IS this custom BatchNorm-augmented head, so it gets its own bespoke module here
rather than a `models.py` backbone-registry entry (which would lose exactly the
architectural change the paper is testing).

Collapsed to a single sigmoid logit (hard-binary BCE on our majority label y),
trained via the shared ``common.train_generic`` protocol -- IDENTICAL optimiser /
epoch budget / early-stop / seeded augmentation to every other baseline -- so
only the architecture differs (the killic2025/varzaneh2026 fairness convention).
Point output.

NOT reproduced (out of scope for an end-to-end net comparison): the paper's own
frozen-feature-extractor training (only the head was trained; here the whole
network is fine-tuned, matching every other from-paper baseline in this suite),
its own optimiser/epoch budget (Adam 1e-5, batch 64, 2000 epochs), and its
classical ellipse-fit head-alignment preprocessing (our crops are already
head-aligned upstream).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

import common

KIND = "train"
CONDITION = "liu2021"


class AlexNetBNSpermNet(nn.Module):
    """AlexNet features -> FC(1024)-BN-Dropout -> FC(256)-BN-Dropout -> 1 logit."""

    FLAT_DIM = 256 * 6 * 6

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = tvm.AlexNet_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = tvm.alexnet(weights=weights)
        self.features = backbone.features
        self.avgpool = backbone.avgpool                    # AdaptiveAvgPool2d((6,6))
        self.classifier = nn.Sequential(
            nn.Linear(self.FLAT_DIM, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.avgpool(self.features(x)).flatten(1)
        return self.classifier(feats).squeeze(1)            # raw logit (B,)


def train_seed(cfg, seed, device):
    _, datasets = common.build_datasets(cfg)

    def build():
        return AlexNetBNSpermNet(pretrained=cfg.pretrained)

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
