"""Lower-bound baseline: ConvNeXt-Atto regressing the mean vote rate n/K (MSE).

Point predictor with NO distribution -- isolates the value of distributional
modelling.  SODA must beat this to justify the Beta head.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

import common
import config
from methods._heads import MeanRegHead

KIND = "train"
CONDITION = "mean_reg"


def train_seed(cfg, seed, device):
    _, datasets = common.build_datasets(cfg)

    def build():
        return MeanRegHead(pretrained=cfg.pretrained, backbone=cfg.backbone)

    def compute_loss(model, batch, dev):
        pred = model(batch["x"].to(dev))
        target = batch["n"].to(dev).float() / config.K_VOTES
        return F.mse_loss(pred, target)

    def predict(model, loader, dev):
        model.eval()
        scores, idxs = [], []
        with torch.no_grad():
            for b in loader:
                scores.append(model(b["x"].to(dev)).cpu().numpy())
                idxs.append(b["idx"].numpy())
        return common.order_preds(np.concatenate(idxs),
                                  score=np.concatenate(scores))

    _, preds, _ = common.train_generic(build, compute_loss, predict,
                                       seed, datasets, cfg, device,
                                       condition=CONDITION)
    return common.make_rows(datasets, preds, CONDITION, seed)
