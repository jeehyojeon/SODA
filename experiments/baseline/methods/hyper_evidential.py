"""Hyper-Evidential HENN (Li et al., ICLR 2024) on ConvNeXt-Atto -- OPTIONAL.

Grouped Dirichlet with a composite ("don't-know") mass over {normal, abnormal}.
This is a SIMPLIFIED binary adaptation of a method designed for composite-set
(overlapping) labels, which is over-spec for our binary vote-fraction setting.
Per the review, this baseline is OPTIONAL / lowest priority and is EXCLUDED from
the default sweep (``OPTIONAL = True``); if a faithful adaptation cannot be shown,
DROP it rather than report a hollow win.

Head emits three evidences [abnormal, normal, composite]; the composite mass is
split into the Beta so contested instances raise vacuity:
    alpha = e_normal   + e_comp/2 + 1
    beta  = e_abnormal + e_comp/2 + 1
Composite supervision is given to genuinely contested instances (n in {2,3}); the
singleton classes get the usual EDL term.  Official code: ICLR-2024 shortlink /
arXiv 2404.10980.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import common
from methods._heads import AttoBase
from methods._losses import edl_loss

KIND = "train"
CONDITION = "hyper_evidential"
OPTIONAL = True                 # not in the default run_baseline.sh METHODS


class _HENNHead(AttoBase):
    def __init__(self, pretrained: bool = True, backbone: str = "convnext_atto") -> None:
        super().__init__(pretrained, backbone=backbone)
        self.fc = nn.Linear(self.in_ch, 3)      # [abnormal, normal, composite]

    def forward(self, x):
        e = F.softplus(self.fc(self.features(x)))       # (B,3) >= 0
        alpha = e[:, 1] + e[:, 2] / 2.0 + 1.0
        beta = e[:, 0] + e[:, 2] / 2.0 + 1.0
        return alpha, beta, e


def train_seed(cfg, seed, device):
    _, datasets = common.build_datasets(cfg)

    def build():
        return _HENNHead(pretrained=cfg.pretrained, backbone=cfg.backbone)

    def compute_loss(model, batch, dev):
        alpha, beta, e = model(batch["x"].to(dev))
        n = batch["n"].to(dev)
        y = batch["y"].to(dev)
        contested = ((n >= 2) & (n <= 3)).float()
        anneal = min(1.0, getattr(model, "_cur_epoch", 0) / 10.0)
        # singleton EDL on the majority label; encourage composite evidence on
        # contested instances (vacuity), discourage it on unanimous ones.
        edl = edl_loss(alpha, beta, y, anneal)
        comp = e[:, 2]
        comp_term = (comp * (1.0 - contested) - comp * contested).mean()
        return edl + 0.1 * comp_term

    def predict(model, loader, dev):
        model.eval()
        a_, b_, idxs = [], [], []
        with torch.no_grad():
            for b in loader:
                alpha, beta, _ = model(b["x"].to(dev))
                a_.append(alpha.cpu().numpy()); b_.append(beta.cpu().numpy())
                idxs.append(b["idx"].numpy())
        alpha = np.concatenate(a_); beta = np.concatenate(b_)
        return common.order_preds(np.concatenate(idxs), alpha=alpha, beta=beta,
                                  score=alpha / (alpha + beta))

    _, preds, _ = common.train_generic(build, compute_loss, predict,
                                       seed, datasets, cfg, device,
                                       condition=CONDITION)
    return common.make_rows(datasets, preds, CONDITION, seed)
