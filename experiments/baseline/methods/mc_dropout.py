"""MC-Dropout (Gal & Ghahramani, 2016) applied to OUR Beta model.

ConvNeXt-Atto Beta head with dropout in the head trunk, trained with the same
Beta-Binomial NLL as the headline.  At test, dropout is kept active and T
stochastic passes are drawn; the T member Betas are moment-matched to a single
Beta.  Distributional output.
"""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn

import common
from config import K_VOTES
from losses import BetaBinomialNLL
from methods._heads import BetaDropoutHead

KIND = "train"
CONDITION = "mc_dropout"
T_PASSES = int(os.environ.get("BASELINE_MC_T", "30"))
DROPOUT_P = 0.2


def make_cfg(base):
    return base


def _enable_dropout(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


def train_seed(cfg, seed, device):
    _, datasets = common.build_datasets(cfg)
    loss_fn = BetaBinomialNLL(k_votes=K_VOTES).to(device)

    def build():
        return BetaDropoutHead(pretrained=cfg.pretrained, dropout=DROPOUT_P,
                               backbone=cfg.backbone)

    def compute_loss(model, batch, dev):
        alpha, beta = model(batch["x"].to(dev))
        return loss_fn(alpha, beta, batch["n"].to(dev))

    def predict(model, loader, dev):
        model.eval(); _enable_dropout(model)          # dropout ON at test
        # collect T stochastic (alpha,beta) samples per instance
        n_inst = len(loader.dataset.instances)
        A = np.zeros((T_PASSES, n_inst)); B = np.zeros((T_PASSES, n_inst))
        with torch.no_grad():
            for t in range(T_PASSES):
                a_, b_, idxs = [], [], []
                for batch in loader:
                    alpha, beta = model(batch["x"].to(dev))
                    a_.append(alpha.cpu().numpy()); b_.append(beta.cpu().numpy())
                    idxs.append(batch["idx"].numpy())
                inv = np.argsort(np.concatenate(idxs))
                A[t] = np.concatenate(a_)[inv]; B[t] = np.concatenate(b_)[inv]
        alpha, beta = common.moment_match_mixture(A, B)
        return {"alpha": alpha, "beta": beta, "score": alpha / (alpha + beta)}

    _, preds, _ = common.train_generic(build, compute_loss, predict,
                                       seed, datasets, cfg, device,
                                       condition=CONDITION)
    return common.make_rows(datasets, preds, CONDITION, seed)
