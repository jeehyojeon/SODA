"""Evidential Deep Learning (Sensoy et al., NeurIPS 2018) on ConvNeXt-Atto.

Head predicts two non-negative evidences -> binary Dirichlet == Beta(alpha, beta);
trained with the EDL loss (expected cross-entropy + annealed KL of the misleading
evidence to the uniform Dirichlet).  Distributional output (emits alpha, beta), so
it competes directly on the Beta-Binomial NLL / beta_width axes.

Ported from github.com/dougbrion/pytorch-classification-uncertainty
(official TF github.com/muratsensoy/uncertainty).
"""
from __future__ import annotations

import numpy as np
import torch

import common
from eval_two_layer import beta_binomial_nll
from methods._heads import EvidentialHead
from methods._losses import edl_loss

KIND = "train"
CONDITION = "evidential"


def train_seed(cfg, seed, device):
    _, datasets = common.build_datasets(cfg)

    def build():
        return EvidentialHead(pretrained=cfg.pretrained, backbone=cfg.backbone)

    def compute_loss(model, batch, dev):
        alpha, beta = model(batch["x"].to(dev))
        y = batch["y"].to(dev)
        anneal = min(1.0, getattr(model, "_cur_epoch", 0) / 10.0)
        return edl_loss(alpha, beta, y, anneal)

    def predict(model, loader, dev):
        model.eval()
        a_, b_, idxs = [], [], []
        with torch.no_grad():
            for b in loader:
                alpha, beta = model(b["x"].to(dev))
                a_.append(alpha.cpu().numpy()); b_.append(beta.cpu().numpy())
                idxs.append(b["idx"].numpy())
        alpha = np.concatenate(a_); beta = np.concatenate(b_)
        return common.order_preds(np.concatenate(idxs), alpha=alpha, beta=beta,
                                  score=alpha / (alpha + beta))

    # Checkpoint selection: val Beta-Binomial NLL, IDENTICAL to the SODA
    # headline (config.selection_metric).  The EDL training loss is an
    # anneal-weighted CE+KL whose scale grows with the epoch (anneal 0->1), so
    # min-of-that selection degenerately locks onto epoch 0 (near-untrained head,
    # majority-class collapse).  EDL emits a proper Beta(alpha,beta), so we select
    # it on the SAME count-based NLL used for every distributional head instead.
    def val_beta_binomial_nll(model, loader, dev):
        model.eval()
        a_, b_, n_ = [], [], []
        with torch.no_grad():
            for b in loader:
                alpha, beta = model(b["x"].to(dev))
                a_.append(alpha.cpu().numpy()); b_.append(beta.cpu().numpy())
                n_.append(b["n"].cpu().numpy())
        return beta_binomial_nll(np.concatenate(a_), np.concatenate(b_),
                                 np.concatenate(n_))

    _, preds, _ = common.train_generic(build, compute_loss, predict,
                                       seed, datasets, cfg, device,
                                       val_loss_fn=val_beta_binomial_nll,
                                       condition=CONDITION)
    return common.make_rows(datasets, preds, CONDITION, seed)
