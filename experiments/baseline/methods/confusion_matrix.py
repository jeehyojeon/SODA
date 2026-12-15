"""Annotator Confusion Matrix (Tanno et al., CVPR 2019) on ConvNeXt-Atto.

Base network predicts the true normal-prob p; each annotator has a learned 2x2
confusion matrix mapping true class -> observed class.  Trained by the observed
per-annotator Bernoulli NLL + a trace regulariser on the confusion matrices
(Tanno: minimise trace to avoid the identity trivial solution).  At test, the
per-annotator observed probs p_1..p_5 give the native Poisson-Binomial disagreement
signal (common.crowd_pb_outputs); the count NLL uses the honest clamped Beta.

No official code released -> faithful reimplementation from the CVPR paper.
Fidelity note: validate on a standard bench (e.g. CIFAR-10H) before headline use.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

import common
from methods._heads import ConfusionHead

KIND = "train"
CONDITION = "confusion_matrix"
TRACE_LAMBDA = 0.01          # Tanno trace regularisation strength


def train_seed(cfg, seed, device):
    _, datasets = common.build_datasets(cfg, dataset_cls=common.AnnotatorCropDataset)

    def build():
        return ConfusionHead(pretrained=cfg.pretrained, n_annot=5, backbone=cfg.backbone)

    def compute_loss(model, batch, dev):
        p = model.true_prob(batch["x"].to(dev))               # (B,)
        ann_p = model.annotator_normal_prob(p).clamp(1e-6, 1 - 1e-6)   # (B,5)
        votes = batch["votes"].to(dev)                        # (B,5)
        nll = F.binary_cross_entropy(ann_p, votes)
        trace = model.confusion().diagonal(dim1=1, dim2=2).sum()
        return nll + TRACE_LAMBDA * trace

    def predict(model, loader, dev):
        model.eval()
        rows, idxs = [], []
        with torch.no_grad():
            for b in loader:
                p = model.true_prob(b["x"].to(dev))
                ann_p = model.annotator_normal_prob(p)        # (B,5)
                rows.append(ann_p.cpu().numpy()); idxs.append(b["idx"].numpy())
        p_mat = np.concatenate(rows, axis=0)
        inv = np.argsort(np.concatenate(idxs))
        p_mat = p_mat[inv]
        score, alpha, beta, unc = common.crowd_pb_outputs(p_mat)
        return {"score": score, "alpha": alpha, "beta": beta, "unc_native": unc}

    _, preds, _ = common.train_generic(build, compute_loss, predict,
                                       seed, datasets, cfg, device,
                                       condition=CONDITION)
    return common.make_rows(datasets, preds, CONDITION, seed)
