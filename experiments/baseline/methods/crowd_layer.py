"""Crowd Layer (Rodrigues & Pereira, AAAI 2018) on ConvNeXt-Atto.

Shared base network predicts the latent normal-logit; per-annotator affine layers
map it to each annotator's logit, trained against the observed per-annotator votes.
At test the base prob is the consensus; the per-annotator probs p_1..p_5 define a
Poisson-Binomial over the vote count, from which we take the NATIVE disagreement
signal P_PB(n in {2,3}) (see common.crowd_pb_outputs).  crowd-kit is unavailable,
so this is a faithful direct implementation of the binary crowd layer.

Refs: github.com/Toloka/crowd-kit, github.com/fmpr/CrowdLayer.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

import common
from methods._heads import CrowdLayerHead

KIND = "train"
CONDITION = "crowd_layer"


def train_seed(cfg, seed, device):
    _, datasets = common.build_datasets(cfg, dataset_cls=common.AnnotatorCropDataset)

    def build():
        return CrowdLayerHead(pretrained=cfg.pretrained, n_annot=5, backbone=cfg.backbone)

    def compute_loss(model, batch, dev):
        annot_logits = model(batch["x"].to(dev))          # (B, 5)
        votes = batch["votes"].to(dev)                    # (B, 5) in {0,1}
        return F.binary_cross_entropy_with_logits(annot_logits, votes)

    def predict(model, loader, dev):
        model.eval()
        rows, idxs = [], []
        with torch.no_grad():
            for b in loader:
                z = model.base_logit(b["x"].to(dev))
                p = torch.sigmoid(model.annotator_logits(z))   # (B, 5)
                rows.append(p.cpu().numpy()); idxs.append(b["idx"].numpy())
        p_mat = np.concatenate(rows, axis=0)
        inv = np.argsort(np.concatenate(idxs))
        p_mat = p_mat[inv]
        score, alpha, beta, unc = common.crowd_pb_outputs(p_mat)
        return {"score": score, "alpha": alpha, "beta": beta, "unc_native": unc}

    _, preds, _ = common.train_generic(build, compute_loss, predict,
                                       seed, datasets, cfg, device,
                                       condition=CONDITION)
    return common.make_rows(datasets, preds, CONDITION, seed)
