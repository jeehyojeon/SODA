"""Temperature scaling (Guo et al., ICML 2017) on ConvNeXt-Atto.

Post-hoc calibration: train a plain sigmoid classifier (BCE on the majority label
y), then fit a single scalar temperature T on the VALIDATION set by minimising NLL,
and report ``score = sigmoid(z / T)``.  Point output (alpha=beta=NaN).

Follows github.com/gpleiss/temperature_scaling (fit T by LBFGS on val logits).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

import common
from methods._heads import SigmoidHead

KIND = "train"
CONDITION = "temperature"


def _fit_temperature(logits: torch.Tensor, y: torch.Tensor) -> float:
    """Scalar T > 0 minimising BCE NLL of y under sigmoid(logits / T)."""
    log_T = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_T], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(logits / log_T.exp(), y)
        loss.backward()
        return loss
    opt.step(closure)
    return float(log_T.exp().item())


def train_seed(cfg, seed, device):
    _, datasets = common.build_datasets(cfg)

    def build():
        return SigmoidHead(pretrained=cfg.pretrained, backbone=cfg.backbone)

    def compute_loss(model, batch, dev):
        logit = model(batch["x"].to(dev))
        return F.binary_cross_entropy_with_logits(logit, batch["y"].to(dev))

    def predict(model, loader, dev):
        model.eval()
        logits, idxs = [], []
        with torch.no_grad():
            for b in loader:
                logits.append(model(b["x"].to(dev)).cpu().numpy())
                idxs.append(b["idx"].numpy())
        return common.order_preds(np.concatenate(idxs),
                                  logit=np.concatenate(logits))

    _, preds, _ = common.train_generic(build, compute_loss, predict,
                                       seed, datasets, cfg, device,
                                       condition=CONDITION)

    # Fit T on validation (labels y = n>=3), apply to val + test.
    val_y = np.array([i.y for i in datasets["val"].instances], dtype=np.float32)
    T = _fit_temperature(torch.tensor(preds["val"]["logit"], dtype=torch.float32),
                         torch.tensor(val_y))
    print(f"    [seed {seed}] fitted temperature T = {T:.4f}", flush=True)
    out = {}
    for split in ("val", "test"):
        z = preds[split]["logit"]
        out[split] = {"score": 1.0 / (1.0 + np.exp(-z / T))}
    return common.make_rows(datasets, out, CONDITION, seed)
