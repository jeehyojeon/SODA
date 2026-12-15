"""Stacked ensemble of four CNNs + MLP meta-classifier (Shahali et al.,
Adv. Intell. Syst. 2024, doi:10.1002/aisy.202400141).

Reimplemented from "Morphology Classification of Live Unstained Human Sperm
Using Ensemble Deep Learning" (nocode-pdf/Advanced Intelligent Systems - 2024 -
Shahali ...). NO public code is released; this follows the paper's Results
(Sec. 2.2-2.3) and Experimental section directly. The paper's own YOLOv3
detection front-end is the exact analogue of this suite's YOLO-crop pipeline and
is therefore not re-implemented -- the method receives single-sperm crops just
like every other baseline.

Architecture (paper Fig. 2c):

  * FOUR ImageNet-pretrained torchvision base CNNs -- DenseNet-169, DenseNet-201,
    ResNet-34, Inception-V3 -- each with its final layer collapsed to a single
    sigmoid logit P(normal). (Paper: "scores exceeding 0.5 as normal and scores
    at or below 0.5 as abnormal".)
  * A binary-class MLP META-CLASSIFIER whose input is the FOUR concatenated
    base-model normal-probabilities (P1..P4 -> 4-d) and whose output is
    P(normal). Simple stacking: the meta-classifier is trained on the base
    models' predictions over the SAME training split the bases were fit on
    (paper: "The model was trained using 80% of the full-agreement dataset").

Training protocol -- this is the paper's *method* (the four-CNN ensemble, the MLP
meta-classifier, and the paper's data-processing components) run under the
suite's SHARED training recipe, so it stays fairness-comparable with
vgg16/killic2025 (decided 2026-07-21). Concretely:

  * SHARED recipe (identical to every other baseline): Adam(``cfg.lr``,
    ``cfg.weight_decay``), ``cfg.batch_size`` (32), <= ``cfg.max_epochs`` (30)
    with early-stop ``cfg.patience`` (10) on the min val loss (= "best epoch is
    frozen"), grad-clip. NOT the paper's own budget (its Optuna lr/optimiser
    search, 100 epochs, batch 10) -- those are tuning choices, dropped for
    same-protocol fairness.
  * KEPT from the paper as genuine *method* components (not tuning knobs):
      - Minority (normal) class OVERSAMPLING (paper, citation [89]: "the
        oversampling technique was applied to the training set of normal images
        to virtually increase the number of images in the normal class"),
        realised via the equal-class-ratio ``data.make_weighted_sampler``. This
        is the ONE protocol difference from vgg16/killic2025 (which train on the
        suite's disabled-sampler plain shuffle); retained because it is a stated,
        cited part of the paper's approach, not a hyperparameter. The paper does
        not state the oversampling ratio, so full class balance is used.
      - ~4x flip data augmentation (paper: "randomly applying horizontal and
        vertical flipping") -- this coincides exactly with the suite's own seeded
        on-the-fly h/v-flip augment that all methods already receive.

NOT specified by the paper and therefore approximated: the meta-classifier's
exact width/depth. Fig. 2c shows a funnel MLP; a 4->32->16->8->1 ReLU stack is
used. This is the only genuinely under-specified component and does not depend on
any data the dataset lacks.

Point output (sigmoid); ``alpha``/``beta``/``unc_native`` = NaN like every other
point baseline.
"""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from torch.utils.data import DataLoader, TensorDataset

import common
import config
from data import make_weighted_sampler
from train import set_seed

KIND = "train"
CONDITION = "shahali2024"

# Paper: four base CNNs (order fixed for reproducible per-base seeding).
BASE_BACKBONES = ("densenet169", "densenet201", "resnet34", "inception_v3")


# --------------------------------------------------------------------------- #
# Base-CNN builders: torchvision backbone -> single sigmoid logit
# --------------------------------------------------------------------------- #
def _build_backbone(name: str, pretrained: bool) -> nn.Module:
    if name == "densenet169":
        w = tvm.DenseNet169_Weights.IMAGENET1K_V1 if pretrained else None
        m = tvm.densenet169(weights=w)
        m.classifier = nn.Linear(m.classifier.in_features, 1)
    elif name == "densenet201":
        w = tvm.DenseNet201_Weights.IMAGENET1K_V1 if pretrained else None
        m = tvm.densenet201(weights=w)
        m.classifier = nn.Linear(m.classifier.in_features, 1)
    elif name == "resnet34":
        w = tvm.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        m = tvm.resnet34(weights=w)
        m.fc = nn.Linear(m.fc.in_features, 1)
    elif name == "inception_v3":
        w = tvm.Inception_V3_Weights.IMAGENET1K_V1 if pretrained else None
        # aux_logits must stay True to load the pretrained state dict; disable it
        # afterwards so forward() always returns a plain tensor (also at 224x224).
        m = tvm.inception_v3(weights=w, transform_input=False)
        m.aux_logits = False
        m.AuxLogits = None
        m.fc = nn.Linear(m.fc.in_features, 1)
    else:
        raise ValueError(f"unknown backbone {name!r}")
    return m


class _BaseCNN(nn.Module):
    """Wraps a backbone so forward returns a flat (B,) raw logit."""

    def __init__(self, name: str, pretrained: bool) -> None:
        super().__init__()
        self.net = _build_backbone(name, pretrained)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


# --------------------------------------------------------------------------- #
# Meta-classifier: 4 base probs -> 1 sigmoid logit (funnel MLP, paper Fig. 2c)
# --------------------------------------------------------------------------- #
class _MetaMLP(nn.Module):
    def __init__(self, n_base: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_base, 32), nn.ReLU(inplace=True),
            nn.Linear(32, 16), nn.ReLU(inplace=True),
            nn.Linear(16, 8), nn.ReLU(inplace=True),
            nn.Linear(8, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


# --------------------------------------------------------------------------- #
# Shared budget knobs (smoke-test env overrides, like common.train_generic)
# --------------------------------------------------------------------------- #
def _budget(cfg):
    ep = os.environ.get("BASELINE_MAX_EPOCHS")
    st = os.environ.get("BASELINE_MAX_STEPS")
    return (int(ep) if ep else cfg.max_epochs,
            int(st) if st else None)


# --------------------------------------------------------------------------- #
# Base-CNN training loop: SHARED recipe (Adam cfg.lr/cfg.weight_decay, batch
# cfg.batch_size, <=cfg.max_epochs, early-stop cfg.patience on min val loss,
# grad-clip, checkpoint save) + the paper's minority oversampling and seeded flip
# augment. Bespoke rather than common.train_generic ONLY because the oversampling
# sampler replaces train_generic's plain-shuffle loader; everything else matches.
# --------------------------------------------------------------------------- #
def _train_base(name: str, base_idx: int, seed: int, datasets, cfg, device: str
                ) -> _BaseCNN:
    max_epochs, max_steps = _budget(cfg)
    # Distinct-but-reproducible init/order per (seed, base).
    sd = 1000 * seed + base_idx
    set_seed(sd)
    datasets["train"].flip_generator = torch.Generator().manual_seed(2000 + sd)
    set_seed(sd)

    model = _BaseCNN(name, pretrained=cfg.pretrained).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=cfg.lr,
                             weight_decay=cfg.weight_decay)
    sampler = make_weighted_sampler(
        datasets["train"].instances,
        generator=torch.Generator().manual_seed(3000 + sd))
    train_loader = DataLoader(datasets["train"], batch_size=cfg.batch_size,
                              sampler=sampler, num_workers=cfg.num_workers,
                              drop_last=False)
    val_loader = DataLoader(datasets["val"], batch_size=cfg.batch_size,
                            shuffle=False, num_workers=cfg.num_workers)

    def _val_loss() -> float:
        model.eval()
        tot, k = 0.0, 0
        with torch.no_grad():
            for b in val_loader:
                logit = model(b["x"].to(device))
                tot += float(F.binary_cross_entropy_with_logits(
                    logit, b["y"].to(device)))
                k += 1
        return tot / max(k, 1)

    best_val, best_state, patience = float("inf"), None, 0
    for epoch in range(max_epochs):
        model.train()
        for step, b in enumerate(train_loader):
            if max_steps is not None and step >= max_steps:
                break
            logit = model(b["x"].to(device))
            loss = F.binary_cross_entropy_with_logits(logit, b["y"].to(device))
            optim.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optim.step()
        vloss = _val_loss()
        print(f"    [{CONDITION} {name} seed {seed}] epoch {epoch:02d} "
              f"val_loss={vloss:.4f}", flush=True)
        if vloss < best_val:
            best_val, patience = vloss, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= cfg.patience:
                break
    if best_state is None:
        best_state = {k: v.detach().cpu().clone()
                      for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    ckpt = os.path.join(config.CKPT_DIR, f"{CONDITION}_{name}_seed{seed}.pt")
    os.makedirs(config.CKPT_DIR, exist_ok=True)
    torch.save(best_state, ckpt)
    return model


# --------------------------------------------------------------------------- #
# Clean (augment-off) per-instance P(normal) over a split, in dataset order.
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _infer_probs(model: nn.Module, datasets, split: str, cfg, device: str
                 ) -> np.ndarray:
    ds = datasets[split]
    saved = ds.augment
    ds.augment = False                       # deterministic features for stacking
    try:
        loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers)
        model.eval()
        probs, idxs = [], []
        for b in loader:
            probs.append(torch.sigmoid(model(b["x"].to(device))).cpu().numpy())
            idxs.append(b["idx"].numpy())
    finally:
        ds.augment = saved
    out = common.order_preds(np.concatenate(idxs),
                             p=np.concatenate(probs))
    return out["p"]


# --------------------------------------------------------------------------- #
# Meta-classifier training (stacking on base probs; paper batch 10 / 100 epochs,
# minority oversampling, min-val-loss best-epoch selection, checkpoint save).
# --------------------------------------------------------------------------- #
def _train_meta(X: dict, y: dict, seed: int, cfg, device: str) -> _MetaMLP:
    max_epochs, _ = _budget(cfg)
    set_seed(10_000 + seed)

    Xtr = torch.tensor(X["train"], dtype=torch.float32)
    ytr = torch.tensor(y["train"], dtype=torch.float32)
    Xva = torch.tensor(X["val"], dtype=torch.float32).to(device)
    yva = torch.tensor(y["val"], dtype=torch.float32).to(device)

    # Minority oversampling on the majority label (paper), mirroring the bases.
    labels = y["train"].astype(np.int64)
    cc = np.bincount(labels, minlength=2).astype(np.float64)
    w = np.where(cc > 0, 1.0 / cc, 0.0)[labels]
    sampler = torch.utils.data.WeightedRandomSampler(
        torch.as_tensor(w, dtype=torch.double), num_samples=len(labels),
        replacement=True, generator=torch.Generator().manual_seed(30_000 + seed))
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=cfg.batch_size,
                        sampler=sampler)

    model = _MetaMLP(Xtr.shape[1]).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=cfg.lr,
                             weight_decay=cfg.weight_decay)

    best_val, best_state, patience = float("inf"), None, 0
    for epoch in range(max_epochs):
        model.train()
        for xb, yb in loader:
            logit = model(xb.to(device))
            loss = F.binary_cross_entropy_with_logits(logit, yb.to(device))
            optim.zero_grad(); loss.backward(); optim.step()
        model.eval()
        with torch.no_grad():
            vloss = float(F.binary_cross_entropy_with_logits(model(Xva), yva))
        if vloss < best_val:
            best_val, patience = vloss, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= cfg.patience:
                break
    if best_state is None:
        best_state = {k: v.detach().cpu().clone()
                      for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    ckpt = os.path.join(config.CKPT_DIR, f"{CONDITION}_meta_seed{seed}.pt")
    os.makedirs(config.CKPT_DIR, exist_ok=True)
    torch.save(best_state, ckpt)
    return model


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
# No make_cfg: like killic2025/vgg16 this runs under the SHARED base recipe
# (Adam cfg.lr/cfg.weight_decay, batch cfg.batch_size, <=cfg.max_epochs, early-stop
# cfg.patience). The only paper-specific piece is the minority oversampling inside
# _train_base/_train_meta; the ensemble architecture is the paper's contribution.
def train_seed(cfg, seed, device):
    _, datasets = common.build_datasets(cfg)

    # ---- Stage 1: train the four base CNNs sequentially (one resident at a
    # time -> peak memory = a single backbone, not four). ----
    X = {s: [] for s in ("train", "val", "test")}
    for base_idx, name in enumerate(BASE_BACKBONES):
        model = _train_base(name, base_idx, seed, datasets, cfg, device)
        for split in ("train", "val", "test"):
            X[split].append(_infer_probs(model, datasets, split, cfg, device))
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    X = {s: np.stack(v, axis=1) for s, v in X.items()}      # (N, 4) each
    y = {s: datasets[s].labels.astype(np.float32) for s in X}

    # ---- Stage 2: meta-classifier (stacking on base probs) ----
    meta = _train_meta(X, y, seed, cfg, device)
    meta.eval()
    preds = {}
    with torch.no_grad():
        for split in ("val", "test"):
            xb = torch.tensor(X[split], dtype=torch.float32).to(device)
            score = torch.sigmoid(meta(xb)).cpu().numpy()
            preds[split] = {"score": score}

    return common.make_rows(datasets, preds, CONDITION, seed)
