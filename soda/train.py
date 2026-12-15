"""Train ONE (condition, seed) run and dump its raw predictions.

Only the Beta-Binomial ('beta') condition is trained now.  Held identical to the
original recipe: data/split/cache, backbone+init, optimiser (Adam lr=2e-5,
batch=32, <=30 ep, patience=10, grad-clip), and the seeded h/v-flip
augmentation.

Checkpoint selection / early stopping use the VALIDATION BETA-BINOMIAL NLL
(lower is better) -- a count-based objective scoring the predicted vote
distribution against the observed count n.  This removes the previous majority
AdjRecall selection contamination.  A count-calibration MAE is logged each epoch
for monitoring only (never used for selection).

The loss is trained UNWEIGHTED: the w_cls grid-search / class weight and the
weighted random sampler have both been removed.  Threshold tau is NOT chosen or
stored here; training only dumps raw scores / (alpha, beta).
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

import config
from config import TrainConfig
from data import CachedCropDataset, Instance, scan_split
from losses import (BetaBinomialNLL, BinaryBCELoss, OrigFocalUWeightLoss,
                    SoftBCELoss)
from models import SpermClassifier


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=config.CODE_ROOT,  # SODA release: was REPO_ROOT (metadata only)
            stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return "N/A"


# --------------------------------------------------------------------------- #
# Forward / scoring
# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict(model: SpermClassifier, loader: DataLoader, device: str
            ) -> Dict[str, np.ndarray]:
    """Return per-instance score / alpha / beta arrays aligned to dataset order."""
    model.eval()
    scores, alphas, betas, idxs = [], [], [], []
    for batch in loader:
        x = batch["x"].to(device)
        if model.condition == "beta":
            a, b = model(x)
            s = a / (a + b)
            alphas.append(a.cpu().numpy())
            betas.append(b.cpu().numpy())
        else:
            logit = model(x)
            s = torch.sigmoid(logit)
            alphas.append(np.full(x.shape[0], np.nan))
            betas.append(np.full(x.shape[0], np.nan))
        scores.append(s.cpu().numpy())
        idxs.append(batch["idx"].numpy())
    order = np.concatenate(idxs)
    inv = np.argsort(order)
    return {
        "score": np.concatenate(scores)[inv],
        "alpha": np.concatenate(alphas)[inv],
        "beta": np.concatenate(betas)[inv],
    }


#: What ``val_metrics`` ACTUALLY minimises, per condition.  ``cfg.selection_metric``
#: names only the headline ('beta') rule, so writing it verbatim into runs_meta
#: mislabelled every sigmoid run as Beta-Binomial-selected.  Selection has always
#: been condition-specific -- this is a metadata fix, not a behaviour change.
SELECTION_METRIC_BY_CONDITION = {
    "beta": "val_beta_binomial_nll",
    "soft": "val_soft_bce_on_rate",   # BCE of sigmoid(z) against n/K
    "bce": "val_binary_bce_on_majority",  # BCE of sigmoid(z) against y=(n>=3)
}


def selection_metric_name(condition: str, cfg) -> str:
    """Name of the validation quantity that actually drove checkpoint selection."""
    try:
        return SELECTION_METRIC_BY_CONDITION[condition]
    except KeyError:
        # Unknown/legacy condition: fall back to the configured name rather than
        # inventing one, but make the uncertainty explicit in the record.
        return f"{cfg.selection_metric} (UNVERIFIED for condition={condition!r})"


@torch.no_grad()
def val_beta_metrics(model: SpermClassifier, loader: DataLoader,
                     loss_fn: BetaBinomialNLL, device: str
                     ) -> Tuple[float, float]:
    """Val Beta-Binomial NLL (selection) + count-calibration MAE (monitor only).

    NLL is the unweighted mean negative log-likelihood of the observed counts n
    under the predicted Beta(alpha, beta); lower is better and drives selection.
    The calibration MAE = mean| alpha/(alpha+beta) - n/K | aligns the predicted
    mean rate E[n]/K with the observed rate n/K and is LOGGED ONLY.
    """
    model.eval()
    alphas, betas, ns = [], [], []
    for batch in loader:
        a, b = model(batch["x"].to(device))
        alphas.append(a.view(-1))
        betas.append(b.view(-1))
        ns.append(batch["n"].to(device).view(-1))
    alpha = torch.cat(alphas)
    beta = torch.cat(betas)
    n = torch.cat(ns)
    nll = float(loss_fn(alpha, beta, n))            # unweighted (w = 1)
    p_pred = alpha / (alpha + beta)                 # E[n]/K
    p_true = n.float() / float(loss_fn.k)           # n/K
    calib_mae = float((p_pred - p_true).abs().mean())
    return nll, calib_mae


@torch.no_grad()
def val_metrics(condition: str, model: SpermClassifier, loader: DataLoader,
                loss_fn, device: str) -> Tuple[float, float]:
    """Condition-agnostic val SELECTION loss (lower=better) + calib MAE (monitor).

    The checkpoint is selected on each condition's OWN validation loss -- the
    same rule as the headline model (val Beta-Binomial NLL).  For 'beta' this
    delegates to ``val_beta_metrics`` so that path is byte-identical; for the
    sigmoid label-ablation variants ('soft'/'bce') it is the matching val BCE.
    calib_mae = mean|p_pred - n/K| is logged only, never used for selection.
    """
    if condition == "beta":
        return val_beta_metrics(model, loader, loss_fn, device)

    model.eval()
    logits, ys, ns = [], [], []
    for batch in loader:
        z = model(batch["x"].to(device)).view(-1)
        logits.append(z)
        ys.append(batch["y"].to(device).view(-1))
        ns.append(batch["n"].to(device).view(-1))
    z = torch.cat(logits)
    y = torch.cat(ys)
    n = torch.cat(ns)
    if condition == "soft":
        loss = float(loss_fn(z, n))
    elif condition == "bce":
        loss = float(loss_fn(z, y))
    else:
        raise ValueError(condition)
    p_pred = torch.sigmoid(z)
    p_true = n.float() / float(config.K_VOTES)
    calib_mae = float((p_pred - p_true).abs().mean())
    return loss, calib_mae


# --------------------------------------------------------------------------- #
# Single training trial
# --------------------------------------------------------------------------- #
@dataclass
class TrialResult:
    best_val_nll: float
    state_dict: Dict
    best_epoch: int
    best_val_calib: float
    history: List[dict]


def _make_loss(condition: str, cfg: TrainConfig, device: str):
    if condition == "orig":
        return OrigFocalUWeightLoss(
            gamma=cfg.orig_gamma, alpha_normal=cfg.orig_alpha_normal,
            u_weights=cfg.orig_u_weights).to(device)
    if condition == "soft":
        return SoftBCELoss().to(device)
    if condition == "bce":
        return BinaryBCELoss().to(device)
    if condition == "beta":
        return BetaBinomialNLL().to(device)
    raise ValueError(condition)


def _compute_loss(condition, loss_fn, out, batch, device):
    y = batch["y"].to(device)
    n = batch["n"].to(device)
    if condition == "orig":
        return loss_fn(out, y, n)
    if condition == "soft":
        return loss_fn(out, n)           # soft-target BCE, q = n/K, unweighted
    if condition == "bce":
        return loss_fn(out, y)           # hard-target BCE on majority label y
    # beta
    alpha, beta = out
    return loss_fn(alpha, beta, n)       # pure Beta-Binomial NLL, w = 1


def train_trial(
    condition: str,
    seed: int,
    train_ds: CachedCropDataset,
    val_ds: CachedCropDataset,
    cfg: TrainConfig,
    device: str,
    loader_generator: torch.Generator,
    max_steps_per_epoch: Optional[int] = None,
) -> TrialResult:
    """Train one model; keep the checkpoint with the lowest val NLL."""
    model = SpermClassifier(condition, pretrained=cfg.pretrained,
                            backbone=cfg.backbone, use_cbam=cfg.use_cbam).to(device)
    loss_fn = _make_loss(condition, cfg, device)
    optim = torch.optim.Adam(model.parameters(), lr=cfg.lr,
                             weight_decay=cfg.weight_decay)

    # Weighted sampler disabled: plain shuffling, no majority-label balancing.
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size,
                              shuffle=True, generator=loader_generator,
                              num_workers=cfg.num_workers, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers)

    best_nll, best_state, patience = float("inf"), None, 0
    best_epoch, best_calib = -1, float("nan")
    history: List[dict] = []
    for epoch in range(cfg.max_epochs):
        model.train()
        train_loss_sum, train_steps = 0.0, 0
        for step, batch in enumerate(train_loader):
            if max_steps_per_epoch is not None and step >= max_steps_per_epoch:
                break
            out = model(batch["x"].to(device))
            loss = _compute_loss(condition, loss_fn, out, batch, device)
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optim.step()
            train_loss_sum += float(loss.detach())
            train_steps += 1
        train_nll = train_loss_sum / max(train_steps, 1)

        # --- checkpoint selection by val (training-loss) (lower=better) ---
        val_nll, val_calib = val_metrics(condition, model, val_loader,
                                         loss_fn, device)
        history.append({"epoch": epoch, "train_nll": train_nll,
                        "val_nll": val_nll, "val_count_calib_mae": val_calib})
        print(f"  [seed {seed}] epoch {epoch:02d} train_nll={train_nll:.4f} "
              f"val_nll={val_nll:.4f} val_count_calib_mae={val_calib:.4f}",
              flush=True)
        if val_nll < best_nll:
            best_nll = val_nll
            best_epoch, best_calib = epoch, val_calib
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= cfg.patience:
                break

    if best_state is None:  # degenerate (e.g. 0 epochs); keep current weights
        best_state = {k: v.detach().cpu().clone()
                      for k, v in model.state_dict().items()}
    return TrialResult(best_val_nll=best_nll, state_dict=best_state,
                       best_epoch=best_epoch, best_val_calib=best_calib,
                       history=history)


# --------------------------------------------------------------------------- #
# One full (condition, seed) run = single training + dump
# --------------------------------------------------------------------------- #
def run_one(
    condition: str,
    seed: int,
    instances: Dict[str, List[Instance]],
    datasets: Dict[str, CachedCropDataset],
    cfg: TrainConfig,
    device: str,
    max_steps_per_epoch: Optional[int] = None,
) -> List[dict]:
    """Train one model (no w_cls grid), dump val+test rows, write runs_meta."""
    set_seed(seed)
    # seeded flip augmentation generator (shared recipe across seeds)
    datasets["train"].flip_generator = torch.Generator().manual_seed(1000 + seed)

    set_seed(seed)  # deterministic init
    trial = train_trial(
        condition, seed, datasets["train"], datasets["val"], cfg, device,
        torch.Generator().manual_seed(seed), max_steps_per_epoch)

    # Persist the best checkpoint (lowest val NLL) and the learning curve.
    config.ensure_dirs()
    ckpt_path = os.path.join(config.CKPT_DIR, f"{condition}_seed{seed}.pt")
    torch.save(trial.state_dict, ckpt_path)
    curve_path = os.path.join(config.RUNS_META_DIR,
                              f"{condition}_seed{seed}_curve.csv")
    with open(curve_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "train_nll", "val_nll",
                                          "val_count_calib_mae"])
        w.writeheader()
        w.writerows(trial.history)

    # Reload best model and dump raw predictions for val + test.
    # (pretrained=False here: weights come from load_state_dict; backbone/use_cbam
    #  must still match the trained architecture.)
    model = SpermClassifier(condition, pretrained=False,
                            backbone=cfg.backbone, use_cbam=cfg.use_cbam).to(device)
    model.load_state_dict(trial.state_dict)
    rows: List[dict] = []
    for split in ("val", "test"):
        ds = datasets[split]
        loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers)
        pred = predict(model, loader, device)
        for i, inst in enumerate(ds.instances):
            rows.append({
                "instance_id": inst.instance_id,
                "image_id": inst.image_id,
                "patient_id": inst.patient_id,
                "box_id": inst.box_id,
                "split": split,
                "bbox_mode": "gt",
                "condition": condition,
                "seed": seed,
                "n": inst.n,
                "votes": inst.votes,
                "score": float(pred["score"][i]),
                "alpha": float(pred["alpha"][i]),
                "beta": float(pred["beta"][i]),
            })

    # runs_meta
    config.ensure_dirs()
    meta = {
        "condition": condition,
        "seed": seed,
        "config": cfg.to_dict(),
        "loss_hyperparams": _loss_hparams(condition, cfg),
        "class_weighting": "none (w=1)",
        "sampler": "disabled (plain shuffle)",
        "selection_metric": selection_metric_name(condition, cfg),
        "selection_metric_val_value": trial.best_val_nll,
        "best_epoch": trial.best_epoch,
        "best_val_calib": trial.best_val_calib,
        "checkpoint_path": ckpt_path,
        "curve_path": curve_path,
        "git_commit": _git_commit(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    meta_path = os.path.join(config.RUNS_META_DIR,
                             f"{condition}_seed{seed}.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    return rows


def _loss_hparams(condition: str, cfg: TrainConfig) -> dict:
    if condition == "orig":
        return {"gamma": cfg.orig_gamma, "alpha_normal": cfg.orig_alpha_normal,
                "u_weights": list(cfg.orig_u_weights)}
    return {"k_votes": config.K_VOTES, "class_weighting": "none (w=1)"}


# --------------------------------------------------------------------------- #
# Dataset construction (shared scan -> identical instances for all conditions)
# --------------------------------------------------------------------------- #
def build_datasets(cfg: TrainConfig,
                   split_dirs: Optional[Dict[str, str]] = None
                   ) -> Tuple[Dict[str, List[Instance]],
                              Dict[str, CachedCropDataset]]:
    split_dirs = split_dirs or config.SPLIT_DIRS
    instances = {s: scan_split(d) for s, d in split_dirs.items()}
    datasets = {}
    for split, insts in instances.items():
        cache = os.path.join(config.CACHE_DIR, f"{split}_{cfg.img_size}.pt")
        datasets[split] = CachedCropDataset(
            insts, img_size=cfg.img_size,
            augment=(split == "train" and cfg.augment),
            disk_cache=cache)
    return instances, datasets


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--condition", required=True, choices=config.CONDITIONS)
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()

    cfg = config.DEFAULT
    device = "cuda" if torch.cuda.is_available() else "cpu"
    insts, dss = build_datasets(cfg)
    rows = run_one(args.condition, args.seed, insts, dss, cfg, device)

    import pandas as pd
    config.ensure_dirs()
    df = pd.DataFrame(rows)
    header = not os.path.exists(config.DUMP_CSV)
    df.to_csv(config.DUMP_CSV, mode="a", header=header, index=False)
    print(f"[done] {args.condition} seed={args.seed}: dumped {len(rows)} rows")
