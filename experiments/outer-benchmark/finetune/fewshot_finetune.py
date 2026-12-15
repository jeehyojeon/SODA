#!/usr/bin/env python3
"""Few-shot LOCAL FINE-TUNING at a new site -- the step after recalibration.

``../recalib/`` showed that re-selecting tau on n = 30-50 local labels repairs a
broken operating point, but it cannot change the ranking (AUC), which stayed at
0.67 on SCIAN and 0.74 on SMIDS.  This script asks how much the same small
labelled budget buys when it is spent on gradient updates instead:

    a new site labels n cases, fine-tunes the frozen headline model on them,
    and is scored on everything else.

PROTOCOL (per dataset, per seed, per budget n, per draw)
--------------------------------------------------------
A label-stratified subset of n instances (prevalence preserved, >= 1 per class)
is the LOCAL set; the REMAINDER is the evaluation set.  Every arm is scored on
the same remainder, so all comparisons are paired.

  zs_frozen   zero-shot, in-domain val-F2 tau            (the original result)
  zs_local    zero-shot, tau = argmax F2 on the local set (= ../recalib arm)
  ft_head     Beta head only fine-tuned on the local set, tau re-selected there
  ft_full     whole network fine-tuned on the local set,  tau re-selected there

Fine-tuning recipe, fixed in advance (there is no local val set to tune it on):
Beta-Binomial NLL with the binary label mapped to n=5 / n=0 (exactly how
prepare_crops.py tags the external crops), Adam, batch 16, seeded h/v flips,
grad-clip 5, EPOCHS epochs, no early stopping.  full: lr 2e-5 / wd 1e-4 (the
headline training recipe); head: lr 1e-3 / wd 1e-4.

Pre-registered (2026-10-28): primary metric = held-out AUC (threshold-free);
primary contrast = ft_full vs zs_local.  F2 is secondary.  A fine-tuned model's
scores on its own training set are overconfident, so a tau picked there lands too
high; the deployable tau (`*_cv` columns) is instead picked on 2-fold
cross-fitted out-of-fold scores of the local set (two extra fine-tunes per arm on
the halves) and applied to the model fine-tuned on the whole local set.  The
in-sample tau is kept for reference; oracle-tau F2 on the remainder is the ceiling.

Run (GPU):
    CUDA_VISIBLE_DEVICES=0 python experiments/outer-benchmark/finetune/fewshot_finetune.py
"""
from __future__ import annotations
# --- SODA release: put <repo>/soda (the core modules) on sys.path ---------
import os as _os, sys as _sys  # noqa: E402
_SODA = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..", "soda"))
if _SODA not in _sys.path:
    _sys.path.insert(0, _SODA)
# ---------------------------------------------------------------------------

import argparse
import copy
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_OUTER = os.path.dirname(_THIS_DIR)
_BINEXP = os.path.dirname(_OUTER)
for _p in (_BINEXP, os.path.join(_OUTER, "recalib")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data import scan_split, CachedCropDataset  # noqa: E402
from losses import BetaBinomialNLL  # noqa: E402
from metrics import f2_score, recall as recall_fn, precision as precision_fn  # noqa: E402
from models import SpermClassifier  # noqa: E402
from fast_tau import best_tau_f2_fast as best_tau_f2  # noqa: E402
from recalibrate import load_indomain_val  # noqa: E402

DATASETS = ("HuSHem", "SCIAN", "SMIDS")
SEEDS = (0, 1, 2, 3, 4)
BUDGETS = (20, 50, 100, 200)
MAX_FRAC = 0.5          # never fine-tune on more than half a dataset (HuSHem: n <= 100)
N_DRAWS = 3
EPOCHS = 15
BATCH = 16
GRAD_CLIP = 5.0
RECIPES = {"ft_head": {"lr": 1e-3, "wd": 1e-4, "head_only": True},
           "ft_full": {"lr": 2e-5, "wd": 1e-4, "head_only": False}}
IMG_SIZE = 224
CKPT_DIR = os.path.join(_BINEXP, "ablation", "outputs_convnext_tiny_hp_sweep", "stage1",
                        "lr2e-05_wd1e-04_img224", "checkpoints")
CROPS_ROOT = os.path.join(_OUTER, "eval_crops")


@torch.no_grad()
def score(model, X: torch.Tensor, device: str, bs: int = 128) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        a, b = model(X[i:i + bs].to(device, non_blocking=True))
        out.append((a / (a + b)).float().cpu().numpy())
    return np.concatenate(out)


def finetune(base_state, X: torch.Tensor, y: np.ndarray, recipe: dict,
             device: str, seed: int) -> SpermClassifier:
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = SpermClassifier("beta", pretrained=False, backbone="convnext_tiny",
                            use_cbam=False).to(device)
    model.load_state_dict(base_state)
    if recipe["head_only"]:
        for p in model.backbone.parameters():
            p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.Adam(params, lr=recipe["lr"], weight_decay=recipe["wd"])
    loss_fn = BetaBinomialNLL().to(device)
    Xd = X.to(device)
    nd = torch.as_tensor(np.where(y == 1, 5, 0), dtype=torch.long, device=device)
    for _ in range(EPOCHS):
        model.train()
        if recipe["head_only"]:
            model.backbone.eval()
        perm = torch.randperm(len(Xd), generator=g).to(device)
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            x = Xd[idx]
            fh = torch.rand(len(idx), generator=g).to(device) < 0.5
            fv = torch.rand(len(idx), generator=g).to(device) < 0.5
            x = torch.where(fh[:, None, None, None], x.flip(3), x)
            x = torch.where(fv[:, None, None, None], x.flip(2), x)
            a, b = model(x)
            loss = loss_fn(a, b, nd[idx])
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
            optim.step()
    return model


def stratified_draw(y: np.ndarray, n: int, rng) -> np.ndarray:
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    k_pos = int(np.clip(round(n * len(pos) / len(y)), 1, n - 1))
    return np.sort(np.concatenate([rng.choice(pos, k_pos, replace=False),
                                   rng.choice(neg, n - k_pos, replace=False)]))


def crossfit_folds(y_loc: np.ndarray, rng) -> list[np.ndarray]:
    """Two label-stratified halves of the local set (for an out-of-fold tau)."""
    halves = [[], []]
    for c in (0, 1):
        idx = rng.permutation(np.where(y_loc == c)[0])
        halves[0].extend(idx[::2])
        halves[1].extend(idx[1::2])
    return [np.sort(np.array(h, dtype=int)) for h in halves]


def evaluate(s_eval, y_eval, tau) -> dict:
    pred = (s_eval >= tau).astype(int)
    tau_or, f2_or = best_tau_f2(s_eval, y_eval)
    return {"auc": roc_auc_score(y_eval, s_eval), "ap": average_precision_score(y_eval, s_eval),
            "tau": tau, "f2": f2_score(y_eval, pred), "recall": recall_fn(y_eval, pred),
            "precision": precision_fn(y_eval, pred), "f2_oracle": f2_or}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--budgets", nargs="+", type=int, default=list(BUDGETS))
    ap.add_argument("--draws", type=int, default=N_DRAWS)
    ap.add_argument("--out", default=os.path.join(_THIS_DIR, "results", "fewshot_draws.csv"))
    args = ap.parse_args()

    device = "cuda"
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    frozen = load_indomain_val()
    done = set()
    if os.path.exists(args.out):
        prev = pd.read_csv(args.out)
        done = set(zip(prev.dataset, prev.seed, prev.n_local, prev.draw))
    rows = []

    for name in args.datasets:
        insts = scan_split(os.path.join(CROPS_ROOT, name, "obb"))
        ds = CachedCropDataset(insts, img_size=IMG_SIZE, augment=False,
                               disk_cache=os.path.join(_THIS_DIR, "cache", f"{name}.pt"))
        X = ds._tensors
        y = np.array([i.y for i in insts], dtype=np.int64)
        print(f"[{name}] N={len(y)} pos={y.sum()} ({100 * y.mean():.1f}%)", flush=True)
        budgets = [n for n in args.budgets if n <= MAX_FRAC * len(y)]

        for seed in args.seeds:
            base = torch.load(os.path.join(CKPT_DIR, f"beta_seed{seed}.pt"), map_location="cpu")
            zs_model = SpermClassifier("beta", pretrained=False, backbone="convnext_tiny",
                                       use_cbam=False).to(device)
            zs_model.load_state_dict(base)
            s_zs = score(zs_model, X, device)
            del zs_model
            tau_frozen = frozen[seed][0]

            for n in budgets:
                for d in range(args.draws):
                    if (name, seed, n, d) in done:
                        continue
                    t0 = time.time()
                    rng = np.random.default_rng([DATASETS.index(name), seed, n, d])
                    loc = stratified_draw(y, n, rng)
                    ev = np.setdiff1d(np.arange(len(y)), loc)
                    common = {"dataset": name, "seed": seed, "n_local": n, "draw": d,
                              "pos_local": int(y[loc].sum()), "n_eval": len(ev)}
                    tau_loc, _ = best_tau_f2(s_zs[loc], y[loc])
                    rows.append({**common, "arm": "zs_frozen",
                                 **evaluate(s_zs[ev], y[ev], tau_frozen)})
                    rows.append({**common, "arm": "zs_local",
                                 **evaluate(s_zs[ev], y[ev], tau_loc)})
                    folds = crossfit_folds(y[loc], rng)
                    for arm, rec in RECIPES.items():
                        ft_seed = 1000 * seed + 10 * d + n
                        m = finetune(base, X[loc], y[loc], rec, device, seed=ft_seed)
                        s_loc, s_ev = score(m, X[loc], device), score(m, X[ev], device)
                        del m
                        tau_ft, _ = best_tau_f2(s_loc, y[loc])
                        # deployable tau: 2-fold cross-fitted out-of-fold scores
                        oof = np.empty(len(loc))
                        for k, held in enumerate(folds):
                            tr = np.setdiff1d(np.arange(len(loc)), held)
                            mk = finetune(base, X[loc[tr]], y[loc[tr]], rec, device,
                                          seed=ft_seed + 100 * (k + 1))
                            oof[held] = score(mk, X[loc[held]], device)
                            del mk
                        tau_cv, _ = best_tau_f2(oof, y[loc])
                        cv = evaluate(s_ev, y[ev], tau_cv)
                        rows.append({**common, "arm": arm, **evaluate(s_ev, y[ev], tau_ft),
                                     **{f"{k}_cv": cv[k] for k in ("tau", "f2", "recall", "precision")}})
                        torch.cuda.empty_cache()
                    last = {r["arm"]: r["auc"] for r in rows[-4:]}
                    print(f"  {name} s{seed} n={n} d{d} pos={common['pos_local']} "
                          + " ".join(f"{k}={v:.3f}" for k, v in last.items())
                          + f"  ({time.time() - t0:.0f}s)", flush=True)
                    out = pd.DataFrame(rows)
                    out.to_csv(args.out, mode="a", header=not os.path.exists(args.out), index=False)
                    rows = []


if __name__ == "__main__":
    main()
