#!/usr/bin/env python3
"""Zero-shot ("outer") benchmark of the MAIN SODA model on external datasets.

No fine-tuning / threshold re-tuning happens on HuSHem / SCIAN / SMIDS: the
frozen 5-seed checkpoints of the headline model (ConvNeXt-Atto, no CBAM, Beta
head, trained on YOLO-detected + head-aligned crops -- see
binomial-exp/ablation/outputs_atto/baseline) are applied AS-IS, with each
seed's OWN val-F2-selected tau (frozen from in-domain training), to the
external crops built by prepare_crops.py. This simulates deploying the
trained model unmodified at a different clinic/hospital.

HuSHem/SCIAN/SMIDS are already single-sperm crops (no multi-instance field of
view), so unlike the in-domain pipeline, NO YOLO detection and NO
tail-alignment is applied here -- see prepare_crops.py's docstring for why
tail-alignment was tried and measured to be actively harmful on SCIAN's
grayscale, near-tail-less crops. Crops pass through only the same
SquarePad+Resize+Normalize transform the model already applies internally
(via data.py's CachedCropDataset).

External datasets only carry a single binary morphology label (not 5
embryologist votes), so the vote-count-based metrics (AUC_disagreement,
ECE_on_votes, Beta-Binomial NLL) are not meaningful here. Instead we
report the standard binary-classification suite: AUC (of the Beta-mean score
against the binary label -- the external-data analogue of AUC_normality), AP
(PR-AUC), Precision/Recall/F1/F2 at the frozen tau, Recall@FPR<=0.2 (for
continuity with the older cross-dataset/cross_dataset_summary.md reports),
NLL (binary cross-entropy from the Beta-mean point score, i.e.
"Binomial-NLL-from-p" -- the same convention used for sigmoid-head baselines
elsewhere in this repo since no real vote counts exist), and ECE.

Run:
    python outer-benchmark/evaluate_outer.py
"""
from __future__ import annotations
# --- SODA release: put <repo>/soda (the core modules) on sys.path ---------
import os as _os, sys as _sys  # noqa: E402
_SODA = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../..", "soda"))
if _SODA not in _sys.path:
    _sys.path.insert(0, _SODA)
# ---------------------------------------------------------------------------

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from torch.utils.data import DataLoader

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_BINEXP = os.path.dirname(_THIS_DIR)
if _BINEXP not in sys.path:
    sys.path.insert(0, _BINEXP)

from data import scan_split, CachedCropDataset  # noqa: E402
from models import SpermClassifier  # noqa: E402
from train import predict  # noqa: E402
import metrics  # noqa: E402

DATASETS = ("HuSHem", "SCIAN", "SMIDS")
SEEDS = (0, 1, 2, 3, 4)
IMG_SIZE = 224
BACKBONE = "convnext_atto"
USE_CBAM = False
CONDITION = "beta"

DEFAULT_CKPT_DIR = os.path.join(_BINEXP, "ablation", "outputs_atto", "baseline", "checkpoints")
DEFAULT_TAU_CSV = os.path.join(_BINEXP, "ablation", "outputs_atto", "baseline",
                               "results", "headline_per_seed.csv")
CROPS_ROOT = os.path.join(_THIS_DIR, "eval_crops")
RESULTS_DIR = os.path.join(_THIS_DIR, "results")


def recall_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.2) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    ok = fpr <= max_fpr
    if not np.any(ok):
        return 0.0
    return float(np.max(tpr[ok]))


def binary_nll(y_true: np.ndarray, p: np.ndarray, eps: float = 1e-7) -> float:
    p = np.clip(p, eps, 1.0 - eps)
    return float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))


def load_taus(tau_csv: str) -> dict:
    df = pd.read_csv(tau_csv)
    return dict(zip(df["seed"].astype(int), df["tau"].astype(float)))


def evaluate_dataset(name: str, ckpt_dir: str, taus: dict, device: str) -> pd.DataFrame:
    obb_dir = os.path.join(CROPS_ROOT, name, "obb")
    instances = scan_split(obb_dir)
    if not instances:
        raise SystemExit(f"no parseable crops found in {obb_dir} -- run prepare_crops.py first")
    y_true = np.array([inst.y for inst in instances], dtype=np.int64)
    n_pos, n_neg = int(y_true.sum()), int((1 - y_true).sum())
    print(f"[{name}] n={len(instances)} (normal={n_pos}, abnormal={n_neg})")

    ds = CachedCropDataset(instances, img_size=IMG_SIZE, augment=False)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)

    rows = []
    for seed in SEEDS:
        ckpt_path = os.path.join(ckpt_dir, f"{CONDITION}_seed{seed}.pt")
        if not os.path.exists(ckpt_path):
            raise SystemExit(f"missing checkpoint: {ckpt_path}")
        model = SpermClassifier(CONDITION, pretrained=False, backbone=BACKBONE,
                                use_cbam=USE_CBAM).to(device)
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state)
        pred = predict(model, loader, device)
        scores = pred["score"]

        tau = taus[seed]
        y_pred = (scores >= tau).astype(int)
        tn, fp, fn, tp = metrics.confusion(y_true, y_pred)
        auc = roc_auc_score(y_true, scores)
        ap = average_precision_score(y_true, scores)
        rec = metrics.recall(y_true, y_pred)
        prec = metrics.precision(y_true, y_pred)
        f1 = metrics.f1_score(y_true, y_pred)
        f2 = metrics.f2_score(y_true, y_pred)
        rec_fpr02 = recall_at_fpr(y_true, scores, 0.2)
        nll = binary_nll(y_true, scores)
        ece, _, _, _ = metrics.expected_calibration_error(scores, y_true)

        rows.append({
            "dataset": name, "seed": seed, "tau": tau, "n": len(instances),
            "auc": auc, "ap": ap, "recall": rec, "recall_fpr02": rec_fpr02,
            "precision": prec, "f1": f1, "f2": f2, "nll": nll, "ece": ece,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        })
        print(f"  seed {seed}: AUC={auc:.4f} AP={ap:.4f} Recall={rec:.4f} "
              f"Precision={prec:.4f} F1={f1:.4f} NLL={nll:.4f} ECE={ece:.4f}")
    return pd.DataFrame(rows)


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["auc", "ap", "recall", "recall_fpr02", "precision", "f1", "f2",
            "nll", "ece", "tp", "fp", "tn", "fn"]
    agg = df[cols].agg(["mean", "std"]).T
    agg.columns = ["mean", "std"]
    agg.index.name = "metric"
    return agg.reset_index()


def main():
    global BACKBONE
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default=DEFAULT_CKPT_DIR)
    ap.add_argument("--tau-csv", default=DEFAULT_TAU_CSV)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--backbone", default="convnext_atto")
    ap.add_argument("--results-dir", default=RESULTS_DIR,
                    help="Default is shared across backbones -- pass a distinct "
                         "path (e.g. results_convnext_tiny) to avoid clobbering "
                         "the atto headline's results.")
    args = ap.parse_args()
    BACKBONE = args.backbone
    results_dir = args.results_dir

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(results_dir, exist_ok=True)

    if not os.path.exists(args.tau_csv):
        raise SystemExit(f"missing tau csv: {args.tau_csv}")
    taus = load_taus(args.tau_csv)
    print(f"Using frozen per-seed tau from {args.tau_csv}: {taus}")
    print(f"backbone={BACKBONE} ckpt_dir={args.ckpt_dir} results_dir={results_dir}")

    all_per_seed = []
    for name in args.datasets:
        df = evaluate_dataset(name, args.ckpt_dir, taus, device)
        df.to_csv(os.path.join(results_dir, f"{name}_per_seed.csv"), index=False)
        agg = aggregate(df)
        agg.to_csv(os.path.join(results_dir, f"{name}_agg.csv"), index=False)
        all_per_seed.append(df)

    combined = pd.concat(all_per_seed, ignore_index=True)
    combined.to_csv(os.path.join(results_dir, "all_per_seed.csv"), index=False)
    print(f"\nWrote per-dataset per-seed/agg CSVs + all_per_seed.csv to {results_dir}")


if __name__ == "__main__":
    main()
