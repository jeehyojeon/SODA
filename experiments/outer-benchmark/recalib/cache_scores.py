#!/usr/bin/env python3
"""Cache per-instance external scores so the recalibration study needs no GPU.

Runs the SAME frozen 5-seed headline checkpoints and the SAME crop pipeline as
``evaluate_outer.py`` (no fine-tuning, no alignment -- see that script's
docstring), but instead of collapsing to metrics at the frozen tau it dumps the
raw per-instance Beta-mean score + binary label to an .npz per dataset.

Everything downstream (``recalibrate.py``) is then pure numpy over those scores,
so the n=30/50 local-recalibration sweep can be re-run in seconds.

Run:
    python outer-benchmark/recalib/cache_scores.py
"""
from __future__ import annotations
# --- SODA release: put <repo>/soda (the core modules) on sys.path ---------
import os as _os, sys as _sys  # noqa: E402
_SODA = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..", "soda"))
if _SODA not in _sys.path:
    _sys.path.insert(0, _SODA)
# ---------------------------------------------------------------------------

import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_OUTER = os.path.dirname(_THIS_DIR)
_BINEXP = os.path.dirname(_OUTER)
if _BINEXP not in sys.path:
    sys.path.insert(0, _BINEXP)

from data import scan_split, CachedCropDataset  # noqa: E402
from models import SpermClassifier  # noqa: E402
from train import predict  # noqa: E402

DATASETS = ("HuSHem", "SCIAN", "SMIDS")
SEEDS = (0, 1, 2, 3, 4)
IMG_SIZE = 224
CONDITION = "beta"

CROPS_ROOT = os.path.join(_OUTER, "eval_crops")
DEFAULT_CKPT_DIR = os.path.join(
    _BINEXP, "ablation", "outputs_convnext_tiny_hp_sweep", "stage1",
    "lr2e-05_wd1e-04_img224", "checkpoints")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default=DEFAULT_CKPT_DIR)
    ap.add_argument("--backbone", default="convnext_tiny")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--out-dir", default=os.path.join(_THIS_DIR, "scores"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"device={device} backbone={args.backbone} ckpt_dir={args.ckpt_dir}")

    for name in args.datasets:
        obb_dir = os.path.join(CROPS_ROOT, name, "obb")
        instances = scan_split(obb_dir)
        if not instances:
            raise SystemExit(f"no parseable crops in {obb_dir} -- run prepare_crops.py first")
        y = np.array([inst.y for inst in instances], dtype=np.int64)
        ids = np.array([inst.instance_id for inst in instances])
        print(f"[{name}] n={len(instances)} pos={int(y.sum())} neg={int((1 - y).sum())}")

        ds = CachedCropDataset(instances, img_size=IMG_SIZE, augment=False)
        loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)

        all_scores = []
        for seed in SEEDS:
            ckpt = os.path.join(args.ckpt_dir, f"{CONDITION}_seed{seed}.pt")
            if not os.path.exists(ckpt):
                raise SystemExit(f"missing checkpoint: {ckpt}")
            model = SpermClassifier(CONDITION, pretrained=False,
                                    backbone=args.backbone, use_cbam=False).to(device)
            model.load_state_dict(torch.load(ckpt, map_location=device))
            pred = predict(model, loader, device)
            all_scores.append(np.asarray(pred["score"], dtype=float))
            print(f"  seed {seed}: mean_score={all_scores[-1].mean():.4f}")

        out = os.path.join(args.out_dir, f"{name}.npz")
        np.savez(out, scores=np.stack(all_scores), y=y, ids=ids, seeds=np.array(SEEDS))
        print(f"  -> {out}  scores shape={np.stack(all_scores).shape}")


if __name__ == "__main__":
    main()
