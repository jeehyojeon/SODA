"""Backbone comparison, GT-train / YOLO-test protocol.

Corrects ``run_ablation_backbones_yolo.py`` (which trained+tested every backbone
purely on YOLO crops -- CBAM=False but still a "reused checkpoint from the old
CBAM-based Phase-1 sweep is NOT reusable" situation) onto the real deployment pipeline
established 2026-07-15: train (+val, model selection) on GT crops, score the
held-out test split on YOLO-detected + head-aligned crops. Every backbone is
retrained fresh under this protocol -- there is NO reusable prior checkpoint for
any of them (the old `outputs_gt_legacy` backbone sweep predates the 2026-07-04
backbone switch and used CBAM=True, a different architecture).

Backbones (10, ``convnext_atto`` excluded -- reused verbatim from
``ablation/outputs_atto/train_gt_test_yolo``, the SODA headline itself):
    densenet121, resnet50, efficientnet_b0, convnext_tiny, densenet169,
    mobilenet_v3_small, deit_small, convnext_femto, convnext_pico, convnext_nano
    -- all use_cbam=False, Beta head, ConvNeXt-Atto's own recipe otherwise.

Outputs live under ``ablation/outputs_backbones_gt_train_yolo_test/<backbone>/``.

    python ablation/run_ablation_backbones_gt_train_yolo_test.py --variant resnet50 --seed 0  # x5 //
    python ablation/run_ablation_backbones_gt_train_yolo_test.py --variant resnet50 --merge
    python ablation/run_ablation_backbones_gt_train_yolo_test.py --variant resnet50 --eval
"""
from __future__ import annotations
# --- SODA release: put <repo>/soda (the core modules) on sys.path ---------
import os as _os, sys as _sys  # noqa: E402
_SODA = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../..", "soda"))
if _SODA not in _sys.path:
    _sys.path.insert(0, _SODA)
# ---------------------------------------------------------------------------

import argparse
import dataclasses
import glob
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_THIS_DIR)
for _p in (_PARENT, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pandas as pd
import torch

import config
import eval_two_layer
from train import build_datasets, run_one
from run_ablation import YOLO_SPLIT_DIRS

ABLATION_ROOT = os.path.join(_THIS_DIR, "outputs_backbones_gt_train_yolo_test")

# Reference (headline) backbone; reused, not retrained --
# ablation/outputs_atto/train_gt_test_yolo IS this row.
REFERENCE = "convnext_atto"

# GT mirror of the patient-wise dataset (dataset-patient), used for train+val.
GT_SPLIT_DIRS = {
    s: os.path.join(config.REPO_ROOT, "dataset-patient", s, "obb")
    for s in ("train", "val", "test")
}
MIXED_SPLIT_DIRS = {
    "train": GT_SPLIT_DIRS["train"],
    "val": GT_SPLIT_DIRS["val"],
    "test": YOLO_SPLIT_DIRS["test"],
}

_BACKBONES = (
    "densenet121", "resnet50", "efficientnet_b0", "convnext_tiny", "densenet169",
    "mobilenet_v3_small", "deit_small", "convnext_femto", "convnext_pico",
    "convnext_nano",
)
VARIANTS = {b: dict(backbone=b, use_cbam=False) for b in _BACKBONES}


def _variant_cfg(variant: str) -> config.TrainConfig:
    if variant not in VARIANTS:
        raise SystemExit(f"unknown variant: {variant} (choose from {list(VARIANTS)})")
    return dataclasses.replace(config.DEFAULT, **VARIANTS[variant])


def _route_outputs(variant: str) -> str:
    vdir = os.path.join(ABLATION_ROOT, variant)
    config.OUTPUT_DIR = vdir
    config.CKPT_DIR = os.path.join(vdir, "checkpoints")
    config.RUNS_META_DIR = os.path.join(vdir, "runs_meta")
    config.RESULTS_DIR = os.path.join(vdir, "results")
    config.FIGURES_DIR = os.path.join(vdir, "figures")
    config.DUMP_CSV = os.path.join(vdir, "dump.csv")
    config.ensure_dirs()
    return vdir


def worker(variant: str, seed: int) -> None:
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
    vdir = _route_outputs(variant)
    cfg = _variant_cfg(variant)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[bb-gtyolo/{variant} seed {seed}] device={device} backbone={cfg.backbone} "
          f"use_cbam={cfg.use_cbam} condition={cfg.condition} "
          f"pretrained={cfg.pretrained} augment={cfg.augment} "
          f"train/val=GT test=YOLO", flush=True)
    config.CACHE_DIR = os.path.join(vdir, "crop_cache")
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    instances, datasets = build_datasets(cfg, split_dirs=MIXED_SPLIT_DIRS)
    rows = run_one(cfg.condition, seed, instances, datasets, cfg, device)
    out = os.path.join(vdir, f"dump_seed{seed}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[bb-gtyolo/{variant} seed {seed}] wrote {len(rows)} rows -> {out}", flush=True)


def merge(variant: str) -> None:
    vdir = _route_outputs(variant)
    parts = sorted(glob.glob(os.path.join(vdir, "dump_seed*.csv")))
    if not parts:
        raise SystemExit(f"no dump_seed*.csv to merge in {vdir}")
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df.to_csv(config.DUMP_CSV, index=False)
    print(f"[merge bb-gtyolo/{variant}] {len(parts)} parts, {len(df)} rows -> {config.DUMP_CSV}")


def evaluate(variant: str) -> None:
    vdir = _route_outputs(variant)
    if not os.path.exists(config.DUMP_CSV):
        raise SystemExit(f"missing merged dump: {config.DUMP_CSV} (run --merge first)")
    print(f"[eval bb-gtyolo/{variant}] dump={config.DUMP_CSV}")
    eval_two_layer.run(config.DUMP_CSV, config.RESULTS_DIR, config.FIGURES_DIR)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=list(VARIANTS))
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--seed", type=int)
    g.add_argument("--merge", action="store_true")
    g.add_argument("--eval", action="store_true")
    args = p.parse_args()
    if args.merge:
        merge(args.variant)
    elif args.eval:
        evaluate(args.variant)
    else:
        worker(args.variant, args.seed)
