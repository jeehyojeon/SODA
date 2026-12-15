"""Component-ablation sweep (recipe axes only), GT-train / YOLO-test protocol.

Corrects the 5 recipe-axis variants of ``run_ablation_atto.py`` (which trained
+tested purely on YOLO crops) onto the real deployment pipeline established
2026-07-15: train (+val, model selection) on GT crops, score the held-out test
split on YOLO-detected + head-aligned crops -- the SAME protocol as the SODA
headline itself (``ablation/outputs_atto/train_gt_test_yolo``,
``ablation/eval_gt_train_yolo_test.py``). Reference row for deltas =
``train_gt_test_yolo`` (not `baseline`, which is train+test-on-YOLO and now
superseded).

Five axes only -- the crop-source axis (no_yolo / yolo_untrained / yolo_noalign)
is EXCLUDED here on purpose: those variants exist specifically to isolate
detector/alignment effects under a single consistent crop source, so mixing
GT-train/YOLO-test into them would defeat their own point. `baseline` itself
(train+test YOLO) is also excluded -- it stays as the "what if the model also
trains on detector noise" comparison point, not something to redo:

    no_augment          h/v-flip aug OFF
    label_binary_bce    Beta head/NLL -> sigmoid head + hard-binary BCE (y=n>=3)
    label_soft_bce       Beta head/NLL -> sigmoid head + soft BCE (q=n/K)
    no_pretrain          ImageNet init -> random init
    split_instance       patient-wise -> per-seed random instance-wise split
                          (TWO pools: GT pool sized/sampled for train+val, YOLO
                          pool sized/sampled for test -- mirrors the patient-wise
                          GT train/val sizes and YOLO test size)

Outputs live under ``ablation/outputs_atto_gt_train_yolo_test/<variant>/``.

    python ablation/run_ablation_atto_gt_train_yolo_test.py --variant no_augment --seed 0   # x5 //
    python ablation/run_ablation_atto_gt_train_yolo_test.py --variant no_augment --merge
    python ablation/run_ablation_atto_gt_train_yolo_test.py --variant no_augment --eval
    python ablation/run_ablation_atto_gt_train_yolo_test.py --variant split_instance --prebuild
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
from typing import Dict, List, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_THIS_DIR)
for _p in (_PARENT, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
import torch

import config
import eval_two_layer
from data import CachedCropDataset, Instance, scan_split
from train import build_datasets, run_one
from run_ablation import YOLO_SPLIT_DIRS, InstanceViewDataset

ABLATION_ROOT_DEFAULT = os.path.join(_THIS_DIR, "outputs_atto_gt_train_yolo_test")

# Backbone is overridable via --backbone (default preserves the exact atto
# config/output path). VARIANTS is rebuilt from BACKBONE at parse time below.
# weight_decay is likewise overridable via --weight-decay (default preserves
# config.DEFAULT.weight_decay == 0.0, the atto recipe).
BACKBONE = "convnext_atto"
WEIGHT_DECAY = config.DEFAULT.weight_decay


def _base() -> Dict:
    return dict(backbone=BACKBONE, use_cbam=False, weight_decay=WEIGHT_DECAY)


def _variants() -> Dict[str, Dict]:
    base = _base()
    return {
        "no_augment":       dict(base, augment=False),
        "label_binary_bce": dict(base, condition="bce"),
        "label_soft_bce":   dict(base, condition="soft"),
        "no_pretrain":      dict(base, pretrained=False),
        "split_instance":   dict(base),
    }


VARIANTS = _variants()


def _ablation_root() -> str:
    if BACKBONE == "convnext_atto":
        return ABLATION_ROOT_DEFAULT
    return os.path.join(_THIS_DIR, f"outputs_{BACKBONE}_gt_train_yolo_test")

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


def _variant_cfg(variant: str) -> config.TrainConfig:
    if variant not in VARIANTS:
        raise SystemExit(f"unknown variant: {variant} (choose from {list(VARIANTS)})")
    return dataclasses.replace(config.DEFAULT, **VARIANTS[variant])


def _route_outputs(variant: str) -> str:
    vdir = os.path.join(_ablation_root(), variant)
    config.OUTPUT_DIR = vdir
    config.CKPT_DIR = os.path.join(vdir, "checkpoints")
    config.RUNS_META_DIR = os.path.join(vdir, "runs_meta")
    config.RESULTS_DIR = os.path.join(vdir, "results")
    config.FIGURES_DIR = os.path.join(vdir, "figures")
    config.DUMP_CSV = os.path.join(vdir, "dump.csv")
    config.ensure_dirs()
    return vdir


# --------------------------------------------------------------------------- #
# split_instance: TWO pools (GT for train/val, YOLO for test), random per-seed
# partition of the SAME sizes as the patient-wise GT/YOLO splits.
# --------------------------------------------------------------------------- #
def _build_pool(split_dirs: Dict[str, str], cache_path: str, img_size: int
               ) -> Tuple[List[Instance], torch.Tensor, Dict[str, int]]:
    per_split = {s: scan_split(d) for s, d in split_dirs.items()}
    all_insts = sorted((i for v in per_split.values() for i in v),
                       key=lambda i: i.instance_id)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    pool = CachedCropDataset(all_insts, img_size=img_size, augment=False,
                             disk_cache=cache_path)
    id2row = {inst.instance_id: k for k, inst in enumerate(pool.instances)}
    return pool.instances, pool._tensors, id2row


def build_mixed_instance_datasets(cfg: config.TrainConfig, seed: int, vdir: str):
    """Per-seed random instance-wise split: train/val drawn from the pooled GT
    crops (sizes = the GT patient-wise train/val sizes), test drawn from the
    pooled YOLO crops (size = the YOLO patient-wise test size)."""
    cache_dir = os.path.join(vdir, "crop_cache")
    gt_insts, gt_shared, gt_id2row = _build_pool(
        GT_SPLIT_DIRS, os.path.join(cache_dir, f"gt_all_{cfg.img_size}.pt"), cfg.img_size)
    yolo_insts, yolo_shared, yolo_id2row = _build_pool(
        YOLO_SPLIT_DIRS, os.path.join(cache_dir, f"yolo_all_{cfg.img_size}.pt"), cfg.img_size)

    gt_per_split_sizes = {s: len(scan_split(d)) for s, d in GT_SPLIT_DIRS.items()}
    yolo_test_size = len(scan_split(YOLO_SPLIT_DIRS["test"]))

    rng = np.random.default_rng(seed)
    gt_order = rng.permutation(len(gt_insts))
    gt_ordered = [gt_insts[k] for k in gt_order]
    n_tr, n_va = gt_per_split_sizes["train"], gt_per_split_sizes["val"]
    train_subset = gt_ordered[:n_tr]
    val_subset = gt_ordered[n_tr:n_tr + n_va]

    yolo_order = rng.permutation(len(yolo_insts))
    test_subset = [yolo_insts[k] for k in yolo_order[:yolo_test_size]]

    subsets = {"train": train_subset, "val": val_subset, "test": test_subset}
    datasets = {
        "train": InstanceViewDataset(train_subset, gt_shared, gt_id2row,
                                     augment=cfg.augment),
        "val": InstanceViewDataset(val_subset, gt_shared, gt_id2row, augment=False),
        "test": InstanceViewDataset(test_subset, yolo_shared, yolo_id2row,
                                    augment=False),
    }
    print(f"[split_instance seed {seed}] GT/YOLO mixed instance-wise sizes "
          f"train={len(train_subset)} val={len(val_subset)} test={len(test_subset)} "
          f"(GT pool={len(gt_insts)}, YOLO pool={len(yolo_insts)})", flush=True)
    return subsets, datasets


def prebuild(variant: str) -> None:
    """Build the instance-wise pool caches once (split_instance only) to avoid a
    5-way parallel build race."""
    vdir = _route_outputs(variant)
    cfg = _variant_cfg(variant)
    if variant == "split_instance":
        build_mixed_instance_datasets(cfg, 0, vdir)
        print(f"[{variant} prebuild] GT+YOLO instance pools ready in {vdir}")
    else:
        print(f"[{variant} prebuild] nothing to prebuild (GT/YOLO cache built lazily)")


def worker(variant: str, seed: int) -> None:
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
    vdir = _route_outputs(variant)
    cfg = _variant_cfg(variant)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[atto-gtyolo/{variant} seed {seed}] device={device} backbone={cfg.backbone} "
          f"use_cbam={cfg.use_cbam} condition={cfg.condition} "
          f"pretrained={cfg.pretrained} augment={cfg.augment}", flush=True)
    if variant == "split_instance":
        instances, datasets = build_mixed_instance_datasets(cfg, seed, vdir)
    else:
        config.CACHE_DIR = os.path.join(vdir, "crop_cache")
        os.makedirs(config.CACHE_DIR, exist_ok=True)
        instances, datasets = build_datasets(cfg, split_dirs=MIXED_SPLIT_DIRS)
    rows = run_one(cfg.condition, seed, instances, datasets, cfg, device)
    out = os.path.join(vdir, f"dump_seed{seed}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[atto-gtyolo/{variant} seed {seed}] wrote {len(rows)} rows -> {out}", flush=True)


def merge(variant: str) -> None:
    vdir = _route_outputs(variant)
    parts = sorted(glob.glob(os.path.join(vdir, "dump_seed*.csv")))
    if not parts:
        raise SystemExit(f"no dump_seed*.csv to merge in {vdir}")
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df.to_csv(config.DUMP_CSV, index=False)
    print(f"[merge atto-gtyolo/{variant}] {len(parts)} parts, {len(df)} rows -> {config.DUMP_CSV}")


def evaluate(variant: str) -> None:
    vdir = _route_outputs(variant)
    if not os.path.exists(config.DUMP_CSV):
        raise SystemExit(f"missing merged dump: {config.DUMP_CSV} (run --merge first)")
    print(f"[eval atto-gtyolo/{variant}] dump={config.DUMP_CSV}")
    eval_two_layer.run(config.DUMP_CSV, config.RESULTS_DIR, config.FIGURES_DIR)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=list(VARIANTS))
    p.add_argument("--backbone", default="convnext_atto")
    p.add_argument("--weight-decay", type=float, default=config.DEFAULT.weight_decay)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--seed", type=int)
    g.add_argument("--merge", action="store_true")
    g.add_argument("--eval", action="store_true")
    g.add_argument("--prebuild", action="store_true")
    args = p.parse_args()
    BACKBONE = args.backbone
    WEIGHT_DECAY = args.weight_decay
    VARIANTS = _variants()
    if args.merge:
        merge(args.variant)
    elif args.eval:
        evaluate(args.variant)
    elif args.prebuild:
        prebuild(args.variant)
    else:
        worker(args.variant, args.seed)
