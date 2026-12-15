"""Leave-one-patient-out (LOPO) sweep, GT-train / YOLO-test protocol.

Structurally identical to ``patient-fold/run_patient_fold_gt_train_yolo_test.py``
(see that file's docstring for the full rationale) -- corrects ``run_lopo.py``
(YOLO/YOLO pool) onto train/val from the GT-crop pool, test from the YOLO-crop
pool. Same 16 folds in ``lopo_folds.json`` (one held-out test patient per fold)
x 5 seeds, same recipe (ConvNeXt-Atto, Beta head, NO CBAM), same 7 headline
metrics. Writes to a SEPARATE output tree
(``lopo/outputs_gt_train_yolo_test/``) so the existing YOLO/YOLO ``outputs/``
is left untouched.

    python lopo/run_lopo_gt_train_yolo_test.py --fold patient9 --seed 0   # x5 //
    python lopo/run_lopo_gt_train_yolo_test.py --fold patient9 --merge
    python lopo/run_lopo_gt_train_yolo_test.py --fold patient9 --eval
    python lopo/run_lopo_gt_train_yolo_test.py --prebuild-pool             # once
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
import json
import os
import sys
from typing import Dict, List, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_THIS_DIR)          # binomial-exp/
_ABL_DIR = os.path.join(_PARENT, "ablation")
_PF_DIR = os.path.join(_PARENT, "patient-fold")
for _p in (_PARENT, _ABL_DIR, _PF_DIR, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pandas as pd
import torch

import config
import eval_two_layer
from data import CachedCropDataset, Instance, scan_split
from train import run_one
# Reuse the exact instance-view dataset used by the split_instance ablation
# (crop-source-agnostic: just a view over a shared preprocessed-tensor stack).
from run_ablation import InstanceViewDataset

from generate_folds import YOLO_SPLIT_DIRS, pkey

OUT_ROOT_DEFAULT = os.path.join(_THIS_DIR, "outputs_gt_train_yolo_test")
# Pool caches are keyed only by img_size (constant 224 across all backbones,
# see config.TrainConfig.img_size), so they're backbone-independent and shared
# under the default (atto) output tree to avoid rebuilding per backbone.
POOL_DIR = os.path.join(OUT_ROOT_DEFAULT, "_pool")
GT_POOL_CACHE = os.path.join(POOL_DIR, f"gt_all_{config.DEFAULT.img_size}.pt")
YOLO_POOL_CACHE = os.path.join(POOL_DIR, f"yolo_all_{config.DEFAULT.img_size}.pt")
FOLDS_JSON = os.path.join(_THIS_DIR, "lopo_folds.json")

# The MAIN headline recipe: ConvNeXt-Atto, Beta head, NO CBAM. Overridable via
# --backbone (default preserves this exact config / output path).
ATTO_CFG = dataclasses.replace(config.DEFAULT, backbone="convnext_atto",
                               use_cbam=False)
CFG = ATTO_CFG


def _out_root() -> str:
    if CFG.backbone == "convnext_atto":
        return OUT_ROOT_DEFAULT
    return os.path.join(_THIS_DIR, f"outputs_{CFG.backbone}_gt_train_yolo_test")

# GT mirror of the patient-wise dataset (dataset-patient), used for train+val.
GT_SPLIT_DIRS = {
    s: os.path.join(config.REPO_ROOT, "dataset-patient", s, "obb")
    for s in ("train", "val", "test")
}


def load_folds() -> Dict[str, Dict[str, str]]:
    """name -> {patient: split} from lopo_folds.json."""
    with open(FOLDS_JSON) as fh:
        blob = json.load(fh)
    out = {}
    for rec in blob["designs"]:
        assign = {}
        for split, pats in rec["assignment"].items():
            for p in pats:
                assign[p] = split
        out[rec["name"]] = assign
    return out


def _build_pool(split_dirs: Dict[str, str], cache_path: str
               ) -> Tuple[List[Instance], torch.Tensor, Dict[str, int]]:
    """Shared preprocessed-tensor stack over ALL pooled crops from split_dirs."""
    per_split = {s: scan_split(d) for s, d in split_dirs.items()}
    all_insts = sorted((i for v in per_split.values() for i in v),
                       key=lambda i: i.instance_id)
    os.makedirs(POOL_DIR, exist_ok=True)
    pool = CachedCropDataset(all_insts, img_size=CFG.img_size,
                             augment=False, disk_cache=cache_path)
    id2row = {inst.instance_id: k for k, inst in enumerate(pool.instances)}
    return pool.instances, pool._tensors, id2row


def _gt_pool() -> Tuple[List[Instance], torch.Tensor, Dict[str, int]]:
    return _build_pool(GT_SPLIT_DIRS, GT_POOL_CACHE)


def _yolo_pool() -> Tuple[List[Instance], torch.Tensor, Dict[str, int]]:
    return _build_pool(YOLO_SPLIT_DIRS, YOLO_POOL_CACHE)


def _route_outputs(fold: str) -> str:
    vdir = os.path.join(_out_root(), fold)
    config.OUTPUT_DIR = vdir
    config.CKPT_DIR = os.path.join(vdir, "checkpoints")
    config.RUNS_META_DIR = os.path.join(vdir, "runs_meta")
    config.RESULTS_DIR = os.path.join(vdir, "results")
    config.FIGURES_DIR = os.path.join(vdir, "figures")
    config.DUMP_CSV = os.path.join(vdir, "dump.csv")
    config.ensure_dirs()
    return vdir


def build_patient_datasets(fold_assign: Dict[str, str]):
    """Patient-partitioned InstanceView datasets: train/val from the GT pool,
    test from the YOLO pool -- same fold_assign applied to both."""
    gt_insts, gt_shared, gt_id2row = _gt_pool()
    yolo_insts, yolo_shared, yolo_id2row = _yolo_pool()

    gt_subsets = {"train": [], "val": []}
    for inst in gt_insts:
        split = fold_assign[pkey(inst.image_id)]
        if split in gt_subsets:
            gt_subsets[split].append(inst)

    test_subset = [inst for inst in yolo_insts
                  if fold_assign[pkey(inst.image_id)] == "test"]

    subsets = {"train": gt_subsets["train"], "val": gt_subsets["val"],
              "test": test_subset}
    datasets = {
        "train": InstanceViewDataset(gt_subsets["train"], gt_shared, gt_id2row,
                                     augment=CFG.augment),
        "val": InstanceViewDataset(gt_subsets["val"], gt_shared, gt_id2row,
                                   augment=False),
        "test": InstanceViewDataset(test_subset, yolo_shared, yolo_id2row,
                                    augment=False),
    }
    return subsets, datasets


def worker(fold: str, seed: int) -> None:
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
    vdir = _route_outputs(fold)
    assign = load_folds()[fold]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    subsets, datasets = build_patient_datasets(assign)
    print(f"[{fold} seed {seed}] device={device} backbone={CFG.backbone} "
          f"use_cbam={CFG.use_cbam} condition={CFG.condition} | "
          f"sizes train={len(subsets['train'])}(GT) val={len(subsets['val'])}(GT) "
          f"test={len(subsets['test'])}(YOLO)", flush=True)
    rows = run_one(CFG.condition, seed, subsets, datasets, CFG, device)
    out = os.path.join(vdir, f"dump_seed{seed}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[{fold} seed {seed}] wrote {len(rows)} rows -> {out}", flush=True)


def merge(fold: str) -> None:
    vdir = _route_outputs(fold)
    parts = sorted(glob.glob(os.path.join(vdir, "dump_seed*.csv")))
    if not parts:
        raise SystemExit(f"no dump_seed*.csv in {vdir}")
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df.to_csv(config.DUMP_CSV, index=False)
    print(f"[merge {fold}] {len(parts)} parts, {len(df)} rows -> {config.DUMP_CSV}")


def evaluate(fold: str) -> None:
    vdir = _route_outputs(fold)
    if not os.path.exists(config.DUMP_CSV):
        raise SystemExit(f"missing merged dump: {config.DUMP_CSV} (run --merge first)")
    print(f"[eval {fold}] dump={config.DUMP_CSV}")
    eval_two_layer.run(config.DUMP_CSV, config.RESULTS_DIR, config.FIGURES_DIR)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fold")
    p.add_argument("--backbone", default="convnext_atto")
    p.add_argument("--weight-decay", type=float, default=config.DEFAULT.weight_decay)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--seed", type=int)
    g.add_argument("--merge", action="store_true")
    g.add_argument("--eval", action="store_true")
    g.add_argument("--prebuild-pool", action="store_true")
    args = p.parse_args()
    CFG = dataclasses.replace(config.DEFAULT, backbone=args.backbone,
                              weight_decay=args.weight_decay, use_cbam=False)
    if args.prebuild_pool:
        gt_insts, gt_tens, _ = _gt_pool()
        print(f"[prebuild-pool] GT: {len(gt_insts)} crops cached -> {GT_POOL_CACHE} "
              f"(shape {tuple(gt_tens.shape)})")
        yolo_insts, yolo_tens, _ = _yolo_pool()
        print(f"[prebuild-pool] YOLO: {len(yolo_insts)} crops cached -> "
              f"{YOLO_POOL_CACHE} (shape {tuple(yolo_tens.shape)})")
    elif args.merge:
        merge(args.fold)
    elif args.eval:
        evaluate(args.fold)
    else:
        worker(args.fold, args.seed)
