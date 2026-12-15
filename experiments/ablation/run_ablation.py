"""Component-ablation sweep on the best beta model.

Each VARIANT = the headline best-model recipe (DenseNet-121 + CBAM + Beta head,
ImageNet-pretrained, h/v-flip aug, GT crops, patient-wise split) with EXACTLY ONE
component removed / swapped / reformulated.  Everything else -- optimiser,
schedule, selection rule (min val training loss), evaluator (tau = argmax val-F2;
seven headline metrics), seeds -- is held identical, so the delta vs the baseline
is attributable to that single change.

This reuses ``train.run_one`` / ``train.build_datasets`` / ``eval_two_layer.run``
verbatim; the only trick is routing outputs to ``ablation/outputs/<variant>/`` by
reassigning the config PATH globals per process, while leaving ``CACHE_DIR``
pointing at the shared, already-built GT-crop cache in ``../outputs/crop_cache``
(no re-caching, img_size unchanged for every crop-identical variant).

Two variants need special handling:
  * ``split_instance`` -- replaces the patient-wise split with a per-seed random
    INSTANCE-wise split (same per-split sizes, patient boundaries ignored).  It
    pools all crops, builds one shared preprocessed-tensor stack, and serves each
    split as an index view.
  * ``label_binary_bce`` / ``label_soft_bce`` -- swap the Beta head + Beta-Binomial
    NLL for a sigmoid head + BCE (hard binary y / soft vote-fraction q=n/K).  The
    condition is carried on ``TrainConfig.condition`` and flows through unchanged.

Usage (see run_ablation.sh for orchestration):
    python ablation/run_ablation.py --variant resnet50 --seed 0   # x5 in parallel
    python ablation/run_ablation.py --variant resnet50 --merge
    python ablation/run_ablation.py --variant resnet50 --eval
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

# This script lives in binomial-exp/ablation/; the pipeline modules (config,
# train, eval_two_layer) live in the parent binomial-exp/.  Put both on path so
# imports work regardless of cwd.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_THIS_DIR)
for _p in (_PARENT, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

import config
import eval_two_layer
from data import CachedCropDataset, Instance, scan_split
from train import build_datasets, run_one

# GT-crop (no-YOLO) sweep outputs are archived under outputs_gt_legacy/ now that
# the YOLO-crop pipeline is the MAIN one (YOLO backbone sweep -> outputs_yolo_backbones/,
# YOLO component ablation -> outputs_atto/).  Re-running this GT sweep lands in the archive.
ABLATION_ROOT = os.path.join(_THIS_DIR, "outputs_gt_legacy")

# Each variant is a dict of TrainConfig overrides applied on top of config.DEFAULT.
# ``baseline`` (no overrides) reproduces the headline model = the DenseNet121 row
# of the backbone comparison.  ``split_instance`` also has no config override; its
# single changed factor (the split) is applied by the special build path in
# ``worker`` keyed on the variant name.
VARIANTS = {
    "baseline":         dict(),                       # main recipe (reference row)
    # data / split
    "split_instance":   dict(),                       # patient-wise -> instance-wise
    # augmentation
    "no_augment":       dict(augment=False),
    # label formulation (sigmoid head + BCE)
    "label_binary_bce": dict(condition="bce"),        # A: hard binary y=(n>=3)
    "label_soft_bce":   dict(condition="soft"),       # B: soft target q=n/K
    # architecture / init removals
    "no_pretrain":      dict(pretrained=False),
    "no_cbam":          dict(use_cbam=False),
    # backbone swaps (all ImageNet-pretrained, CBAM + Beta head unchanged)
    "resnet50":         dict(backbone="resnet50"),
    "efficientnet_b0":  dict(backbone="efficientnet_b0"),
    "convnext_tiny":    dict(backbone="convnext_tiny"),
    "densenet169":      dict(backbone="densenet169"),
    "mobilenet_v3_small": dict(backbone="mobilenet_v3_small"),
    "deit_small":       dict(backbone="deit_small"),
    "convnext_atto":    dict(backbone="convnext_atto"),
    # CBAM ablation on the ConvNeXt-Atto backbone: same recipe as
    # ``convnext_atto`` (Beta head, ImageNet-pretrained, GT crops, patient-wise
    # split) with ONLY the CBAM attention block removed from the head.  Paired
    # against ``convnext_atto`` (CBAM on) to isolate CBAM's effect on Atto.
    "convnext_atto_no_cbam": dict(backbone="convnext_atto", use_cbam=False),
    "convnext_femto":   dict(backbone="convnext_femto"),
    "convnext_pico":    dict(backbone="convnext_pico"),
    "convnext_nano":    dict(backbone="convnext_nano"),
    # crop source: YOLO-detected + tail-aligned crops instead of GT obb crops
    # (built by gen_yolo_crops.py -> dataset-patient-yolo).  Handled specially in
    # worker (own split_dirs + own cache); everything else is the main recipe.
    "yolo_crops":       dict(),
}

# YOLO-detected-crop mirror of the patient-wise dataset (ablation #4).
YOLO_SPLIT_DIRS = {
    s: os.path.join(config.REPO_ROOT, "dataset-patient-yolo", s, "obb")
    for s in ("train", "val", "test")
}


def _variant_cfg(variant: str) -> config.TrainConfig:
    if variant not in VARIANTS:
        raise SystemExit(f"unknown variant: {variant} (choose from {list(VARIANTS)})")
    return dataclasses.replace(config.DEFAULT, **VARIANTS[variant])


def _route_outputs(variant: str) -> str:
    """Point the config output globals at ablation/outputs/<variant>/.

    IMPORTANT: CACHE_DIR is deliberately left untouched so every GT-crop variant
    reads the same prebuilt crop cache (img_size is identical across variants).
    ``split_instance`` uses its OWN cache under the variant dir (see worker).
    """
    vdir = os.path.join(ABLATION_ROOT, variant)
    config.OUTPUT_DIR = vdir
    config.CKPT_DIR = os.path.join(vdir, "checkpoints")
    config.RUNS_META_DIR = os.path.join(vdir, "runs_meta")
    config.RESULTS_DIR = os.path.join(vdir, "results")
    config.FIGURES_DIR = os.path.join(vdir, "figures")
    config.DUMP_CSV = os.path.join(vdir, "dump.csv")
    # CACHE_DIR intentionally NOT reassigned (shared cache in ../outputs/crop_cache).
    config.ensure_dirs()
    return vdir


# --------------------------------------------------------------------------- #
# Instance-wise split (ablation #1) support
# --------------------------------------------------------------------------- #
class InstanceViewDataset(Dataset):
    """A view over a SHARED preprocessed-tensor stack for one instance sublist.

    Used only by ``split_instance``: all crops are pooled and re-partitioned per
    seed, so the heavy SquarePad+Resize+ToTensor+Normalize transform is computed
    ONCE for the whole pool and each split is just an index view.  Mirrors the
    ``CachedCropDataset`` item contract (x, y, n, idx) and the seeded h/v-flip
    augmentation that ``run_one`` drives via ``.flip_generator`` (train only).
    """

    def __init__(self, instances: List[Instance], shared_tensors: torch.Tensor,
                 id2row: Dict[str, int], augment: bool = False,
                 flip_generator=None) -> None:
        self.instances = instances
        self._shared = shared_tensors
        self._rows = [id2row[i.instance_id] for i in instances]
        self.augment = augment
        self.flip_generator = flip_generator

    def __len__(self) -> int:
        return len(self.instances)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        x = self._shared[self._rows[idx]].clone()
        if self.augment:
            g = self.flip_generator
            if torch.rand((), generator=g).item() < 0.5:
                x = torch.flip(x, dims=[2])  # horizontal
            if torch.rand((), generator=g).item() < 0.5:
                x = torch.flip(x, dims=[1])  # vertical
        inst = self.instances[idx]
        return {
            "x": x,
            "y": torch.tensor(float(inst.y), dtype=torch.float32),
            "n": torch.tensor(inst.n, dtype=torch.long),
            "idx": torch.tensor(idx, dtype=torch.long),
        }


def build_instance_datasets(cfg: config.TrainConfig, seed: int, vdir: str,
                            split_dirs: Dict[str, str] = None
                            ) -> Tuple[Dict[str, List[Instance]],
                                       Dict[str, InstanceViewDataset]]:
    """Per-seed random INSTANCE-wise split, same per-split sizes as patient-wise.

    Pools all crops from ``split_dirs`` (default = GT dataset-patient/{split}/obb;
    the YOLO-rebased study passes YOLO_SPLIT_DIRS so the instance split sits on the
    same YOLO crops as its baseline), builds one shared preprocessed-tensor stack
    (cached, reused across seeds), then draws a random partition into the SAME
    train/val/test sizes as the patient-wise split -- ignoring patient boundaries,
    which is precisely the ablated factor.
    """
    split_dirs = split_dirs or config.SPLIT_DIRS
    per_split = {s: scan_split(d) for s, d in split_dirs.items()}
    sizes = {s: len(v) for s, v in per_split.items()}
    all_insts = sorted((i for v in per_split.values() for i in v),
                       key=lambda i: i.instance_id)

    # Shared preprocessed tensor stack for the whole pool (built once).
    cache = os.path.join(vdir, "crop_cache", f"all_{cfg.img_size}.pt")
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    pool = CachedCropDataset(all_insts, img_size=cfg.img_size, augment=False,
                             disk_cache=cache)
    shared = pool._tensors
    id2row = {inst.instance_id: k for k, inst in enumerate(pool.instances)}

    # Per-seed random instance-wise partition into the patient-wise sizes.
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(all_insts))
    ordered = [all_insts[k] for k in order]
    n_tr, n_va = sizes["train"], sizes["val"]
    subsets = {
        "train": ordered[:n_tr],
        "val": ordered[n_tr:n_tr + n_va],
        "test": ordered[n_tr + n_va:],
    }
    datasets = {
        "train": InstanceViewDataset(subsets["train"], shared, id2row,
                                     augment=cfg.augment),
        "val": InstanceViewDataset(subsets["val"], shared, id2row, augment=False),
        "test": InstanceViewDataset(subsets["test"], shared, id2row, augment=False),
    }
    print(f"[split_instance seed {seed}] instance-wise sizes "
          f"train={len(subsets['train'])} val={len(subsets['val'])} "
          f"test={len(subsets['test'])} (pool={len(all_insts)})", flush=True)
    return subsets, datasets


# --------------------------------------------------------------------------- #
# Worker / merge / evaluate
# --------------------------------------------------------------------------- #
def worker(variant: str, seed: int) -> None:
    # Cap intra-op CPU threads so 5 parallel seeds don't oversubscribe the cores
    # (env OMP/MKL vars from run_ablation.sh handle BLAS; this covers torch too).
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
    vdir = _route_outputs(variant)
    cfg = _variant_cfg(variant)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[{variant} seed {seed}] device={device} cfg="
          f"condition={cfg.condition} backbone={cfg.backbone} "
          f"pretrained={cfg.pretrained} use_cbam={cfg.use_cbam} "
          f"augment={cfg.augment}", flush=True)
    if variant == "split_instance":
        instances, datasets = build_instance_datasets(cfg, seed, vdir)
    elif variant == "yolo_crops":
        # Same recipe, but the crops come from YOLO detections (own split_dirs)
        # and therefore need their OWN cache (different pixels than the GT crops).
        config.CACHE_DIR = os.path.join(vdir, "crop_cache")
        os.makedirs(config.CACHE_DIR, exist_ok=True)
        instances, datasets = build_datasets(cfg, split_dirs=YOLO_SPLIT_DIRS)
    else:
        instances, datasets = build_datasets(cfg)  # reads shared GT-crop cache
    rows = run_one(cfg.condition, seed, instances, datasets, cfg, device)
    out = os.path.join(vdir, f"dump_seed{seed}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[{variant} seed {seed}] wrote {len(rows)} rows -> {out}", flush=True)


def merge(variant: str) -> None:
    vdir = _route_outputs(variant)
    parts = sorted(glob.glob(os.path.join(vdir, "dump_seed*.csv")))
    if not parts:
        raise SystemExit(f"no dump_seed*.csv to merge in {vdir}")
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df.to_csv(config.DUMP_CSV, index=False)
    print(f"[merge {variant}] {len(parts)} parts, {len(df)} rows -> {config.DUMP_CSV}")


def evaluate(variant: str) -> None:
    vdir = _route_outputs(variant)
    if not os.path.exists(config.DUMP_CSV):
        raise SystemExit(f"missing merged dump: {config.DUMP_CSV} (run --merge first)")
    print(f"[eval {variant}] dump={config.DUMP_CSV}")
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
