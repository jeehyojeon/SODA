"""ConvNeXt-Tiny hyperparameter sweep -- Stage 1: learning_rate x weight_decay.

Tiny beat Atto on every metric in the backbone sweep
(``outputs_backbones_gt_train_yolo_test/summary.md``: F2 0.4982 vs 0.4274) but has
always been trained at the SAME fixed (lr=2e-5, weight_decay=0.0, img_size=224) as
every other backbone -- none of those three have ever been tuned specifically for
Tiny. This is Stage 1 of a 2-stage coordinate search that tunes them, ahead of
promoting Tiny to the new headline model (promotion itself was a separate,
later step).

Stage 1 fixes img_size=224 (the Stage-1 default / ImageNet-pretrained convention)
and grids learning_rate x weight_decay (4x4 = 16 variants, 5 seeds each). Stage 2
(``run_ablation_tiny_hparams_stage2.py``) then fixes the Stage-1 winner and sweeps
img_size.

Winner selection = LOWEST 5-seed-mean VALIDATION Beta-Binomial NLL, i.e. the exact
same metric already used for per-run checkpoint/epoch selection
(``config.TrainConfig.selection_metric == "val_beta_binomial_nll"``, persisted per
seed as ``selection_metric_val_value`` in ``runs_meta/beta_seed{S}.json``) -- NOT
test-set F2/NLL. See ``summarize_tiny_hparams_stage1.py``.

Outputs live under ``ablation/outputs_convnext_tiny_hp_sweep/stage1/<variant>/``,
fully separate from every existing Atto and Tiny output tree (nothing there is
read or modified). The crop-tensor cache is shared across all 16 variants (they
all use img_size=224) at ``ablation/_shared_crop_cache/img224/`` -- build it ONCE
via ``--prebuild`` before launching any seeds, else the first variant's 5 parallel
seeds will race to build it.

    python ablation/run_ablation_tiny_hparams_stage1.py --prebuild
    python ablation/run_ablation_tiny_hparams_stage1.py --variant lr2e-05_wd0e+00_img224 --seed 0  # x5 //
    python ablation/run_ablation_tiny_hparams_stage1.py --variant lr2e-05_wd0e+00_img224 --merge
    python ablation/run_ablation_tiny_hparams_stage1.py --variant lr2e-05_wd0e+00_img224 --eval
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
from run_ablation_backbones_gt_train_yolo_test import MIXED_SPLIT_DIRS

ABLATION_ROOT = os.path.join(_THIS_DIR, "outputs_convnext_tiny_hp_sweep")
STAGE_ROOT = os.path.join(ABLATION_ROOT, "stage1")
SHARED_CACHE_ROOT = os.path.join(_THIS_DIR, "_shared_crop_cache")

_TINY = dict(backbone="convnext_tiny", use_cbam=False)

IMG_SIZE = 224
LEARNING_RATES = (1e-5, 2e-5, 5e-5, 1e-4)
WEIGHT_DECAYS = (0.0, 1e-4, 1e-3, 1e-2)


def _variant_name(lr: float, wd: float, img_size: int = IMG_SIZE) -> str:
    return f"lr{lr:.0e}_wd{wd:.0e}_img{img_size}"


VARIANTS = {
    _variant_name(lr, wd): dict(_TINY, lr=lr, weight_decay=wd, img_size=IMG_SIZE)
    for lr in LEARNING_RATES
    for wd in WEIGHT_DECAYS
}


def _variant_cfg(variant: str) -> config.TrainConfig:
    if variant not in VARIANTS:
        raise SystemExit(f"unknown variant: {variant} (choose from {list(VARIANTS)})")
    return dataclasses.replace(config.DEFAULT, **VARIANTS[variant])


def _shared_cache_dir(img_size: int) -> str:
    d = os.path.join(SHARED_CACHE_ROOT, f"img{img_size}")
    os.makedirs(d, exist_ok=True)
    return d


def _route_outputs(variant: str) -> str:
    vdir = os.path.join(STAGE_ROOT, variant)
    config.OUTPUT_DIR = vdir
    config.CKPT_DIR = os.path.join(vdir, "checkpoints")
    config.RUNS_META_DIR = os.path.join(vdir, "runs_meta")
    config.RESULTS_DIR = os.path.join(vdir, "results")
    config.FIGURES_DIR = os.path.join(vdir, "figures")
    config.DUMP_CSV = os.path.join(vdir, "dump.csv")
    config.ensure_dirs()
    return vdir


def prebuild() -> None:
    """Build the shared img224 crop cache ONCE before any variant's seeds run.

    lr/weight_decay never affect the cached tensors (only img_size does), so all
    16 Stage-1 variants share this single cache -- avoids both the 5-way parallel
    build race AND 16x redundant rebuilding of identical pixels.
    """
    vdir = _route_outputs(next(iter(VARIANTS)))  # any variant; img_size is shared
    cfg = _variant_cfg(next(iter(VARIANTS)))
    config.CACHE_DIR = _shared_cache_dir(cfg.img_size)
    build_datasets(cfg, split_dirs=MIXED_SPLIT_DIRS)
    print(f"[tiny-hp-s1 prebuild] shared cache ready at {config.CACHE_DIR}")


def worker(variant: str, seed: int) -> None:
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
    vdir = _route_outputs(variant)
    cfg = _variant_cfg(variant)
    config.CACHE_DIR = _shared_cache_dir(cfg.img_size)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[tiny-hp-s1/{variant} seed {seed}] device={device} backbone={cfg.backbone} "
          f"lr={cfg.lr} weight_decay={cfg.weight_decay} img_size={cfg.img_size} "
          f"train/val=GT test=YOLO", flush=True)
    instances, datasets = build_datasets(cfg, split_dirs=MIXED_SPLIT_DIRS)
    rows = run_one(cfg.condition, seed, instances, datasets, cfg, device)
    out = os.path.join(vdir, f"dump_seed{seed}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[tiny-hp-s1/{variant} seed {seed}] wrote {len(rows)} rows -> {out}", flush=True)


def merge(variant: str) -> None:
    vdir = _route_outputs(variant)
    parts = sorted(glob.glob(os.path.join(vdir, "dump_seed*.csv")))
    if not parts:
        raise SystemExit(f"no dump_seed*.csv to merge in {vdir}")
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df.to_csv(config.DUMP_CSV, index=False)
    print(f"[merge tiny-hp-s1/{variant}] {len(parts)} parts, {len(df)} rows -> {config.DUMP_CSV}")


def evaluate(variant: str) -> None:
    vdir = _route_outputs(variant)
    if not os.path.exists(config.DUMP_CSV):
        raise SystemExit(f"missing merged dump: {config.DUMP_CSV} (run --merge first)")
    print(f"[eval tiny-hp-s1/{variant}] dump={config.DUMP_CSV}")
    eval_two_layer.run(config.DUMP_CSV, config.RESULTS_DIR, config.FIGURES_DIR)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=list(VARIANTS))
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--seed", type=int)
    g.add_argument("--merge", action="store_true")
    g.add_argument("--eval", action="store_true")
    g.add_argument("--prebuild", action="store_true")
    args = p.parse_args()
    if args.prebuild:
        prebuild()
    elif args.merge:
        if not args.variant:
            raise SystemExit("--variant is required with --merge")
        merge(args.variant)
    elif args.eval:
        if not args.variant:
            raise SystemExit("--variant is required with --eval")
        evaluate(args.variant)
    else:
        if not args.variant:
            raise SystemExit("--variant is required with --seed")
        worker(args.variant, args.seed)
