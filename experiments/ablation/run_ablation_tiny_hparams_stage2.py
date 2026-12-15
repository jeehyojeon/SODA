"""ConvNeXt-Tiny hyperparameter sweep -- Stage 2: img_size, at a fixed (lr, wd).

By default fixes (lr, weight_decay) to the Stage-1 winner (lowest 5-seed-mean
validation Beta-Binomial NLL, see ``summarize_tiny_hparams_stage1.py`` /
``stage1/winner.json``) and sweeps img_size in {160, 192, 256, 288}.

The (lr, weight_decay) point can instead be overridden with the
``TINY_HP_LR``/``TINY_HP_WD`` env vars (set BOTH together) -- e.g. because the
val-NLL-argmin pick trades away too much test-set F2/Recall/Precision and a
human picks a different point off the Stage-1 table by eye. Each distinct
(lr, wd) pair gets its OWN output root (tagged by the pair, e.g.
``stage2_lr2e-05_wd1e-04/``), so overridden reruns never clobber the original
``stage2/`` (Stage-1-winner) results -- multiple (lr, wd) points can have their
own img_size sweep on disk side by side.

img_size=224 is NOT retrained: whichever (lr, wd) is in effect, its img_size=224
point already exists as one of Stage 1's 16 grid cells
(``stage1/lr..._wd..._img224/``) and is reused as-is -- see
``summarize_tiny_hparams_stage2.py``, which folds that row back in when producing
the final 3-way (lr, weight_decay, img_size) ranking.

img_size is a free preprocessing hyperparameter here, not an architectural
constraint: ConvNeXt-Tiny is a fully-convolutional backbone (global average pool
head), so no code changes are needed across sizes -- only the crop-tensor cache,
which is already keyed by ``{split}_{img_size}.pt`` (``config.py`` docstring).

Requires Stage 1 to be complete (``stage1/winner.json`` must exist -- run
``summarize_tiny_hparams_stage1.py`` first) even when overriding (lr, wd), since
the reused img224 point comes from Stage 1's grid.

    python ablation/run_ablation_tiny_hparams_stage2.py --prebuild --variant img192
    python ablation/run_ablation_tiny_hparams_stage2.py --variant img192 --seed 0  # x5 //
    python ablation/run_ablation_tiny_hparams_stage2.py --variant img192 --merge
    python ablation/run_ablation_tiny_hparams_stage2.py --variant img192 --eval

    # override (lr, wd) instead of using the Stage-1 val-NLL winner:
    TINY_HP_LR=2e-5 TINY_HP_WD=1e-4 python ablation/run_ablation_tiny_hparams_stage2.py --variant img192 --seed 0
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
STAGE1_ROOT = os.path.join(ABLATION_ROOT, "stage1")
SHARED_CACHE_ROOT = os.path.join(_THIS_DIR, "_shared_crop_cache")

_TINY = dict(backbone="convnext_tiny", use_cbam=False)

IMG_SIZES = (160, 192, 256, 288)

_WINNER_PATH = os.path.join(STAGE1_ROOT, "winner.json")
if not os.path.exists(_WINNER_PATH):
    raise SystemExit(
        f"Stage 1 winner not found at {_WINNER_PATH}. Run Stage 1 "
        "(run_ablation_tiny_hparams_stage1.sh) then "
        "summarize_tiny_hparams_stage1.py before starting Stage 2."
    )
with open(_WINNER_PATH) as _fh:
    _STAGE1_WINNER = json.load(_fh)

_LR_OVERRIDE = os.environ.get("TINY_HP_LR")
_WD_OVERRIDE = os.environ.get("TINY_HP_WD")
if _LR_OVERRIDE is not None and _WD_OVERRIDE is not None:
    BEST_LR = float(_LR_OVERRIDE)
    BEST_WD = float(_WD_OVERRIDE)
    LR_WD_SOURCE = "env override (TINY_HP_LR/TINY_HP_WD)"
    STAGE_ROOT = os.path.join(ABLATION_ROOT, f"stage2_lr{BEST_LR:.0e}_wd{BEST_WD:.0e}")
elif _LR_OVERRIDE is not None or _WD_OVERRIDE is not None:
    raise SystemExit("set BOTH TINY_HP_LR and TINY_HP_WD together, or neither")
else:
    BEST_LR = float(_STAGE1_WINNER["lr"])
    BEST_WD = float(_STAGE1_WINNER["weight_decay"])
    LR_WD_SOURCE = "stage1/winner.json (val-NLL argmin)"
    STAGE_ROOT = os.path.join(ABLATION_ROOT, "stage2")

# The reused img_size=224 point: whichever (lr, wd) is in effect, it's one of
# Stage 1's own 16 grid cells (that's the whole grid -- img_size=224 fixed).
STAGE1_IMG224_VARIANT = f"lr{BEST_LR:.0e}_wd{BEST_WD:.0e}_img224"

print(f"[tiny-hp-s2] (lr, weight_decay) = ({BEST_LR:.0e}, {BEST_WD:.0e}) "
      f"[source: {LR_WD_SOURCE}] -> output root {STAGE_ROOT}", file=sys.stderr, flush=True)


def _variant_name(img_size: int) -> str:
    return f"img{img_size}"


VARIANTS = {
    _variant_name(sz): dict(_TINY, lr=BEST_LR, weight_decay=BEST_WD, img_size=sz)
    for sz in IMG_SIZES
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


def prebuild(variant: str) -> None:
    """Build variant's img_size crop cache once before its 5 seeds run."""
    _route_outputs(variant)
    cfg = _variant_cfg(variant)
    config.CACHE_DIR = _shared_cache_dir(cfg.img_size)
    build_datasets(cfg, split_dirs=MIXED_SPLIT_DIRS)
    print(f"[tiny-hp-s2/{variant} prebuild] cache ready at {config.CACHE_DIR}")


def worker(variant: str, seed: int) -> None:
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
    vdir = _route_outputs(variant)
    cfg = _variant_cfg(variant)
    config.CACHE_DIR = _shared_cache_dir(cfg.img_size)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[tiny-hp-s2/{variant} seed {seed}] device={device} backbone={cfg.backbone} "
          f"lr={cfg.lr} weight_decay={cfg.weight_decay} img_size={cfg.img_size} "
          f"train/val=GT test=YOLO", flush=True)
    instances, datasets = build_datasets(cfg, split_dirs=MIXED_SPLIT_DIRS)
    rows = run_one(cfg.condition, seed, instances, datasets, cfg, device)
    out = os.path.join(vdir, f"dump_seed{seed}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[tiny-hp-s2/{variant} seed {seed}] wrote {len(rows)} rows -> {out}", flush=True)


def merge(variant: str) -> None:
    vdir = _route_outputs(variant)
    parts = sorted(glob.glob(os.path.join(vdir, "dump_seed*.csv")))
    if not parts:
        raise SystemExit(f"no dump_seed*.csv to merge in {vdir}")
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df.to_csv(config.DUMP_CSV, index=False)
    print(f"[merge tiny-hp-s2/{variant}] {len(parts)} parts, {len(df)} rows -> {config.DUMP_CSV}")


def evaluate(variant: str) -> None:
    vdir = _route_outputs(variant)
    if not os.path.exists(config.DUMP_CSV):
        raise SystemExit(f"missing merged dump: {config.DUMP_CSV} (run --merge first)")
    print(f"[eval tiny-hp-s2/{variant}] dump={config.DUMP_CSV}")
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
    if not args.variant:
        raise SystemExit("--variant is required")
    if args.prebuild:
        prebuild(args.variant)
    elif args.merge:
        merge(args.variant)
    elif args.eval:
        evaluate(args.variant)
    else:
        worker(args.variant, args.seed)
