"""Dispatcher for one baseline method: train a seed / assemble / merge / eval.

Mirrors ``ablation/run_ablation_atto.py`` but dispatches to a per-method module in
``baseline/methods/<method>.py``.  A method module declares:

  * ``KIND``        : "train" (default) or "assemble" (reuse/constant -- no per-seed
                      training; writes all ``dump_seed*.csv`` in ``--prebuild``).
  * ``train_seed(cfg, seed, device) -> list[dict]``   [train kind]
  * ``assemble(cfg, device) -> None``                  [assemble kind; writes dumps]
  * ``prebuild(cfg, device) -> None``   (optional: pseudo-masks / teacher)
  * ``make_cfg(base) -> TrainConfig``   (optional: per-method recipe overrides)

Usage:
    python baseline/run_baseline.py --method mean_reg --seed 0
    python baseline/run_baseline.py --method mean_reg --merge
    python baseline/run_baseline.py --method mean_reg --eval
    python baseline/run_baseline.py --method soft_label --prebuild   # assemble reuse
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
import importlib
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
import common

# Optional: override ONLY the test split's crop source, leaving train/val on
# whatever config.SPLIT_DIRS already resolved to (GT by default). This is how
# the GT-train/YOLO-test protocol is run (mirrors the SODA headline fix in
# ablation/eval_gt_train_yolo_test.py) without touching every method module --
# both common.build_datasets and train.build_datasets read config.SPLIT_DIRS
# live at call time, so mutating it here before any method runs is enough.
_TEST_SPLIT_OVERRIDE = os.environ.get("BASELINE_TEST_SPLIT_DIR")
if _TEST_SPLIT_OVERRIDE:
    config.SPLIT_DIRS["test"] = _TEST_SPLIT_OVERRIDE

METHODS = [
    "constant", "mean_reg", "vgg16", "shmc_net", "killic2025", "varzaneh2026",
    "zhang2022", "liu2021", "ilhan2020mobilenet", "shahali2024",
    "evidential", "temperature", "soft_label",
    "crowd_layer", "confusion_matrix", "hyper_evidential",
    "deep_ensemble", "mc_dropout",
]


# Same-backbone-control override: AttoBase-family methods (mean_reg,
# temperature, evidential, mc_dropout, crowd_layer, confusion_matrix,
# hyper_evidential) read cfg.backbone/cfg.weight_decay directly. Paper-faithful
# methods with their own make_cfg (vgg16, ilhan2020mobilenet) still override
# backbone back to their own paper architecture regardless of these flags,
# since make_cfg is applied AFTER this base. Defaults preserve exact prior
# (atto, wd=0.0) behavior.
BACKBONE = "convnext_atto"
WEIGHT_DECAY = config.DEFAULT.weight_decay


def _load(method: str):
    return importlib.import_module(f"methods.{method}")


def _cfg(mod):
    base = dataclasses.replace(config.DEFAULT, backbone=BACKBONE,
                               weight_decay=WEIGHT_DECAY)
    return mod.make_cfg(base) if hasattr(mod, "make_cfg") else base


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def worker(method: str, seed: int) -> None:
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
    vdir = common.route_outputs(method)
    mod = _load(method)
    if getattr(mod, "KIND", "train") == "assemble":
        print(f"[{method} seed {seed}] assemble-kind: dumps written in --prebuild; "
              f"nothing to train.", flush=True)
        return
    cfg = _cfg(mod)
    rows = mod.train_seed(cfg, seed, _device())
    out = os.path.join(vdir, f"dump_seed{seed}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[{method} seed {seed}] wrote {len(rows)} rows -> {out}", flush=True)


def prebuild(method: str) -> None:
    vdir = common.route_outputs(method)
    mod = _load(method)
    cfg = _cfg(mod)
    if getattr(mod, "KIND", "train") == "assemble":
        mod.assemble(cfg, _device())
        print(f"[{method} prebuild] assembled dumps in {vdir}", flush=True)
    elif hasattr(mod, "prebuild"):
        mod.prebuild(cfg, _device())
        print(f"[{method} prebuild] done", flush=True)
    else:
        print(f"[{method} prebuild] nothing to prebuild", flush=True)


def merge(method: str) -> None:
    vdir = common.route_outputs(method)
    parts = sorted(glob.glob(os.path.join(vdir, "dump_seed*.csv")))
    if not parts:
        raise SystemExit(f"no dump_seed*.csv to merge in {vdir}")
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df.to_csv(config.DUMP_CSV, index=False)
    print(f"[merge {method}] {len(parts)} parts, {len(df)} rows -> {config.DUMP_CSV}")


def evaluate(method: str) -> None:
    common.route_outputs(method)
    if not os.path.exists(config.DUMP_CSV):
        raise SystemExit(f"missing merged dump: {config.DUMP_CSV} (run --merge first)")
    print(f"[eval {method}] dump={config.DUMP_CSV}")
    eval_two_layer.run(config.DUMP_CSV, config.RESULTS_DIR, config.FIGURES_DIR)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True, choices=METHODS)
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
    if args.merge:
        merge(args.method)
    elif args.eval:
        evaluate(args.method)
    elif args.prebuild:
        prebuild(args.method)
    else:
        worker(args.method, args.seed)
