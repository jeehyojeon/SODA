"""Re-score the ConvNeXt-Tiny baseline suite on GT-crop test (no retraining).

Companion to ``ablation/eval_tiny_gt_test.py``, which did exactly this for the
SODA headline.  Every method in the tiny tree was already trained on GT
crops -- only the TEST crop source differs between the deployment protocol
(YOLO-detected boxes) and the detector-free upper bound (GT boxes).  So the GT
row is a pure re-inference pass over the saved checkpoints, not a retrain.

Convention, inherited from ``eval_tiny_gt_test.py``: the VAL rows are reused
verbatim from the source tree's dumps.  Val is GT under both protocols, so
recomputing it would be a no-op for every deterministic method -- but reusing
it makes tau selection identical by construction, so the GT-vs-Detect contrast
cannot be confounded by a moved operating point (this matters for mc_dropout,
whose predict pass is stochastic).  ``--check-val`` re-derives val anyway and
reports the max drift, as a sanity check that the checkpoint-reload path
reproduces the original model.

    python baseline/rescore_gt_test.py                  # all methods
    python baseline/rescore_gt_test.py --methods mean_reg crowd_layer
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

SRC_ROOT = os.path.join(_THIS_DIR, "outputs_gt_train_yolo_test_convnext_tiny")
DST_ROOT = os.path.join(_THIS_DIR, "outputs_gt_test_convnext_tiny")

# Must be set before ``config`` is imported.  Note BASELINE_TEST_SPLIT_DIR is
# deliberately NOT set: unset means config.SPLIT_DIRS["test"] stays at the GT
# default (dataset-patient/test/obb), which is the whole point of this run.
os.environ["BASELINE_OUTPUT_ROOT"] = DST_ROOT
os.environ.setdefault("BINEXP_CACHE_DIR",
                      os.path.join(_PARENT, "outputs_gt_test_cache"))
os.environ.pop("BASELINE_TEST_SPLIT_DIR", None)
# Assemble-kind sources, re-pointed at their GT-test counterparts.
os.environ["BASELINE_ENSEMBLE_SRC"] = os.path.join(
    _PARENT, "ablation", "outputs_convnext_tiny_gt_test")
os.environ["BASELINE_SOFT_LABEL_SRC"] = os.path.join(
    _PARENT, "ablation", "outputs_convnext_tiny_gt_test_label_soft_bce")

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import common
import config
import eval_two_layer
from train import set_seed

BACKBONE = "convnext_tiny"
WEIGHT_DECAY = 1e-4
TRAIN_KIND = ["mean_reg", "temperature", "evidential", "mc_dropout",
              "crowd_layer", "confusion_matrix"]
ASSEMBLE_KIND = ["constant", "soft_label", "deep_ensemble"]

_ckpt_src = {"method": None}          # set by the driver before each method


def _rescore_generic(build_model, compute_loss, predict_fn, seed, datasets,
                     cfg, device, val_loss_fn=None, max_steps_per_epoch=None,
                     condition=None):
    """Drop-in replacement for ``common.train_generic`` that loads instead of trains.

    Same signature, same return shape; ``compute_loss``/``val_loss_fn`` are
    accepted and ignored.  Seeding mirrors the original up to the point of
    model construction so that anything stochastic downstream (mc_dropout's
    predict pass) is at least reproducible run-to-run.
    """
    ckpt = os.path.join(SRC_ROOT, _ckpt_src["method"], "checkpoints",
                        f"{condition}_seed{seed}.pt")
    if not os.path.exists(ckpt):
        raise SystemExit(f"[rescore] missing checkpoint {ckpt}")
    set_seed(seed)
    model = build_model().to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    preds = {}
    for split in ("val", "test"):
        loader = DataLoader(datasets[split], batch_size=cfg.batch_size,
                            shuffle=False, num_workers=cfg.num_workers)
        set_seed(seed)
        preds[split] = predict_fn(model, loader, device)
    return model, preds, {"rescored_from": ckpt}


def _splice_val(rows, method, seed, check_val):
    """Replace recomputed val rows with the source tree's, keeping tau fixed."""
    df = pd.DataFrame(rows)
    src = pd.read_csv(os.path.join(SRC_ROOT, method, f"dump_seed{seed}.csv"))
    src_val = src[src["split"] == "val"].copy()
    new_val = df[df["split"] == "val"]
    if check_val and len(src_val) == len(new_val):
        a = src_val.sort_values("instance_id")["score"].to_numpy(float)
        b = new_val.sort_values("instance_id")["score"].to_numpy(float)
        print(f"    [{method} seed {seed}] val score max|drift| = "
              f"{np.max(np.abs(a - b)):.3e}", flush=True)
    test = df[df["split"] == "test"]
    return pd.concat([src_val[test.columns], test], ignore_index=True)


def run_train_method(method, check_val):
    vdir = common.route_outputs(method)
    _ckpt_src["method"] = method
    mod = importlib.import_module(f"methods.{method}")
    base = dataclasses.replace(config.DEFAULT, backbone=BACKBONE,
                               weight_decay=WEIGHT_DECAY, pretrained=False)
    cfg = mod.make_cfg(base) if hasattr(mod, "make_cfg") else base
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for seed in range(5):
        rows = mod.train_seed(cfg, seed, device)
        out = _splice_val(rows, method, seed, check_val)
        out.to_csv(os.path.join(vdir, f"dump_seed{seed}.csv"), index=False)
        print(f"[{method} seed {seed}] {len(out)} rows "
              f"({int((out.split == 'test').sum())} GT test)", flush=True)


def run_assemble_method(method):
    vdir = common.route_outputs(method)
    mod = importlib.import_module(f"methods.{method}")
    base = dataclasses.replace(config.DEFAULT, backbone=BACKBONE,
                               weight_decay=WEIGHT_DECAY, pretrained=False)
    cfg = mod.make_cfg(base) if hasattr(mod, "make_cfg") else base
    mod.assemble(cfg, "cuda" if torch.cuda.is_available() else "cpu")


def merge_and_eval(method):
    vdir = common.route_outputs(method)
    parts = sorted(glob.glob(os.path.join(vdir, "dump_seed*.csv")))
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df.to_csv(config.DUMP_CSV, index=False)
    print(f"[merge {method}] {len(parts)} parts, {len(df)} rows", flush=True)
    eval_two_layer.run(config.DUMP_CSV, config.RESULTS_DIR, config.FIGURES_DIR)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="*", default=TRAIN_KIND + ASSEMBLE_KIND)
    p.add_argument("--check-val", action="store_true", default=True)
    args = p.parse_args()

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
    print(f"[rescore] test split = {config.SPLIT_DIRS['test']}")
    print(f"[rescore] cache      = {config.CACHE_DIR}")
    print(f"[rescore] dst        = {DST_ROOT}")
    for m in args.methods:
        print(f"{'=' * 66}\n[rescore] {m}", flush=True)
        if m in ASSEMBLE_KIND:
            run_assemble_method(m)
        else:
            run_train_method(m, args.check_val)
        merge_and_eval(m)
    print("[rescore] done")


if __name__ == "__main__":
    common.train_generic = _rescore_generic
    main()
