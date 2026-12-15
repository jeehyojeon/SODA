"""Re-score the Kilic et al. 2025 baseline on GT-crop test (no retraining).

Killic2025 (CBAM-ResNet50) lives in the *sperm-specific* baseline tree
``outputs_gt_train_yolo_test`` (it keeps its own paper backbone, so it is not
part of the ConvNeXt-Tiny ``rescore_gt_test.py`` suite).  This is the exact
same idea as that companion script and ``ablation/eval_tiny_gt_test.py``: the
method was already GT-trained, so only the TEST crop source changes between the
deployment protocol (YOLO-detected boxes) and the detector-free upper bound (GT
boxes).  We reload the five saved checkpoints and re-infer -- no retrain.

Convention (inherited): VAL rows are spliced in verbatim from the source tree's
dumps so tau selection is identical by construction and the GT-vs-Detect
contrast is not confounded by a moved operating point.  ``--check-val``
re-derives val and prints max drift as a checkpoint-reload sanity check.

    python baseline/rescore_gt_test_killic.py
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

METHOD = "killic2025"
SRC_ROOT = os.path.join(_THIS_DIR, "outputs_gt_train_yolo_test")
DST_ROOT = os.path.join(_THIS_DIR, "outputs_gt_test_killic2025")

# Must be set before ``config`` is imported.  BASELINE_TEST_SPLIT_DIR is
# deliberately UNSET: unset means config.SPLIT_DIRS["test"] stays at the GT
# default (dataset-patient/test/obb), which is the whole point of this run.
os.environ["BASELINE_OUTPUT_ROOT"] = DST_ROOT
os.environ.setdefault("BINEXP_CACHE_DIR",
                      os.path.join(_PARENT, "outputs_gt_test_cache"))
os.environ.pop("BASELINE_TEST_SPLIT_DIR", None)

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import common
import config
import eval_two_layer
from train import set_seed


def _rescore_generic(build_model, compute_loss, predict_fn, seed, datasets,
                     cfg, device, val_loss_fn=None, max_steps_per_epoch=None,
                     condition=None):
    """Drop-in replacement for ``common.train_generic`` that loads instead of trains."""
    ckpt = os.path.join(SRC_ROOT, METHOD, "checkpoints",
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


def _splice_val(rows, seed, check_val):
    """Replace recomputed val rows with the source tree's, keeping tau fixed."""
    df = pd.DataFrame(rows)
    src = pd.read_csv(os.path.join(SRC_ROOT, METHOD, f"dump_seed{seed}.csv"))
    src_val = src[src["split"] == "val"].copy()
    new_val = df[df["split"] == "val"]
    if check_val and len(src_val) == len(new_val):
        a = src_val.sort_values("instance_id")["score"].to_numpy(float)
        b = new_val.sort_values("instance_id")["score"].to_numpy(float)
        print(f"    [{METHOD} seed {seed}] val score max|drift| = "
              f"{np.max(np.abs(a - b)):.3e}", flush=True)
    test = df[df["split"] == "test"]
    return pd.concat([src_val[test.columns], test], ignore_index=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check-val", action="store_true", default=True)
    args = p.parse_args()

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
    print(f"[rescore] test split = {config.SPLIT_DIRS['test']}")
    print(f"[rescore] cache      = {config.CACHE_DIR}")
    print(f"[rescore] dst        = {DST_ROOT}")

    vdir = common.route_outputs(METHOD)
    mod = importlib.import_module(f"methods.{METHOD}")
    # killic ignores cfg.backbone (ResNet50 internal); pretrained=False since we
    # load the checkpoint anyway.  img_size stays 224 (matches the GT cache).
    base = dataclasses.replace(config.DEFAULT, pretrained=False)
    cfg = mod.make_cfg(base) if hasattr(mod, "make_cfg") else base
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for seed in range(5):
        rows = mod.train_seed(cfg, seed, device)
        out = _splice_val(rows, seed, args.check_val)
        out.to_csv(os.path.join(vdir, f"dump_seed{seed}.csv"), index=False)
        print(f"[{METHOD} seed {seed}] {len(out)} rows "
              f"({int((out.split == 'test').sum())} GT test)", flush=True)

    parts = sorted(glob.glob(os.path.join(vdir, "dump_seed*.csv")))
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df.to_csv(config.DUMP_CSV, index=False)
    print(f"[merge {METHOD}] {len(parts)} parts, {len(df)} rows", flush=True)
    eval_two_layer.run(config.DUMP_CSV, config.RESULTS_DIR, config.FIGURES_DIR)
    print("[rescore] done")


if __name__ == "__main__":
    common.train_generic = _rescore_generic
    main()
