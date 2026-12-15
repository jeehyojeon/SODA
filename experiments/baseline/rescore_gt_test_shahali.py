"""Re-score the Shahali et al. 2024 ensemble on GT-crop test (no retraining).

Shahali2024 (four base CNNs + MLP meta-classifier) lives in the sperm-specific
baseline tree ``outputs_gt_train_yolo_test``.  Same idea as
``rescore_gt_test_killic.py`` / ``ablation/eval_tiny_gt_test.py``: the method was
GT-trained, so only the TEST crop source changes between the deployment protocol
(YOLO boxes) and the detector-free upper bound (GT boxes).  We reload the saved
checkpoints (4 bases + meta per seed) and re-infer -- no retrain.

Bespoke (not the ``common.train_generic`` monkeypatch used for killic) because
shahali2024's forward pass is a two-stage stack: run the four base CNNs to get
per-instance P(normal) features, then the meta-MLP on the concatenated 4-d
vector.  We reuse the method module's own builders / ``_infer_probs`` so the
inference path is identical to training-time scoring.

Convention (inherited): VAL rows are spliced in verbatim from the source dump so
tau selection is identical by construction and the GT-vs-Detect contrast is not
confounded by a moved operating point.  ``--check-val`` prints val score drift.

    python baseline/rescore_gt_test_shahali.py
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

METHOD = "shahali2024"
SRC_ROOT = os.path.join(_THIS_DIR, "outputs_gt_train_yolo_test")
DST_ROOT = os.path.join(_THIS_DIR, "outputs_gt_test_shahali2024")

# Must be set before ``config`` is imported.  BASELINE_TEST_SPLIT_DIR is
# deliberately UNSET -> config.SPLIT_DIRS["test"] stays GT (dataset-patient),
# which is the whole point of this run.
os.environ["BASELINE_OUTPUT_ROOT"] = DST_ROOT
os.environ.setdefault("BINEXP_CACHE_DIR",
                      os.path.join(_PARENT, "outputs_gt_test_cache"))
os.environ.pop("BASELINE_TEST_SPLIT_DIR", None)

import numpy as np
import pandas as pd
import torch

import common
import config
import eval_two_layer
from methods import shahali2024 as sh


def _rescore_seed(seed, datasets, cfg, device):
    """Reload the 4 bases + meta for ``seed`` and score val/test in dataset order."""
    ckpt_dir = os.path.join(SRC_ROOT, METHOD, "checkpoints")
    X = {s: [] for s in ("val", "test")}
    for name in sh.BASE_BACKBONES:
        model = sh._BaseCNN(name, pretrained=False).to(device)
        ck = os.path.join(ckpt_dir, f"{METHOD}_{name}_seed{seed}.pt")
        if not os.path.exists(ck):
            raise SystemExit(f"[rescore] missing checkpoint {ck}")
        model.load_state_dict(torch.load(ck, map_location=device))
        for split in ("val", "test"):
            X[split].append(sh._infer_probs(model, datasets, split, cfg, device))
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    X = {s: np.stack(v, axis=1) for s, v in X.items()}          # (N, 4)

    meta = sh._MetaMLP(len(sh.BASE_BACKBONES)).to(device)
    mck = os.path.join(ckpt_dir, f"{METHOD}_meta_seed{seed}.pt")
    if not os.path.exists(mck):
        raise SystemExit(f"[rescore] missing checkpoint {mck}")
    meta.load_state_dict(torch.load(mck, map_location=device))
    meta.eval()
    preds = {}
    with torch.no_grad():
        for split in ("val", "test"):
            xb = torch.tensor(X[split], dtype=torch.float32).to(device)
            preds[split] = {"score": torch.sigmoid(meta(xb)).cpu().numpy()}
    return common.make_rows(datasets, preds, METHOD, seed)


def _splice_val(rows, seed, check_val):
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
    cfg = dataclasses.replace(config.DEFAULT, pretrained=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, datasets = common.build_datasets(cfg)
    for seed in range(5):
        rows = _rescore_seed(seed, datasets, cfg, device)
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
    main()
