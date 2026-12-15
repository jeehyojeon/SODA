"""Soft-label baseline (Peterson et al., ICCV 2019): train on the soft vote-
fraction target q = n/K.  This is exactly the existing ``label_soft_bce`` ablation
(ConvNeXt-Atto, sigmoid head, SoftBCELoss), so we REUSE its 5-seed dumps rather
than retrain.  Method reference dataset: github.com/jcpeterson/cifar-10h.
"""
from __future__ import annotations

import glob
import os
import shutil

import config

KIND = "assemble"
CONDITION = "soft"          # dumps carry condition="soft"; eval selects it

_DEFAULT_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                            "ablation", "outputs_atto", "label_soft_bce")   # <repo>/experiments/ablation/...
# Overridable so a promoted-backbone run can point at that backbone's own
# rebuilt label_soft_bce axis instead of the atto one (e.g.
# ablation/outputs_convnext_tiny_gt_train_yolo_test/label_soft_bce).
_SRC = os.environ.get("BASELINE_SOFT_LABEL_SRC", _DEFAULT_SRC)


def assemble(cfg, device):
    src = _SRC if os.path.isdir(_SRC) else os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "ablation", "outputs_atto", "label_soft_bce")
    parts = sorted(glob.glob(os.path.join(src, "dump_seed*.csv")))
    if not parts:
        raise SystemExit(f"[soft_label] no source dumps in {src} "
                         f"(run the label_soft_bce ablation first)")
    for p in parts:
        shutil.copy(p, os.path.join(config.OUTPUT_DIR, os.path.basename(p)))
    print(f"[soft_label] reused {len(parts)} dumps from {src}")
