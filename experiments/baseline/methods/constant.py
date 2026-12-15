"""Lower-bound baseline: predict the training-set mean vote fraction for every
instance (image-independent).  Must be beaten to show the model uses the image.

Seed-independent, so the identical prediction is written for all 5 seeds to fit
the 5-seed table.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

import common
import config
from data import scan_split

KIND = "assemble"
CONDITION = "constant"


def assemble(cfg, device):
    insts = {s: scan_split(d) for s, d in config.SPLIT_DIRS.items()}
    qbar = float(np.mean([i.n for i in insts["train"]]) / config.K_VOTES)
    for seed in config.SEEDS:
        preds = {sp: {"score": qbar} for sp in ("val", "test")}
        rows = common.make_rows_insts(insts, preds, CONDITION, seed)
        out = os.path.join(config.OUTPUT_DIR, f"dump_seed{seed}.csv")
        pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[constant] train mean vote fraction = {qbar:.4f}; wrote 5 seed dumps")
