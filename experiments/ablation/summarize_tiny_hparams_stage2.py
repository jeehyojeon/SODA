"""Aggregate Stage-2 (ConvNeXt-Tiny, img_size @ a fixed lr/weight_decay).

Folds the Stage-1 grid cell for this (lr, weight_decay) at img_size=224 back in
(reused, NOT retrained -- see ``run_ablation_tiny_hparams_stage2.py``'s
docstring) alongside the 4 newly-trained img_size in {160,192,256,288}
variants, ranks all 5 by 5-seed-mean VALIDATION Beta-Binomial NLL (ascending,
lower=better -- same criterion as Stage 1 / per-run checkpoint selection, not
test-set F2), and writes the FINAL (lr*, weight_decay*, img_size*) winner for
this (lr, wd) point's img_size sweep.

(lr, weight_decay) is either the Stage-1 val-NLL winner or a
``TINY_HP_LR``/``TINY_HP_WD`` override -- see
``run_ablation_tiny_hparams_stage2.py``'s docstring. Writes into whichever
``STAGE_ROOT`` that script resolved (``stage2/`` or
``stage2_lr..._wd.../``): ``summary.csv``, ``summary.md``, ``winner.json``.
"""
from __future__ import annotations
# --- SODA release: put <repo>/soda (the core modules) on sys.path ---------
import os as _os, sys as _sys  # noqa: E402
_SODA = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../..", "soda"))
if _SODA not in _sys.path:
    _sys.path.insert(0, _SODA)
# ---------------------------------------------------------------------------

import json
import os
import sys
from typing import Dict, Optional, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_THIS_DIR)
for _p in (_PARENT, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd

from run_ablation_tiny_hparams_stage2 import (
    STAGE_ROOT, STAGE1_ROOT, VARIANTS, BEST_LR, BEST_WD, STAGE1_IMG224_VARIANT,
)
import config

SEEDS = config.SEEDS

REF_COLUMNS = [
    ("AUC_normality",    "AUC_normality",    True),
    ("Recall",           "Recall",           True),
    ("F2",               "F2",               True),
    ("test_NLL",         "NLL",              False),
    ("ECE_votes",        "ECE_on_votes",     False),
    ("AUC_disagreement", "AUC_disagreement", True),
    ("Precision",        "Precision",        True),
]


def _val_nll_mean_std(vdir: str) -> Tuple[float, float]:
    vals = []
    for s in SEEDS:
        meta_path = os.path.join(vdir, "runs_meta", f"beta_seed{s}.json")
        if not os.path.exists(meta_path):
            continue
        with open(meta_path) as fh:
            meta = json.load(fh)
        vals.append(float(meta["selection_metric_val_value"]))
    if not vals:
        return float("nan"), float("nan")
    return float(np.mean(vals)), float(np.std(vals))


def _read_headline(results_dir: str) -> Dict[str, Tuple[float, float]]:
    path = os.path.join(results_dir, "headline_agg.csv")
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)
    return {str(r["metric"]): (float(r["mean"]), float(r["std"]))
            for _, r in df.iterrows()}


def _fmt(ms) -> str:
    if ms is None or not isinstance(ms, tuple) or np.isnan(ms[0]):
        return "n/a"
    return f"{ms[0]:.3f} ± {ms[1]:.3f}"


def main() -> None:
    rows = []

    # Reused Stage-1 grid cell at this (lr, wd), img_size=224 (not retrained).
    s1_vdir = os.path.join(STAGE1_ROOT, STAGE1_IMG224_VARIANT)
    if not os.path.exists(s1_vdir):
        raise SystemExit(
            f"Stage-1 grid cell {STAGE1_IMG224_VARIANT} not found at {s1_vdir} "
            "-- this (lr, weight_decay) point wasn't part of the Stage-1 grid."
        )
    val_nll_mean, val_nll_std = _val_nll_mean_std(s1_vdir)
    ref = _read_headline(os.path.join(s1_vdir, "results"))
    rows.append({
        "variant": f"img224 (Stage-1 grid cell, reused)",
        "lr": BEST_LR, "weight_decay": BEST_WD, "img_size": 224,
        "val_NLL_mean": val_nll_mean, "val_NLL_std": val_nll_std,
        **{disp: ref.get(key) for disp, key, _hib in REF_COLUMNS},
    })

    # Newly-trained Stage-2 img_size variants.
    for variant, overrides in VARIANTS.items():
        vdir = os.path.join(STAGE_ROOT, variant)
        val_nll_mean, val_nll_std = _val_nll_mean_std(vdir)
        ref = _read_headline(os.path.join(vdir, "results"))
        rows.append({
            "variant": variant,
            "lr": overrides["lr"], "weight_decay": overrides["weight_decay"],
            "img_size": overrides["img_size"],
            "val_NLL_mean": val_nll_mean, "val_NLL_std": val_nll_std,
            **{disp: ref.get(key) for disp, key, _hib in REF_COLUMNS},
        })

    df = pd.DataFrame(rows).sort_values("val_NLL_mean", ascending=True, na_position="last")
    os.makedirs(STAGE_ROOT, exist_ok=True)

    csv_df = df.copy()
    for disp, _key, _hib in REF_COLUMNS:
        csv_df[disp] = df[disp].apply(lambda ms: ms[0] if isinstance(ms, tuple) else np.nan)
        csv_df[f"{disp}_std"] = df[disp].apply(lambda ms: ms[1] if isinstance(ms, tuple) else np.nan)
    csv_df.to_csv(os.path.join(STAGE_ROOT, "summary.csv"), index=False)

    disp_keys = [c[0] for c in REF_COLUMNS]
    md = ["# ConvNeXt-Tiny HP sweep -- Stage 2 (img_size, "
          f"lr={BEST_LR:.0e} weight_decay={BEST_WD:.0e} fixed)",
          "",
          "Ranked by 5-seed-mean **validation** Beta-Binomial NLL (ascending, "
          "lower=better) -- same criterion as Stage 1 / per-run checkpoint "
          "selection, NOT test-set F2. The img224 row is this (lr, wd) point's "
          "own Stage-1 grid cell, reused as-is (not retrained). Remaining "
          "columns are test-set reference metrics only.",
          "",
          "| variant | lr | weight_decay | img_size | val_NLL (mean±std) | "
          + " | ".join(disp_keys) + " |",
          "|" + "---|" * (5 + len(disp_keys))]
    for _, r in df.iterrows():
        md.append(
            "| " + r["variant"] + f" | {r['lr']:.0e} | {r['weight_decay']:.0e} | "
            f"{int(r['img_size'])} | "
            + _fmt((r["val_NLL_mean"], r["val_NLL_std"])) + " | "
            + " | ".join(_fmt(r[k]) for k in disp_keys) + " |"
        )
    md += ["", "- ranking metric: val_NLL (lower is better). Reference metrics: "
                "lower is better for ECE_votes/test_NLL; higher is better for AUCs, R/P/F2."]
    with open(os.path.join(STAGE_ROOT, "summary.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))

    best = df.iloc[0]
    winner = {
        "lr": float(best["lr"]),
        "weight_decay": float(best["weight_decay"]),
        "img_size": int(best["img_size"]),
        "val_NLL_mean": float(best["val_NLL_mean"]),
        "val_NLL_std": float(best["val_NLL_std"]),
        "variant": best["variant"],
    }
    winner_path = os.path.join(STAGE_ROOT, "winner.json")
    with open(winner_path, "w") as fh:
        json.dump(winner, fh, indent=2)
    print(f"\n[summarize-stage2] FINAL winner (lr*, weight_decay*, img_size*) -> "
          f"{winner_path}: {winner}")


if __name__ == "__main__":
    main()
