"""Assemble the GT-train/YOLO-test component-ablation table.

Same format as ``ablation_summary_atto.py`` (the original YOLO/YOLO version):
reads each variant's 5-seed headline aggregate from
``ablation/outputs_atto_gt_train_yolo_test/<variant>/results/headline_agg.csv``
and emits ``outputs_atto_gt_train_yolo_test/summary.csv`` (wide, mean ± std +
tau), ``summary_long.csv`` (mean/std/delta-vs-baseline), and ``summary.md``.
Same seven headline metrics as ``eval_two_layer.py`` (tau = argmax val-F2).
``baseline`` here is NOT one of the 5 trained variants -- it's the external
GT-train/YOLO-test headline row (``ablation/outputs_atto/train_gt_test_yolo``,
reused, not retrained), injected as the delta reference.
"""
from __future__ import annotations
# --- SODA release: put <repo>/soda (the core modules) on sys.path ---------
import os as _os, sys as _sys  # noqa: E402
_SODA = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../..", "soda"))
if _SODA not in _sys.path:
    _sys.path.insert(0, _SODA)
# ---------------------------------------------------------------------------

import argparse
import os
import sys
from typing import Dict, Optional, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_THIS_DIR)
for _p in (_PARENT, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pandas as pd

import run_ablation_atto_gt_train_yolo_test as R


def _baseline_results(backbone: str) -> str:
    """The reused (not retrained) reference row for this backbone.

    For the default atto backbone this is the SODA headline itself
    (``ablation/outputs_atto/train_gt_test_yolo``). For convnext_tiny, the
    headline recipe is lr=2e-5/weight_decay=1e-4/img_size=224 (promoted
    2026-07-17), NOT the
    weight_decay=0.0 row from the original 11-backbone sweep, so it's sourced
    from the HP-sweep tree instead. For any other backbone, the equivalent
    already-trained GT-train/YOLO-test row lives in the 11-backbone sweep
    (``ablation/outputs_backbones_gt_train_yolo_test/<backbone>``) -- same
    protocol, already computed, no retraining needed.
    """
    if backbone == "convnext_atto":
        return os.path.join(_THIS_DIR, "outputs_atto", "train_gt_test_yolo", "results")
    if backbone == "convnext_tiny":
        return os.path.join(_THIS_DIR, "outputs_convnext_tiny_hp_sweep", "stage1",
                            "lr2e-05_wd1e-04_img224", "results")
    return os.path.join(_THIS_DIR, "outputs_backbones_gt_train_yolo_test",
                        backbone, "results")

COLUMNS = [
    ("AUC_normality",    "AUC_normality",    True),
    ("Recall",           "Recall",           True),
    ("F2",               "F2",               True),
    ("NLL",              "NLL",              False),
    ("ECE_votes",        "ECE_on_votes",     False),
    ("AUC_disagreement", "AUC_disagreement", True),
    ("AUC_nonunanim",    "AUC_nonunanimous", True),
    ("Precision",        "Precision",        True),
]


def _read_headline(results_dir: str) -> Dict[str, Tuple[float, float]]:
    path = os.path.join(results_dir, "headline_agg.csv")
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)
    return {str(r["metric"]): (float(r["mean"]), float(r["std"]))
            for _, r in df.iterrows()}


def _fmt(ms: Optional[Tuple[float, float]]) -> str:
    if ms is None:
        return "n/a"
    return f"{ms[0]:.3f} ± {ms[1]:.3f}"


def main(backbone: str = "convnext_atto") -> None:
    R.BACKBONE = backbone
    ablation_root = R._ablation_root()
    variants = R._variants()
    baseline_results = _baseline_results(backbone)

    per_variant = {"train_gt_test_yolo": _read_headline(baseline_results)}
    per_variant.update({v: _read_headline(os.path.join(ablation_root, v, "results"))
                        for v in variants})
    base = per_variant.get("train_gt_test_yolo", {})

    wide_rows, long_rows = [], []
    for name, metrics in per_variant.items():
        wide = {"Comparison": name}
        for disp, key, _hib in COLUMNS:
            wide[disp] = _fmt(metrics.get(key))
        wide["tau"] = _fmt(metrics.get("tau"))
        wide_rows.append(wide)
        for disp, key, hib in COLUMNS:
            ms = metrics.get(key)
            if ms is None:
                continue
            b = base.get(key)
            long_rows.append({
                "variant": name, "metric": disp, "mean": ms[0], "std": ms[1],
                "delta_vs_baseline": (ms[0] - b[0]) if b else float("nan"),
                "higher_is_better": hib,
            })

    os.makedirs(ablation_root, exist_ok=True)
    cols = ["Comparison"] + [c[0] for c in COLUMNS] + ["tau"]
    pd.DataFrame(wide_rows)[cols].to_csv(
        os.path.join(ablation_root, "summary.csv"), index=False)
    pd.DataFrame(long_rows).to_csv(
        os.path.join(ablation_root, "summary_long.csv"), index=False)

    disp_keys = [c[0] for c in COLUMNS]
    if backbone == "convnext_atto":
        baseline_note = (
            "`ablation/outputs_atto/train_gt_test_yolo` (reused, not retrained) "
            "-- NOT the same as the (now-superseded) `ablation/outputs_atto/"
            "baseline` directory, which trained+tested on YOLO crops only."
        )
    elif backbone == "convnext_tiny":
        baseline_note = (
            "`ablation/outputs_convnext_tiny_hp_sweep/stage1/lr2e-05_wd1e-04_img224` "
            "(the promoted headline recipe -- lr=2e-5, weight_decay=1e-4, "
            "img_size=224, confirmed 2026-07-17 -- reused, not retrained)."
        )
    else:
        baseline_note = (
            f"`ablation/outputs_backbones_gt_train_yolo_test/{backbone}` (reused "
            "from the 11-backbone sweep, same GT-train/YOLO-test protocol, not "
            "retrained)."
        )
    md = [f"# Component ablation — {backbone} (no CBAM, Beta head), "
          "GT-train / YOLO-test",
          "",
          "Each variant = the MAIN recipe (train/val on GT crops, test on "
          "YOLO-detected + head-aligned crops -- the deployment-representative "
          f"protocol) with ONE component changed (backbone fixed to "
          f"{backbone}). 5-seed mean ± std; τ = argmax val-F2. "
          f"`train_gt_test_yolo` = the reference row, sourced from "
          f"{baseline_note}",
          "",
          "| Comparison | " + " | ".join(disp_keys) + " | τ |",
          "|" + "---|" * (len(disp_keys) + 2)]
    for row in wide_rows:
        md.append("| " + row["Comparison"] + " | "
                  + " | ".join(row[k] for k in disp_keys) + " | " + row["tau"] + " |")
    md += ["", "- lower is better: ECE_votes, NLL — higher is better: AUCs, R/P/F2"]
    with open(os.path.join(ablation_root, "summary.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")

    print("\n".join(md))
    print(f"\n[summary] wrote {os.path.join(ablation_root, 'summary.csv')}")


if __name__ == "__main__":
    _p = argparse.ArgumentParser()
    _p.add_argument("--backbone", default="convnext_atto")
    main(_p.parse_args().backbone)
