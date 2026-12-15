"""Assemble the GT-train/YOLO-test backbone comparison table (no-CBAM base).

Same format as ``ablation_summary_backbones_yolo.py`` (the original YOLO/YOLO
version): reads each backbone's 5-seed headline aggregate from
``ablation/outputs_backbones_gt_train_yolo_test/<backbone>/results/headline_agg.csv``
and emits ``outputs_backbones_gt_train_yolo_test/summary.csv`` (wide, mean ±
std + tau), ``summary_long.csv`` (mean/std/delta-vs-reference), and
``summary.md``. Same seven headline metrics as ``eval_two_layer.py`` (tau =
argmax val-F2). Deltas are computed against the headline backbone
``convnext_atto`` -- the external GT-train/YOLO-test row
(``ablation/outputs_atto/train_gt_test_yolo``, reused, not retrained).
"""
from __future__ import annotations
# --- SODA release: put <repo>/soda (the core modules) on sys.path ---------
import os as _os, sys as _sys  # noqa: E402
_SODA = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../..", "soda"))
if _SODA not in _sys.path:
    _sys.path.insert(0, _SODA)
# ---------------------------------------------------------------------------

import os
import sys
from typing import Dict, Optional, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_THIS_DIR)
for _p in (_PARENT, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pandas as pd

from run_ablation_backbones_gt_train_yolo_test import ABLATION_ROOT, VARIANTS, REFERENCE

REFERENCE_RESULTS = os.path.join(_THIS_DIR, "outputs_atto", "train_gt_test_yolo", "results")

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


def main() -> None:
    per_variant = {REFERENCE: _read_headline(REFERENCE_RESULTS)}
    per_variant.update({v: _read_headline(os.path.join(ABLATION_ROOT, v, "results"))
                        for v in VARIANTS})
    ref = per_variant.get(REFERENCE, {})

    wide_rows, long_rows = [], []
    for name, metrics in per_variant.items():
        wide = {"Backbone": name}
        for disp, key, _hib in COLUMNS:
            wide[disp] = _fmt(metrics.get(key))
        wide["tau"] = _fmt(metrics.get("tau"))
        wide_rows.append(wide)
        for disp, key, hib in COLUMNS:
            ms = metrics.get(key)
            if ms is None:
                continue
            b = ref.get(key)
            long_rows.append({
                "backbone": name, "metric": disp, "mean": ms[0], "std": ms[1],
                "delta_vs_reference": (ms[0] - b[0]) if b else float("nan"),
                "higher_is_better": hib,
            })
    # sort rows by F2 descending (reference first) for a readable ranking
    def _f2(name):
        return per_variant[name].get("F2", (float("-inf"), 0.0))[0]
    ordered = [REFERENCE] + sorted([v for v in VARIANTS], key=_f2, reverse=True)
    wide_rows = sorted(wide_rows, key=lambda r: ordered.index(r["Backbone"]))

    os.makedirs(ABLATION_ROOT, exist_ok=True)
    cols = ["Backbone"] + [c[0] for c in COLUMNS] + ["tau"]
    pd.DataFrame(wide_rows)[cols].to_csv(
        os.path.join(ABLATION_ROOT, "summary.csv"), index=False)
    pd.DataFrame(long_rows).to_csv(
        os.path.join(ABLATION_ROOT, "summary_long.csv"), index=False)

    disp_keys = [c[0] for c in COLUMNS]
    md = ["# Backbone comparison — no-CBAM base, GT-train / YOLO-test",
          "",
          "Each row = the headline recipe (no CBAM, Beta head, train/val on "
          "GT crops, test on YOLO-detected + head-aligned crops) with ONLY "
          "the backbone changed. 5-seed mean ± std; τ = argmax val-F2. Rows "
          f"sorted by F2 descending. Deltas vs the headline backbone "
          f"`{REFERENCE}` (= `ablation/outputs_atto/train_gt_test_yolo`, "
          "reused, not retrained).",
          "",
          "| Backbone | " + " | ".join(disp_keys) + " | τ |",
          "|" + "---|" * (len(disp_keys) + 2)]
    for row in wide_rows:
        md.append("| " + row["Backbone"] + " | "
                  + " | ".join(row[k] for k in disp_keys) + " | " + row["tau"] + " |")
    md += ["", "- lower is better: ECE_votes, NLL — higher is better: AUCs, R/P/F2"]
    with open(os.path.join(ABLATION_ROOT, "summary.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")

    print("\n".join(md))
    print(f"\n[summary] wrote {os.path.join(ABLATION_ROOT, 'summary.csv')}")


if __name__ == "__main__":
    main()
