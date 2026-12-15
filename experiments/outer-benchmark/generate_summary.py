#!/usr/bin/env python3
"""Build results/summary.md from evaluate_outer.py's per-dataset CSVs.

Mirrors the side-by-side table style of cross-dataset/cross_dataset_summary.md,
plus a row of the in-domain (own test-set) headline for context.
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

import pandas as pd

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_BINEXP = os.path.dirname(_THIS_DIR)
DEFAULT_RESULTS_DIR = os.path.join(_THIS_DIR, "results")
DATASETS = ("HuSHem", "SCIAN", "SMIDS")
DEFAULT_IN_DOMAIN_HEADLINE = os.path.join(_BINEXP, "ablation", "outputs_atto", "baseline",
                                          "results", "headline_agg.csv")
DEFAULT_MODEL_LABEL = "ConvNeXt-Atto, no CBAM, Beta head; see `ablation/outputs_atto/baseline`"

MAIN_COLS = ["auc", "ap", "recall", "recall_fpr02", "precision", "f1", "f2",
            "nll", "ece"]
COL_LABELS = {
    "auc": "AUC", "ap": "PR-AUC", "recall": "Recall",
    "recall_fpr02": "Recall@FPR<=0.2", "precision": "Precision", "f1": "F1",
    "f2": "F2", "nll": "NLL", "ece": "ECE",
}

# Column order/labels mirrored from baseline/baseline_summary.py's performance.md
# ("show" list there), so the two tables read side by side. F2 (not F1) matches
# eval_two_layer.py's headline (tau is selected to maximise F2).
HEADLINE_COLS = ["AUC_normality", "Recall", "F2", "NLL", "ECE_on_votes",
                 "AUC_disagreement", "Precision"]


def fmt(mean, std, digits=3):
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--in-domain-headline", default=DEFAULT_IN_DOMAIN_HEADLINE)
    ap.add_argument("--model-label", default=DEFAULT_MODEL_LABEL)
    args = ap.parse_args()
    RESULTS_DIR = args.results_dir
    IN_DOMAIN_HEADLINE = args.in_domain_headline

    lines = []
    lines.append("# Outer (Cross-Dataset) Benchmark -- Zero-Shot Transfer")
    lines.append("")
    lines.append(f"The MAIN SODA model ({args.model_label}, trained on "
                 "YOLO-detected + head-aligned crops) "
                 "applied AS-IS -- no fine-tuning, no threshold re-tuning -- to three "
                 "external datasets, simulating deployment at a different clinic.")
    lines.append("")
    lines.append("Each external dataset only carries one binary morphology label (not 5 "
                 "embryologist votes). `AUC_disagreement` requires contested-{2,3}-vote "
                 "counts that don't exist here, so it is `n/a` for the three external rows. "
                 "`ECE_on_votes` and `NLL` for those rows are binary-ECE / binary-cross-"
                 "entropy computed against the single binary GT label (\"Binomial-NLL-"
                 "from-p\"), not the true vote-based definitions -- marked with `*`. "
                 "`AUC_normality` is the external-data analogue of the in-domain metric of "
                 "the same name (ROC-AUC of the Beta-mean score vs. the binary label).")
    lines.append("")
    lines.append("| Dataset | " + " | ".join(HEADLINE_COLS) + " |")
    lines.append("|" + "---|" * (len(HEADLINE_COLS) + 1))

    per_dataset_agg = {}
    for name in DATASETS:
        agg_path = os.path.join(RESULTS_DIR, f"{name}_agg.csv")
        per_seed_path = os.path.join(RESULTS_DIR, f"{name}_per_seed.csv")
        if not os.path.exists(agg_path):
            continue
        agg = pd.read_csv(agg_path).set_index("metric")
        per_seed = pd.read_csv(per_seed_path)
        per_dataset_agg[name] = (agg, per_seed)
        row_cells = [
            fmt(agg.loc["auc", "mean"], agg.loc["auc", "std"]),
            fmt(agg.loc["recall", "mean"], agg.loc["recall", "std"]),
            fmt(agg.loc["f2", "mean"], agg.loc["f2", "std"]),
            fmt(agg.loc["nll", "mean"], agg.loc["nll", "std"]) + "*",
            fmt(agg.loc["ece", "mean"], agg.loc["ece", "std"]) + "*",
            "n/a",
            fmt(agg.loc["precision", "mean"], agg.loc["precision", "std"]),
        ]
        lines.append(f"| {name} (zero-shot) | " + " | ".join(row_cells) + " |")

    if os.path.exists(IN_DOMAIN_HEADLINE):
        hd = pd.read_csv(IN_DOMAIN_HEADLINE).set_index("metric")
        row_cells = [fmt(hd.loc[c, "mean"], hd.loc[c, "std"]) for c in HEADLINE_COLS]
        lines.append("| SODA (in-domain, own test set) | " + " | ".join(row_cells) + " |")

    lines.append("")
    lines.append("(`*` = binary-CE / binary-ECE analogue, not the true vote-based metric. "
                 "The in-domain row is the frozen headline model's own in-domain "
                 f"performance -- see `{args.in_domain_headline}` -- shown for scale, "
                 "not a zero-shot result. Full per-dataset breakdown, incl. PR-AUC, F1, "
                 "Recall@FPR<=0.2 and confusion counts, is in the per-seed tables below.)")

    lines.append("")
    lines.append("## Key finding: ranking transfers partially, the frozen operating point does not")
    lines.append("")
    lines.append("AUC (ranking quality) survives zero-shot transfer best on HuSHem, "
                 "somewhat on SMIDS, and weakest on SCIAN (see table above) -- SCIAN's "
                 "residual gap even after removing alignment (see README) is consistent "
                 "with its much lower native image resolution (heavily upsampled, blurry "
                 "crops) rather than a pipeline artifact. More strikingly, **Recall/F2 at "
                 "the frozen in-domain tau (~0.28-0.35) collapse to ~0 in most seeds** on "
                 "all three external sets, even where AUC is still reasonable -- "
                 "the external score distributions "
                 "(driven by very different normal/abnormal base rates and imaging "
                 "conditions than the in-domain ~5-8% positive rate) sit mostly BELOW the "
                 "frozen threshold, so the model rarely fires positive at all. This is "
                 "exactly the failure mode a real cross-hospital deployment without local "
                 "recalibration would hit: the model still separates classes somewhat "
                 "(AUC), but the decision threshold learned at one site does not carry over "
                 "to another site's score distribution. Recall@FPR<=0.2 (a threshold-free "
                 "operating-point summary) is included above precisely because it isn't "
                 "hostage to this miscalibration.")
    lines.append("")
    lines.append("---")
    lines.append("")

    for name in DATASETS:
        if name not in per_dataset_agg:
            continue
        agg, per_seed = per_dataset_agg[name]
        lines.append(f"## {name} -- Per-Seed Metrics")
        lines.append("")
        show_cols = ["seed", "tau"] + MAIN_COLS + ["tp", "fp", "tn", "fn"]
        lines.append(per_seed[show_cols].round(4).to_markdown(index=False))
        lines.append("")

    out_path = os.path.join(RESULTS_DIR, "summary.md")
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
