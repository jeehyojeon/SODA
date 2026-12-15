"""Assemble the leave-one-patient-out (LOPO) table for the MAIN headline model
(YOLO crops).

Reads each fold's 5-seed headline aggregate
(``lopo/outputs/<fold>/results/headline_agg.csv``) and its per-seed rows, and
emits:

  * ``summary.csv``  -- wide, one row per held-out patient (+ an OVERALL row =
    mean +/- std pooled over all folds x seeds), cells = ``mean +/- std``, same
    seven headline metrics + tau as ``eval_two_layer.py``.
  * ``summary_long.csv`` -- tidy (fold, metric, mean, std).
  * ``performance.md``  -- a readable report.

Model for every cell: ConvNeXt-Atto + Beta head, NO CBAM, YOLO-detected +
head-aligned crops (dataset-patient-yolo, MAIN input).

Patient 14 has zero normal-vote (y=n>=3) instances in the whole dataset; when
held out as the test fold its test set is single-class by construction, so
AUC_normality / Recall / Precision / F2 are undefined (NaN -> "n/a") for that
row. This is expected, not a pipeline bug -- flagged explicitly below.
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

from config import MAJORITY_THRESHOLD
from metrics import best_tau_f2, f2_score, precision, recall

# Overridable so the GT-train/YOLO-test rerun (run_lopo_gt_train_yolo_test.py,
# writes to outputs_gt_train_yolo_test/, or outputs_<backbone>_gt_train_yolo_test/
# for a non-default --backbone) can reuse this summary unchanged.
OUT_ROOT = os.environ.get("LOPO_OUT_ROOT", os.path.join(_THIS_DIR, "outputs"))
# Human-readable label for the markdown title/body only (backbone-agnostic
# otherwise -- all numeric logic reads whatever OUT_ROOT points at).
BACKBONE_LABEL = os.environ.get("LOPO_BACKBONE_LABEL", "ConvNeXt-Atto")
FOLDS_JSON = os.path.join(_THIS_DIR, "lopo_folds.json")

# Metrics that are structurally undefined (not just numerically 0) on a
# single-class (degenerate) test fold: y has no positives, so Recall/Precision/F2
# fall back to metrics.py's 0.0 tp==0 convention instead of NaN. That 0.0 is
# NOT "the model scored zero" -- it's "the question was unanswerable" -- so it
# must not be averaged into OVERALL alongside the other 15 folds' real scores.
DEGENERATE_NA_KEYS = {"Recall", "Precision", "F2"}


def _pooled_classification(non_degenerate_folds: list) -> pd.DataFrame:
    """Instance-pooled Recall/Precision/F2, one value per seed.

    F2 (not F1) is reported here, matching eval_two_layer.py's headline: tau
    is selected to maximise F2, so F2 is the metric actually at its
    operating-point optimum.

    Per-fold Recall/Precision/F2 (fold-average-of-folds) is the wrong estimator
    for a skewed LOPO panel: fold sizes range 108..853 test instances and
    positive counts 3..177 (see lopo_folds.json), so weighting every fold
    equally over- or under-counts patients according to how much data they
    contributed. The unbiased estimate pools every non-degenerate fold's test
    predictions together (each fold's own val-F2-selected tau, applied to its
    own test rows) and computes one Recall/Precision/F2 per seed over the
    pooled set; the reported OVERALL is the 5-seed mean +/- std of THOSE five
    numbers -- not a mean over 75 fold x seed cells.
    """
    rows = []
    for s in range(5):
        pooled_y, pooled_yhat = [], []
        for fold in non_degenerate_folds:
            dump_path = os.path.join(OUT_ROOT, fold, f"dump_seed{s}.csv")
            if not os.path.exists(dump_path):
                continue
            df = pd.read_csv(dump_path)
            df = df[(df["bbox_mode"] == "gt") & (df["condition"] == "beta")].copy()
            df["y"] = (df["n"] >= MAJORITY_THRESHOLD).astype(int)
            val = df[df["split"] == "val"]
            test = df[df["split"] == "test"]
            tau, _ = best_tau_f2(val["score"].to_numpy(), val["y"].to_numpy())
            pooled_y.append(test["y"].to_numpy())
            pooled_yhat.append((test["score"].to_numpy() >= tau).astype(int))
        if not pooled_y:
            continue
        y = np.concatenate(pooled_y)
        yhat = np.concatenate(pooled_yhat)
        rows.append({"seed": s, "n_total": len(y), "n_pos": int(y.sum()),
                     "Recall": recall(y, yhat), "Precision": precision(y, yhat),
                     "F2": f2_score(y, yhat)})
    return pd.DataFrame(rows)

# (display, headline_agg metric key, higher_is_better)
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
HEAD_KEYS = [k for _, k, _ in COLUMNS]


def _fold_records():
    with open(FOLDS_JSON) as fh:
        return json.load(fh)["designs"]


def _read_agg(fold: str) -> Dict[str, Tuple[float, float]]:
    path = os.path.join(OUT_ROOT, fold, "results", "headline_agg.csv")
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)
    return {str(r["metric"]): (float(r["mean"]), float(r["std"]))
            for _, r in df.iterrows()}


def _read_per_seed(fold: str) -> Optional[pd.DataFrame]:
    path = os.path.join(OUT_ROOT, fold, "results", "headline_per_seed.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df.insert(0, "fold", fold)
    return df


def _fmt(ms: Optional[Tuple[float, float]]) -> str:
    if ms is None or (isinstance(ms, tuple) and ms[0] != ms[0]):
        return "n/a"
    return f"{ms[0]:.3f} ± {ms[1]:.3f}"


def main() -> None:
    records = _fold_records()
    folds = [r["name"] for r in records]
    degenerate = {r["name"] for r in records if r.get("degenerate_test")}
    non_degenerate = [d for d in folds if d not in degenerate]
    held_out = {r["name"]: r["held_out_patient"] for r in records}

    per_fold = {d: _read_agg(d) for d in folds}
    per_seed_all = [df for df in (_read_per_seed(d) for d in folds) if df is not None]
    pooled = pd.concat(per_seed_all, ignore_index=True) if per_seed_all else pd.DataFrame()

    wide_rows, long_rows = [], []
    for d in folds:
        m = per_fold[d]
        label = d + (" *" if d in degenerate else "")
        row = {"fold": label}
        for disp, key, _h in COLUMNS:
            if d in degenerate and disp in DEGENERATE_NA_KEYS:
                # Structurally undefined (0/0), not a real 0.0 -- see
                # DEGENERATE_NA_KEYS docstring. Excluded from OVERALL below.
                row[disp] = "n/a"
                continue
            row[disp] = _fmt(m.get(key))
            if key in m:
                long_rows.append({"fold": d, "metric": disp,
                                  "mean": m[key][0], "std": m[key][1]})
        row["tau"] = _fmt(m.get("tau"))
        wide_rows.append(row)

    n_runs = len(folds) * 5
    n_cls_runs = len(non_degenerate) * 5
    pooled_cls = _pooled_classification(non_degenerate)
    if not pooled.empty:
        overall = {"fold": f"OVERALL ({n_runs} runs; Recall/Precision/F2 "
                            f"pooled over {len(non_degenerate)} folds)"}
        pooled_non_degen = pooled[pooled["fold"].isin(non_degenerate)]
        for disp, key, _h in COLUMNS:
            if disp in DEGENERATE_NA_KEYS and not pooled_cls.empty:
                # Instance-pooled per seed (see _pooled_classification), not a
                # fold-average -- unbiased under this panel's skewed fold sizes.
                vals = pooled_cls[disp].to_numpy(dtype=float)
                overall[disp] = f"{vals.mean():.3f} ± {vals.std(ddof=1):.3f}"
                long_rows.append({"fold": "OVERALL", "metric": disp,
                                  "mean": float(vals.mean()),
                                  "std": float(vals.std(ddof=1))})
            elif key in pooled.columns:
                # AUCs: fold-average over the non-degenerate folds only --
                # patient14's AUC cells are genuine NaN (single-class test),
                # not a fabricated 0, so nanmean already drops them correctly;
                # restrict explicitly to non_degenerate for clarity.
                src = pooled_non_degen if disp in ("AUC_disagreement", "AUC_normality") else pooled
                vals = src[key].to_numpy(dtype=float)
                overall[disp] = (f"{np.nanmean(vals):.3f} ± {np.nanstd(vals, ddof=1):.3f}"
                                 if np.isfinite(vals).any() else "n/a")
                long_rows.append({"fold": "OVERALL", "metric": disp,
                                  "mean": float(np.nanmean(vals)),
                                  "std": float(np.nanstd(vals, ddof=1))})
            else:
                overall[disp] = "n/a"
        overall["tau"] = (f"{pooled['tau'].mean():.3f} ± "
                          f"{pooled['tau'].std(ddof=1):.3f}"
                          if "tau" in pooled.columns else "n/a")
        wide_rows.append(overall)

    cols = ["fold"] + [c[0] for c in COLUMNS] + ["tau"]
    wide_df = pd.DataFrame(wide_rows)[cols]
    os.makedirs(OUT_ROOT, exist_ok=True)
    wide_df.to_csv(os.path.join(OUT_ROOT, "summary.csv"), index=False)
    pd.DataFrame(long_rows).to_csv(os.path.join(OUT_ROOT, "summary_long.csv"), index=False)

    # markdown report
    _gt_train_yolo_test = "gt_train_yolo_test" in OUT_ROOT
    disp_keys = [c[0] for c in COLUMNS]
    title_source = ("GT-train / YOLO-test" if _gt_train_yolo_test else "YOLO crops")
    lines = [
        f"# Leave-one-patient-out (LOPO) — {BACKBONE_LABEL} (no CBAM, Beta head, {title_source})",
        "",
        "MAIN headline model trained on **16 leave-one-patient-out folds** "
        "(each of the 16 merged patients held out as the sole test patient in "
        "turn; train/val = a fresh balanced re-split of the other 15; see "
        "`lopo_folds.json`), **seeds 0–4** each. Same seven headline metrics as "
        "the main pipeline / ablation (`eval_two_layer.py`; τ = argmax val-F2). "
        "Each cell = 5-seed mean ± std. **OVERALL**: NLL / ECE_votes = mean ± "
        f"std over all {n_runs} fold×seed runs (16 folds, incl. patient14 -- "
        "valid there); AUC_disagreement / AUC_normality = mean ± std over "
        f"{n_cls_runs} fold×seed runs (**15 folds, patient14 excluded** -- "
        "single-class test fold, AUC structurally undefined); Recall / "
        "Precision / F2 = 5-seed mean ± std of instance-pooled scores (all "
        f"{len(non_degenerate)} non-degenerate folds' test predictions "
        "concatenated per seed, one Recall/Precision/F2 computed per seed, "
        "then averaged over seeds -- NOT a mean over per-fold values, which "
        "would over/under-weight patients by nothing but which fold they "
        "landed in; patient14 excluded, same reason as the AUCs).",
        "",
        "| fold | " + " | ".join(disp_keys) + " | τ |",
        "|" + "---|" * (len(disp_keys) + 2),
    ]
    for row in wide_rows:
        lines.append("| " + row["fold"] + " | "
                     + " | ".join(row[k] for k in disp_keys)
                     + " | " + row["tau"] + " |")
    lines += [
        "",
        "- lower is better: ECE_votes, NLL — higher is better: AUCs, Recall/Precision/F2",
        (f"- Model: {BACKBONE_LABEL} backbone, Beta-Binomial head, **no CBAM**, "
         "ImageNet-pretrained, **train/val on GT crops (`dataset-patient`), "
         "test on YOLO-detected + head-aligned crops (`dataset-patient-yolo`)** "
         "-- deployment-representative protocol, h/v-flip aug; checkpoint by "
         "min val Beta-Binomial NLL; τ frozen from val-F2."
         if _gt_train_yolo_test else
         f"- Model: {BACKBONE_LABEL} backbone, Beta-Binomial head, **no CBAM**, "
         "ImageNet-pretrained, **YOLO-detected + head-aligned crops** "
         "(`dataset-patient-yolo`, MAIN input), h/v-flip aug; checkpoint by min "
         "val Beta-Binomial NLL; τ frozen from val-F2."),
        "- `fold = patient{P}` means patient P is the sole held-out TEST "
        "patient; train/val are a balanced re-split of the remaining 15 "
        "patients (`lopo/generate_lopo_folds.py`).",
    ]
    if degenerate:
        sizes = {r["name"]: r["sizes"]["test"] for r in records}
        pos = {r["name"]: r["test_pos_count"] for r in records}
        detail = ", ".join(f"patient {held_out[d]} ({pos[d]}/{sizes[d]} "
                           f"normal-vote instances)" for d in sorted(degenerate))
        lines.append(
            f"- `*` = **degenerate single-class test fold**: {detail} — "
            "AUC_disagreement / AUC_normality / Recall / Precision / F2 are "
            "structurally undefined (n/a) for that fold and excluded from "
            "OVERALL for those five metrics; expected, not a bug. Only "
            "ECE_votes / NLL are valid for this fold and remain in the "
            "16-fold OVERALL for those two metrics. Use **15-fold LOPO** "
            "(patient14 excluded) as the reference for classification/AUC "
            "conclusions drawn from this table.")
    with open(os.path.join(OUT_ROOT, "performance.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    print(f"\n[summary] wrote {os.path.join(OUT_ROOT, 'summary.csv')}")
    print(f"[summary] wrote {os.path.join(OUT_ROOT, 'summary_long.csv')}")
    print(f"[summary] wrote {os.path.join(OUT_ROOT, 'performance.md')}")


if __name__ == "__main__":
    main()
