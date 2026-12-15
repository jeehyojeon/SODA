"""Recall-workload trade-off for the current headline model.

Headline model (see ``[[convnext-tiny-candidate]]`` memory / repo README):
    backbone=convnext_tiny, lr=2e-5, weight_decay=1e-4, img_size=224
    (5-seed beta condition, GT-train/YOLO-test protocol).
Default ``--dump`` points at its 5-seed dump:
    ablation/outputs_convnext_tiny_hp_sweep/stage1/lr2e-05_wd1e-04_img224/dump.csv
This is the exact dump ``eval_two_layer.py`` was run against to produce the
reported headline numbers (F2=0.5060, Recall=0.6643, Precision=0.2630,
tau=0.2395 mean over 5 seeds) -- this script re-derives Recall/tau from the
same (score, y) pairs, so its operating-point row must match those numbers.

Workload = positive predicted ratio (PPR):
    PPR = (TP + FP) / (TP + FP + TN + FN) = mean(yhat)
i.e. the fraction of test instances the model flags as abnormal-suspect
(positive prediction) and would therefore require expert review under a
"model flags -> human reviews" screening protocol. Recall is measured over
the SAME test split at the SAME threshold, so as the threshold sweeps
0 -> 1, PPR falls monotonically while Recall (generally) falls too --
the trade-off curve traces coverage-vs-sensitivity for a reviewer who only
looks at flagged cases.

The figure additionally plots Efficiency = 1 - Workload (a linear flip of PPR,
"how much of the review workload is avoided") on the shared-axis panel and as
the trade-off curve's x-axis, matching the two-panel clinical-analysis figure
style (dual-axis threshold panel + trade-off curve, starred operating point
with dashed guide lines, shaded "optimal range"). Workload (PPR) itself
remains the metric of record in every CSV; Efficiency is a plotting-only
convenience column derived from it.

tau (decision threshold) is selected PER SEED on the VALIDATION split by
argmax F2 (``metrics.best_tau_f2``), frozen to test -- IDENTICAL selection
rule to ``eval_two_layer.py``'s operating-point layer. Adjusted Recall is
retired repo-wide and is NOT used here (see ``metrics.py`` module docstring).
Only ONE operating point is marked (the val-F2 tau, labelled "Example
operating threshold" -- the figure shows the whole trade-off curve, and the
star is one illustrative deployment choice on it, NOT a claim of optimality;
cf. the threshold-instability finding that demoted F2 from the baseline
headline) -- unlike the old clinical_analysis_v11 figure this is based on,
there is no separate "Recall-optimal"/"Efficiency-optimal" criterion defined
anywhere in this repo, and F2-optimal IS the chosen point here (tau is
selected BY argmax F2), so inventing extra marker points would be redundant
or arbitrary.

Outputs (workload/results/, workload/figures/):
    recall_workload_per_seed.csv   -- one row per (seed, threshold): recall,
                                       workload (PPR), efficiency (1-PPR)
    recall_workload_agg.csv        -- mean/std over 5 seeds per threshold
    operating_point_per_seed.csv   -- one row per seed: tau, recall, workload,
                                       efficiency
    operating_point_agg.csv        -- mean/std over 5 seeds
    recall_workload.png / .pdf     -- (a) Recall & Efficiency vs threshold
                                       (b) Recall vs Efficiency trade-off curve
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

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_THIS_DIR)
for _p in (_PARENT, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from config import MAJORITY_THRESHOLD
from metrics import best_tau_f2, recall as recall_fn

plt.rcParams.update({"font.size": 13, "figure.dpi": 110})

DEFAULT_DUMP = os.path.join(
    _PARENT, "ablation", "outputs_convnext_tiny_hp_sweep", "stage1",
    "lr2e-05_wd1e-04_img224", "dump.csv")
RESULTS_DIR = os.path.join(_THIS_DIR, "results")
FIGURES_DIR = os.path.join(_THIS_DIR, "figures")

THRESHOLDS = np.linspace(0.0, 1.0, 201)


def load_beta(dump_csv: str, bbox_mode: str = "gt") -> pd.DataFrame:
    df = pd.read_csv(dump_csv)
    conds = list(pd.unique(df["condition"]))
    condition = "beta" if "beta" in conds else conds[0]
    df = df[(df["bbox_mode"] == bbox_mode) & (df["condition"] == condition)].copy()
    df["y"] = (df["n"] >= MAJORITY_THRESHOLD).astype(int)
    return df


def workload(score: np.ndarray, tau: float) -> float:
    """PPR = (TP+FP)/(TP+FP+TN+FN) = fraction predicted positive."""
    return float(np.mean(score >= tau))


def curve_rows(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (seed, threshold): Recall, Workload(PPR), Efficiency(=1-PPR)
    on the TEST split. Efficiency is a linear reparametrisation of Workload
    (kept for the figure only, matching the requested clinical-analysis-style
    plot); Workload (PPR) remains the metric of record in the CSVs."""
    recs = []
    for s in sorted(int(x) for x in df["seed"].unique()):
        g = df[df["seed"] == s]
        test = g[g["split"] == "test"]
        y = test["y"].to_numpy()
        score = test["score"].to_numpy()
        for t in THRESHOLDS:
            yhat = (score >= t).astype(int)
            wl = workload(score, t)
            recs.append({"seed": s, "threshold": float(t),
                         "recall": recall_fn(y, yhat),
                         "workload": wl, "efficiency": 1.0 - wl})
    return pd.DataFrame(recs)


def operating_point_rows(df: pd.DataFrame) -> pd.DataFrame:
    """One row per seed: tau = argmax val-F2, frozen to test (same rule as
    ``eval_two_layer.py``)."""
    recs = []
    for s in sorted(int(x) for x in df["seed"].unique()):
        g = df[df["seed"] == s]
        val, test = g[g["split"] == "val"], g[g["split"] == "test"]
        tau, val_f2 = best_tau_f2(val["score"].to_numpy(), val["y"].to_numpy())
        y = test["y"].to_numpy()
        score = test["score"].to_numpy()
        yhat = (score >= tau).astype(int)
        wl = workload(score, tau)
        recs.append({"seed": s, "tau": float(tau), "val_F2": float(val_f2),
                     "recall": recall_fn(y, yhat), "workload": wl, "efficiency": 1.0 - wl})
    return pd.DataFrame(recs)


def _agg(df: pd.DataFrame, group: str, cols) -> pd.DataFrame:
    g = df.groupby(group)[cols].agg(["mean", "std"])
    g.columns = [f"{c}_{stat}" for c, stat in g.columns]
    return g.reset_index()


def fig_recall_workload(agg: pd.DataFrame, op_agg: dict, path: str) -> None:
    t = agg["threshold"].to_numpy()
    rec_m, rec_s = agg["recall_mean"].to_numpy(), agg["recall_std"].fillna(0).to_numpy()
    eff_m, eff_s = agg["efficiency_mean"].to_numpy(), agg["efficiency_std"].fillna(0).to_numpy()

    tau_m, tau_s = op_agg["tau_mean"], op_agg["tau_std"]
    rec_op, eff_op = op_agg["recall_mean"], op_agg["efficiency_mean"]

    COL_RECALL, COL_EFF, COL_RANGE, COL_STAR = "tab:blue", "tab:green", "0.6", "gold"
    fig, axes = plt.subplots(1, 2, figsize=(39, 18.0), gridspec_kw={"wspace": 0.42})

    # (a) Recall & Efficiency vs threshold, in the clinical_analysis_v11 style:
    # dual y-axis curves + shaded seed-variation band + a starred example
    # operating threshold with dashed guide lines onto both curves.
    ax1 = axes[0]
    ax1t = ax1.twinx()
    ax1.axvspan(tau_m - tau_s, tau_m + tau_s, color=COL_RANGE, alpha=0.2, zorder=0)
    l1, = ax1.plot(t, rec_m, color=COL_RECALL, lw=12.0, label="Recall")
    ax1.fill_between(t, rec_m - rec_s, rec_m + rec_s, color=COL_RECALL, alpha=0.15)
    l2, = ax1t.plot(t, eff_m, color=COL_EFF, lw=12.0, label="Efficiency")
    ax1t.fill_between(t, eff_m - eff_s, eff_m + eff_s, color=COL_EFF, alpha=0.15)

    ax1.vlines(tau_m, 0, max(rec_op, eff_op), color=COL_STAR, ls="--", lw=7.2, alpha=0.8, zorder=5)
    ax1.hlines(rec_op, 0, tau_m, color=COL_STAR, ls="--", lw=7.2, alpha=0.8, zorder=5)
    ax1t.hlines(eff_op, tau_m, 1.0, color=COL_STAR, ls="--", lw=7.2, alpha=0.8, zorder=5)
    ax1.scatter([tau_m], [rec_op], marker="*", s=2800, color=COL_STAR, edgecolors="black",
               linewidths=4.0, zorder=10)
    ax1t.scatter([tau_m], [eff_op], marker="*", s=2800, color=COL_STAR, edgecolors="black",
                linewidths=4.0, zorder=10)

    ax1.set_xlabel("Classification threshold", fontsize=60)
    ax1.set_ylabel("Recall", color=COL_RECALL, fontweight="bold", fontsize=60)
    ax1t.set_ylabel("Efficiency (Workload Reduction)", color=COL_EFF, fontweight="bold", fontsize=60)
    ax1.tick_params(axis="y", labelcolor=COL_RECALL, labelsize=48)
    ax1t.tick_params(axis="y", labelcolor=COL_EFF, labelsize=48)
    ax1.tick_params(axis="x", labelsize=48)
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1.05)
    ax1t.set_ylim(0, 1.05)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1t.grid(False)

    # (b) Recall vs Efficiency trade-off curve, same star + guide lines.
    ax2 = axes[1]
    order = np.argsort(eff_m)
    ax2.plot(eff_m[order], rec_m[order], color="black", lw=12.0)
    ax2.fill_between(eff_m[order], (rec_m - rec_s)[order], (rec_m + rec_s)[order],
                     color="black", alpha=0.12)
    ax2.hlines(rec_op, 0, eff_op, color=COL_STAR, ls="--", lw=7.2, alpha=0.8, zorder=5)
    ax2.vlines(eff_op, 0, rec_op, color=COL_STAR, ls="--", lw=7.2, alpha=0.8, zorder=5)
    ax2.scatter([eff_op], [rec_op], marker="*", s=3400, color=COL_STAR, edgecolors="black",
               linewidths=4.0, zorder=10)

    ax2.set_xlabel("Efficiency (Workload Reduction)", fontsize=60)
    ax2.set_ylabel("Recall (Sensitivity)", fontsize=60)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1.05)
    ax2.tick_params(axis="both", labelsize=48)
    ax2.grid(True, linestyle=":", alpha=0.5)

    legend_elements = [
        Line2D([0], [0], color=COL_RECALL, lw=16, label="Recall"),
        Line2D([0], [0], color=COL_EFF, lw=16, label="Efficiency"),
        Patch(facecolor=COL_RANGE, alpha=0.3, label="Threshold variation across seeds (tau +/- 1 SD)"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor=COL_STAR, markersize=80,
              markeredgecolor="black", label="Example operating threshold"),
    ]
    fig.legend(handles=legend_elements, loc="upper center", bbox_to_anchor=(0.5, 1.12),
              ncol=2, frameon=False, fontsize=66)

    fig.suptitle("Recall-workload trade-off -- convnext_tiny (lr=2e-5, wd=1e-4, img=224), "
                 "5-seed mean +/- std", fontsize=60, y=1.30)
    fig.savefig(path + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(path + ".pdf", bbox_inches="tight")
    plt.close(fig)


def run(dump_csv: str, out_results: str, out_figs: str) -> None:
    os.makedirs(out_results, exist_ok=True)
    os.makedirs(out_figs, exist_ok=True)
    df = load_beta(dump_csv)

    rc = curve_rows(df)
    rc.to_csv(os.path.join(out_results, "recall_workload_per_seed.csv"), index=False)
    agg = _agg(rc, "threshold", ["recall", "workload", "efficiency"])
    agg.to_csv(os.path.join(out_results, "recall_workload_agg.csv"), index=False)

    op = operating_point_rows(df)
    op.to_csv(os.path.join(out_results, "operating_point_per_seed.csv"), index=False)
    op_cols = ("tau", "val_F2", "recall", "workload", "efficiency")
    op_agg = {f"{c}_mean": float(op[c].mean()) for c in op_cols}
    op_agg.update({f"{c}_std": float(op[c].std(ddof=1)) for c in op_cols})
    pd.DataFrame([op_agg]).to_csv(os.path.join(out_results, "operating_point_agg.csv"), index=False)

    fig_recall_workload(agg, op_agg, os.path.join(out_figs, "recall_workload"))
    _report(op, op_agg)


def _report(op: pd.DataFrame, op_agg: dict) -> None:
    L = "=" * 74
    print(f"\n{L}\nRECALL-WORKLOAD -- convnext_tiny lr=2e-5 wd=1e-4 img=224 "
          f"(5-seed mean +/- std)\n{L}")
    print("  tau     = argmax F2 on VALIDATION split (per seed); frozen to test.")
    print("  Workload (PPR) = fraction of test instances predicted positive "
          "(flagged for review); Efficiency = 1 - Workload.\n")
    print(f"  tau        : {op_agg['tau_mean']:.4f} +/- {op_agg['tau_std']:.4f}")
    print(f"  Recall     : {op_agg['recall_mean']:.4f} +/- {op_agg['recall_std']:.4f}")
    print(f"  Workload   : {op_agg['workload_mean']:.4f} +/- {op_agg['workload_std']:.4f}")
    print(f"  Efficiency : {op_agg['efficiency_mean']:.4f} +/- {op_agg['efficiency_std']:.4f}")
    print(f"\n  Per-seed:")
    print(op.to_string(index=False))
    print(L)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dump", default=DEFAULT_DUMP)
    p.add_argument("--results", default=RESULTS_DIR)
    p.add_argument("--figs", default=FIGURES_DIR)
    args = p.parse_args()
    run(args.dump, args.results, args.figs)
