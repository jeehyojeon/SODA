"""Appendix calibration evidence: ECE-on-votes table + reliability diagram.

The paper reports NLL and calls calibration a selling point but shows neither a
reliability diagram nor an ECE table.  Both quantities already exist per run; this script collects
them into paper-ready artifacts and adds the multi-method reliability figure
that was missing (only single-method per-run plots existed).

What is plotted
---------------
ECE-on-votes calibrates the predicted normal-vote rate p_hat against the
observed rate n/5, in 10 equal-width bins -- identical binning to
`metrics.expected_calibration_error`, so the curve and the reported ECE are the
same computation.  Instances are pooled over the 5 seeds.

The companion panel is the bin population.  It is not decoration: 75.5% of the
640 test instances are unanimous-abnormal, so almost all the mass sits in the
first bin and a curve drawn without it invites over-reading the sparse
right-hand bins.  (75.5% is the TEST split; the figure is built from the dumps.
The corresponding whole-dataset share is 73.6% -- do not mix the two.)

Figure design follows the dataviz skill: four series (the maximum that clears
the all-pairs CVD and normal-vision gates for this palette), fixed hue order,
2px lines, 8px markers, recessive grid, legend plus in-legend ECE values, and
text in neutral ink rather than series colour.  The palette was checked with the
skill's six checks rather than by eye -- `#1baf7a` lands at 2.74:1 against the
surface, a contrast WARN, which is why every series is named in the legend
instead of relying on colour alone.
"""
from __future__ import annotations
# --- SODA release: put <repo>/soda (the core modules) on sys.path ---------
import os as _os, sys as _sys  # noqa: E402
_SODA = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "soda"))
if _SODA not in _sys.path:
    _sys.path.insert(0, _SODA)
# ---------------------------------------------------------------------------

import os
import sys

BE = os.path.dirname(os.path.abspath(__file__))
if BE not in sys.path:
    sys.path.insert(0, BE)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import K_VOTES
from metrics import expected_calibration_error

HP = f"{BE}/ablation/outputs_convnext_tiny_hp_sweep/stage1/lr2e-05_wd1e-04_img224"
DET = f"{BE}/baseline/outputs_gt_train_yolo_test_convnext_tiny"
ABL = f"{BE}/ablation/outputs_convnext_tiny_gt_train_yolo_test"

# fixed hue order, validated all-pairs (light mode) -- do not cycle or reorder
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"]
INK, INK_SOFT, GRID = "#0b0b0b", "#52514e", "#c9c8c3"

PLOTTED = [
    ("SODA (ours)", HP),
    ("Soft-label BCE", f"{ABL}/label_soft_bce"),
    ("Hard-binary BCE (vote-blind)", f"{ABL}/label_binary_bce"),
    ("Confusion matrix", f"{DET}/confusion_matrix"),
]
# the ECE table covers every method in the comparison, not just the plotted four
TABULATED = PLOTTED + [
    ("Crowd layer", f"{DET}/crowd_layer"),
    ("Evidential", f"{DET}/evidential"),
    ("Temperature scaling", f"{DET}/temperature"),
    ("MC-dropout", f"{DET}/mc_dropout"),
    ("Deep ensemble", f"{DET}/deep_ensemble"),
]


def pooled(run_dir: str) -> tuple[np.ndarray, np.ndarray]:
    """(p_hat, n) over the test split, pooled across seeds."""
    df = pd.read_csv(os.path.join(run_dir, "dump.csv"))
    if "bbox_mode" in df:
        df = df[df["bbox_mode"] == df["bbox_mode"].iloc[0]]
    conds = list(pd.unique(df["condition"]))
    df = df[df["condition"] == ("beta" if "beta" in conds else conds[0])]
    te = df[df["split"] == "test"]
    a, b = te["alpha"].to_numpy(float), te["beta"].to_numpy(float)
    p = (a / (a + b)) if (np.isfinite(a).all() and np.isfinite(b).all()) \
        else te["score"].to_numpy(float)
    return p, te["n"].to_numpy(int)


def agg_ece(run_dir: str) -> tuple[float, float]:
    df = pd.read_csv(os.path.join(run_dir, "results", "headline_agg.csv"))
    r = df[df["metric"] == "ECE_on_votes"].iloc[0]
    return float(r["mean"]), float(r["std"])


def main() -> None:
    fig, (ax, axh) = plt.subplots(
        2, 1, figsize=(6.0, 6.6), sharex=True,
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.12})

    ax.plot([0, 1], [0, 1], ls=(0, (4, 3)), lw=1.2, color=INK_SOFT,
            zorder=1, label="perfect calibration")

    rows = []
    for i, (name, run) in enumerate(PLOTTED):
        p, n = pooled(run)
        ece, conf, acc, cnt = expected_calibration_error(p, n / K_VOTES, 10)
        m = ~np.isnan(conf)
        mean, std = agg_ece(run)
        ax.plot(conf[m], acc[m], marker="o", ms=8, lw=2.0, color=PALETTE[i],
                zorder=3, label=f"{name}  (ECE {mean:.3f})",
                markeredgecolor="white", markeredgewidth=1.2)
        # step() with `post` needs the closing edge, else the last bin is drawn
        # as an open line running off the axis instead of a closed block
        edges = np.linspace(0, 1, 11)
        axh.step(edges, np.append(cnt, cnt[-1]), where="post", lw=1.6,
                 color=PALETTE[i], zorder=3)

    for name, run in TABULATED:
        mean, std = agg_ece(run)
        rows.append({"method": name, "ECE_on_votes": mean, "std": std})

    ax.set_ylabel("observed normal-vote rate  $n/5$", color=INK)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, color=GRID, lw=0.6, alpha=0.9)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_SOFT)
    # lower right is the only region the curves never enter (they run
    # bottom-left to top-right), so the legend cannot collide with a series
    leg = ax.legend(loc="lower right", frameon=False, fontsize=9,
                    labelcolor=INK)
    leg.set_zorder(5)

    axh.set_yscale("log")
    axh.set_xlabel("predicted normal-vote rate  $\\hat{p}$", color=INK)
    axh.set_ylabel("instances\n(log)", color=INK)
    axh.grid(True, color=GRID, lw=0.6, alpha=0.9)
    axh.set_axisbelow(True)
    for s in ("top", "right"):
        axh.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        axh.spines[s].set_color(GRID)
    axh.tick_params(colors=INK_SOFT)

    out_fig = os.path.join(BE, "figures_calibration")
    os.makedirs(out_fig, exist_ok=True)
    base = os.path.join(out_fig, "reliability_votes_comparison")
    fig.savefig(base + ".png", dpi=200, bbox_inches="tight",
                facecolor="#fcfcfb")
    fig.savefig(base + ".pdf", bbox_inches="tight", facecolor="#fcfcfb")
    plt.close(fig)

    tab = pd.DataFrame(rows).sort_values("ECE_on_votes")
    tab.to_csv(os.path.join(BE, "calibration_ece_table.csv"), index=False)

    lines = ["# Calibration appendix", "",
             "## ECE-on-votes (5-seed mean ± std, detect-bbox, test split)", "",
             "Predicted normal-vote rate $\\hat{p}$ against the observed rate "
             "$n/5$, 10 equal-width bins.  Threshold-free: the operating point "
             "$\\tau$ does not enter, so this number is comparable across "
             "methods regardless of where each one fires.", "",
             "| method | ECE-on-votes |", "|---|---|"]
    for _, r in tab.iterrows():
        lines.append(f"| {r['method']} | {r['ECE_on_votes']:.3f} ± "
                     f"{r['std']:.3f} |")
    lines += ["",
              "## Reliability diagram", "",
              "`figures_calibration/reliability_votes_comparison.{pdf,png}` — "
              "four methods against the identity line, with the bin population "
              "underneath on a log scale.", "",
              "Read the lower panel first: 75.5% of the 640 test instances "
              "are unanimous-abnormal, so the leftmost bin holds most of the "
              "mass and the right-hand bins are thin.  Deviations out there "
              "move ECE very little and should not be read as large "
              "miscalibration.", ""]

    out_md = os.path.join(BE, "CALIBRATION_APPENDIX.md")
    with open(out_md, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {out_md}\nwrote {base}.pdf / .png")


if __name__ == "__main__":
    main()
