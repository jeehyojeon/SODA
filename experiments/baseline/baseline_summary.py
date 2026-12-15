"""Consolidate EVERY metric family for EVERY baseline into ONE comparison table.

Reads each method's four aggregate files
(``results/{dist_metrics,binary_metrics,controlled,headline}_agg.csv``) plus the
headline SODA reference (``ablation/outputs_atto/baseline/results/``), and emits:

  * ``summary.csv``      -- wide, one row per method, EVERY metric as "mean +/- std".
  * ``summary_long.csv`` -- per (method, metric): mean, std, delta_vs_soda,
                            higher_is_better, and the k/5 seed win-rate of SODA
                            vs that baseline (paired by seed index).
  * ``performance.md``   -- printed markdown table.

Fairness details baked in:
  * Crowd Layer / Confusion Matrix get a native Poisson-Binomial disagreement cell
    ``AUC_disagree_native`` = AUROC of ``unc_native`` = P_PB(n in {2,3}) on the
    SAME primary population as ``eval_two_layer`` (contested {2,3} vs unanimous
    {0,5}); their Beta ``beta_width`` is legitimately near-chance and kept only for
    reference.
  * Significance is reported as a descriptive k/5 seed win-rate, NOT an
    underpowered p-value (5 seeds).  Deep-Ensemble's spread is a correlated LOO
    sub-ensemble spread, not seed variance (noted in the header).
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

_THIS = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_THIS)
for _p in (_PARENT, _THIS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import MAJORITY_THRESHOLD  # noqa: F401  (kept for clarity)

# Same ``BASELINE_OUTPUT_ROOT`` override as common.py, so the summary reads/writes
# the YOLO tree when set.  SODA defaults to the YOLO-crop headline ablation, but
# is overridable via ``BASELINE_SODA_RESULTS`` so the GT table can source its
# matching GT SODA (ablation/outputs_atto/no_yolo/results) instead.
BASELINE_ROOT = os.environ.get(
    "BASELINE_OUTPUT_ROOT", os.path.join(_THIS, "outputs"))
SODA_RESULTS = os.environ.get(
    "BASELINE_SODA_RESULTS",
    os.path.join(_PARENT, "ablation", "outputs_atto", "baseline", "results"))
# Caption text for the SODA row in performance.md -- overridable so a
# promoted-backbone run's summary doesn't keep saying "ConvNeXt-Atto".
SODA_LABEL = os.environ.get(
    "BASELINE_SODA_LABEL", "ConvNeXt-Atto no-CBAM Beta head (headline)")
# Name of the SODA row itself.  The atto GT-train/YOLO-test table had been
# hand-edited to "SODA (Atto)" after the tiny backbone was promoted, so that
# tree could be told apart from outputs_gt_train_yolo_test_convnext_tiny -- a
# manual edit that any regeneration silently reverted.  Exposing it as an
# override keeps that disambiguation reproducible.
SODA_ROW = os.environ.get("BASELINE_SODA_ROW", "SODA (ours)")

# Optional extra SODA-variant rows (e.g. a different backbone candidate),
# shown alongside the primary SODA row + the same competitor methods,
# WITHOUT retraining or duplicating the 14 competitor trees. Format:
# "label1::results_dir1;;label2::results_dir2". Default empty = no change to
# existing behavior/output.
EXTRA_SODA = os.environ.get("BASELINE_EXTRA_SODA", "")


def _parse_extra_soda(spec: str):
    out = []
    for item in spec.split(";;"):
        item = item.strip()
        if not item:
            continue
        label, path = item.split("::", 1)
        out.append((label.strip(), path.strip()))
    return out

# Display order + direction (higher_is_better).  tau is an operating point, not a
# quality metric -> excluded from win-rate but shown.
METRICS = [
    ("NLL", False), ("ECE_on_votes", False),
    ("AUC_disagreement", True), ("AUC_nonunanimous", True),
    ("AUC_disagree_native", True),
    ("beta_width_AUROC_primary", True),
    ("AUC_normality", True), ("PR_AUC", True),
    ("Recall", True), ("Precision", True), ("F1", True), ("F2", True),
    ("auroc_bd05_primary", True), ("auroc_bw_primary", True),
]
AGG_FILES = ["dist_metrics_agg", "binary_metrics_agg", "controlled_agg",
             "headline_agg"]

# Rows in the table (order).  SODA reference first.
METHOD_ORDER = [
    "constant", "mean_reg", "vgg16", "shmc_net", "killic2025", "varzaneh2026",
    "zhang2022", "liu2021", "ilhan2020mobilenet", "shahali2024",
    "temperature", "soft_label", "evidential",
    "crowd_layer", "confusion_matrix", "hyper_evidential",
    "mc_dropout", "deep_ensemble",
]
CROWD_METHODS = {"crowd_layer", "confusion_matrix"}


def _read_aggs(results_dir: str) -> dict:
    """metric -> (mean, std) merged across the four *_agg.csv files."""
    out = {}
    for name in AGG_FILES:
        path = os.path.join(results_dir, f"{name}.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        for _, r in df.iterrows():
            out[str(r["metric"])] = (float(r["mean"]), float(r["std"]))
    return out


def _read_perseed(results_dir: str) -> pd.DataFrame:
    path = os.path.join(results_dir, "headline_per_seed.csv")
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


def _pb_native_auroc(method: str) -> tuple:
    """(mean, std, per_seed_dict) of the native PB disagreement AUROC for a crowd
    method, computed from ``unc_native`` on the primary population (test split)."""
    dump = os.path.join(BASELINE_ROOT, method, "dump.csv")
    if not os.path.exists(dump):
        return (np.nan, np.nan, {})
    df = pd.read_csv(dump)
    if "unc_native" not in df.columns:
        return (np.nan, np.nan, {})
    df = df[df["split"] == "test"]
    per_seed = {}
    for s, g in df.groupby("seed"):
        n = g["n"].to_numpy()
        prim = np.isin(n, [0, 2, 3, 5])
        lab = np.isin(n[prim], [2, 3]).astype(int)
        sig = g["unc_native"].to_numpy()[prim]
        if len(np.unique(lab)) < 2 or not np.all(np.isfinite(sig)):
            continue
        per_seed[int(s)] = float(roc_auc_score(lab, sig))
    if not per_seed:
        return (np.nan, np.nan, {})
    vals = np.array(list(per_seed.values()))
    return (float(vals.mean()), float(vals.std(ddof=1) if len(vals) > 1 else 0.0),
            per_seed)


def _fmt(ms) -> str:
    if ms is None or (isinstance(ms, tuple) and not np.isfinite(ms[0])):
        return "n/a"
    return f"{ms[0]:.3f} ± {ms[1]:.3f}"


def _win_rate(soda_ps: pd.DataFrame, base_ps: pd.DataFrame,
              metric: str, higher_better: bool) -> str:
    """k/5: how many seeds SODA beats the baseline on ``metric`` (paired by seed)."""
    if soda_ps.empty or base_ps.empty or metric not in soda_ps.columns \
            or metric not in base_ps.columns:
        return ""
    d = soda_ps.set_index("seed")[metric]
    b = base_ps.set_index("seed")[metric]
    seeds = sorted(set(d.index) & set(b.index))
    if not seeds:
        return ""
    wins = sum((d[s] > b[s]) if higher_better else (d[s] < b[s]) for s in seeds)
    return f"{wins}/{len(seeds)}"


# Methods scoring below this F2 are not plausible contenders, so including them
# in the "spread" would inflate it and understate how much of the gap between
# real candidates is threshold noise.
CONTENDER_F2 = 0.35


def _tau_note_stats(present, per_method):
    """Numbers behind note [1], computed from THIS tree's dumps.

    Returns (val positives, test positives, mean F2 lost to operating-point
    misselection, F2 spread across contenders, number of contenders).  Computed
    rather than hardcoded because split sizes differ between output trees.
    """
    from metrics import best_tau_f2, candidate_taus, f2_score

    n_val_pos = n_test_pos = 0
    gaps = []
    for m in present:
        dump = os.path.join(BASELINE_ROOT, m, "dump.csv")
        if not os.path.exists(dump):
            continue
        df = pd.read_csv(dump)
        df["y"] = (df["n"] >= MAJORITY_THRESHOLD).astype(int)
        if not n_val_pos:
            s0 = df[df.seed == df.seed.min()]
            n_val_pos = int(s0[s0.split == "val"].y.sum())
            n_test_pos = int(s0[s0.split == "test"].y.sum())
        if m in ("constant",) or m in EXCLUDED_FROM_STATS:
            continue
        for _, g in df.groupby("seed"):
            val, test = g[g.split == "val"], g[g.split == "test"]
            tau, _ = best_tau_f2(val.score.to_numpy(), val.y.to_numpy())
            ts, ty = test.score.to_numpy(), test.y.to_numpy()
            oracle = max(f2_score(ty, (ts >= t).astype(int))
                         for t in candidate_taus(ts))
            gaps.append(oracle - f2_score(ty, (ts >= tau).astype(int)))

    f2s = [per_method[m].get("F2", (np.nan, np.nan))[0] for m in present
           if m not in EXCLUDED_FROM_STATS]
    f2s = [v for v in f2s if np.isfinite(v) and v > CONTENDER_F2]
    spread = (max(f2s) - min(f2s)) if len(f2s) > 1 else float("nan")
    return (n_val_pos, n_test_pos, float(np.mean(gaps)) if gaps else float("nan"),
            spread, len(f2s))


# Methods whose dumps are known-invalid and must not contribute to the note [1]
# statistics (their degenerate scores would distort both terms).
EXCLUDED_FROM_STATS = {"shmc_net"}


def main() -> None:
    soda_aggs = _read_aggs(SODA_RESULTS)
    soda_ps = _read_perseed(SODA_RESULTS)
    extra_soda = _parse_extra_soda(EXTRA_SODA)
    extra_soda_data = [(label, _read_aggs(path), _read_perseed(path))
                          for label, path in extra_soda]

    # gather per-method metric dicts (+ per-seed frames for win-rate)
    per_method, per_method_ps, native = {}, {}, {}
    present = []
    for m in METHOD_ORDER:
        rdir = os.path.join(BASELINE_ROOT, m, "results")
        if not os.path.exists(os.path.join(rdir, "headline_agg.csv")):
            continue
        present.append(m)
        per_method[m] = _read_aggs(rdir)
        per_method_ps[m] = _read_perseed(rdir)
        if m in CROWD_METHODS:
            mean, std, ps = _pb_native_auroc(m)
            per_method[m]["AUC_disagree_native"] = (mean, std)
            native[m] = ps

    metric_keys = [k for k, _ in METRICS]

    # ---- wide summary.csv (SODA first) ----
    def row_for(name, metrics):
        row = {"Method": name}
        for k in metric_keys:
            row[k] = _fmt(metrics.get(k))
        row["tau"] = _fmt(metrics.get("tau"))
        return row

    wide_rows = [row_for(SODA_ROW, soda_aggs)]
    for label, metrics, _ps in extra_soda_data:
        wide_rows.append(row_for(label, metrics))
    for m in present:
        wide_rows.append(row_for(m, per_method[m]))
    cols = ["Method"] + metric_keys + ["tau"]
    wide = pd.DataFrame(wide_rows)[cols]
    os.makedirs(BASELINE_ROOT, exist_ok=True)
    wide.to_csv(os.path.join(BASELINE_ROOT, "summary.csv"), index=False)

    # ---- long summary_long.csv ----
    long_rows = []
    for label, metrics, ps in extra_soda_data:
        for k, hib in METRICS:
            ms = metrics.get(k)
            if ms is None or not np.isfinite(ms[0]):
                continue
            d = soda_aggs.get(k)
            long_rows.append({
                "method": label, "metric": k, "mean": ms[0], "std": ms[1],
                "higher_is_better": hib,
                "delta_vs_soda": (soda_aggs[k][0] - ms[0]) if d else np.nan,
                "soda_winrate": _win_rate(soda_ps, ps, k, hib),
            })
    for m in present:
        for k, hib in METRICS:
            ms = per_method[m].get(k)
            if ms is None or not np.isfinite(ms[0]):
                continue
            d = soda_aggs.get(k)
            long_rows.append({
                "method": m, "metric": k, "mean": ms[0], "std": ms[1],
                "higher_is_better": hib,
                "delta_vs_soda": (soda_aggs[k][0] - ms[0]) if d else np.nan,
                "soda_winrate": _win_rate(soda_ps, per_method_ps[m], k, hib),
            })
    pd.DataFrame(long_rows).to_csv(
        os.path.join(BASELINE_ROOT, "summary_long.csv"), index=False)

    # ---- performance.md ----
    # Threshold-free metrics lead; the single-operating-point columns follow and
    # are explicitly marked as reference values, NOT a basis for ranking.
    #
    # Why F2 was demoted from the headline: every binary column is read at one
    # threshold tau selected as the argmax of validation F2, and that choice is
    # badly determined here.  The val split carries 36 positives and test 28, so
    # test Recall moves in steps of 1/28 = 3.6%.  Measured over this suite
    # (tau_stability_analysis.py) the mean test F2 given up to operating-point
    # misselection is 0.071, against a total spread of only 0.125 between the
    # nine methods scoring above 0.35 -- threshold noise consumes ~57% of the
    # very differences a ranking would be asserting.  A one-standard-error
    # selection rule was implemented as the intended fix and did not deliver
    # (mean tau_cv 0.269 -> 0.251, worse for several methods); selecting tau on
    # pooled out-of-fold LOPO predictions would help but LOPO exists only for the
    # headline model.  So the screening claim rests on the threshold-free
    # columns and on the recall-workload / risk-coverage curves.
    (n_val_pos, n_test_pos, gap_mean,
     f2_spread, n_contenders) = _tau_note_stats(present, per_method)
    # Both disagreement AUROCs are shown side by side.  They use the SAME
    # signal (-|p-0.5|) but different positive sets -- contested{2,3} vs
    # unanimous{0,5} with n in {1,4} dropped (AUC_disagreement), versus
    # non-unanimous{1,2,3,4} vs unanimous{0,5} over the full test set
    # (AUC_nonunanimous).  They differ by ~0.05 for the same model, so carrying
    # only one of them per table is how the two got conflated across the
    # manuscript's tables; reporting both makes the intended one unambiguous.
    free = ["AUC_normality", "AUC_disagreement", "AUC_nonunanimous",
            "NLL", "ECE_on_votes"]
    fixed = ["Recall", "Precision", "F2"]
    show = free + fixed
    lines = ["# Baseline comparison (5-seed mean ± std)", "",
             f"SODA = {SODA_LABEL}.  "
             "Lower is better: NLL, ECE_on_votes.  Higher: all AUCs, Recall, "
             "Precision, F2.",
             "Deep-Ensemble spread is a correlated LOO sub-ensemble spread, NOT "
             "seed variance.  Win-rate (k/5) in summary_long.csv is descriptive, "
             "not a significance test.", "",
             "**Columns 1-5 are threshold-free and carry the comparison.**  "
             "Columns 6-8 are read at a single operating point (tau = argmax "
             "validation F2, per seed) and are reported for reference only -- "
             "see note [1]; they should not be used to rank methods.", "",
             "| Method | " + " | ".join(free)
             + " | " + " | ".join(f"{k} [1]" for k in fixed) + " |",
             "|" + "---|" * (len(show) + 1)]
    # Notes [2]-[4] report failures diagnosed specifically under the
    # GT-train/YOLO-test protocol (the shmc_net underflow and the varzaneh2026
    # transfer collapse are both properties of scoring GT-trained models on YOLO
    # crops), so they are emitted only for that tree.  Other trees get note [1],
    # which is about tau selection and applies wherever tau is chosen on val.
    gt_yolo_tree = "gt_train_yolo_test" in os.path.basename(BASELINE_ROOT)
    # Methods whose test row is not a valid measurement -- rendered struck-through
    # and italic so the table cannot be read as ranking them. See the notes.
    excluded = {"shmc_net": "[2]"} if gt_yolo_tree else {}
    for name, metrics in [(SODA_ROW, soda_aggs)] + \
            [(label, m) for label, m, _ps in extra_soda_data] + \
            [(m, per_method[m]) for m in present]:
        cells = [_fmt(metrics.get(k)) for k in show]
        if name in excluded:
            name = f"~~{name}~~ (excluded {excluded[name]})"
            cells = [f"*{c}*" for c in cells]
        lines.append("| " + name + " | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Notes",
        "",
        "[1] **Single-operating-point columns are not rankable on this data.** "
        f"tau is chosen per seed as the argmax of validation F2 on {n_val_pos} "
        f"positives, and test Recall is quantised to 1/{n_test_pos} = "
        f"{100.0 / max(n_test_pos, 1):.1f}%. Mean test F2 given up to "
        f"operating-point misselection is {gap_mean:.3f}, against a "
        f"{f2_spread:.3f} total spread across the {n_contenders} methods above "
        f"F2 {CONTENDER_F2:.2f} -- roughly {100 * gap_mean / max(f2_spread, 1e-9):.0f}% "
        "of the between-method differences. A one-standard-error selection rule "
        "was implemented as the intended fix and did not resolve the instability "
        "(it left mean tau_cv essentially unchanged and made several methods "
        "worse); tau selection on pooled out-of-fold LOPO predictions would help, "
        "but LOPO has been run for the headline model only, so it is not "
        "available suite-wide. See `tau_stability_analysis.py`.",
        "",
    ]
    if gt_yolo_tree:
        lines += [
        "",
        "[2] **shmc_net is EXCLUDED from the ranking** -- its numbers are an "
        "arithmetic artifact, not a performance measurement. Sigmoid underflows "
        "to exactly 0.0 on ~545-580 of 640 test crops, so AUC_normality 0.483 is "
        "read off a >500-way tie and NLL 5.93 is the log(0) penalty on positives; "
        "Recall 0.036 is one instance out of 28. Two causes were separated. "
        "(a) Training divergence: the mask stream was ImageNet-initialised, but a "
        "binary {0,1} mask is far off that manifold, so its activations grew "
        "unboundedly (stage3 |max| 15 -> 83814 within one epoch) while BN chased "
        "the moving target -- train loss fell normally (0.74 -> 0.13) while "
        "eval-mode logits blew up. This IS fixed, by scratch-initialising the "
        "mask stream (`methods/shmc_net.py`): val is now clean (val loss "
        "0.21-0.28, 1/698 saturated, val AUC 0.73). (b) Transfer: the pseudo-mask "
        "foreground fraction shifts from 0.33-0.38 on GT crops to 0.23 on YOLO "
        "crops, and the mask-stream representation does not survive it -- test "
        "stays saturated at 545/640 after (a), and also after replacing the "
        "stream's BatchNorm with GroupNorm (which removes running statistics "
        "entirely), so this is not reducible to a normalisation-statistics gap. "
        "Cause of (b) unresolved; under the GT-train/YOLO-test protocol this "
        "method has no valid test row. Report SHMC-Net's published HuSHeM/SCIAN "
        "numbers instead. Anyone reproducing this will hit the same underflow.",
        "",
        "[3] **varzaneh2026** shows the largest GT->YOLO transfer degradation in "
        "the suite (val AUC 0.850 +- 0.021 -> test AUC 0.601 +- 0.135). Training "
        "itself is clean and converged on all five seeds (val BCE 0.174-0.198), "
        "so this is a transfer result, not a failed reproduction. The cause is "
        "unresolved: BN-normalised backbones are on average less stable here "
        "than LayerNorm/unnormalised ones (mean test-AUC sd 0.055 vs 0.018), but "
        "the pattern is not clean -- zhang2022 and ilhan2020mobilenet are also "
        "BN and are stable. No causal claim is made from n=1.",
        "",
        "[4] **killic2025** is a different failure from [3] and should not be "
        "grouped with it: it does not converge cleanly (val loss oscillating "
        "0.31-0.91 across epochs), so its spread reflects optimisation "
        "instability rather than transfer.",
    ]
    with open(os.path.join(BASELINE_ROOT, "performance.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    print(f"\n[summary] wrote summary.csv / summary_long.csv / performance.md "
          f"in {BASELINE_ROOT}  ({len(present)} methods + SODA)")


if __name__ == "__main__":
    main()
