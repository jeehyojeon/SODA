"""Paired significance tests and data-uncertainty intervals for the main table.

The reported spreads are 5-seed standard deviations.  Those describe training
variability only: they say nothing about how much a metric would move on a
different sample of sperm, which on 640 test instances from 3 specimens is the
larger source of uncertainty.  A reader comparing "0.828 +/- 0.007 vs
0.829 +/- 0.009" cannot tell whether anything separates the two methods.

This script adds the two things that are missing:

1.  PAIRED SEED TEST.  The 5 seeds are matched across methods (same seed, same
    split), so differences can be tested pairwise.  With n=5 the Wilcoxon
    signed-rank test bottoms out at p=0.0625, so it can never reach 0.05; the
    paired t-test is reported alongside and both are labelled as
    training-variability tests, not evidence about the sample.

2.  CLUSTER BOOTSTRAP over the 82 test fields of view.  Sperm within one FOV
    share staining, focus and preparation, so resampling instances would treat
    correlated observations as independent and give intervals that are too
    narrow.  Every method is evaluated on the SAME resampled FOVs at the SAME
    seed, so the difference distribution is properly paired and the shared
    sample noise cancels.

Point estimates are checked against the published headline_agg.csv before any
interval is reported; a mismatch aborts rather than producing plausible-looking
numbers from a different metric definition.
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

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from config import K_VOTES
from eval_two_layer import beta_binomial_nll, binomial_nll
from metrics import best_tau_f2, expected_calibration_error, f2_score

N_BOOT = 4000
RNG = np.random.default_rng(20260728)

HP = f"{BE}/ablation/outputs_convnext_tiny_hp_sweep/stage1/lr2e-05_wd1e-04_img224"
DET = f"{BE}/baseline/outputs_gt_train_yolo_test_convnext_tiny"
ABL = f"{BE}/ablation/outputs_convnext_tiny_gt_train_yolo_test"

REFERENCE = "SODA"
METHODS = {
    "SODA": HP,
    "Soft-label BCE": f"{ABL}/label_soft_bce",
    "Hard-binary BCE": f"{ABL}/label_binary_bce",
    "Crowd layer": f"{DET}/crowd_layer",
    "Confusion matrix": f"{DET}/confusion_matrix",
    "Evidential": f"{DET}/evidential",
    "MC-dropout": f"{DET}/mc_dropout",
    "Deep ensemble": f"{DET}/deep_ensemble",
}
METRICS = ["AUC_normality", "AUC_nonunanimous", "NLL", "ECE_on_votes", "F2"]
HIGHER_BETTER = {"AUC_normality": True, "AUC_nonunanimous": True,
                 "NLL": False, "ECE_on_votes": False, "F2": True}


def load(run_dir: str) -> dict[int, dict]:
    """Per seed: aligned test arrays + the val-F2 tau frozen from that seed."""
    df = pd.read_csv(os.path.join(run_dir, "dump.csv"))
    if "bbox_mode" in df:
        df = df[df["bbox_mode"] == df["bbox_mode"].iloc[0]]
    conds = list(pd.unique(df["condition"]))
    cond = "beta" if "beta" in conds else conds[0]
    df = df[df["condition"] == cond]

    out = {}
    for seed, g in df.groupby("seed"):
        val, te = g[g["split"] == "val"], g[g["split"] == "test"]
        te = te.sort_values("instance_id")
        tau, _ = best_tau_f2(val["score"].to_numpy(float),
                             (val["n"] >= 3).astype(int).to_numpy())
        a, b = te["alpha"].to_numpy(float), te["beta"].to_numpy(float)
        is_beta = bool(np.isfinite(a).all() and np.isfinite(b).all())
        out[int(seed)] = {
            "ids": te["instance_id"].to_numpy(),
            "image_id": te["image_id"].to_numpy(),
            "n": te["n"].to_numpy(int),
            "score": te["score"].to_numpy(float),
            "alpha": a, "beta": b, "is_beta": is_beta,
            "p": (a / (a + b)) if is_beta else te["score"].to_numpy(float),
            "tau": float(tau),
        }
    return out


def metrics_on(d: dict, idx: np.ndarray) -> dict[str, float]:
    """All five metrics on a subset of instances (an index array into the seed)."""
    n = d["n"][idx]
    y = (n >= K_VOTES // 2 + 1).astype(int)
    score, p = d["score"][idx], d["p"][idx]
    res = {}
    res["AUC_normality"] = (roc_auc_score(y, score)
                            if len(np.unique(y)) > 1 else np.nan)
    lab = np.isin(n, [1, 2, 3, 4]).astype(int)
    bd = -np.abs(p - 0.5)
    res["AUC_nonunanimous"] = (roc_auc_score(lab, bd)
                               if len(np.unique(lab)) > 1 else np.nan)
    res["NLL"] = (beta_binomial_nll(d["alpha"][idx], d["beta"][idx], n)
                  if d["is_beta"] else binomial_nll(score, n))
    res["ECE_on_votes"] = expected_calibration_error(p, n / K_VOTES, 10)[0]
    res["F2"] = f2_score(y, (score >= d["tau"]).astype(int))
    return res


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values within one metric's family of tests.

    Each metric is compared against the same 7 competitors, so the family is
    those 7 tests; without a correction, one of them clearing 0.05 by chance is
    likely.  Holm is used rather than Bonferroni because it is uniformly more
    powerful at the same familywise error rate.
    """
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def published(run_dir: str) -> dict[str, float]:
    path = os.path.join(run_dir, "results", "headline_agg.csv")
    df = pd.read_csv(path)
    return {str(r["metric"]): float(r["mean"]) for _, r in df.iterrows()}


def main() -> None:
    data = {name: load(path) for name, path in METHODS.items()}
    seeds = sorted(set.intersection(*(set(d) for d in data.values())))

    # ---- validate point estimates against the published tables -------------
    print("validating point estimates against headline_agg.csv ...")
    per_seed = {}
    for name, d in data.items():
        rows = []
        for s in seeds:
            full = np.arange(len(d[s]["n"]))
            rows.append(metrics_on(d[s], full))
        per_seed[name] = pd.DataFrame(rows, index=seeds)
        pub = published(METHODS[name])
        for m in METRICS:
            got, want = per_seed[name][m].mean(), pub.get(m, np.nan)
            if np.isfinite(want) and abs(got - want) > 5e-4:
                raise SystemExit(f"  MISMATCH {name} {m}: recomputed {got:.6f} "
                                 f"vs published {want:.6f}")
        print(f"  OK  {name}")

    # ---- FOV cluster bootstrap, paired across methods -----------------------
    ref = data[REFERENCE]
    fovs = np.unique(ref[seeds[0]]["image_id"])
    fov_index = {name: {s: {f: np.where(d[s]["image_id"] == f)[0] for f in fovs}
                        for s in seeds} for name, d in data.items()}

    diffs = {name: {m: np.empty(N_BOOT) for m in METRICS}
             for name in METHODS if name != REFERENCE}
    print(f"\ncluster bootstrap: {N_BOOT} resamples of {len(fovs)} FOVs ...")
    for b in range(N_BOOT):
        pick = fovs[RNG.integers(0, len(fovs), len(fovs))]
        cache = {}
        for name, d in data.items():
            acc = []
            for s in seeds:
                idx = np.concatenate([fov_index[name][s][f] for f in pick])
                acc.append(metrics_on(d[s], idx))
            cache[name] = {m: float(np.nanmean([a[m] for a in acc]))
                           for m in METRICS}
        for name in diffs:
            for m in METRICS:
                diffs[name][m][b] = cache[name][m] - cache[REFERENCE][m]

    # ---- report -------------------------------------------------------------
    lines = ["# Paired significance tests and sample-level intervals", "",
             f"Reference method: **{REFERENCE}**.  Detect-bbox protocol, test "
             f"split ({len(ref[seeds[0]]['n'])} instances, {len(fovs)} FOVs), "
             f"{len(seeds)} seeds.  Every entry is *competitor minus "
             f"{REFERENCE}*, so the sign convention is: negative favours "
             f"{REFERENCE} on higher-is-better metrics, positive favours it on "
             f"lower-is-better ones.", "",
             "`seed p` tests training variability across the 5 matched seeds; "
             "the Wilcoxon signed-rank test cannot go below p=0.0625 at n=5, so "
             "it is shown only to indicate direction.  `bootstrap CI` resamples "
             "whole FOVs and is the interval that reflects how much the numbers "
             "would move on another sample of sperm.", ""]

    rows = []
    for m in METRICS:
        raw_p = {}
        for name in METHODS:
            if name == REFERENCE:
                continue
            d = diffs[name][m]
            raw_p[name] = min(2 * min((d <= 0).mean(), (d >= 0).mean()), 1.0)
        adj_p = holm(raw_p)

        lines += [f"## {m}" + ("  (higher is better)" if HIGHER_BETTER[m]
                               else "  (lower is better)"), "",
                  "| method | value | Δ vs ref | 95% CI (FOV bootstrap) | "
                  "boot p | Holm p | seed p (t) | seed p (Wilcoxon) |",
                  "|---|---|---|---|---|---|---|---|"]
        ref_val = per_seed[REFERENCE][m].mean()
        lines.append(f"| **{REFERENCE}** | {ref_val:.4f} | — | — | — | — | — | — |")
        for name in METHODS:
            if name == REFERENCE:
                continue
            v = per_seed[name][m]
            d = diffs[name][m]
            lo, hi = np.percentile(d, [2.5, 97.5])
            pb, pa = raw_p[name], adj_p[name]
            paired = v.to_numpy() - per_seed[REFERENCE][m].to_numpy()
            pt = stats.ttest_rel(v, per_seed[REFERENCE][m]).pvalue \
                if np.ptp(paired) > 0 else 1.0
            try:
                pw = stats.wilcoxon(paired).pvalue
            except ValueError:
                pw = 1.0
            sig = "**" if pa < 0.05 else ""
            lines.append(
                f"| {name} | {v.mean():.4f} | {sig}{paired.mean():+.4f}{sig} | "
                f"({lo:+.4f}, {hi:+.4f}) | {pb:.4f} | {pa:.4f} | {pt:.4f} | "
                f"{pw:.4f} |")
            rows.append({"metric": m, "method": name, "value": v.mean(),
                         "delta": paired.mean(), "ci_lo": lo, "ci_hi": hi,
                         "p_boot": pb, "p_holm": pa, "p_t": pt,
                         "p_wilcoxon": pw})
        lines.append("")
    lines += ["Bold marks differences surviving Holm correction within the "
              "metric's family of seven comparisons.", ""]

    # ---- headline reading ---------------------------------------------------
    df_rows = pd.DataFrame(rows)
    key = df_rows[df_rows["method"] == "Soft-label BCE"]
    lines += ["## The comparison that matters", "",
              f"{REFERENCE} versus the simplest vote-aware alternative, "
              "soft-label BCE:", "",
              "| metric | Δ | 95% CI | bootstrap p | Holm p | separated? |",
              "|---|---|---|---|---|---|"]
    for _, r in key.iterrows():
        sep = "yes" if r["p_holm"] < 0.05 else "no"
        lines.append(f"| {r['metric']} | {r['delta']:+.4f} | "
                     f"({r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}) | "
                     f"{r['p_boot']:.4f} | {r['p_holm']:.4f} | {sep} |")
    lines.append("")

    vb = df_rows[df_rows["method"] == "Hard-binary BCE"]
    lines += ["## The vote-supervision claim", "",
              f"{REFERENCE} versus the vote-BLIND control (hard-binary BCE on "
              "the majority label), which is the comparison that tests whether "
              "preserving the five votes buys anything at all:", "",
              "| metric | Δ | 95% CI | bootstrap p | Holm p | separated? |",
              "|---|---|---|---|---|---|"]
    for _, r in vb.iterrows():
        sep = "yes" if r["p_holm"] < 0.05 else "no"
        lines.append(f"| {r['metric']} | {r['delta']:+.4f} | "
                     f"({r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}) | "
                     f"{r['p_boot']:.4f} | {r['p_holm']:.4f} | {sep} |")
    lines.append("")

    out = os.path.join(BE, "SIGNIFICANCE_TESTS.md")
    with open(out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    df_rows.to_csv(os.path.join(BE, "significance_tests.csv"), index=False)
    print("\n".join(lines))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
