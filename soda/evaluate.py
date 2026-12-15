"""Evaluation stage: consume the dump, derive everything, store nothing derived.

Implements the full analysis (1)-(7): headline binary table, the three
uncertainty sources, Test-A (detection), Test-B (risk-coverage/actionability),
calibration, the beta-vs-proxy diagnostic, and the Wilcoxon verdict, plus
figures (PNG+PDF) and tidy CSV outputs.

Conventions
-----------
- y = (n >= MAJORITY_THRESHOLD).
- tau is chosen PER (condition, seed) on VAL by maximising Adjusted Recall and
  applied ONLY to that same condition+seed's TEST rows.
- Uncertainty sources (higher => abstain first):
    boundary   = -|score - tau|                              (per-seed)
    ensemble   = var of score across the 5 seeds (by instance_id, shared)
    beta_width = a*b / ((a+b)^2 (a+b+1))   or 90% CI width    (per-seed, beta)
- Curve "area" = mean metric over the coverage grid (trapezoidal); higher better.
"""
from __future__ import annotations

import argparse
import os
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

import config
from config import MAJORITY_THRESHOLD, K_VOTES
from metrics import (adjusted_recall, balanced_accuracy, best_tau_adjusted_recall,
                     expected_calibration_error, f2_score, is_contested, recall,
                     vote_entropy)

plt.rcParams.update({
    "font.size": 16, "axes.titlesize": 18, "axes.labelsize": 16,
    "legend.fontsize": 12, "figure.dpi": 110,
})

COVERAGES = np.round(np.arange(1.00, 0.50 - 1e-9, -0.05), 2)  # 1.00 -> 0.50
SOURCES = ("boundary", "ensemble", "beta_width")


# --------------------------------------------------------------------------- #
# Loading + per-run frames
# --------------------------------------------------------------------------- #
def load_dump(path: str, bbox_mode: str = "gt") -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["bbox_mode"] == bbox_mode].copy()
    df["y"] = (df["n"] >= MAJORITY_THRESHOLD).astype(int)
    return df


def per_run_test_frames(df: pd.DataFrame) -> Dict[Tuple[str, int], pd.DataFrame]:
    """For each (condition, seed): pick tau on val, return tagged test frame."""
    out: Dict[Tuple[str, int], pd.DataFrame] = {}
    for (cond, seed), g in df.groupby(["condition", "seed"]):
        val = g[g["split"] == "val"]
        test = g[g["split"] == "test"].copy()
        tau, _ = best_tau_adjusted_recall(val["score"].to_numpy(),
                                          val["y"].to_numpy())
        test["tau"] = tau
        test["yhat"] = (test["score"] >= tau).astype(int)
        test["boundary"] = -np.abs(test["score"] - tau)
        out[(cond, int(seed))] = test.sort_values("instance_id").reset_index(drop=True)
    return out


def ensemble_variance(frames: Dict[Tuple[str, int], pd.DataFrame], cond: str,
                      seeds: List[int]) -> pd.Series:
    """Per-instance variance of score across the 5 seeds (shared, by id)."""
    cols = {}
    for s in seeds:
        f = frames[(cond, s)]
        cols[s] = f.set_index("instance_id")["score"]
    mat = pd.DataFrame(cols)
    return mat.var(axis=1, ddof=0)  # population variance across seeds


def beta_width(alpha: np.ndarray, beta: np.ndarray, mode: str = "variance",
               cred: float = 0.90) -> np.ndarray:
    """Beta uncertainty: posterior variance (default) or credible-interval width."""
    if mode == "variance":
        s = alpha + beta
        return alpha * beta / (s ** 2 * (s + 1))
    # 90% credible-interval width via the Beta inverse-CDF
    lo = (1 - cred) / 2
    hi = 1 - lo
    return stats.beta.ppf(hi, alpha, beta) - stats.beta.ppf(lo, alpha, beta)


# --------------------------------------------------------------------------- #
# (1) Headline binary table
# --------------------------------------------------------------------------- #
def headline_table(frames, conditions, seeds) -> pd.DataFrame:
    recs = []
    for cond in conditions:
        for s in seeds:
            f = frames[(cond, s)]
            y, score, yhat = f["y"].to_numpy(), f["score"].to_numpy(), f["yhat"].to_numpy()
            recs.append({
                "condition": cond, "seed": s,
                "ROC-AUC": _safe_auc(y, score, roc_auc_score),
                "PR-AUC": _safe_auc(y, score, average_precision_score),
                "Recall": recall(y, yhat),
                "F2": f2_score(y, yhat),
                "AdjRecall": adjusted_recall(y, yhat),
            })
    per_seed = pd.DataFrame(recs)
    agg = (per_seed.drop(columns=["seed"]).groupby("condition")
           .agg(["mean", "std"]).reset_index())
    return per_seed, agg


def _safe_auc(y, score, fn) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(fn(y, score))


# --------------------------------------------------------------------------- #
# Uncertainty source values per (condition, seed)
# --------------------------------------------------------------------------- #
def source_values(frames, conditions, seeds, beta_mode: str
                  ) -> Dict[Tuple[str, str, int], pd.Series]:
    """Map (condition, source, seed) -> Series indexed by instance_id."""
    vals: Dict[Tuple[str, str, int], pd.Series] = {}
    for cond in conditions:
        ens = ensemble_variance(frames, cond, seeds)
        for s in seeds:
            f = frames[(cond, s)].set_index("instance_id")
            vals[(cond, "boundary", s)] = f["boundary"]
            vals[(cond, "ensemble", s)] = ens.reindex(f.index)
            if cond == "beta":
                bw = beta_width(f["alpha"].to_numpy(), f["beta"].to_numpy(),
                                mode=beta_mode)
                vals[(cond, "beta_width", s)] = pd.Series(bw, index=f.index)
    return vals


# --------------------------------------------------------------------------- #
# (3) Test A -- detection of contested instances
# --------------------------------------------------------------------------- #
def test_a(frames, source_vals, conditions, seeds) -> pd.DataFrame:
    recs = []
    for cond in conditions:
        for src in SOURCES:
            if (cond, src, seeds[0]) not in source_vals:
                continue
            for s in seeds:
                f = frames[(cond, s)].set_index("instance_id")
                u = source_vals[(cond, src, s)].reindex(f.index).to_numpy()
                n = f["n"].to_numpy()
                contested = is_contested(n)
                H = vote_entropy(n, K_VOTES)
                recs.append({
                    "condition": cond, "source": src, "seed": s,
                    "AUROC_contested": _safe_auc(contested, u, roc_auc_score),
                    "AUPRC_contested": _safe_auc(contested, u, average_precision_score),
                    "Spearman_H": _safe_spearman(u, H),
                })
    return pd.DataFrame(recs)


def _safe_spearman(a, b) -> float:
    if np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    return float(stats.spearmanr(a, b).correlation)


# --------------------------------------------------------------------------- #
# (4) Test B -- risk-coverage / actionability
# --------------------------------------------------------------------------- #
_METRIC_FNS = {
    "AdjRecall": adjusted_recall, "F2": f2_score, "Recall": recall,
    "BalancedAcc": balanced_accuracy,
}


def risk_coverage(frames, source_vals, conditions, seeds) -> pd.DataFrame:
    """One row per (condition, source, seed, coverage, metric)."""
    recs = []
    for cond in conditions:
        for src in SOURCES:
            if (cond, src, seeds[0]) not in source_vals:
                continue
            for s in seeds:
                f = frames[(cond, s)].set_index("instance_id")
                u = source_vals[(cond, src, s)].reindex(f.index).to_numpy()
                y = f["y"].to_numpy()
                yhat = f["yhat"].to_numpy()
                N = len(y)
                order = np.argsort(-u)  # most uncertain first
                for c in COVERAGES:
                    k = int(np.floor((1 - c) * N))  # abstain count
                    keep = order[k:] if k < N else np.array([], dtype=int)
                    yk, yhk = y[keep], yhat[keep]
                    for mname, fn in _METRIC_FNS.items():
                        val = fn(yk, yhk) if len(yk) else float("nan")
                        recs.append({"condition": cond, "source": src, "seed": s,
                                     "coverage": float(c), "metric": mname,
                                     "value": val})
    return pd.DataFrame(recs)


def curve_area(rc: pd.DataFrame, metric: str = "AdjRecall") -> pd.DataFrame:
    """Per (condition, source, seed): mean metric over coverage (trapezoid)."""
    recs = []
    sub = rc[rc["metric"] == metric]
    for (cond, src, s), g in sub.groupby(["condition", "source", "seed"]):
        g = g.sort_values("coverage")
        x = g["coverage"].to_numpy()
        ys = g["value"].to_numpy()
        valid = ~np.isnan(ys)
        if valid.sum() < 2:
            area = float("nan")
        else:
            area = float(np.trapz(ys[valid], x[valid]) /
                         (x[valid].max() - x[valid].min()))
        recs.append({"condition": cond, "source": src, "seed": s,
                     "metric": metric, "area": area})
    return pd.DataFrame(recs)


# --------------------------------------------------------------------------- #
# (5) Calibration
# --------------------------------------------------------------------------- #
def calibration(frames, conditions, seeds, n_bins: int = 10):
    rows, diagrams = [], {}
    for cond in conditions:
        eces = []
        pooled_scores, pooled_y = [], []
        for s in seeds:
            f = frames[(cond, s)]
            e, _, _, _ = expected_calibration_error(
                f["score"].to_numpy(), f["y"].to_numpy(), n_bins)
            eces.append(e)
            pooled_scores.append(f["score"].to_numpy())
            pooled_y.append(f["y"].to_numpy())
        ps = np.concatenate(pooled_scores)
        py = np.concatenate(pooled_y)
        e_pool, conf, acc, cnt = expected_calibration_error(ps, py, n_bins)
        rows.append({"condition": cond, "ECE_mean": float(np.mean(eces)),
                     "ECE_std": float(np.std(eces)), "ECE_pooled": e_pool})
        diagrams[cond] = (conf, acc, cnt)
    return pd.DataFrame(rows), diagrams


# --------------------------------------------------------------------------- #
# (6) Diagnostic: beta_width vs cheaper proxies
# --------------------------------------------------------------------------- #
def diagnostic(frames, source_vals, seeds, coverage: float = 0.8) -> dict:
    cond = "beta"
    out = {"spearman": {}, "disagreement": {}}
    # Spearman(boundary, beta_width) and Spearman(ensemble, beta_width)
    for proxy in ("boundary", "ensemble"):
        rs = []
        for s in seeds:
            f = frames[(cond, s)].set_index("instance_id")
            bw = source_vals[(cond, "beta_width", s)].reindex(f.index).to_numpy()
            px = source_vals[(cond, proxy, s)].reindex(f.index).to_numpy()
            rs.append(_safe_spearman(px, bw))
        out["spearman"][proxy] = (float(np.nanmean(rs)), float(np.nanstd(rs)))

    # Disagreement at fixed coverage: who is right when they disagree?
    for proxy in ("boundary", "ensemble"):
        bw_abstain_err, px_abstain_err = [], []
        bw_only_n, px_only_n = 0, 0
        for s in seeds:
            f = frames[(cond, s)].set_index("instance_id")
            y, yhat = f["y"].to_numpy(), f["yhat"].to_numpy()
            err = (y != yhat).astype(int)
            N = len(y)
            k = int(np.floor((1 - coverage) * N))
            bw = source_vals[(cond, "beta_width", s)].reindex(f.index).to_numpy()
            px = source_vals[(cond, proxy, s)].reindex(f.index).to_numpy()
            bw_abstain = _abstain_mask(bw, k)
            px_abstain = _abstain_mask(px, k)
            # beta abstains AND proxy keeps
            bw_only = bw_abstain & (~px_abstain)
            px_only = (~bw_abstain) & px_abstain
            bw_abstain_err.append(err[bw_only])
            px_abstain_err.append(err[px_only])
            bw_only_n += int(bw_only.sum())
            px_only_n += int(px_only.sum())
        bw_err = np.concatenate(bw_abstain_err) if bw_abstain_err else np.array([])
        px_err = np.concatenate(px_abstain_err) if px_abstain_err else np.array([])
        out["disagreement"][proxy] = {
            "beta_abstains_proxy_keeps": {
                "n": bw_only_n,
                "error_rate": float(bw_err.mean()) if bw_err.size else float("nan")},
            "proxy_abstains_beta_keeps": {
                "n": px_only_n,
                "error_rate": float(px_err.mean()) if px_err.size else float("nan")},
        }
    return out


def _abstain_mask(u: np.ndarray, k: int) -> np.ndarray:
    """Boolean mask of the k highest-uncertainty instances."""
    mask = np.zeros(len(u), dtype=bool)
    if k > 0:
        mask[np.argsort(-u)[:k]] = True
    return mask


# --------------------------------------------------------------------------- #
# (7) Verdict -- paired Wilcoxon
# --------------------------------------------------------------------------- #
def verdict(area_df: pd.DataFrame, test_a_df: pd.DataFrame, seeds) -> dict:
    out = {"area_wilcoxon": {}, "testA_wilcoxon": {}, "summary": ""}
    cond = "beta"

    def per_seed(df, col, src):
        sub = df[(df["condition"] == cond) & (df["source"] == src)]
        return sub.sort_values("seed")[col].to_numpy()

    bw_area = per_seed(area_df, "area", "beta_width")
    for proxy in ("boundary", "ensemble"):
        px_area = per_seed(area_df, "area", proxy)
        out["area_wilcoxon"][proxy] = _wilcoxon(bw_area, px_area)

    bw_auc = per_seed(test_a_df, "AUROC_contested", "beta_width")
    for proxy in ("boundary", "ensemble"):
        px_auc = per_seed(test_a_df, "AUROC_contested", proxy)
        out["testA_wilcoxon"][proxy] = _wilcoxon(bw_auc, px_auc)
    return out


def _wilcoxon(a: np.ndarray, b: np.ndarray) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    res = {"n": int(len(a)), "mean_diff": float(np.mean(a - b)) if len(a) else float("nan")}
    if len(a) < 1 or np.allclose(a, b):
        res["p_value"] = float("nan")
        return res
    try:
        res["p_value"] = float(stats.wilcoxon(a, b, zero_method="zsplit").pvalue)
    except ValueError:
        res["p_value"] = float("nan")
    return res


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def fig_risk_coverage(rc: pd.DataFrame, conditions, metric: str, path: str):
    fig, axes = plt.subplots(1, len(conditions), figsize=(6 * len(conditions), 5),
                             sharey=True, squeeze=False)
    sub = rc[rc["metric"] == metric]
    for ax, cond in zip(axes[0], conditions):
        for src in SOURCES:
            g = sub[(sub["condition"] == cond) & (sub["source"] == src)]
            if g.empty:
                continue
            stat = g.groupby("coverage")["value"].agg(["mean", "std"]).sort_index()
            x = stat.index.to_numpy()
            m, sd = stat["mean"].to_numpy(), stat["std"].fillna(0).to_numpy()
            ax.plot(x, m, marker="o", label=src)
            ax.fill_between(x, m - sd, m + sd, alpha=0.2)
        ax.set_title(cond)
        ax.set_xlabel("coverage")
        ax.invert_xaxis()
        ax.grid(True, alpha=0.3)
    axes[0][0].set_ylabel(metric)
    axes[0][-1].legend()
    fig.suptitle(f"Risk-coverage ({metric})")
    fig.tight_layout()
    _savefig(fig, path)


def fig_reliability(diagrams, path: str):
    conds = list(diagrams.keys())
    fig, axes = plt.subplots(1, len(conds), figsize=(5 * len(conds), 5),
                             squeeze=False)
    for ax, cond in zip(axes[0], conds):
        conf, acc, cnt = diagrams[cond]
        ax.plot([0, 1], [0, 1], "k--", alpha=0.6)
        m = ~np.isnan(conf)
        ax.plot(conf[m], acc[m], marker="s")
        ax.set_title(cond)
        ax.set_xlabel("confidence")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
    axes[0][0].set_ylabel("accuracy")
    fig.suptitle("Reliability diagram (pooled over seeds)")
    fig.tight_layout()
    _savefig(fig, path)


def fig_testa_bars(test_a_df: pd.DataFrame, path: str):
    agg = test_a_df.groupby(["condition", "source"])["AUROC_contested"].agg(
        ["mean", "std"]).reset_index()
    conds = sorted(agg["condition"].unique())
    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.25
    x = np.arange(len(conds))
    for i, src in enumerate(SOURCES):
        means, stds = [], []
        for cond in conds:
            row = agg[(agg["condition"] == cond) & (agg["source"] == src)]
            means.append(row["mean"].values[0] if len(row) else np.nan)
            stds.append(row["std"].values[0] if len(row) else 0)
        ax.bar(x + (i - 1) * width, means, width, yerr=stds, capsize=3, label=src)
    ax.axhline(0.5, color="k", ls="--", alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(conds)
    ax.set_ylabel("AUROC (contested)")
    ax.set_title("Test-A: detecting contested instances")
    ax.legend()
    fig.tight_layout()
    _savefig(fig, path)


def _savefig(fig, path_noext: str):
    fig.savefig(path_noext + ".png", bbox_inches="tight")
    fig.savefig(path_noext + ".pdf", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def run_evaluation(dump_csv: str, out_results: str, out_figs: str,
                   beta_mode: str = "variance",
                   bbox_mode: str = "gt") -> dict:
    os.makedirs(out_results, exist_ok=True)
    os.makedirs(out_figs, exist_ok=True)
    df = load_dump(dump_csv, bbox_mode)
    conditions = [c for c in config.CONDITIONS if c in df["condition"].unique()]
    seeds = sorted(int(s) for s in df["seed"].unique())

    frames = per_run_test_frames(df)
    svals = source_values(frames, conditions, seeds, beta_mode)

    # (1)
    per_seed_head, head_agg = headline_table(frames, conditions, seeds)
    per_seed_head.to_csv(os.path.join(out_results, "headline_per_seed.csv"), index=False)
    head_agg.to_csv(os.path.join(out_results, "headline_agg.csv"), index=False)

    # (3)
    ta = test_a(frames, svals, conditions, seeds)
    ta.to_csv(os.path.join(out_results, "test_a_per_seed.csv"), index=False)
    ta_agg = (ta.drop(columns=["seed"]).groupby(["condition", "source"])
              .agg(["mean", "std"]).reset_index())
    ta_agg.to_csv(os.path.join(out_results, "test_a_agg.csv"), index=False)

    # (4)
    rc = risk_coverage(frames, svals, conditions, seeds)
    rc.to_csv(os.path.join(out_results, "risk_coverage.csv"), index=False)
    area = pd.concat([curve_area(rc, m) for m in _METRIC_FNS], ignore_index=True)
    area.to_csv(os.path.join(out_results, "curve_area.csv"), index=False)

    # (5)
    cal, diagrams = calibration(frames, conditions, seeds)
    cal.to_csv(os.path.join(out_results, "calibration.csv"), index=False)

    # (6)
    diag = diagnostic(frames, svals, seeds) if "beta" in conditions else {}

    # (7)
    area_adj = area[area["metric"] == "AdjRecall"]
    verd = verdict(area_adj, ta, seeds) if "beta" in conditions else {}

    # Figures
    fig_risk_coverage(rc, conditions, "AdjRecall",
                      os.path.join(out_figs, "risk_coverage_adjrecall"))
    fig_risk_coverage(rc, conditions, "F2",
                      os.path.join(out_figs, "risk_coverage_f2"))
    fig_reliability(diagrams, os.path.join(out_figs, "reliability"))
    fig_testa_bars(ta, os.path.join(out_figs, "test_a_auroc_bars"))

    _print_report(head_agg, ta_agg, cal, diag, verd, conditions)
    return {"headline": head_agg, "test_a": ta_agg, "calibration": cal,
            "diagnostic": diag, "verdict": verd}


def _print_report(head_agg, ta_agg, cal, diag, verd, conditions):
    line = "=" * 72
    print(f"\n{line}\n(1) HEADLINE BINARY TABLE (test, mean over seeds)\n{line}")
    print(head_agg.to_string(index=False))
    print(f"\n{line}\n(3) TEST A -- detecting contested (mean over seeds)\n{line}")
    print(ta_agg.to_string(index=False))
    print(f"\n{line}\n(5) CALIBRATION (ECE)\n{line}")
    print(cal.to_string(index=False))
    if diag:
        print(f"\n{line}\n(6) DIAGNOSTIC (beta_width vs proxies)\n{line}")
        for proxy, (m, sd) in diag["spearman"].items():
            print(f"  Spearman(beta_width, {proxy}) = {m:.3f} +/- {sd:.3f}")
        for proxy, d in diag["disagreement"].items():
            a = d["beta_abstains_proxy_keeps"]
            b = d["proxy_abstains_beta_keeps"]
            print(f"  [cov=0.8 vs {proxy}] beta-abstains/{proxy}-keeps: "
                  f"n={a['n']} err={a['error_rate']:.3f} | "
                  f"{proxy}-abstains/beta-keeps: n={b['n']} err={b['error_rate']:.3f}")
    if verd:
        print(f"\n{line}\n(7) VERDICT -- paired Wilcoxon across seeds\n{line}")
        print("  convention: curve area = mean metric over coverage; higher=better")
        for proxy, r in verd["area_wilcoxon"].items():
            print(f"  AdjRecall-area  beta_width vs {proxy}: "
                  f"mean_diff={r['mean_diff']:.4f} p={r['p_value']}")
        for proxy, r in verd["testA_wilcoxon"].items():
            print(f"  TestA-AUROC     beta_width vs {proxy}: "
                  f"mean_diff={r['mean_diff']:.4f} p={r['p_value']}")
        print("\n  " + _plain_verdict(verd))
    print(line)


def _plain_verdict(verd: dict) -> str:
    wins = []
    for proxy, r in verd["area_wilcoxon"].items():
        if not np.isnan(r["mean_diff"]):
            better = "better" if r["mean_diff"] > 0 else "worse"
            wins.append(f"on risk-coverage area the Beta width is {better} than "
                        f"{proxy} (mean diff {r['mean_diff']:+.4f}, p={r['p_value']})")
    return ("VERDICT: " + "; ".join(wins) + ". With only 5 seeds these Wilcoxon "
            "p-values are weak evidence; read the mean differences and the "
            "risk-coverage figures alongside them.") if wins else \
        "VERDICT: insufficient data for a conclusion."


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dump", default=config.DUMP_CSV)
    p.add_argument("--results", default=config.RESULTS_DIR)
    p.add_argument("--figs", default=config.FIGURES_DIR)
    p.add_argument("--beta-mode", default="variance",
                   choices=["variance", "ci"])
    args = p.parse_args()
    run_evaluation(args.dump, args.results, args.figs, beta_mode=args.beta_mode)
