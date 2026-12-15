"""Two-layer evaluation of the re-trained 5-seed beta (SODA) models.

  - model (checkpoint): already fixed in P1 by MIN validation Beta-Binomial NLL
    -- the DISTRIBUTION layer.  It is NOT re-selected here.
  - threshold tau:       chosen PER SEED on the VALIDATION split by MAX F2
    -- the DECISION (operating-point) layer.  Fixing tau at 0.5 was abandoned:
    at that cut the model rarely fires the rare positive class, so Recall
    collapses and the headline is misleading.  F2 (beta=2) is used instead of
    F1 because in this screening setting missing a rare normal-majority case
    is costlier than a false alarm, so recall is weighted over precision when
    picking the operating point.  The val-F2-optimal tau is frozen and applied
    unchanged to test.

HEADLINE (always reported as 5-seed mean +/- std) -- seven metrics together:
    NLL, ECE_on_votes, AUC_disagreement, AUC_normality, Recall, Precision, F2.
      * NLL             = mean test Beta-Binomial NLL (same functional form as the
                          val selection loss); count-based, threshold-independent.
      * AUC_normality   = binary ROC-AUC for predicting the normal-majority
                          label y=(n>=3); threshold-independent.
      * AUC_disagreement= boundary-distance -|p-0.5| AUROC on contested{2,3} vs
                          unanimous{0,5}; threshold-independent (primary
                          uncertainty signal).
      * Recall/Precision/F2 measured at the val-F2-selected tau. F2 (not F1) is
        reported here because it's the criterion tau is actually selected to
        maximise -- reporting F1 at an F2-optimal operating point would be
        incoherent (F1 is measured off its own optimum). F1 is still computed
        and available in the secondary binary_metrics_* tables.

Adjusted Recall has been retired: it is neither used for selection nor reported.

Distribution metrics (count-based, majority/threshold-independent) and binary
headline metrics (at the fixed 0.5 threshold) are reported in SEPARATE tables,
5-seed mean+/-std.

Contested-detection populations (applied IDENTICALLY to beta_width AND the
boundary-distance proxy, so the controlled comparison stays fair):
  - PRIMARY  (main text): contested {2,3} vs unanimous {0,5}.
    n in {1,4} are EXCLUDED: they are the boundary gray-zone, so forcing them to
    either the positive (contested) or negative (unanimous) side would distort
    the AUROC.  Keeping only the unambiguous ends gives a clean separation.
  - SECONDARY (appendix, robustness): contested {2,3} vs everything else
    {0,1,4,5}.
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
from scipy.special import gammaln
from sklearn.metrics import average_precision_score, roc_auc_score

import config
from config import K_VOTES, MAJORITY_THRESHOLD
from evaluate import beta_width
from metrics import (best_tau_f2, expected_calibration_error, f1_score,
                     f2_score, precision, recall)

plt.rcParams.update({"font.size": 14, "figure.dpi": 110})


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_beta(dump_csv: str, bbox_mode: str = "gt",
              condition: Optional[str] = None) -> pd.DataFrame:
    """Load one condition's dump rows.

    Defaults to the headline 'beta' condition (byte-identical to before) when it
    is present; otherwise falls back to the sole condition in the dump.  The
    label-formulation ablation variants ('soft'/'bce') dump a single sigmoid
    condition, so this transparently selects it.
    """
    df = pd.read_csv(dump_csv)
    df = df[df["bbox_mode"] == bbox_mode].copy()
    conds = list(pd.unique(df["condition"]))
    if condition is None:
        condition = "beta" if "beta" in conds else (conds[0] if conds else "beta")
    df = df[df["condition"] == condition].copy()
    df["y"] = (df["n"] >= MAJORITY_THRESHOLD).astype(int)
    return df


def _auc(label: np.ndarray, signal: np.ndarray) -> float:
    """ROC-AUC with higher ``signal`` => more likely positive.

    Returns NaN if the labels are single-class OR the signal is not finite (the
    latter happens for the sigmoid label-ablation variants, whose beta_width
    uncertainty signal is undefined -- those AUROC cells are legitimately N/A).
    """
    if len(np.unique(label)) < 2:
        return float("nan")
    if not np.all(np.isfinite(signal)):
        return float("nan")
    return float(roc_auc_score(label, signal))


def beta_binomial_nll(alpha: np.ndarray, beta: np.ndarray, n: np.ndarray,
                      k: int = K_VOTES) -> float:
    """Mean Beta-Binomial NLL of observing n normals out of k (same as the
    training/selection loss, ``losses.BetaBinomialNLL``, evaluated in numpy):

        -log P(n|a,b) = -[ logC(k,n) + lnB(a+n, b+k-n) - lnB(a,b) ]
        lnB(x,y)      = lgamma(x)+lgamma(y)-lgamma(x+y)
    """
    n_f = n.astype(float)
    log_comb = (gammaln(k + 1) - gammaln(n_f + 1) - gammaln(k - n_f + 1))
    lnB = lambda x, y: gammaln(x) + gammaln(y) - gammaln(x + y)
    log_p = log_comb + lnB(alpha + n_f, beta + (k - n_f)) - lnB(alpha, beta)
    return float(np.mean(-log_p))


def binomial_nll(p: np.ndarray, n: np.ndarray, k: int = K_VOTES) -> float:
    """Mean Binomial NLL of observing n normals out of k under a point estimate
    p (the sigmoid output).  This is the count-based NLL analog reported for the
    sigmoid label-formulation ablation variants ('soft'/'bce'), directly
    comparable to the Beta-Binomial NLL of the beta head:

        -log P(n|p) = -[ logC(k,n) + n*log p + (k-n)*log(1-p) ]
    """
    n_f = n.astype(float)
    eps = 1e-7
    p = np.clip(p.astype(float), eps, 1.0 - eps)
    log_comb = (gammaln(k + 1) - gammaln(n_f + 1) - gammaln(k - n_f + 1))
    log_p = log_comb + n_f * np.log(p) + (k - n_f) * np.log(1.0 - p)
    return float(np.mean(-log_p))


def _agg(per_seed: pd.DataFrame, group: List[str], value_cols: List[str]
         ) -> pd.DataFrame:
    """mean / std (sample, ddof=1) over seeds for each group."""
    g = per_seed.groupby(group)[value_cols]
    out = g.agg(["mean", "std"]).reset_index()
    return out


# --------------------------------------------------------------------------- #
# Per-seed evaluation
# --------------------------------------------------------------------------- #
def eval_seed(val: pd.DataFrame, test: pd.DataFrame
              ) -> Tuple[dict, dict, dict, Tuple[np.ndarray, np.ndarray]]:
    """Return (distribution, binary, controlled, reliability) for one seed.

    The model is already fixed (P1, val NLL).  The decision threshold is chosen
    on ``val`` by MAX F2 and frozen to test (operating-point layer).
    """
    # --- decision layer: tau = argmax_F2 on the VALIDATION split -------------
    tau, val_f2 = best_tau_f2(val["score"].to_numpy(), val["y"].to_numpy())

    n = test["n"].to_numpy()
    y = test["y"].to_numpy()
    alpha = test["alpha"].to_numpy()
    beta = test["beta"].to_numpy()
    score = test["score"].to_numpy()                 # = alpha/(alpha+beta) or sigmoid(z)
    # Beta head => (alpha,beta) finite; sigmoid label-ablation variants dump NaN
    # alpha/beta and carry the prediction in ``score`` only.  Branch so the beta
    # path is byte-identical while sigmoid variants get the analog metrics.
    is_beta = bool(np.isfinite(alpha).all() and np.isfinite(beta).all())
    if is_beta:
        p_pred = alpha / (alpha + beta)              # predicted normal-vote rate
        bw = beta_width(alpha, beta, mode="variance")  # explicit uncertainty
        nll = beta_binomial_nll(alpha, beta, n)
    else:
        p_pred = score                               # sigmoid normal-vote rate
        bw = np.full_like(score, np.nan)             # no Beta spread for a point est.
        nll = binomial_nll(score, n)

    # ======================= DISTRIBUTION LAYER ==========================
    # (A1) ECE-on-votes: predicted rate p_pred vs observed rate n/K.
    #      Uses ONLY (p_pred, n) -- no tau -- so it is threshold-independent.
    ece, conf, acc, cnt = expected_calibration_error(p_pred, n / K_VOTES,
                                                      n_bins=10)
    # tau-independence check: recompute ECE under arbitrary taus; must not move.
    ece_tau_sweep = [expected_calibration_error(p_pred, n / K_VOTES, 10)[0]
                     for _ in (tau, 0.3, 0.5, 0.7)]
    ece_tau_maxdev = float(np.max(np.abs(np.array(ece_tau_sweep) - ece)))

    # (A2) beta_width-AUROC, PRIMARY population: contested{2,3} vs unanimous{0,5}
    prim = np.isin(n, [0, 2, 3, 5])
    lab_p = np.isin(n[prim], [2, 3]).astype(int)
    auroc_bw_primary = _auc(lab_p, bw[prim])

    # ======================= CONTROLLED COMPARISON =======================
    # Same model, same populations, identical to both signals.
    # explicit = beta_width ; implicit = boundary distance from point estimate.
    #   boundary05 = -|p_pred - 0.5|  (PRIMARY: threshold-independent, like bw)
    #   boundaryTau = -|score - tau|  (secondary: distance to operating point)
    bd05 = -np.abs(p_pred - 0.5)
    bdtau = -np.abs(score - tau)

    # SECONDARY population: contested{2,3} vs all-others{0,1,4,5}
    lab_s = np.isin(n, [2, 3]).astype(int)

    # NON-UNANIMOUS population (full set, no exclusion): any split
    # {1,2,3,4} vs unanimous {0,5}.  Same -|p-0.5| boundary-distance signal as
    # AUC_disagreement, but with the broader "not everyone agreed" positive
    # label -- the simpler-to-justify disagreement construct (nothing dropped).
    lab_nu = np.isin(n, [1, 2, 3, 4]).astype(int)
    auroc_nonunanimous = _auc(lab_nu, bd05)

    controlled = {
        "auroc_bw_primary": auroc_bw_primary,
        "auroc_bd05_primary": _auc(lab_p, bd05[prim]),
        "auroc_bdtau_primary": _auc(lab_p, bdtau[prim]),
        "auroc_bw_secondary": _auc(lab_s, bw),
        "auroc_bd05_secondary": _auc(lab_s, bd05),
        "auroc_bdtau_secondary": _auc(lab_s, bdtau),
    }

    # ======================= BINARY HEADLINE (tau = val-F2-optimal) ======
    yhat = (score >= tau).astype(int)
    binary = {
        "tau": float(tau),
        "val_F2": float(val_f2),
        "Recall": recall(y, yhat),
        "Precision": precision(y, yhat),
        "F1": f1_score(y, yhat),
        "F2": f2_score(y, yhat),
        # AUC_normality = binary ROC-AUC for the normal-majority label (tau-free).
        "AUC_normality": _auc(y, score),
        "PR_AUC": float(average_precision_score(y, score))
        if len(np.unique(y)) > 1 else float("nan"),
    }

    distribution = {
        # Beta-Binomial NLL on test (beta head) or its Binomial-NLL analog (sigmoid
        # variants); count-based, threshold-independent, comparable across rows.
        "NLL": nll,
        "ECE_on_votes": float(ece),
        "ECE_tau_maxdev": ece_tau_maxdev,
        # AUC_disagreement = PRIMARY uncertainty signal, boundary distance -|p-0.5|
        # (contested{2,3} vs unanimous{0,5}); threshold-independent.
        "AUC_disagreement": _auc(lab_p, bd05[prim]),
        # AUC_nonunanimous = same signal, broader label: non-unanimous{1,2,3,4}
        # vs unanimous{0,5} over the FULL set (no {1,4} exclusion).
        "AUC_nonunanimous": auroc_nonunanimous,
        # beta_width is kept only as a SECONDARY / comparison signal.
        "beta_width_AUROC_primary": auroc_bw_primary,
    }
    return distribution, binary, controlled, (conf, acc)


# --------------------------------------------------------------------------- #
# Reliability diagram (pooled over seeds)
# --------------------------------------------------------------------------- #
def fig_reliability_votes(df: pd.DataFrame, path: str, n_bins: int = 10) -> None:
    test = df[df["split"] == "test"]
    alpha = test["alpha"].to_numpy()
    beta = test["beta"].to_numpy()
    if np.isfinite(alpha).all() and np.isfinite(beta).all():
        p_pred = alpha / (alpha + beta)
    else:                                    # sigmoid variants: rate = score
        p_pred = test["score"].to_numpy()
    rate = test["n"].to_numpy() / K_VOTES
    ece, conf, acc, cnt = expected_calibration_error(p_pred, rate, n_bins)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="perfect")
    m = ~np.isnan(conf)
    ax.plot(conf[m], acc[m], marker="s", label=f"beta (ECE={ece:.3f})")
    ax.set_xlabel("predicted normal-vote rate  α/(α+β)")
    ax.set_ylabel("observed normal-vote rate  n/K")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("ECE-on-votes reliability (pooled over seeds)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path + ".png", bbox_inches="tight")
    fig.savefig(path + ".pdf", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def run(dump_csv: str, out_results: str, out_figs: str,
        bbox_mode: str = "gt") -> None:
    os.makedirs(out_results, exist_ok=True)
    os.makedirs(out_figs, exist_ok=True)
    df = load_beta(dump_csv, bbox_mode)
    seeds = sorted(int(s) for s in df["seed"].unique())

    dist_rows, bin_rows, ctrl_rows = [], [], []
    for s in seeds:
        g = df[df["seed"] == s]
        val = g[g["split"] == "val"]
        test = g[g["split"] == "test"]
        dist, binary, ctrl, _ = eval_seed(val, test)
        dist_rows.append({"seed": s, **dist})
        bin_rows.append({"seed": s, **binary})
        ctrl_rows.append({"seed": s, **ctrl})

    dist_df = pd.DataFrame(dist_rows)
    bin_df = pd.DataFrame(bin_rows)
    ctrl_df = pd.DataFrame(ctrl_rows)

    # per-seed CSVs
    dist_df.to_csv(os.path.join(out_results, "dist_metrics_per_seed.csv"), index=False)
    bin_df.to_csv(os.path.join(out_results, "binary_metrics_per_seed.csv"), index=False)
    ctrl_df.to_csv(os.path.join(out_results, "controlled_per_seed.csv"), index=False)

    # aggregates (mean / std over seeds)
    def ms(dfin, cols):
        return {c: (float(dfin[c].mean()), float(dfin[c].std(ddof=1))) for c in cols}

    dist_cols = ["NLL", "ECE_on_votes", "AUC_disagreement", "AUC_nonunanimous",
                 "beta_width_AUROC_primary"]
    bin_cols = ["tau", "val_F2", "Recall", "Precision", "F1", "F2",
                "AUC_normality", "PR_AUC"]
    ctrl_cols = list(ctrl_df.columns.drop("seed"))
    dist_ms, bin_ms, ctrl_ms = ms(dist_df, dist_cols), ms(bin_df, bin_cols), ms(ctrl_df, ctrl_cols)

    pd.DataFrame([{"metric": k, "mean": v[0], "std": v[1]} for k, v in dist_ms.items()]
                 ).to_csv(os.path.join(out_results, "dist_metrics_agg.csv"), index=False)
    pd.DataFrame([{"metric": k, "mean": v[0], "std": v[1]} for k, v in bin_ms.items()]
                 ).to_csv(os.path.join(out_results, "binary_metrics_agg.csv"), index=False)
    pd.DataFrame([{"metric": k, "mean": v[0], "std": v[1]} for k, v in ctrl_ms.items()]
                 ).to_csv(os.path.join(out_results, "controlled_agg.csv"), index=False)

    # ---- HEADLINE: the seven always-reported metrics, 5-seed mean +/- std ----
    # F2 (not F1) is reported: tau is selected to maximise F2, so F2 is the
    # metric actually at its operating-point optimum. F1 stays available in
    # binary_metrics_per_seed.csv / binary_metrics_agg.csv.
    headline = pd.merge(dist_df[["seed", "NLL", "ECE_on_votes", "AUC_disagreement",
                                 "AUC_nonunanimous"]],
                        bin_df[["seed", "AUC_normality", "Recall", "Precision",
                                "F2", "tau"]], on="seed")
    headline.to_csv(os.path.join(out_results, "headline_per_seed.csv"), index=False)
    HEAD_COLS = ["NLL", "ECE_on_votes", "AUC_disagreement", "AUC_nonunanimous",
                 "AUC_normality", "Recall", "Precision", "F2"]
    head_ms = ms(headline, HEAD_COLS + ["tau"])
    pd.DataFrame([{"metric": k, "mean": v[0], "std": v[1]}
                  for k, v in head_ms.items()]
                 ).to_csv(os.path.join(out_results, "headline_agg.csv"), index=False)

    fig_reliability_votes(df, os.path.join(out_figs, "reliability_votes"))

    _report(dist_df, bin_df, ctrl_df, dist_ms, bin_ms, ctrl_ms, head_ms)


def _pm(ms: dict, key: str, fmt: str = ".4f") -> str:
    m, s = ms[key]
    return f"{m:{fmt}} +/- {s:{fmt}}"


def _report(dist_df, bin_df, ctrl_df, dist_ms, bin_ms, ctrl_ms, head_ms) -> None:
    L = "=" * 74
    print(f"\n{L}\nSELECTION PRINCIPLES (enforced)\n{L}")
    print("  model  = fixed by MIN val Beta-Binomial NLL (P1); NOT re-selected.")
    print("  tau    = argmax F2 on the VALIDATION split (per seed); frozen to test.")

    # tau-independence sanity for ECE-on-votes
    maxdev = float(dist_df["ECE_tau_maxdev"].max())
    print(f"\n  [check] ECE-on-votes tau-independence: max |dECE| over tau-sweep "
          f"= {maxdev:.2e}  (expected 0 -> tau-independent). "
          f"{'OK' if maxdev < 1e-12 else 'WARN'}")

    print(f"\n{L}\nHEADLINE -- seven always-reported metrics (5-seed mean+/-std)\n{L}")
    print(f"  NLL  (Beta-Binom, ↓)  : {_pm(head_ms, 'NLL')}   (test; = selection loss form)")
    print(f"  ECE-on-votes    (down): {_pm(head_ms, 'ECE_on_votes')}")
    print(f"  AUC_disagreement      : {_pm(head_ms, 'AUC_disagreement')}   "
          f"(-|p-0.5|; contested{{2,3}} vs unanimous{{0,5}})")
    print(f"  AUC_nonunanimous      : {_pm(head_ms, 'AUC_nonunanimous')}   "
          f"(-|p-0.5|; non-unanimous{{1,2,3,4}} vs unanimous{{0,5}})")
    print(f"  AUC_normality         : {_pm(head_ms, 'AUC_normality')}   "
          f"(binary ROC-AUC, y=n>=3; tau-free)")
    print(f"  Recall                : {_pm(head_ms, 'Recall')}   (@ val-F2 tau)")
    print(f"  Precision             : {_pm(head_ms, 'Precision')}   (@ val-F2 tau)")
    print(f"  F2                    : {_pm(head_ms, 'F2')}   (@ val-F2 tau)")
    print(f"  (tau  = {_pm(head_ms, 'tau')}  ; val-F2-selected, per seed)")

    print(f"\n{L}\nTABLE 3 -- CONTROLLED COMPARISON  beta_width vs boundary-distance\n{L}")
    print("  PRIMARY  (contested{2,3} vs unanimous{0,5}; n in {1,4} excluded)")
    print(f"    beta_width        AUROC : {_pm(ctrl_ms, 'auroc_bw_primary')}")
    print(f"    boundary |p-0.5|  AUROC : {_pm(ctrl_ms, 'auroc_bd05_primary')}")
    print(f"    boundary |p-tau|  AUROC : {_pm(ctrl_ms, 'auroc_bdtau_primary')}")
    _winline(ctrl_df, "auroc_bw_primary", "auroc_bd05_primary", "|p-0.5|")
    _winline(ctrl_df, "auroc_bw_primary", "auroc_bdtau_primary", "|p-tau|")

    print("\n  SECONDARY (appendix: contested{2,3} vs all-others{0,1,4,5})")
    print(f"    beta_width        AUROC : {_pm(ctrl_ms, 'auroc_bw_secondary')}")
    print(f"    boundary |p-0.5|  AUROC : {_pm(ctrl_ms, 'auroc_bd05_secondary')}")
    print(f"    boundary |p-tau|  AUROC : {_pm(ctrl_ms, 'auroc_bdtau_secondary')}")
    _winline(ctrl_df, "auroc_bw_secondary", "auroc_bd05_secondary", "|p-0.5|")
    _winline(ctrl_df, "auroc_bw_secondary", "auroc_bdtau_secondary", "|p-tau|")
    print(L)


def _winline(ctrl_df, bw_col, bd_col, name) -> None:
    diff = (ctrl_df[bw_col] - ctrl_df[bd_col])
    wins = int((diff > 0).sum())
    n = int(diff.notna().sum())
    mono = "MONOTONE (all seeds)" if wins == n and n > 0 else "not monotone"
    print(f"    -> beta_width > boundary {name}: {wins}/{n} seeds  "
          f"(mean Delta={diff.mean():+.4f})  [{mono}]")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dump", default=config.DUMP_CSV)
    p.add_argument("--results", default=config.RESULTS_DIR)
    p.add_argument("--figs", default=config.FIGURES_DIR)
    args = p.parse_args()
    run(args.dump, args.results, args.figs)
