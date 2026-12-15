"""Is the learned dispersion s = alpha+beta usable as a TRIAGE signal?

Companion to ``interval_coverage.py``. That script establishes that the
rho-learned family predicts an honest interval *width*. This one asks the
separate operational question: does s_hat tell you WHICH instances to hand to a
human, beyond what p_hat already says?

Motivated by a proposal to replace the incumbent tier signal
``d(x) = -|p-0.5|`` with a genuinely Beta-Binomial functional, either

    candidate A:  u(x) = U - L, the width of a central credible interval on n
    candidate B:  D(x) = P(2 <= n <= 3)   ("probability of being contested")

Three tests, in the order that matters -- each explains the one above it:

  1. RELABELING CHECK. Spearman rank correlation of each candidate against
     -|p-0.5|. Any candidate at ~1.0 cannot produce a different deferral curve
     and must not be run through risk_coverage.py. Also counts distinct values,
     since a discrete 6-point support makes interval width heavily tied.
  2. STRATIFIED AUC. Bin on p_hat (equal-count), then ask whether s_hat
     separates non-unanimous from unanimous instances WITHIN a bin. Null is
     0.5; permutation test shuffles s_hat within strata.
  3. NESTED LRT. y_dis ~ f(p) vs f(p, s) by logistic regression, where f(p)
     spans {|p-0.5|, logit p, (logit p)^2} so that s cannot win merely by
     proxying curvature in p. Reports the chi2 LRT and, more honestly, 5-fold
     CV AUROC of both models.

The same trap this guards against already bit crowd_layer/confusion_matrix,
whose beta_width was a bit-identical relabeling of boundary distance.

Dumps only, no retraining. Writes results/ds_*.csv.

Reproduce:
    python experiments/risk-coverage/dispersion_signal_probe.py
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
import warnings

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_THIS_DIR)
for _p in (_PARENT, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
from scipy.stats import betabinom, chi2, rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from risk_coverage import (
    DEFAULT_HEADLINE_DUMP, RESULTS_DIR, _test_arrays, load_beta, taus_per_seed)

warnings.filterwarnings("ignore", category=FutureWarning)

K = 5                     # annotators per instance
N_P_BINS = 10             # equal-count strata on p_hat
N_PERM = 2000             # within-stratum permutations
N_CV_FOLDS = 5
EPS = 1e-6
RNG_SEED = 0


# --------------------------------------------------------------------------- #
# Signals
# --------------------------------------------------------------------------- #
def pmf_matrix(alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """(N, K+1) Beta-Binomial pmf over vote counts n = 0..K."""
    ks = np.arange(K + 1)[None, :]
    return betabinom.pmf(ks, K, alpha[:, None], beta[:, None])


def central_interval_width(pmf: np.ndarray, level: float) -> np.ndarray:
    """Width U-L of the equal-tailed central interval on n at `level`.

    Same convention as interval_coverage.py: strip (1-level)/2 of mass from
    each tail. On a 6-point support this is coarse by construction -- that
    coarseness is the point of test 1.
    """
    cdf = np.cumsum(pmf, axis=1)
    lo, hi = (1.0 - level) / 2.0, 1.0 - (1.0 - level) / 2.0
    L = np.argmax(cdf >= lo, axis=1)
    U = np.argmax(cdf >= hi, axis=1)
    return (U - L).astype(float)


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def auc(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney AUC; nan when a class is absent."""
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def stratified_auc(y: np.ndarray, s: np.ndarray, strata: np.ndarray) -> float:
    """AUC pooled over strata, weighted by each stratum's discordant pairs."""
    num = den = 0.0
    for b in np.unique(strata):
        m = strata == b
        a = auc(y[m], s[m])
        if np.isnan(a):
            continue
        w = (y[m] == 1).sum() * (y[m] == 0).sum()
        num, den = num + a * w, den + w
    return num / den if den > 0 else np.nan


def partial_spearman(x, y, z) -> float:
    """Spearman(x, y) controlling for z, via residuals of a rank regression."""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    return spearmanr(res(rx), res(ry))[0]


def design(p: np.ndarray, s: np.ndarray, with_s: bool) -> np.ndarray:
    """f(p) spans |p-0.5|, logit p and its square, so s cannot win the LRT by
    standing in for unmodelled curvature in p."""
    lg = np.log((p + EPS) / (1 - p + EPS))
    cols = [np.abs(p - 0.5), lg, lg ** 2]
    if with_s:
        cols += [s, np.log(s), s * np.abs(p - 0.5)]
    return np.column_stack(cols)


def _fit_loglik(X: np.ndarray, y: np.ndarray) -> float:
    Xs = StandardScaler().fit_transform(X)
    ph = LogisticRegression(penalty=None, max_iter=5000).fit(Xs, y).predict_proba(Xs)[:, 1]
    ph = np.clip(ph, 1e-12, 1 - 1e-12)
    return float(np.sum(y * np.log(ph) + (1 - y) * np.log(1 - ph)))


def _cv_auc(X: np.ndarray, y: np.ndarray, seed: int) -> float:
    Xs = StandardScaler().fit_transform(X)
    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(N_CV_FOLDS, shuffle=True, random_state=seed).split(Xs, y):
        oof[te] = LogisticRegression(penalty=None, max_iter=5000).fit(
            Xs[tr], y[tr]).predict_proba(Xs[te])[:, 1]
    return roc_auc_score(y, oof)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    rng = np.random.default_rng(RNG_SEED)
    df = load_beta(DEFAULT_HEADLINE_DUMP)
    taus = taus_per_seed(df)

    relabel, resid, lrt = [], [], []

    for seed in sorted(taus):
        t = _test_arrays(df, seed)
        alpha, beta = t["alpha"].to_numpy(), t["beta"].to_numpy()
        n = t["n"].to_numpy()
        p, s = alpha / (alpha + beta), alpha + beta
        pmf = pmf_matrix(alpha, beta)
        d_incumbent = -np.abs(p - 0.5)

        # -- test 1: is the candidate a relabeling of the incumbent? --------- #
        candidates = {
            "u_width90": central_interval_width(pmf, 0.90),
            "u_width50": central_interval_width(pmf, 0.50),
            "D_P(2<=n<=3)": pmf[:, 2] + pmf[:, 3],
            "D_P(1<=n<=4)": pmf[:, 1:5].sum(axis=1),
        }
        for name, sig in candidates.items():
            relabel.append({
                "seed": seed, "signal": name,
                "spearman_vs_bd05": spearmanr(d_incumbent, sig)[0],
                "n_distinct_values": len(np.unique(sig)),
                "n_instances": len(sig),
            })

        # -- test 2: does s_hat survive conditioning on p_hat? --------------- #
        y_nonunan = ((n >= 1) & (n <= 4)).astype(int)
        contested = np.where((n >= 2) & (n <= 3), 1,
                             np.where((n == 0) | (n == 5), 0, -1))

        edges = np.quantile(p, np.linspace(0, 1, N_P_BINS + 1))
        edges[0], edges[-1] = -np.inf, np.inf
        strata = np.digitize(p, edges[1:-1])

        a_strat = stratified_auc(y_nonunan, s, strata)
        null = np.empty(N_PERM)
        for i in range(N_PERM):
            sp = s.copy()
            for b in np.unique(strata):
                m = strata == b
                sp[m] = rng.permutation(sp[m])
            null[i] = stratified_auc(y_nonunan, sp, strata)

        m_c = contested >= 0
        resid.append({
            "seed": seed,
            "AUC_s_marginal": auc(y_nonunan, s),
            "AUC_s_given_p": a_strat,
            "perm_p": float((np.abs(null - 0.5) >= abs(a_strat - 0.5)).mean()),
            "AUC_s_given_p_contested": stratified_auc(contested[m_c], s[m_c], strata[m_c]),
            "partial_spearman_s_ydis_given_p": partial_spearman(s, y_nonunan, p),
            "AUC_bd05_reference": auc(y_nonunan, d_incumbent),
            "s_mean": s.mean(), "s_cv": s.std() / s.mean(),
            "s_min": s.min(), "s_max": s.max(),
        })

        # -- test 3: nested LRT + out-of-sample CV AUROC --------------------- #
        for target, lo, hi in (("nonunanimous_1to4", 1, 4), ("contested_2to3", 2, 3)):
            y = ((n >= lo) & (n <= hi)).astype(int)
            X0, X1 = design(p, s, False), design(p, s, True)
            lr = 2 * (_fit_loglik(X1, y) - _fit_loglik(X0, y))
            dof = X1.shape[1] - X0.shape[1]
            a0, a1 = _cv_auc(X0, y, seed), _cv_auc(X1, y, seed)
            lrt.append({
                "seed": seed, "target": target, "n_pos": int(y.sum()),
                "LR_stat": lr, "df": dof, "p_chi2": float(chi2.sf(max(lr, 0.0), dof)),
                "cvAUC_p_only": a0, "cvAUC_p_plus_s": a1, "cvAUC_delta": a1 - a0,
            })

    relabel_df = pd.DataFrame(relabel)
    resid_df = pd.DataFrame(resid)
    lrt_df = pd.DataFrame(lrt)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    relabel_df.to_csv(os.path.join(RESULTS_DIR, "ds_relabeling_per_seed.csv"), index=False)
    resid_df.to_csv(os.path.join(RESULTS_DIR, "ds_s_given_p_per_seed.csv"), index=False)
    lrt_df.to_csv(os.path.join(RESULTS_DIR, "ds_lrt_per_seed.csv"), index=False)

    fmt = lambda v: f"{v:.4f}"
    pd.set_option("display.width", 220)

    print("=" * 78)
    print("TEST 1  Are the proposed signals relabelings of d(x) = -|p-0.5|?")
    print("=" * 78)
    print(relabel_df.groupby("signal").agg(
        spearman_mean=("spearman_vs_bd05", "mean"),
        spearman_std=("spearman_vs_bd05", "std"),
        distinct_values=("n_distinct_values", "max"),
    ).to_string(float_format=fmt))
    print("\n  Spearman ~1.0 => identical ranking => identical deferral curve.")

    print("\n" + "=" * 78)
    print("TEST 2  Does s_hat separate disagreement WITHIN p_hat strata?")
    print("=" * 78)
    print(resid_df.to_string(index=False, float_format=fmt))
    print("\n  mean over seeds:")
    print(resid_df.drop(columns=["seed"]).mean().to_frame("mean").to_string(float_format=fmt))

    print("\n" + "=" * 78)
    print("TEST 3  Nested LRT: y_dis ~ f(p) vs f(p, s)")
    print("=" * 78)
    print(lrt_df.groupby("target")[
        ["LR_stat", "p_chi2", "cvAUC_p_only", "cvAUC_p_plus_s", "cvAUC_delta"]
    ].mean().to_string(float_format=fmt))
    n_sig = int((lrt_df["p_chi2"] < 0.05).sum())
    n_cv_up = int((lrt_df["cvAUC_delta"] > 0).sum())
    print(f"\n  seed x target with LRT p < 0.05 : {n_sig} / {len(lrt_df)}")
    print(f"  seed x target where adding s RAISES CV AUROC : {n_cv_up} / {len(lrt_df)}")
    print(f"\nWrote 3 CSVs to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
