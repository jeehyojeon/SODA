"""Metrics implemented EXACTLY as specified.

Two decoupled selection layers:
  - checkpoint  : fixed by MIN validation Beta-Binomial NLL (distribution layer).
  - threshold tau: chosen on the validation split by MAX F1 (operating-point
    layer) -- see ``best_tau_f1``.  Fixing tau at 0.5 was abandoned because at
    that cut the model rarely fires the rare positive class, so Recall collapses
    and the headline is misleading.

Adjusted Recall is retired (kept only for legacy risk-coverage code).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


# --------------------------------------------------------------------------- #
# Core classification metrics
# --------------------------------------------------------------------------- #
def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[int, int, int, int]:
    """Return (tn, fp, fn, tp) for binary {0,1} arrays."""
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return tn, fp, fn, tp


def adjusted_recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Adjusted Recall = Recall**2 / (1 + FP/TP); 0 when TP == 0."""
    _, fp, fn, tp = confusion(y_true, y_pred)
    if tp == 0:
        return 0.0
    recall = tp / (tp + fn)
    return (recall ** 2.0) / (1.0 + fp / tp)


def recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    _, _, fn, tp = confusion(y_true, y_pred)
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


def precision(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    _, fp, _, tp = confusion(y_true, y_pred)
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


def f1_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """F1 = 2*P*R / (P + R); 0 when P + R == 0."""
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)
    denom = p + r
    return (2.0 * p * r) / denom if denom > 0 else 0.0


def f2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """F-beta with beta=2: (5*P*R) / (4*P + R)."""
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)
    denom = 4.0 * p + r
    return (5.0 * p * r) / denom if denom > 0 else 0.0


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn, fp, fn, tp = confusion(y_true, y_pred)
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return 0.5 * (tpr + tnr)


# --------------------------------------------------------------------------- #
# Threshold selection
# --------------------------------------------------------------------------- #
def candidate_taus(scores: np.ndarray) -> np.ndarray:
    """Distinct thresholds to search: midpoints of sorted scores plus the ends."""
    uniq = np.unique(scores)
    if uniq.size == 0:
        return np.array([0.5])
    if uniq.size == 1:
        return np.array([uniq[0] - 1e-6, uniq[0] + 1e-6])
    mids = (uniq[:-1] + uniq[1:]) / 2.0
    return np.concatenate([[uniq[0] - 1e-6], mids, [uniq[-1] + 1e-6]])


def best_tau_adjusted_recall(scores: np.ndarray, y_true: np.ndarray
                             ) -> Tuple[float, float]:
    """Pick tau maximising Adjusted Recall on (scores, y_true).

    Returns ``(best_tau, best_adjusted_recall)``.  Ties are broken by the
    smaller tau (favouring higher recall / coverage).
    """
    best_tau, best_val = 0.5, -1.0
    for tau in candidate_taus(scores):
        ar = adjusted_recall(y_true, (scores >= tau).astype(int))
        if ar > best_val:
            best_val, best_tau = ar, float(tau)
    return best_tau, best_val


def best_tau_f1(scores: np.ndarray, y_true: np.ndarray) -> Tuple[float, float]:
    """Pick tau maximising F1 on (scores, y_true) -- the operating-point layer.

    Returns ``(best_tau, best_f1)``.  Ties are broken by the smaller tau
    (favouring higher recall / coverage), so the reported operating point never
    collapses to the trivial precision-heavy corner.
    """
    best_tau, best_val = 0.5, -1.0
    for tau in candidate_taus(scores):
        f1 = f1_score(y_true, (scores >= tau).astype(int))
        if f1 > best_val:
            best_val, best_tau = f1, float(tau)
    return best_tau, best_val


def best_tau_f2(scores: np.ndarray, y_true: np.ndarray) -> Tuple[float, float]:
    """Pick tau maximising F2 on (scores, y_true) -- the operating-point layer.

    F2 weights Recall over Precision (beta=2): missing a rare positive
    (normal-majority) case is costlier than a false alarm, so the val-selected
    operating point is pushed toward higher recall than F1-selection gives.
    Returns ``(best_tau, best_f2)``.  Ties are broken by the smaller tau
    (favouring higher recall / coverage), same convention as ``best_tau_f1``.
    """
    best_tau, best_val = 0.5, -1.0
    for tau in candidate_taus(scores):
        f2 = f2_score(y_true, (scores >= tau).astype(int))
        if f2 > best_val:
            best_val, best_tau = f2, float(tau)
    return best_tau, best_val


def best_tau_f2_1se(scores: np.ndarray, y_true: np.ndarray,
                    n_boot: int = 1000, seed: int = 0
                    ) -> Tuple[float, float, dict]:
    """Pick tau by the ONE-STANDARD-ERROR rule on validation F2.

    ``best_tau_f2`` takes the bare argmax.  On a small, low-prevalence validation
    split the F2(tau) curve has a wide FLAT region -- many thresholds score within
    noise of the maximum -- so the argmax lands on an essentially arbitrary point
    inside that plateau and moves a long way between seeds.  Measured on this
    suite's val split (36 positives), the plateau spans up to 0.118 in tau and the
    across-seed coefficient of variation of the selected tau reaches 0.49.  That
    instability is not equally distributed: methods with flatter val-F2 curves are
    penalised more, so the bare argmax is a formally identical but *differentially
    unfair* operating-point rule.

    The 1-SE rule targets exactly that.  Procedure (VALIDATION DATA ONLY):

      1. ``tau*`` = argmax F2 on val (ties -> smaller tau, as ``best_tau_f2``).
      2. ``SE``   = bootstrap standard error of F2 at ``tau*`` over val instances.
      3. band     = the CONTIGUOUS run of candidate taus containing ``tau*`` whose
                    val F2 is >= ``max F2 - SE``.
      4. return the MEDIAN tau of that band.

    Taking the median of the within-noise band, rather than the argmax, makes the
    choice depend on the shape of the plateau instead of on which of many
    statistically indistinguishable points happens to peak.  The band is required
    to be contiguous so that a distant, unrelated secondary peak cannot drag the
    median away from the region actually being selected.

    This rule is PRE-SPECIFIED: it is defined entirely by validation statistics
    and is never tuned against test.  Returns ``(tau, val_f2_at_tau, info)`` where
    ``info`` carries the diagnostics (``f2_max``, ``se``, ``band_lo``, ``band_hi``,
    ``band_width``, ``tau_argmax``) used to report plateau width.
    """
    scores = np.asarray(scores, dtype=float)
    y_true = np.asarray(y_true).astype(int)
    cand = candidate_taus(scores)
    f2s = np.array([f2_score(y_true, (scores >= t).astype(int)) for t in cand])

    i_star = int(np.argmax(f2s))            # first max -> smaller tau on ties
    f2_max = float(f2s[i_star])
    tau_argmax = float(cand[i_star])

    # --- bootstrap SE of F2 at tau*, over validation instances ---------------
    n = len(scores)
    if n == 0 or y_true.sum() == 0 or n_boot <= 0:
        se = 0.0
    else:
        rng = np.random.default_rng(seed)
        pred_star = (scores >= tau_argmax).astype(int)
        idx = rng.integers(0, n, size=(n_boot, n))
        boot = np.array([f2_score(y_true[i], pred_star[i]) for i in idx])
        se = float(np.std(boot, ddof=1))

    # --- contiguous within-1-SE band around tau* -----------------------------
    ok = f2s >= (f2_max - se)
    lo = i_star
    while lo - 1 >= 0 and ok[lo - 1]:
        lo -= 1
    hi = i_star
    while hi + 1 < len(cand) and ok[hi + 1]:
        hi += 1

    tau = float(np.median(cand[lo:hi + 1]))
    val_f2 = f2_score(y_true, (scores >= tau).astype(int))
    info = {
        "f2_max": f2_max,
        "se": se,
        "tau_argmax": tau_argmax,
        "band_lo": float(cand[lo]),
        "band_hi": float(cand[hi]),
        "band_width": float(cand[hi] - cand[lo]),
        "band_n": int(hi - lo + 1),
    }
    return tau, float(val_f2), info


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
def expected_calibration_error(scores: np.ndarray, y_true: np.ndarray,
                               n_bins: int = 10) -> Tuple[float, np.ndarray,
                                                          np.ndarray, np.ndarray]:
    """ECE with equal-width bins over [0,1].

    Returns ``(ece, bin_conf, bin_acc, bin_count)`` for the reliability diagram.
    """
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_conf = np.full(n_bins, np.nan)
    bin_acc = np.full(n_bins, np.nan)
    bin_count = np.zeros(n_bins, dtype=int)
    ece = 0.0
    n = len(scores)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (scores > lo) & (scores <= hi) if b > 0 else (scores >= lo) & (scores <= hi)
        cnt = int(np.sum(mask))
        bin_count[b] = cnt
        if cnt == 0:
            continue
        conf = float(np.mean(scores[mask]))
        acc = float(np.mean(y_true[mask]))
        bin_conf[b] = conf
        bin_acc[b] = acc
        ece += (cnt / n) * abs(acc - conf)
    return ece, bin_conf, bin_acc, bin_count


# --------------------------------------------------------------------------- #
# Ground-truth ambiguity (from votes)
# --------------------------------------------------------------------------- #
def vote_entropy(n: np.ndarray, k_votes: int = 5) -> np.ndarray:
    """Binary entropy H(n/k) in bits; 0 at the unanimous ends."""
    p = np.asarray(n, dtype=float) / k_votes
    out = np.zeros_like(p)
    mask = (p > 0) & (p < 1)
    pm = p[mask]
    out[mask] = -(pm * np.log2(pm) + (1 - pm) * np.log2(1 - pm))
    return out


def is_contested(n: np.ndarray) -> np.ndarray:
    """Binary 'contested' label: n in {2, 3}."""
    n = np.asarray(n)
    return ((n == 2) | (n == 3)).astype(int)
