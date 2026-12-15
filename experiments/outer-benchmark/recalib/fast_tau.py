"""O(n log n) drop-in for ``metrics.best_tau_f2``.

``metrics.best_tau_f2`` rescans every instance at every candidate threshold
(O(n^2)); the recalibration sweep calls it ~10^4 times on n up to 2026, which is
too slow.  This computes the same quantity by sorting once and sweeping
cumulative TP/PP counts.

Identical by construction, including the tie-break: ``metrics.candidate_taus``
returns thresholds in ASCENDING order and ``best_tau_f2`` keeps the first strict
maximum, i.e. the smallest tau; ``np.argmax`` on the same ordering does the same.
``verify()`` asserts the equivalence on real data.
"""
from __future__ import annotations
# --- SODA release: put <repo>/soda (the core modules) on sys.path ---------
import os as _os, sys as _sys  # noqa: E402
_SODA = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..", "soda"))
if _SODA not in _sys.path:
    _sys.path.insert(0, _SODA)
# ---------------------------------------------------------------------------

import numpy as np


def best_tau_f2_fast(scores: np.ndarray, y_true: np.ndarray):
    """Return ``(best_tau, best_f2)`` maximising F2 = 5TP / (4P + PP)."""
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y_true).astype(int)

    uniq, inv = np.unique(scores, return_inverse=True)
    m = uniq.size
    if m == 0:
        return 0.5, 0.0
    if m == 1:
        cand = np.array([uniq[0] - 1e-6, uniq[0] + 1e-6])
    else:
        mids = (uniq[:-1] + uniq[1:]) / 2.0
        cand = np.concatenate([[uniq[0] - 1e-6], mids, [uniq[-1] + 1e-6]])

    # counts per unique value, then suffix sums = "predict top (m-k) uniques"
    pos_per = np.bincount(inv, weights=y, minlength=m)
    tot_per = np.bincount(inv, minlength=m)
    tp = np.concatenate([[0.0], np.cumsum(pos_per[::-1])])[::-1]   # len m+1, tp[k]
    pp = np.concatenate([[0.0], np.cumsum(tot_per[::-1])])[::-1]

    P = float(y.sum())
    denom = 4.0 * P + pp
    f2 = np.where(denom > 0, 5.0 * tp / np.where(denom > 0, denom, 1.0), 0.0)

    if m == 1:                      # cand has 2 entries; f2 has 2 (k=0,1)
        f2 = f2[:2]
    i = int(np.argmax(f2))
    return float(cand[i]), float(f2[i])


def verify(scores: np.ndarray, y_true: np.ndarray, atol: float = 1e-9) -> bool:
    """Assert agreement with the canonical implementation."""
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))))
    from metrics import best_tau_f2
    t_ref, f_ref = best_tau_f2(scores, y_true)
    t_new, f_new = best_tau_f2_fast(scores, y_true)
    assert abs(f_ref - f_new) < atol, f"F2 mismatch: {f_ref} vs {f_new}"
    assert abs(t_ref - t_new) < atol, f"tau mismatch: {t_ref} vs {t_new}"
    return True
