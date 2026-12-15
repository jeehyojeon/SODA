"""Tiny numeric unit checks for the EXACT-spec pieces (run via `python test_units.py`)."""
from __future__ import annotations
# --- SODA release: put <repo>/soda (the core modules) on sys.path ---------
import os as _os, sys as _sys  # noqa: E402
_SODA = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "soda"))
if _SODA not in _sys.path:
    _sys.path.insert(0, _SODA)
# ---------------------------------------------------------------------------

import math

import numpy as np
import torch

from losses import BetaBinomialNLL, OrigFocalUWeightLoss, SoftBCELoss
from metrics import adjusted_recall, best_tau_f2, best_tau_f2_1se, f2_score


def test_adjusted_recall():
    # TP==0 -> 0
    assert adjusted_recall(np.array([1, 0]), np.array([0, 0])) == 0.0
    # recall=1, FP/TP = 1/1 -> 1/(1+1)=0.5
    y = np.array([1, 0]); yhat = np.array([1, 1])
    assert abs(adjusted_recall(y, yhat) - 0.5) < 1e-9
    # perfect -> recall^2/(1+0)=1
    assert abs(adjusted_recall(np.array([1, 0]), np.array([1, 0])) - 1.0) < 1e-9
    print("ok  adjusted_recall")


def test_f2():
    # P=R=1 -> 1
    assert abs(f2_score(np.array([1, 0]), np.array([1, 0])) - 1.0) < 1e-9
    print("ok  f2")


def test_best_tau_f2_ties_pick_smaller():
    # Separable scores: the selected tau must sit in the gap, and ties must
    # resolve to the SMALLER tau (documented convention, favours recall).
    s = np.array([0.05, 0.1, 0.15, 0.2, 0.75, 0.8, 0.85, 0.9])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    tau, f2 = best_tau_f2(s, y)
    assert abs(f2 - 1.0) < 1e-9
    assert 0.2 < tau < 0.75
    print("ok  best_tau_f2 tie-break")


def test_best_tau_f2_1se_sits_inside_band():
    # On a separable problem the 1-SE band is the whole indistinguishable gap,
    # so the returned tau must land inside it and still separate perfectly.
    s = np.array([0.05, 0.1, 0.15, 0.2, 0.75, 0.8, 0.85, 0.9])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    tau, f2, info = best_tau_f2_1se(s, y, n_boot=200, seed=0)
    assert info["band_lo"] <= tau <= info["band_hi"]
    assert info["band_width"] >= 0.0
    assert abs(f2 - 1.0) < 1e-9
    # deterministic for a fixed bootstrap seed
    assert best_tau_f2_1se(s, y, n_boot=200, seed=0)[0] == tau
    print("ok  best_tau_f2_1se band")


def test_best_tau_f2_1se_degenerate_inputs():
    # All-negative labels (SE undefined) and constant scores must not raise.
    s = np.array([0.3, 0.3, 0.3, 0.3])
    y = np.array([0, 0, 0, 0])
    tau, f2, info = best_tau_f2_1se(s, y, n_boot=50, seed=0)
    assert np.isfinite(tau) and f2 == 0.0 and info["se"] == 0.0
    print("ok  best_tau_f2_1se degenerate")


def test_beta_binomial():
    # Beta(1,1) is uniform => P(n) = 1/(K+1) for all n (Beta-Binomial uniform).
    loss = BetaBinomialNLL(k_votes=5)
    a = torch.ones(6); b = torch.ones(6)
    n = torch.arange(6)
    w = torch.ones(6)
    nll = loss(a, b, n, w).item()
    assert abs(nll - (-math.log(1.0 / 6.0))) < 1e-5, nll
    print("ok  beta-binomial (uniform prior)")


def test_orig_focal():
    # Manual single-instance focal value check.
    loss = OrigFocalUWeightLoss(gamma=6.0, alpha_normal=0.98,
                                u_weights=[3.5, 1, .3, .3, .4, .5])
    logit = torch.tensor([0.0])           # p = 0.5
    y = torch.tensor([1.0]); n = torch.tensor([5])
    got = loss(logit, y, n).item()
    p_t = 0.5
    # n=5 -> U-weight W[5]=0.5
    expected = 0.5 * (0.98 * (1 - p_t) ** 6 * -math.log(p_t))
    assert abs(got - expected) < 1e-6, (got, expected)
    print("ok  orig focal+Uweight")


def test_soft_bce():
    loss = SoftBCELoss(k_votes=5)
    logit = torch.tensor([0.0]); n = torch.tensor([3]); w = torch.tensor([2.0])
    got = loss(logit, n, w).item()
    q = 3 / 5
    expected = 2.0 * (-(q * math.log(0.5) + (1 - q) * math.log(0.5)))
    assert abs(got - expected) < 1e-6, (got, expected)
    print("ok  soft-bce")


if __name__ == "__main__":
    test_adjusted_recall()
    test_f2()
    test_beta_binomial()
    test_orig_focal()
    test_soft_bce()
    print("\nALL UNIT CHECKS PASSED")
