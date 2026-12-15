"""Disagreement score, review tiers and the Beta-Binomial vote distribution.

    python tests/test_disagreement.py   (or: python -m pytest tests)
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "soda"))

from disagreement import ambiguity_of, cuts_on_d_scale, disagreement_score, tertile_cuts  # noqa: E402


def test_score_range_and_shape():
    p = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    assert np.allclose(disagreement_score(p), [0.0, 0.5, 1.0, 0.5, 0.0])
    print("ok  d = 1 - 2|p - 1/2|")


def test_tiers_equivalent_on_d_scale():
    lo, hi = 0.4447, 0.4931
    d_warn, d_conf = cuts_on_d_scale(lo, hi)
    rng = np.random.default_rng(0)
    for p in rng.uniform(0, 1, 5000):
        t = ambiguity_of(abs(p - 0.5), lo, hi)
        d = float(disagreement_score(p))
        expect = "warning" if d > d_warn else ("confident" if d <= d_conf else "caution")
        assert t == expect, (p, t, expect)
    print("ok  tiers on |p-1/2| == tiers on d")


def test_tertile_cuts_are_order_statistics():
    v = [0.5, 0.1, 0.3, 0.2, 0.4, 0.0]
    assert tertile_cuts(v) == (0.2, 0.4)
    print("ok  tertile_cuts")


def test_vote_pmf_is_beta_binomial():
    from pipeline import vote_pmf   # needs torch / cv2 (soda.pipeline imports them)
    for a, b in [(1.0, 1.0), (0.3, 2.5), (8.0, 3.0)]:
        pmf = vote_pmf(a, b)
        assert abs(pmf.sum() - 1) < 1e-9
        assert abs((np.arange(6) * pmf).sum() / 5 - a / (a + b)) < 1e-9   # mean = p_hat
    assert np.allclose(vote_pmf(1.0, 1.0), np.full(6, 1 / 6))              # Beta(1,1) -> uniform
    print("ok  vote_pmf")


if __name__ == "__main__":
    test_score_range_and_shape()
    test_tiers_equivalent_on_d_scale()
    test_tertile_cuts_are_order_statistics()
    test_vote_pmf_is_beta_binomial()
