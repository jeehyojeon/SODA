"""Fast unit checks for the baseline plumbing (no training).

    python baseline/test_units.py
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

import common


def test_pb_pmf_sums_to_one():
    for p in ([.9, .9, .1, .1, .1], [.42] * 5, [0, 0, 0, 0, 0], [1, 1, 1, 1, 1]):
        pmf = common.poisson_binomial_pmf(p)
        assert abs(pmf.sum() - 1.0) < 1e-9, (p, pmf.sum())
        assert len(pmf) == len(p) + 1


def test_pb_contested_ranks_split_above_consensus():
    # confident 2:3 split = high disagreement; near-consensus = low.
    split = common.pb_contested_prob([.9, .9, .1, .1, .1])
    consensus = common.pb_contested_prob([.95, .95, .9, .9, .95])
    assert split > consensus, (split, consensus)
    # and variance would MIS-rank: all-ambiguous var > confident-split var
    def var(p):
        p = np.array(p); return float((p * (1 - p)).sum())
    assert var([.42] * 5) > var([.9, .9, .1, .1, .1])


def test_pb_degenerate():
    assert common.poisson_binomial_pmf([1, 1, 1, 1, 1])[-1] == 1.0
    assert common.poisson_binomial_pmf([0, 0, 0, 0, 0])[0] == 1.0


def test_crowd_pb_outputs_shapes():
    p = np.array([[.9, .9, .1, .1, .1], [.2, .2, .2, .2, .2]])
    score, alpha, beta, unc = common.crowd_pb_outputs(p)
    assert score.shape == alpha.shape == beta.shape == unc.shape == (2,)
    assert np.all(alpha > 0) and np.all(beta > 0)
    assert np.isclose(score[0], 0.42)          # mean rate = 2.1/5


def test_mean_match_beta_recovers_mean():
    a, b = common.mean_match_beta(np.array([0.3]), np.array([0.02]))
    assert abs(a[0] / (a[0] + b[0]) - 0.3) < 1e-6


def test_crowd_pb_beta_does_not_double_count_sampling_noise():
    """Regression guard for the 2026-07-20 over-dispersion bug.

    A Poisson-Binomial is never over-dispersed relative to a Binomial, so the
    Beta fitted for the NLL column must degenerate (s = alpha+beta -> s_max),
    making the Beta-Binomial numerically a Binomial(K, m).  The old code passed
    ``var_n / K**2`` as if it were Var[p], which pinned s at K-1 = 4 and
    inflated the count variance by (2K-1)/K = 1.8.
    """
    K = 5
    p = np.array([[0.42] * K,                    # equal p_j: PB == Binomial
                  [0.9, 0.9, 0.1, 0.1, 0.1]])    # spread p_j: PB under-dispersed
    score, alpha, beta, _ = common.crowd_pb_outputs(p)
    s = alpha + beta
    assert np.all(s > 1e3), f"Beta must degenerate for a PB target, got s={s}"

    # The fitted Beta-Binomial's count variance must not exceed the Binomial
    # ceiling K*m*(1-m); the buggy version sat at 1.8x the PB variance.
    m = score
    var_bb = K * m * (1 - m) * (1 + (K - 1) / (s + 1))
    var_binom = K * m * (1 - m)
    assert np.all(var_bb <= var_binom * 1.01), (
        f"over-dispersed fit: {var_bb} vs binomial ceiling {var_binom}")


def test_annotator_dataset_votes():
    import config
    from data import scan_split
    insts = scan_split(config.SPLIT_DIRS["test"])[:20]
    if not insts:
        return
    ds = common.AnnotatorCropDataset(insts, img_size=224, augment=False,
                                     disk_cache=None)
    for i in range(min(5, len(ds))):
        item = ds[i]
        assert item["votes"].shape == (5,)
        assert int(item["votes"].sum().item()) == int(item["n"].item())


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn(); print(f"ok  {fn.__name__}")
    print(f"\nAll {len(fns)} unit checks passed.")
