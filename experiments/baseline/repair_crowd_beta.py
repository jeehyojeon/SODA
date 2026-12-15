"""One-off repair of the crowd-method Beta fit in already-written dumps.

Background: ``common.crowd_pb_outputs`` used to pass ``var_n / K**2`` -- the
variance of the observed count over K -- into ``mean_match_beta`` as if it were
the variance of the LATENT rate.  ``eval_two_layer`` then scores the row with a
Beta-Binomial, which re-adds the Bernoulli sampling noise that ``var_n`` already
contained.  The result was a fit over-dispersed by exactly (2K-1)/K = 1.8 at
K=5, with s = alpha+beta pinned at K-1 = 4.  ``common.py`` is fixed; this script
repairs the dumps that were written before the fix so the published tables can
be regenerated without re-running inference.

Why no re-inference is needed
-----------------------------
The corrupted fit is an INVERTIBLE deterministic post-hoc transform of the
Poisson-Binomial moments, so those moments are exactly recoverable from what the
dump already stores:

    m      = alpha/(alpha+beta)                  (unchanged by the bug)
    s_old  = alpha+beta                          (pinned at K-1)
    var_n  = K**2 * m*(1-m) / (s_old + 1)        (the old code's rate_var * K**2)

Feeding ``var_n`` back through the corrected formula reproduces exactly what a
re-run of ``crowd_pb_outputs`` would emit.  The script asserts that the result
matches an independent closed-form check (Beta-Binomial NLL under the repaired
fit == Binomial NLL at p=m, which is what the degenerate fit must reduce to),
so a silent mis-repair cannot pass.

Only ``alpha``/``beta`` change.  ``score`` (= m), ``unc_native``, ``n``, and
every id column are untouched, so ECE-on-votes, AUC_disagreement and all binary
metrics are unaffected -- the NLL column is the only thing that moves.

Usage:
    python baseline/repair_crowd_beta.py            # dry run, prints the deltas
    python baseline/repair_crowd_beta.py --apply    # rewrite dumps (.bak kept)
"""
from __future__ import annotations
# --- SODA release: put <repo>/soda (the core modules) on sys.path ---------
import os as _os, sys as _sys  # noqa: E402
_SODA = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../..", "soda"))
if _SODA not in _sys.path:
    _sys.path.insert(0, _SODA)
# ---------------------------------------------------------------------------

import argparse
import glob
import os
import shutil
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_THIS)
for _p in (_PARENT, _THIS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
from scipy.special import gammaln

import common

K = 5
METHODS = ("crowd_layer", "confusion_matrix")
BACKUP_SUFFIX = ".prebugfix.bak"


def _bb_nll(alpha, beta, n, k: int = K) -> np.ndarray:
    n = np.asarray(n, dtype=float)
    lnB = lambda x, y: gammaln(x) + gammaln(y) - gammaln(x + y)
    log_comb = gammaln(k + 1) - gammaln(n + 1) - gammaln(k - n + 1)
    return -(log_comb + lnB(alpha + n, beta + (k - n)) - lnB(alpha, beta))


def _binom_nll(p, n, k: int = K) -> np.ndarray:
    n = np.asarray(n, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    log_comb = gammaln(k + 1) - gammaln(n + 1) - gammaln(k - n + 1)
    return -(log_comb + n * np.log(p) + (k - n) * np.log(1 - p))


def repair_frame(df: pd.DataFrame) -> tuple:
    """Return (repaired_df, was_already_repaired). Raises if the dump does not
    look like a pre-fix crowd dump."""
    a = df["alpha"].to_numpy(dtype=float)
    b = df["beta"].to_numpy(dtype=float)
    s_old = a + b
    m = a / s_old

    # ``mean_match_beta`` clamps to exactly s_max, so a repaired dump is
    # identifiable exactly rather than by a threshold.
    if np.allclose(s_old, 1e4):
        return df, True                      # already carries the degenerate fit

    # Correctness guard on the inversion.  Under the OLD formula
    #     s_old = m(1-m)*K**2/var_n - 1,
    # and a Poisson-Binomial always satisfies var_n <= K*m*(1-m), which is
    # exactly equivalent to s_old >= K-1.  s_old = K-1 is the floor, attained
    # when every annotator probability is equal; more spread p_j push s_old up.
    # Anything below the floor means the dump did not come from that formula.
    if s_old.min() < (K - 1.0) - 1e-6:
        raise SystemExit(
            f"s = alpha+beta below the Poisson-Binomial floor {K - 1}; "
            f"min={s_old.min():.4f} -- dump is not a pre-fix crowd dump, "
            "refusing to repair")
    if s_old.max() >= 1e4:
        raise SystemExit(
            f"s = alpha+beta hit the s_max clamp (max={s_old.max():.4g}); "
            "the old moments are not recoverable -- re-run inference instead")

    # Invert the old transform to recover the Poisson-Binomial count variance,
    # then re-fit through the corrected path.
    var_n = (K ** 2) * m * (1.0 - m) / (s_old + 1.0)
    rate_var = (var_n - K * m * (1.0 - m)) / (K * (K - 1.0))
    alpha_new, beta_new = common.mean_match_beta(m, rate_var)

    s_new = alpha_new + beta_new
    assert np.all(s_new > 1e3), f"repair did not degenerate: s={s_new[:5]}"
    assert np.allclose(alpha_new / s_new, m, atol=1e-6), "mean not preserved"

    # Independent check: the degenerate Beta-Binomial must reduce to
    # Binomial(K, m).  The comparison is made on the MEAN, which is the quantity
    # the tables actually publish.  At the s_max=1e4 clamp the residual
    # over-dispersion factor is 1 + (K-1)/(s+1) = 1.0004, so agreement is tight
    # in aggregate (~3e-4).  Individual instances can still differ by ~0.3 nats
    # where m is extreme and n is surprising (e.g. m=3e-4 with n=2): there both
    # models call the observation essentially impossible and merely disagree on
    # how impossible, which does not move any reported number.
    n = df["n"].to_numpy()
    bb, bn = _bb_nll(alpha_new, beta_new, n), _binom_nll(m, n)
    assert abs(float(bb.mean()) - float(bn.mean())) < 1e-3, (
        f"repaired fit does not reduce to Binomial(K,m): "
        f"mean BB {bb.mean():.6f} vs Binomial {bn.mean():.6f}")

    out = df.copy()
    out["alpha"] = alpha_new
    out["beta"] = beta_new
    return out, False


def process(path: str, apply: bool) -> dict:
    df = pd.read_csv(path)
    rep, already = repair_frame(df)
    test = df["split"] == "test"
    old_nll = float(np.mean(_bb_nll(df.loc[test, "alpha"].to_numpy(float),
                                    df.loc[test, "beta"].to_numpy(float),
                                    df.loc[test, "n"].to_numpy())))
    new_nll = float(np.mean(_bb_nll(rep.loc[test, "alpha"].to_numpy(float),
                                    rep.loc[test, "beta"].to_numpy(float),
                                    rep.loc[test, "n"].to_numpy())))
    if apply and not already:
        bak = path + BACKUP_SUFFIX
        if not os.path.exists(bak):
            shutil.copy2(path, bak)
        rep.to_csv(path, index=False)
    return {"path": os.path.relpath(path, _THIS), "already": already,
            "test_NLL_old": old_nll, "test_NLL_new": new_nll,
            "delta": new_nll - old_nll}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true",
                    help="rewrite the dumps (a .prebugfix.bak copy is kept)")
    args = ap.parse_args()

    targets = []
    for tree in sorted(glob.glob(os.path.join(_THIS, "outputs*"))):
        for method in METHODS:
            mdir = os.path.join(tree, method)
            if not os.path.isdir(mdir):
                continue
            targets += sorted(glob.glob(os.path.join(mdir, "dump*.csv")))

    rows = [process(p, args.apply) for p in targets]
    out = pd.DataFrame(rows)
    mode = "APPLIED" if args.apply else "DRY RUN (pass --apply to write)"
    print(f"\n=== crowd Beta-fit repair -- {mode} ===")
    print(out.to_string(index=False))
    if not args.apply:
        print("\nNothing written.")


if __name__ == "__main__":
    main()
