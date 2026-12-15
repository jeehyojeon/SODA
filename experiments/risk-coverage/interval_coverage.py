"""Prediction-interval coverage: is the predicted vote-count distribution honest?

Each instance has 5 annotator votes, so every model implicitly predicts a
distribution over the vote count n in {0..5}. Take its central prediction
interval at nominal level c and count how often the OBSERVED n falls inside.

    empirical ~= nominal  -> the distribution's width is honest
    empirical <  nominal  -> overconfident, intervals too narrow
    empirical >  nominal  -> underconfident / over-wide intervals

WHY THIS IS THE RIGHT TEST
--------------------------
The two model families differ at exactly one mathematical point, and this is
the only diagnostic in the repo that touches it:

  Binomial (rho = 0 FORCED)   n ~ Binomial(5, p).  Variance is pinned at
      5p(1-p); the model CANNOT learn the spread from data. Structurally
      unable to widen its intervals.  [constant, mean_reg, soft_label,
      temperature]
  Beta-Binomial (rho LEARNED) n ~ BetaBinom(5, alpha, beta).  Overdispersion
      rho = 1/(alpha+beta+1) is a free, learned quantity, so the width is
      fit to the data.  [SODA, deep_ensemble, evidential, mc_dropout]

A THIRD family had to be split out (``PB_FAMILY``): crowd_layer and
confusion_matrix look Beta-Binomial but their rho is PINNED at 0.2 -- see the
``PB_MOMENT_MATCH`` comment below. A structural constant is not a learned
dispersion, so they are evidence for neither side and are reported separately.

Family assignment is AUTO-DETECTED: first the repo's own rule
(``eval_two_layer.py:163``: alpha/beta finite => beta head), then a
coefficient-of-variation test on rho to catch the pinned case. The two
predictive PMFs are exactly the ones ``eval_two_layer`` already scores NLL
with (``beta_binomial_nll`` / ``binomial_nll``). So an interval built here is
built from the same distribution the published NLL grades.

Testing all 10 systems grouped by family is far stronger than a
SODA-vs-soft_label pair: the claim is STRUCTURAL (about rho), so it should
hold family-wide or not at all.

DISCRETENESS: READ THE TABLE WITH THE SELF-MASS COLUMN
-----------------------------------------------------
n has only 6 support points, so an equal-tailed discrete interval essentially
never carries exactly the nominal mass -- it is CONSERVATIVE by construction
(P(L<=n<=U) >= c). With a confident model, P(n=0) alone can exceed 0.95, so
even the nominal-50% interval is {0} and carries ~95% mass. That is a fact
about the support, NOT about the model, and it will swamp the rho effect if
read naively.

So every table carries three numbers, not one:
    nominal      -- the level asked for
    self_mass    -- the mass the model's OWN distribution puts in the interval
                    it just produced (what the model actually claims)
    empirical    -- how often the observed n landed inside
The honest calibration gap is ``empirical - self_mass``. ``nominal`` vs
``empirical`` is what was requested and is reported, but the discreteness
penalty lives entirely in ``self_mass - nominal``.

Mean interval WIDTH (U-L+1, in vote counts) is reported alongside: coverage
without sharpness is meaningless, since [0,5] covers 100% of the time.

RANDOMIZED PIT (the discreteness-free version)
----------------------------------------------
u = F(n-1) + v * P(n), with v ~ Uniform(0,1), is EXACTLY Uniform(0,1) when the
predictive distribution is correct, whatever the support granularity
(Dunn-Smyth randomized quantile residuals). Coverage computed from u is
therefore free of the conservatism above and is the sharp test of the same
question. Reported at the same four levels, plus a KS statistic against
uniformity.

Splits: TEST is primary (YOLO crops, the deployment condition). VAL (GT crops)
is reported too -- it costs nothing and the val->test gap separates
"miscalibrated" from "miscalibrated by the GT->YOLO shift".

No retraining: reads saved dumps only.

Outputs (risk-coverage/results/, risk-coverage/figures/):
    ic_coverage_per_seed.csv  -- (method, split, level, seed): empirical /
                                 self_mass / width / PIT coverage
    ic_coverage_agg.csv       -- mean/std over 5 seeds
    ic_family_agg.csv         -- the same, pooled by predictive family
    ic_dispersion_agg.csv     -- learned rho = 1/(alpha+beta+1) per method
    ic_pit_ks_agg.csv         -- KS statistic of the randomized PIT vs uniform
    ic_paired_soda_vs_soft.csv -- seed-paired SODA vs soft_label
    interval_coverage.png / .pdf

Findings are written up in ``performance_interval_coverage.md``.
"""
from __future__ import annotations
# --- SODA release: put <repo>/soda (the core modules) on sys.path ---------
import os as _os, sys as _sys  # noqa: E402
_SODA = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../..", "soda"))
if _SODA not in _sys.path:
    _sys.path.insert(0, _SODA)
# ---------------------------------------------------------------------------

import argparse
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_THIS_DIR)
for _p in (_PARENT, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats

from config import K_VOTES

plt.rcParams.update({"font.size": 13, "figure.dpi": 110})

DEFAULT_HEADLINE_DUMP = os.path.join(
    _PARENT, "ablation", "outputs_convnext_tiny_hp_sweep", "stage1",
    "lr2e-05_wd1e-04_img224", "dump.csv")
DEFAULT_BASELINE_ROOT = os.path.join(
    _PARENT, "baseline", "outputs_gt_train_yolo_test_convnext_tiny")
RESULTS_DIR = os.path.join(_THIS_DIR, "results")
FIGURES_DIR = os.path.join(_THIS_DIR, "figures")

LEVELS = (0.50, 0.80, 0.90, 0.95)
SPLITS = ("test", "val")
PIT_DRAWS = 20          # average the randomized PIT over this many draws
BETA_FAMILY = "Beta-Binomial (rho learned)"
BINOM_FAMILY = "Binomial (rho = 0 forced)"
PB_FAMILY = "Beta-Binomial (rho clamped to ~0 by PB moment-match)"

# crowd_layer / confusion_matrix reach BetaBinom via ``common.crowd_pb_outputs``,
# which moment-matches a Poisson-Binomial's RATE mean/var into a Beta.
#
# UPDATED 2026-07-20 after the crowd_pb_outputs variance fix.  The PRE-fix
# behaviour was alpha+beta = 4 analytically, i.e. rho pinned at 0.2 with wide,
# double-counted intervals.  Post-fix the matched quantity is Var[p] rather than
# var_n/K**2, and because a Poisson-Binomial is always UNDER-dispersed relative
# to a Binomial the solved Var[p] is always <= 0 and clamps, giving
# alpha+beta = s_max = 1e4 universally, i.e. rho ~ 1e-4.  Their predictive is now
# effectively Binomial(K, m) -- reached by a CLAMP, not by design.
#
# They are still split into their own family, but for a different reason than
# before: they are degenerate rather than differently-dispersed, so they are not
# evidence for or against the learned-rho claim either way.  Folding them into
# BINOM_FAMILY does not overturn that claim at the 80/90/95% levels, but it does
# flatten the 50% level to a tie -- so the family result is quoted from 80% up.
# Auto-detected by rho having zero spread (the CV test catches both regimes).
PB_MOMENT_MATCH = ("crowd_layer", "confusion_matrix")
RHO_CV_PINNED = 1e-3      # coefficient-of-variation cut separating pinned from learned rho

FAM_COL = {BETA_FAMILY: "tab:blue", BINOM_FAMILY: "tab:orange",
           PB_FAMILY: "tab:green"}


# --------------------------------------------------------------------------- #
# Predictive distributions -- identical branch to eval_two_layer.py:163
# --------------------------------------------------------------------------- #
def predictive_pmf(df: pd.DataFrame, k: int = K_VOTES):
    """Return (pmf [N x k+1], family). Beta head -> Beta-Binomial(k, a, b);
    sigmoid head -> Binomial(k, p). Same dispatch rule and same two
    distributions ``eval_two_layer`` scores NLL with."""
    alpha, beta = df["alpha"].to_numpy(float), df["beta"].to_numpy(float)
    is_beta = bool(np.isfinite(alpha).all() and np.isfinite(beta).all())
    ks = np.arange(k + 1)[None, :]
    if is_beta:
        pmf = stats.betabinom.pmf(ks, k, alpha[:, None], beta[:, None])
        return pmf, BETA_FAMILY
    p = np.clip(df["score"].to_numpy(float), 1e-7, 1 - 1e-7)
    pmf = stats.binom.pmf(ks, k, p[:, None])
    return pmf, BINOM_FAMILY


def equal_tailed_interval(pmf: np.ndarray, level: float):
    """Central (equal-tailed) discrete interval [L, U] with P(L<=n<=U) >= level.

    Drops at most (1-level)/2 mass from each tail:
        L = min{j : F(j) >  a2}      (so F(L-1) <= a2)
        U = min{j : F(j) >= 1 - a2}  (so 1-F(U) <= a2)
    Conservative by construction on a 6-point support -- see module docstring.
    """
    a2 = (1.0 - level) / 2.0
    cdf = np.cumsum(pmf, axis=1)
    cdf[:, -1] = 1.0                       # guard float drift
    L = np.argmax(cdf > a2, axis=1)
    U = np.argmax(cdf >= 1.0 - a2, axis=1)
    return L, U


def randomized_pit(pmf: np.ndarray, n: np.ndarray, rng) -> np.ndarray:
    """u = F(n-1) + v*P(n), v ~ U(0,1): exactly Uniform(0,1) under a correct
    predictive distribution, regardless of support granularity."""
    cdf = np.cumsum(pmf, axis=1)
    idx = np.arange(len(n))
    below = np.where(n > 0, cdf[idx, np.maximum(n - 1, 0)], 0.0)
    at = pmf[idx, n]
    return below + rng.random(len(n)) * at


# --------------------------------------------------------------------------- #
# Per-(method, split, seed) evaluation
# --------------------------------------------------------------------------- #
def eval_group(g: pd.DataFrame, rng) -> list:
    """One row per nominal level for a single (method, split, seed) group."""
    pmf, family = predictive_pmf(g)
    n = g["n"].to_numpy(int)
    idx = np.arange(len(n))

    # Randomized PIT, averaged over PIT_DRAWS draws to damp the auxiliary noise.
    pits = np.stack([randomized_pit(pmf, n, rng) for _ in range(PIT_DRAWS)])
    ks_stat = float(np.mean([stats.kstest(u, "uniform").statistic for u in pits]))

    recs = []
    for lv in LEVELS:
        L, U = equal_tailed_interval(pmf, lv)
        inside = (n >= L) & (n <= U)
        # Mass the model's own distribution assigns to the interval it produced.
        cdf = np.cumsum(pmf, axis=1)
        self_mass = cdf[idx, U] - np.where(L > 0, cdf[idx, np.maximum(L - 1, 0)], 0.0)
        a2 = (1.0 - lv) / 2.0
        pit_cov = float(np.mean((pits >= a2) & (pits <= 1.0 - a2)))
        recs.append({
            "family": family, "level": lv,
            "empirical": float(np.mean(inside)),
            "self_mass": float(np.mean(self_mass)),
            "width": float(np.mean(U - L + 1)),
            "pit_coverage": pit_cov,
            "ks_pit": ks_stat,
        })
    return recs


def _family_of(method: str, raw_family: str, disp: pd.DataFrame) -> str:
    """Demote a beta-family method to PB_FAMILY when its rho has NO spread --
    a pinned constant is not a learned dispersion. Auto-detected, then checked
    against the documented ``PB_MOMENT_MATCH`` list."""
    if raw_family != BETA_FAMILY:
        return raw_family
    row = disp[disp["method"] == method]
    if not row.empty and float(row["rho_cv"].iloc[0]) < RHO_CV_PINNED:
        assert method in PB_MOMENT_MATCH, (
            f"{method} has pinned rho but is not in PB_MOMENT_MATCH -- "
            "investigate before trusting its family label")
        return PB_FAMILY
    return raw_family


def collect(methods: dict, disp: pd.DataFrame, rng_seed: int = 20260720) -> pd.DataFrame:
    recs = []
    for method, dump in methods.items():
        df = pd.read_csv(dump)
        cond = list(pd.unique(df["condition"]))[0]
        df = df[(df["bbox_mode"] == "gt") & (df["condition"] == cond)]
        for split in SPLITS:
            for seed in sorted(int(s) for s in df["seed"].unique()):
                g = df[(df["split"] == split) & (df["seed"] == seed)]
                if g.empty:
                    continue
                rng = np.random.default_rng(rng_seed + seed)
                for r in eval_group(g, rng):
                    r["family"] = _family_of(method, r["family"], disp)
                    recs.append({"method": method, "split": split, "seed": seed,
                                 "n_instances": len(g), **r})
    return pd.DataFrame(recs)


def dispersion(methods: dict) -> pd.DataFrame:
    """Learned overdispersion rho = 1/(alpha+beta+1) per method (0 by
    construction for the Binomial family -- that is the whole point)."""
    recs = []
    for method, dump in methods.items():
        df = pd.read_csv(dump)
        cond = list(pd.unique(df["condition"]))[0]
        df = df[(df["bbox_mode"] == "gt") & (df["condition"] == cond)
                & (df["split"] == "test")]
        a, b = df["alpha"].to_numpy(float), df["beta"].to_numpy(float)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            recs.append({"method": method, "family": BINOM_FAMILY,
                         "rho_mean": 0.0, "rho_std": 0.0,
                         "conc_mean": float("nan")})
            continue
        rho = 1.0 / (a + b + 1.0)
        # Separation is unambiguous: CV ~ 2e-5 for the PB moment-match methods
        # (post-fix rho clamped at ~1e-4 to 5 significant figures) vs ~ 3e-1 for
        # methods that genuinely fit a per-instance width. Four orders of
        # magnitude. The CV test is agnostic to WHICH constant rho is pinned at,
        # so it survived the 2026-07-20 fix unchanged (0.2 -> 1e-4).
        cv = float(rho.std(ddof=1) / rho.mean())
        fam = BETA_FAMILY if cv >= RHO_CV_PINNED else PB_FAMILY
        recs.append({"method": method, "family": fam,
                     "rho_mean": float(rho.mean()), "rho_std": float(rho.std(ddof=1)),
                     "rho_cv": cv, "conc_mean": float((a + b).mean())})
    return pd.DataFrame(recs)


def _agg(df: pd.DataFrame, group, cols) -> pd.DataFrame:
    g = df.groupby(group)[list(cols)].agg(["mean", "std"])
    g.columns = [f"{c}_{stat}" for c, stat in g.columns]
    return g.reset_index()


def paired_pair(per_seed: pd.DataFrame, ref: str = "SODA",
                rival: str = "soft_label", split: str = "test") -> pd.DataFrame:
    """Seed-paired SODA vs soft_label at each level. Both models see the
    SAME instances with the same seeds, so this is a clean pairing. n=5 seeds
    is small and non-independent -- p-values are a guide, not proof.

    ``abs_pit_err`` = |PIT coverage - nominal|, the thing that should shrink if
    the learned width is more honest.
    """
    recs = []
    for lv in LEVELS:
        a = per_seed[(per_seed["method"] == ref) & (per_seed["split"] == split)
                     & (per_seed["level"] == lv)].sort_values("seed")
        b = per_seed[(per_seed["method"] == rival) & (per_seed["split"] == split)
                     & (per_seed["level"] == lv)].sort_values("seed")
        for col, better in (("pit_coverage", "closer to nominal"),
                            ("empirical", "closer to nominal"),
                            ("width", "wider")):
            if col == "width":
                da, db = a[col].to_numpy(), b[col].to_numpy()
            else:                       # score by distance to the nominal level
                da = np.abs(a[col].to_numpy() - lv)
                db = np.abs(b[col].to_numpy() - lv)
            d = da - db
            t, p = stats.ttest_rel(da, db)
            recs.append({"level": lv, "metric": col, "criterion": better,
                         "SODA": float(da.mean()), "soft_label": float(db.mean()),
                         "mean_diff": float(d.mean()),
                         "n_seeds_SODA_better": int((d < 0).sum()) if col != "width"
                                                   else int((d > 0).sum()),
                         "n_seeds": len(d), "p_value": float(p)})
    return pd.DataFrame(recs)


# --------------------------------------------------------------------------- #
# Figure
# --------------------------------------------------------------------------- #
def fig_coverage(agg: pd.DataFrame, fam_agg: pd.DataFrame, disp: pd.DataFrame,
                 path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    lv = np.array(LEVELS)

    # (a) discrete equal-tailed: nominal vs empirical, per family + the two
    #     headline systems named individually.
    ax = axes[0]
    ax.plot([0.4, 1.0], [0.4, 1.0], color="black", ls=":", lw=1.5, zorder=1)
    for fam, col in FAM_COL.items():
        f = fam_agg[(fam_agg["family"] == fam) & (fam_agg["split"] == "test")]
        if f.empty:
            continue
        f = f.sort_values("level")
        ax.plot(f["level"], f["empirical_mean"], color=col, lw=3.0, marker="o",
                ms=8, zorder=5)
        ax.fill_between(f["level"], f["empirical_mean"] - f["empirical_std"].fillna(0),
                        f["empirical_mean"] + f["empirical_std"].fillna(0),
                        color=col, alpha=0.15, zorder=2)
    for m, col, ls in (("SODA", "tab:blue", "--"), ("soft_label", "tab:orange", "--")):
        s = agg[(agg["method"] == m) & (agg["split"] == "test")].sort_values("level")
        ax.plot(s["level"], s["empirical_mean"], color=col, ls=ls, lw=2.0,
                marker="s", ms=6, alpha=0.85, zorder=6)
    ax.set_xlabel("Nominal level")
    ax.set_ylabel("Empirical coverage (test)")
    ax.set_title("Discrete equal-tailed interval", loc="left", fontweight="bold",
                 fontsize=12)
    ax.grid(True, linestyle=":", alpha=0.5)

    # (b) the same after removing the discreteness penalty.
    ax = axes[1]
    ax.plot([0.4, 1.0], [0.4, 1.0], color="black", ls=":", lw=1.5, zorder=1)
    for fam, col in FAM_COL.items():
        f = fam_agg[(fam_agg["family"] == fam) & (fam_agg["split"] == "test")]
        if f.empty:
            continue
        f = f.sort_values("level")
        ax.plot(f["level"], f["pit_coverage_mean"], color=col, lw=3.0, marker="o",
                ms=8, zorder=5)
        ax.fill_between(f["level"],
                        f["pit_coverage_mean"] - f["pit_coverage_std"].fillna(0),
                        f["pit_coverage_mean"] + f["pit_coverage_std"].fillna(0),
                        color=col, alpha=0.15, zorder=2)
    for m, col in (("SODA", "tab:blue"), ("soft_label", "tab:orange")):
        s = agg[(agg["method"] == m) & (agg["split"] == "test")].sort_values("level")
        ax.plot(s["level"], s["pit_coverage_mean"], color=col, ls="--", lw=2.0,
                marker="s", ms=6, alpha=0.85, zorder=6)
    ax.set_xlabel("Nominal level")
    ax.set_ylabel("Empirical coverage, randomized PIT (test)")
    ax.set_title("Discreteness-free (randomized PIT)", loc="left",
                 fontweight="bold", fontsize=12)
    ax.grid(True, linestyle=":", alpha=0.5)

    # (c) learned overdispersion per method -- the mechanism under test.
    ax = axes[2]
    d = disp.sort_values(["family", "rho_mean"])
    cols = [FAM_COL[f] for f in d["family"]]
    ax.barh(np.arange(len(d)), d["rho_mean"], color=cols)
    ax.set_yticks(np.arange(len(d)))
    ax.set_yticklabels(d["method"], fontsize=10)
    ax.set_xlabel("Learned overdispersion  rho = 1/(alpha+beta+1)")
    ax.set_title("Dispersion actually learned", loc="left", fontweight="bold",
                 fontsize=12)
    ax.grid(True, axis="x", linestyle=":", alpha=0.5)

    handles = [Line2D([0], [0], color=c, lw=4, label=f) for f, c in FAM_COL.items()]
    handles += [
        Line2D([0], [0], color="0.3", ls="--", lw=2, marker="s",
               label="SODA / soft_label individually"),
        Line2D([0], [0], color="black", ls=":", lw=1.5, label="perfect calibration"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.13),
               ncol=2, frameon=False, fontsize=11)
    fig.suptitle("Prediction-interval coverage on the vote count n -- "
                 "convnext_tiny protocol, 5-seed mean +/- std", fontsize=12, y=1.22)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(path + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(path + ".pdf", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def discover_methods(headline_dump: str, baseline_root: str) -> dict:
    methods = {"SODA": headline_dump}
    for name in sorted(os.listdir(baseline_root)):
        d = os.path.join(baseline_root, name, "dump.csv")
        if os.path.exists(d):
            methods[name] = d
    return methods


def run(headline_dump: str, baseline_root: str, out_results: str,
        out_figs: str) -> None:
    os.makedirs(out_results, exist_ok=True)
    os.makedirs(out_figs, exist_ok=True)

    methods = discover_methods(headline_dump, baseline_root)
    disp = dispersion(methods)
    disp.to_csv(os.path.join(out_results, "ic_dispersion_agg.csv"), index=False)

    per_seed = collect(methods, disp)
    per_seed.to_csv(os.path.join(out_results, "ic_coverage_per_seed.csv"), index=False)

    paired = paired_pair(per_seed)
    paired.to_csv(os.path.join(out_results, "ic_paired_soda_vs_soft.csv"), index=False)

    cols = ["empirical", "self_mass", "width", "pit_coverage"]
    agg = _agg(per_seed, ["method", "family", "split", "level"], cols)
    agg.to_csv(os.path.join(out_results, "ic_coverage_agg.csv"), index=False)

    fam_agg = _agg(per_seed, ["family", "split", "level"], cols)
    fam_agg.to_csv(os.path.join(out_results, "ic_family_agg.csv"), index=False)

    ks = _agg(per_seed[per_seed["level"] == LEVELS[0]],
              ["method", "family", "split"], ["ks_pit"])
    ks.to_csv(os.path.join(out_results, "ic_pit_ks_agg.csv"), index=False)

    fig_coverage(agg, fam_agg, disp, os.path.join(out_figs, "interval_coverage"))
    _report(agg, fam_agg, ks, disp, paired)


def _report(agg: pd.DataFrame, fam_agg: pd.DataFrame, ks: pd.DataFrame,
            disp: pd.DataFrame, paired: pd.DataFrame) -> None:
    L = "=" * 78
    print(f"\n{L}\nPREDICTION-INTERVAL COVERAGE on the vote count n "
          f"(k=5 annotators)\n{L}")
    print("  self_mass = mass the model's OWN distribution puts in the interval it")
    print("  produced. On a 6-point support the equal-tailed interval is")
    print("  conservative by construction, so self_mass > nominal is DISCRETENESS,")
    print("  not the model. The honest gap is (empirical - self_mass).")
    print("  PIT = randomized-PIT coverage, which removes that penalty entirely.\n")

    for split in SPLITS:
        print(f"\n--- {split.upper()} split "
              f"({'YOLO crops, deployment condition' if split == 'test' else 'GT crops'}) ---")
        print("\n  BY FAMILY (pooled):")
        f = fam_agg[fam_agg["split"] == split].sort_values(["family", "level"])
        show = f.assign(
            nominal=(f["level"] * 100).round(0).astype(int).astype(str) + "%",
            empirical=f["empirical_mean"].round(3).astype(str) + " +/- "
                      + f["empirical_std"].fillna(0).round(3).astype(str),
            self_mass=f["self_mass_mean"].round(3).astype(str),
            gap=(f["empirical_mean"] - f["self_mass_mean"]).round(3).astype(str),
            PIT=f["pit_coverage_mean"].round(3).astype(str),
            width=f["width_mean"].round(2).astype(str),
        )[["family", "nominal", "empirical", "self_mass", "gap", "PIT", "width"]]
        print(show.to_string(index=False))

        print("\n  SODA vs soft_label (the named pair):")
        s = agg[(agg["split"] == split) & (agg["method"].isin(["SODA", "soft_label"]))]
        s = s.sort_values(["method", "level"])
        show = s.assign(
            nominal=(s["level"] * 100).round(0).astype(int).astype(str) + "%",
            empirical=s["empirical_mean"].round(3).astype(str) + " +/- "
                      + s["empirical_std"].fillna(0).round(3).astype(str),
            self_mass=s["self_mass_mean"].round(3).astype(str),
            gap=(s["empirical_mean"] - s["self_mass_mean"]).round(3).astype(str),
            PIT=s["pit_coverage_mean"].round(3).astype(str),
            width=s["width_mean"].round(2).astype(str),
        )[["method", "nominal", "empirical", "self_mass", "gap", "PIT", "width"]]
        print(show.to_string(index=False))

    print("\n\nLEARNED OVERDISPERSION (test split):")
    print(disp.sort_values("rho_mean", ascending=False).round(4).to_string(index=False))

    print("\n\nPAIRED SODA vs soft_label (test, seed-matched, n=5):")
    print("  for coverage rows the score is |coverage - nominal| (lower better)")
    pr = paired.assign(
        nominal=(paired["level"] * 100).round(0).astype(int).astype(str) + "%",
        SODA_=paired["SODA"].round(4),
        soft_=paired["soft_label"].round(4),
        wins=paired["n_seeds_SODA_better"].astype(str) + "/"
             + paired["n_seeds"].astype(str),
        p=paired["p_value"].round(4),
    )[["nominal", "metric", "SODA_", "soft_", "wins", "p"]]
    print(pr.to_string(index=False))

    print("\n\nRANDOMIZED-PIT UNIFORMITY (KS statistic, lower = more honest):")
    k = ks[ks["split"] == "test"].sort_values("ks_pit_mean")
    print(k.assign(KS=k["ks_pit_mean"].round(4).astype(str) + " +/- "
                   + k["ks_pit_std"].fillna(0).round(4).astype(str))
          [["method", "family", "KS"]].to_string(index=False))
    print(L)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--headline-dump", default=DEFAULT_HEADLINE_DUMP)
    p.add_argument("--baseline-root", default=DEFAULT_BASELINE_ROOT)
    p.add_argument("--results", default=RESULTS_DIR)
    p.add_argument("--figs", default=FIGURES_DIR)
    args = p.parse_args()
    run(args.headline_dump, args.baseline_root, args.results, args.figs)
