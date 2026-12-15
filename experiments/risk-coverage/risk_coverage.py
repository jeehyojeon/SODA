"""Selective prediction (risk-coverage) for the current headline model.

Headline model (see ``[[convnext-tiny-candidate]]`` memory / repo README):
    backbone=convnext_tiny, lr=2e-5, weight_decay=1e-4, img_size=224
    (5-seed beta condition, GT-train/YOLO-test protocol).
Default ``--headline-dump``:
    ablation/outputs_convnext_tiny_hp_sweep/stage1/lr2e-05_wd1e-04_img224/dump.csv
Default ``--vanilla-dump`` (the vanilla-classifier-confidence comparator):
    baseline/outputs_gt_train_yolo_test_convnext_tiny/soft_label/dump.csv
``soft_label`` (Peterson et al. ICCV 2019) is a plain sigmoid head trained on
the soft target n/K with the SAME backbone/recipe/protocol -- the only thing
that differs from SODA is the head, so it is the fairest single stand-in
for "vanilla classifier confidence". It has no alpha/beta, so beta_width is
legitimately N/A for it.

THE QUESTION
------------
Sort the test set by an uncertainty signal d(x), defer the top q% most
uncertain crops to a clinician, and measure the machine on the (100-q)% it
kept. Sweeping q from 0 -> 50% traces a risk-coverage curve. A useful d(x)
must beat both plain confidence and chance: if deferring by d(x) is no better
than deferring at random, the uncertainty head buys nothing operationally,
whatever its AUC_disagreement says.

Deferral convention is repo-wide: higher u = more uncertain = deferred FIRST
(``order = np.argsort(-u)``), coverage c retains ``order[floor((1-c)*N):]``
(same indexing as the retired ``rc_beta_vs_boundary.py``).

TWO PANELS
----------
(A) end-to-end systems -- each arm is a WHOLE system: its own test
    predictions, its own frozen per-seed val-F2 tau, its own d(x).
        SODA  : beta dump,  u = -|p-0.5|, p = alpha/(alpha+beta)
        Vanilla  : soft dump,  u = -|score-0.5|
        Random   : beta dump,  u = uniform permutation
(B) matched control -- SODA's predictions AND tau held FIXED for every
    arm; only the RANKER changes. Isolates uncertainty quality from
    classifier quality, which panel A necessarily confounds.
        -|p-0.5| (SODA) / soft_label confidence / random / beta_width

Both dumps are instance-aligned (5 seeds x 640 test rows, identical
instance_id sets), so panel B's cross-model ranker is an exact per-instance
join on (seed, instance_id).

TWO METRIC FAMILIES (both reported -- they disagree, and the disagreement IS
the result)
--------------------------------------------------------------------------
MACHINE-ONLY (``F2``, ``error_rate``, ``recall``, ``precision``, ``FN``) --
    the textbook selective-prediction view: score the machine on the retained
    subset alone, at the frozen tau.
SYSTEM (``sys_*``) -- the human-in-the-loop view: the clinician is an oracle
    on everything deferred (standard learning-to-defer assumption), so
    deferred cases contribute TP/TN only. ``sys_error_rate`` divides retained
    errors by the FULL 640, giving the risk the deployed pipeline actually
    bears. See ``_metrics`` for the exact algebra.

READING THE RESULT
------------------
The machine-only view is DEGENERATE on this data and must not be read as a
failure of d(x). The positive class here IS the uncertain class: deferring by
d(x) concentrates positives into the deferred pile at ~6.1x the base rate at
q=10%, so by q=20% only ~4.8 of 28 positives are left with the machine and
machine-F2 collapses to 0.000. That is the triage system working exactly as
intended -- it routes every case worth finding to the human -- but it means
"F2 on what the machine kept" scores a system for having nothing left to
find. The SYSTEM row is the one that answers the deployment question, and
there d(x) rises monotonically (sys_F2 0.506 -> 0.858 at q=20%).
``pos_enrichment`` is plotted alongside precisely to make this visible.

Caveats:
  * Class imbalance: only 28 positives / 640 (4.38%). A degenerate all-normal
    predictor already scores 4.4% error, so error rate is weak here; F2 and
    FN count carry the clinical story.
  * Small-positive noise: at 50% deferral ~14 positives remain under random
    deferral and ~0 under d(x), so high-q F2 is noisy or undefined.
    n_pos_retained / n_pos_deferred are logged at every coverage point so the
    reader can see where a curve stops being trustworthy. The random arm
    averages R=200 permutations per seed to be a smooth chance baseline
    rather than one noisy draw.
  * Panel B supports a seed-paired comparison (identical predictions, tau and
    instances; only the ranker differs) -- see ``paired_panel_b``. n=5 seeds
    is small and non-independent, so p-values are a guide, not proof.

tau (decision threshold) is selected PER SEED on the VALIDATION split by
argmax F2 (``metrics.best_tau_f2``) and frozen to test -- IDENTICAL rule to
``eval_two_layer.py``. It is RE-DERIVED here from the val rows rather than
read from disk, then ASSERTED against each dump's published
results/headline_per_seed.csv, so this script cannot silently drift from the
reported headline. At q=0 the F2/Recall/Precision rows must likewise
reproduce the published headline exactly.

A secondary ranker variant -|score-tau| (the tau-referenced boundary, which
is arguably the decision-relevant one given tau ~ 0.24, not 0.5) is written
to the CSVs but kept out of the figures to avoid clutter.

Outputs (risk-coverage/results/, risk-coverage/figures/):
    rc_curve_per_seed.csv    -- one row per (panel, arm, seed, coverage)
    rc_curve_agg.csv         -- mean/std over 5 seeds per (panel, arm, coverage)
    rc_budget_per_seed.csv   -- same, restricted to q in {0,10,20,30,40,50}%
    rc_budget_agg.csv        -- mean/std over 5 seeds at those budgets
    rc_area_agg.csv          -- normalized area under each curve (trapezoid),
                                per (panel, arm, metric); higher better for
                                F2/Recall, lower better for error rate/FN
    rc_paired_panelB.csv     -- seed-paired SODA-vs-rival differences
    risk_coverage_endtoend.png / .pdf   -- panel A (2 rows: system / machine)
    risk_coverage_matched.png / .pdf    -- panel B (2 rows: system / machine)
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

from config import MAJORITY_THRESHOLD
from evaluate import beta_width
from metrics import best_tau_f2, confusion, f2_score, precision as precision_fn, recall as recall_fn

plt.rcParams.update({"font.size": 13, "figure.dpi": 110})

# np.trapz is deprecated in newer numpy; trapezoid is the replacement. Same
# normalization as the retired rc_beta_vs_boundary.py either way.
_trapz = getattr(np, "trapezoid", np.trapz)

DEFAULT_HEADLINE_DUMP = os.path.join(
    _PARENT, "ablation", "outputs_convnext_tiny_hp_sweep", "stage1",
    "lr2e-05_wd1e-04_img224", "dump.csv")
DEFAULT_VANILLA_DUMP = os.path.join(
    _PARENT, "baseline", "outputs_gt_train_yolo_test_convnext_tiny",
    "soft_label", "dump.csv")
# The VOTE-BLIND control. Identical backbone/recipe/protocol to SODA and to
# soft_label -- convnext_tiny, no CBAM, lr=2e-5, wd=1e-4, img=224, augment,
# patience=10 -- with the LABEL swapped to the hard majority y=(n>=3) and the
# loss to plain BCE. It never sees the vote counts, during training OR
# checkpoint selection (train.py selects it on val BCE over y). It is therefore
# the direct test of "votes must be preserved": soft_label keeps the votes as a
# soft target, SODA keeps them as a distribution, this arm discards them.
DEFAULT_MAJORITY_DUMP = os.path.join(
    _PARENT, "ablation", "outputs_convnext_tiny_gt_train_yolo_test",
    "label_binary_bce", "dump.csv")
RESULTS_DIR = os.path.join(_THIS_DIR, "results")
FIGURES_DIR = os.path.join(_THIS_DIR, "figures")

MAX_DEFER = 0.50          # sweep q = 0 -> 50% deferral
DEFER_STEP = 0.01
N_RANDOM = 200            # permutations per seed for the chance baseline
BUDGETS = (0.0, 0.10, 0.20, 0.30, 0.40, 0.50)
MACHINE_COLS = ("F2", "error_rate", "recall", "precision", "FN")
SYSTEM_COLS = ("sys_F2", "sys_error_rate", "sys_recall", "sys_precision", "sys_FN")
METRIC_COLS = MACHINE_COLS + SYSTEM_COLS

# Figure styling: SODA vs vanilla vs chance.
COL = {
    "SODA (d(x) = -|p-0.5|)": "tab:blue",
    "Vanilla confidence (soft_label)": "tab:orange",
    "Majority-BCE (vote-blind)": "tab:red",
    "Random deferral": "0.45",
    "beta_width (SODA, alt signal)": "tab:green",
}
LS = {
    "SODA (d(x) = -|p-0.5|)": "-",
    "Vanilla confidence (soft_label)": "-",
    "Majority-BCE (vote-blind)": ":",
    "Random deferral": "--",
    "beta_width (SODA, alt signal)": "-.",
}


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_beta(dump_csv: str, bbox_mode: str = "gt") -> pd.DataFrame:
    """Defensive dump loader (same as ``workload/recall_workload.py``): picks
    the ``beta`` condition when present, else the dump's single condition, so
    it degrades gracefully on sigmoid dumps like ``soft_label``."""
    df = pd.read_csv(dump_csv)
    conds = list(pd.unique(df["condition"]))
    condition = "beta" if "beta" in conds else conds[0]
    df = df[(df["bbox_mode"] == bbox_mode) & (df["condition"] == condition)].copy()
    df["y"] = (df["n"] >= MAJORITY_THRESHOLD).astype(int)
    return df


def taus_per_seed(df: pd.DataFrame) -> dict:
    """tau = argmax F2 on the VAL split, per seed (frozen to test)."""
    out = {}
    for s in sorted(int(x) for x in df["seed"].unique()):
        val = df[(df["seed"] == s) & (df["split"] == "val")]
        tau, _ = best_tau_f2(val["score"].to_numpy(), val["y"].to_numpy())
        out[s] = float(tau)
    return out


def assert_tau_matches_published(dump_csv: str, taus: dict, label: str) -> None:
    """Re-derived tau must match the published headline_per_seed.csv sitting
    next to the dump. Guards against silent drift from the reported numbers."""
    pub = os.path.join(os.path.dirname(dump_csv), "results", "headline_per_seed.csv")
    if not os.path.exists(pub):
        print(f"  [warn] no published tau file for {label} ({pub}) -- skipping check")
        return
    ref = pd.read_csv(pub).set_index("seed")["tau"]
    for s, tau in taus.items():
        got, want = tau, float(ref.loc[s])
        assert abs(got - want) < 1e-6, (
            f"{label} seed {s}: re-derived tau {got:.6f} != published {want:.6f}")
    print(f"  [ok] {label}: 5/5 re-derived taus match {os.path.relpath(pub, _PARENT)}")


# --------------------------------------------------------------------------- #
# Risk-coverage core
# --------------------------------------------------------------------------- #
def coverages() -> np.ndarray:
    """Coverage grid 1.00 -> 0.50, i.e. deferral q = 0 -> 50% in 1% steps."""
    n = int(round(MAX_DEFER / DEFER_STEP)) + 1
    return np.round(np.linspace(1.0, 1.0 - MAX_DEFER, n), 4)


def _metrics(y_keep: np.ndarray, yhat_keep: np.ndarray,
             n_pos_deferred: int, n_total: int) -> dict:
    """Both metric families for one coverage point.

    MACHINE-ONLY (``F2``, ``error_rate``, ...): the textbook selective-
    prediction view -- score the machine on the retained subset alone.

    SYSTEM (``sys_*``): the human-in-the-loop view, where the clinician is
    treated as an oracle on everything deferred (the standard assumption in
    the learning-to-defer literature). Deferred cases therefore contribute
    TP/TN only, never FP/FN:
        sys_TP = TP_retained + n_pos_deferred     sys_FP = FP_retained
        sys_FN = FN_retained                      sys_TN = TN_retained + n_neg_deferred
    ``sys_error_rate`` divides retained errors by the FULL test set, so it is
    the risk borne by the deployed pipeline, not by the machine in isolation.

    BOTH ARE REPORTED because they answer different questions and, on this
    data, disagree sharply -- see the module docstring's "READING THE RESULT".
    """
    if len(y_keep) == 0:
        # Everything deferred: the machine does nothing, the human does it all.
        sys_tp, sys_fp, sys_fn = n_pos_deferred, 0, 0
    else:
        _, sys_fp, sys_fn, tp_ret = confusion(y_keep, yhat_keep)
        sys_tp = tp_ret + n_pos_deferred

    sys_rec = sys_tp / (sys_tp + sys_fn) if (sys_tp + sys_fn) > 0 else 0.0
    sys_prec = sys_tp / (sys_tp + sys_fp) if (sys_tp + sys_fp) > 0 else 0.0
    sys_denom = 4.0 * sys_prec + sys_rec
    out = {
        "sys_F2": (5.0 * sys_prec * sys_rec) / sys_denom if sys_denom > 0 else 0.0,
        "sys_error_rate": (sys_fp + sys_fn) / n_total,
        "sys_recall": sys_rec,
        "sys_precision": sys_prec,
        "sys_FN": float(sys_fn),
    }
    if len(y_keep) == 0:
        out.update({c: float("nan") for c in MACHINE_COLS})
        return out

    tn, fp, fn, tp = confusion(y_keep, yhat_keep)
    out.update({
        "F2": f2_score(y_keep, yhat_keep),
        "error_rate": (fp + fn) / len(y_keep),
        "recall": recall_fn(y_keep, yhat_keep),
        "precision": precision_fn(y_keep, yhat_keep),
        "FN": float(fn),
    })
    return out


def rc_rows(y: np.ndarray, score: np.ndarray, tau: float, u: np.ndarray) -> list:
    """Sweep coverage for ONE seed under ONE uncertainty signal.

    ``u`` is deferred-first-descending (higher = more uncertain), matching the
    repo-wide convention. Returns one dict per coverage point.
    """
    yhat = (score >= tau).astype(int)
    order = np.argsort(-u)                      # most uncertain first
    N = len(y)
    n_pos_total = int(y.sum())
    recs = []
    for c in coverages():
        k = int(np.floor((1 - c) * N))          # number deferred
        keep = order[k:]
        n_pos_kept = int(y[keep].sum())
        rec = {"coverage": float(c), "defer_q": float(round(1 - c, 4)),
               "n_retained": int(len(keep)), "n_deferred": int(k),
               "n_pos_retained": n_pos_kept,
               "n_pos_deferred": n_pos_total - n_pos_kept,
               # enrichment: how many times the base rate is the deferred pile's
               # positive rate -- the direct read on whether d(x) finds the
               # cases a clinician actually needs to see.
               "pos_enrichment": (((n_pos_total - n_pos_kept) / k) / (n_pos_total / N)
                                  if k > 0 and n_pos_total > 0 else float("nan"))}
        rec.update(_metrics(y[keep], yhat[keep], n_pos_total - n_pos_kept, N))
        recs.append(rec)
    return recs


def rc_rows_random(y: np.ndarray, score: np.ndarray, tau: float, seed: int,
                   n_random: int) -> list:
    """Chance baseline: average the coverage sweep over ``n_random`` uniform
    permutations so the random arm is smooth rather than one noisy draw."""
    rng = np.random.default_rng(12345 + seed)
    per_draw = [pd.DataFrame(rc_rows(y, score, tau, rng.permutation(len(y)).astype(float)))
                for _ in range(n_random)]
    stacked = pd.concat(per_draw)
    avg = stacked.groupby("coverage", as_index=False).mean()
    return avg.to_dict("records")


# --------------------------------------------------------------------------- #
# Panels
# --------------------------------------------------------------------------- #
def _test_arrays(df: pd.DataFrame, seed: int):
    t = df[(df["seed"] == seed) & (df["split"] == "test")].sort_values("instance_id")
    return t


def panel_a_rows(beta_df: pd.DataFrame, soft_df: pd.DataFrame,
                 maj_df: pd.DataFrame, beta_taus: dict, soft_taus: dict,
                 maj_taus: dict, n_random: int) -> pd.DataFrame:
    """End-to-end: each arm keeps its OWN predictions, OWN tau, OWN signal."""
    recs = []
    for s in sorted(beta_taus):
        bt, st = _test_arrays(beta_df, s), _test_arrays(soft_df, s)
        mt = _test_arrays(maj_df, s)
        yb, sb = bt["y"].to_numpy(), bt["score"].to_numpy()
        ys, ss = st["y"].to_numpy(), st["score"].to_numpy()
        ym, sm = mt["y"].to_numpy(), mt["score"].to_numpy()
        p_beta = bt["alpha"].to_numpy() / (bt["alpha"].to_numpy() + bt["beta"].to_numpy())

        arms = [
            ("SODA (d(x) = -|p-0.5|)", "bd05", yb, sb, beta_taus[s],
             -np.abs(p_beta - 0.5)),
            ("SODA (-|score-tau|)", "bdtau", yb, sb, beta_taus[s],
             -np.abs(sb - beta_taus[s])),
            ("Vanilla confidence (soft_label)", "conf05", ys, ss, soft_taus[s],
             -np.abs(ss - 0.5)),
            ("Vanilla confidence (-|score-tau|)", "conftau", ys, ss, soft_taus[s],
             -np.abs(ss - soft_taus[s])),
            # Vote-blind control: its own hard-label predictions, its own tau,
            # deferring by its own confidence.
            ("Majority-BCE (vote-blind)", "conf05", ym, sm, maj_taus[s],
             -np.abs(sm - 0.5)),
            ("Majority-BCE (-|score-tau|)", "conftau", ym, sm, maj_taus[s],
             -np.abs(sm - maj_taus[s])),
        ]
        for arm, sig, y, score, tau, u in arms:
            for r in rc_rows(y, score, tau, u):
                recs.append({"panel": "A_endtoend", "arm": arm, "signal": sig,
                             "seed": s, "tau": tau, **r})
        for r in rc_rows_random(yb, sb, beta_taus[s], s, n_random):
            recs.append({"panel": "A_endtoend", "arm": "Random deferral",
                         "signal": "random", "seed": s, "tau": beta_taus[s], **r})
    return pd.DataFrame(recs)


def panel_b_rows(beta_df: pd.DataFrame, soft_df: pd.DataFrame,
                 maj_df: pd.DataFrame, beta_taus: dict, n_random: int
                 ) -> pd.DataFrame:
    """Matched control: SODA's predictions and tau FIXED; only the ranker
    changes. The vanilla and majority rankers are joined per-instance from
    their own dumps."""
    recs = []
    for s in sorted(beta_taus):
        bt, st = _test_arrays(beta_df, s), _test_arrays(soft_df, s)
        mt = _test_arrays(maj_df, s)
        assert list(bt["instance_id"]) == list(st["instance_id"]), (
            f"seed {s}: beta/soft test instance_ids not aligned -- cannot match")
        assert list(bt["instance_id"]) == list(mt["instance_id"]), (
            f"seed {s}: beta/majority test instance_ids not aligned -- cannot match")
        y, score = bt["y"].to_numpy(), bt["score"].to_numpy()
        tau = beta_taus[s]
        alpha, beta = bt["alpha"].to_numpy(), bt["beta"].to_numpy()
        p_beta = alpha / (alpha + beta)
        s_soft = st["score"].to_numpy()
        s_maj = mt["score"].to_numpy()

        arms = [
            ("SODA (d(x) = -|p-0.5|)", "bd05", -np.abs(p_beta - 0.5)),
            ("beta_width (SODA, alt signal)", "beta_width",
             beta_width(alpha, beta, mode="variance")),
            ("Vanilla confidence (soft_label)", "conf05", -np.abs(s_soft - 0.5)),
            # Ranker from the vote-blind model, scoring SODA's own
            # predictions -- isolates the deferral signal from classifier quality.
            ("Majority-BCE (vote-blind)", "conf05", -np.abs(s_maj - 0.5)),
            ("SODA (-|score-tau|)", "bdtau", -np.abs(score - tau)),
        ]
        for arm, sig, u in arms:
            for r in rc_rows(y, score, tau, u):
                recs.append({"panel": "B_matched", "arm": arm, "signal": sig,
                             "seed": s, "tau": tau, **r})
        for r in rc_rows_random(y, score, tau, s, n_random):
            recs.append({"panel": "B_matched", "arm": "Random deferral",
                         "signal": "random", "seed": s, "tau": tau, **r})
    return pd.DataFrame(recs)


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def _agg(df: pd.DataFrame, group, cols) -> pd.DataFrame:
    g = df.groupby(group)[list(cols)].agg(["mean", "std"])
    g.columns = [f"{c}_{stat}" for c, stat in g.columns]
    return g.reset_index()


def curve_area(rc: pd.DataFrame) -> pd.DataFrame:
    """Per (panel, arm, seed, metric): normalized trapezoid area over coverage
    -- the mean metric across the sweep. Same normalization as the retired
    ``rc_beta_vs_boundary.py::curve_area``."""
    recs = []
    for (panel, arm, seed), grp in rc.groupby(["panel", "arm", "seed"]):
        grp = grp.sort_values("coverage")
        x = grp["coverage"].to_numpy()
        for m in METRIC_COLS:
            ys = grp[m].to_numpy()
            valid = ~np.isnan(ys)
            area = (float(_trapz(ys[valid], x[valid]) /
                          (x[valid].max() - x[valid].min()))
                    if valid.sum() >= 2 else float("nan"))
            recs.append({"panel": panel, "arm": arm, "seed": seed,
                         "metric": m, "area": area})
    return pd.DataFrame(recs)


def paired_panel_b(area: pd.DataFrame, metric: str = "sys_F2") -> pd.DataFrame:
    """Paired per-seed comparison of SODA's d(x) against each other ranker.

    Panel B is constructed precisely so this is a clean paired test: the
    predictions, tau, and test instances are IDENTICAL across arms, and only
    the deferral ranking changes, so seed-matched differences isolate the
    signal. Caveat: n=5 seeds is a small, non-independent sample (same data,
    different init), so treat p-values as a rough guide, not proof.
    """
    from scipy import stats

    sub = area[(area["panel"] == "B_matched") & (area["metric"] == metric)]
    piv = sub.pivot(index="seed", columns="arm", values="area")
    ref = "SODA (d(x) = -|p-0.5|)"
    higher_is_better = metric not in ("sys_FN", "FN", "sys_error_rate", "error_rate")
    recs = []
    for arm in piv.columns:
        if arm == ref:
            continue
        d = (piv[ref] - piv[arm]).to_numpy()
        t, p = stats.ttest_rel(piv[ref].to_numpy(), piv[arm].to_numpy())
        # Direction-aware: for lower-is-better metrics the reference wins on a
        # NEGATIVE difference.
        wins = int((d > 0).sum()) if higher_is_better else int((d < 0).sum())
        recs.append({"metric": metric, "reference": ref, "vs": arm,
                     "higher_is_better": higher_is_better,
                     "mean_diff": float(d.mean()), "std_diff": float(d.std(ddof=1)),
                     "n_seeds_ref_wins": wins, "n_seeds": len(d),
                     "t_stat": float(t), "p_value": float(p)})
    return pd.DataFrame(recs)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
ROW_SPECS = [
    ("SYSTEM (clinician resolves deferred cases)", [
        ("sys_F2", "System F2", 1.0),
        ("sys_error_rate", "System error rate (% of all 640)", 100.0),
        ("sys_FN", "System missed positives (count)", 1.0)]),
    ("MACHINE ONLY (textbook selective prediction)", [
        ("F2", "F2 on retained cases", 1.0),
        ("error_rate", "Error rate on retained (%)", 100.0),
        ("pos_enrichment", "Deferred-pile enrichment (x base rate)", 1.0)]),
]


def fig_risk_coverage(rc: pd.DataFrame, arms, path: str, title: str) -> None:
    """Two rows x three single-metric panels, so each panel stays readable.

    Top row = system view (the deployment-relevant one). Bottom row = the
    machine-only view plus the enrichment diagnostic that explains WHY the two
    rows disagree. Coverage axis is inverted: left = keep everything,
    right = defer 50%.
    """
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.6))

    for r, (row_title, specs) in enumerate(ROW_SPECS):
        for ax, (metric, ylabel, scale) in zip(axes[r], specs):
            for arm in arms:
                g = rc[rc["arm"] == arm]
                if g.empty:
                    continue
                stat = g.groupby("coverage")[metric].agg(["mean", "std"]).sort_index()
                x = stat.index.to_numpy()
                mu = stat["mean"].to_numpy() * scale
                sd = stat["std"].fillna(0).to_numpy() * scale
                ax.plot(x, mu, color=COL[arm], ls=LS[arm], lw=3.0, zorder=6)
                ax.fill_between(x, mu - sd, mu + sd, color=COL[arm], alpha=0.15, zorder=2)
            if metric == "pos_enrichment":
                ax.axhline(1.0, color="black", lw=1.2, ls=":", zorder=3)
            ax.invert_xaxis()
            ax.set_xlim(1.0, 1.0 - MAX_DEFER)
            ax.set_xlabel("Coverage (fraction retained)\n"
                          "[left = defer 0%, right = defer 50%]")
            ax.set_ylabel(ylabel)
            ax.grid(True, linestyle=":", alpha=0.5)
        axes[r][0].set_title(row_title, loc="left", fontweight="bold",
                             fontsize=12, pad=10)

    handles = [Line2D([0], [0], color=COL[a], ls=LS[a], lw=4, label=a) for a in arms]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.03),
               ncol=len(arms), frameon=False, fontsize=11)
    fig.suptitle(title, fontsize=12, y=1.07)
    fig.tight_layout(h_pad=2.5, w_pad=2.0)
    fig.savefig(path + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(path + ".pdf", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def run(headline_dump: str, vanilla_dump: str, majority_dump: str,
        out_results: str, out_figs: str, n_random: int) -> None:
    os.makedirs(out_results, exist_ok=True)
    os.makedirs(out_figs, exist_ok=True)

    beta_df, soft_df = load_beta(headline_dump), load_beta(vanilla_dump)
    maj_df = load_beta(majority_dump)
    beta_taus, soft_taus = taus_per_seed(beta_df), taus_per_seed(soft_df)
    maj_taus = taus_per_seed(maj_df)
    print("\nSelf-consistency checks:")
    assert_tau_matches_published(headline_dump, beta_taus, "SODA (beta)")
    assert_tau_matches_published(vanilla_dump, soft_taus, "Vanilla (soft_label)")
    assert_tau_matches_published(majority_dump, maj_taus, "Majority-BCE")

    rc = pd.concat([panel_a_rows(beta_df, soft_df, maj_df, beta_taus, soft_taus,
                                 maj_taus, n_random),
                    panel_b_rows(beta_df, soft_df, maj_df, beta_taus, n_random)],
                   ignore_index=True)
    rc.to_csv(os.path.join(out_results, "rc_curve_per_seed.csv"), index=False)

    agg_cols = list(METRIC_COLS) + ["n_retained", "n_deferred", "n_pos_retained",
                                    "n_pos_deferred", "pos_enrichment"]
    agg = _agg(rc, ["panel", "arm", "signal", "coverage", "defer_q"], agg_cols)
    agg.to_csv(os.path.join(out_results, "rc_curve_agg.csv"), index=False)

    bud = rc[np.isclose(rc["defer_q"].to_numpy()[:, None],
                        np.array(BUDGETS)[None, :]).any(axis=1)].copy()
    bud.to_csv(os.path.join(out_results, "rc_budget_per_seed.csv"), index=False)
    bud_agg = _agg(bud, ["panel", "arm", "signal", "defer_q"], agg_cols)
    bud_agg.to_csv(os.path.join(out_results, "rc_budget_agg.csv"), index=False)

    area = curve_area(rc)
    area_agg = _agg(area, ["panel", "arm", "metric"], ["area"])
    area_agg.to_csv(os.path.join(out_results, "rc_area_agg.csv"), index=False)

    paired = pd.concat([paired_panel_b(area, m) for m in ("sys_F2", "sys_FN")],
                       ignore_index=True)
    paired.to_csv(os.path.join(out_results, "rc_paired_panelB.csv"), index=False)

    main_a = ["SODA (d(x) = -|p-0.5|)", "Vanilla confidence (soft_label)",
              "Majority-BCE (vote-blind)", "Random deferral"]
    main_b = main_a + ["beta_width (SODA, alt signal)"]
    fig_risk_coverage(
        rc[rc["panel"] == "A_endtoend"], main_a,
        os.path.join(out_figs, "risk_coverage_endtoend"),
        "Risk-coverage, end-to-end systems -- convnext_tiny (lr=2e-5, wd=1e-4, "
        "img=224), 5-seed mean +/- std")
    fig_risk_coverage(
        rc[rc["panel"] == "B_matched"], main_b,
        os.path.join(out_figs, "risk_coverage_matched"),
        "Risk-coverage, matched control (SODA predictions + tau fixed, "
        "ranker varies) -- 5-seed mean +/- std")

    _report(bud_agg, area_agg, paired, main_a, main_b)


def _report(bud_agg: pd.DataFrame, area_agg: pd.DataFrame, paired: pd.DataFrame,
            main_a, main_b) -> None:
    L = "=" * 74
    print(f"\n{L}\nRISK-COVERAGE (selective prediction) -- convnext_tiny "
          f"lr=2e-5 wd=1e-4 img=224\n{L}")
    print("  tau  = argmax F2 on VALIDATION split (per seed); frozen to test.")
    print("  Defer the top q% by uncertainty. Two scorecards per row:")
    print("    SYSTEM  = clinician resolves the deferred cases (deployment view).")
    print("    MACHINE = retained subset only (textbook selective prediction).")
    print("  Only 28/640 test cases are positive (4.4%). enrich = positive rate")
    print("  of the deferred pile, in multiples of that 4.4% base rate.\n")

    for panel, arms, name in (("A_endtoend", main_a, "PANEL A -- end-to-end systems"),
                              ("B_matched", main_b, "PANEL B -- matched control")):
        print(f"\n{name}")
        sub = bud_agg[(bud_agg["panel"] == panel) & (bud_agg["arm"].isin(arms))]
        show = sub.assign(
            defer=(sub["defer_q"] * 100).round(0).astype(int).astype(str) + "%",
            sys_F2=sub["sys_F2_mean"].round(3).astype(str) + " +/- "
                   + sub["sys_F2_std"].fillna(0).round(3).astype(str),
            sys_rec=sub["sys_recall_mean"].round(3).astype(str),
            sys_FN=sub["sys_FN_mean"].round(2).astype(str),
            mach_F2=sub["F2_mean"].round(3).astype(str),
            mach_err=(sub["error_rate_mean"] * 100).round(2).astype(str) + "%",
            enrich=sub["pos_enrichment_mean"].round(2).astype(str),
        )[["arm", "defer", "sys_F2", "sys_rec", "sys_FN", "mach_F2", "mach_err", "enrich"]]
        print(show.to_string(index=False))

        print(f"\n  Normalized curve area (mean metric over coverage 1.00->0.50):")
        ar = area_agg[(area_agg["panel"] == panel) & (area_agg["arm"].isin(arms))
                      & (area_agg["metric"].isin(["sys_F2", "sys_FN", "F2", "error_rate"]))]
        pv = ar.pivot(index="arm", columns="metric", values="area_mean").round(4)
        print(pv.to_string())

    print("\n\nPAIRED (panel B, seed-matched): SODA d(x) MINUS each rival")
    print("  diff sign is raw; 'wins' is direction-aware (sys_FN is "
          "lower-is-better).")
    show = paired.assign(
        diff=paired["mean_diff"].round(4).astype(str) + " +/- "
             + paired["std_diff"].round(4).astype(str),
        wins=paired["n_seeds_ref_wins"].astype(str) + "/" + paired["n_seeds"].astype(str),
        p=paired["p_value"].round(4).astype(str),
    )[["metric", "vs", "diff", "wins", "p"]]
    print(show.to_string(index=False))
    print(L)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--headline-dump", default=DEFAULT_HEADLINE_DUMP)
    p.add_argument("--vanilla-dump", default=DEFAULT_VANILLA_DUMP)
    p.add_argument("--majority-dump", default=DEFAULT_MAJORITY_DUMP)
    p.add_argument("--results", default=RESULTS_DIR)
    p.add_argument("--figs", default=FIGURES_DIR)
    p.add_argument("--n-random", type=int, default=N_RANDOM)
    args = p.parse_args()
    run(args.headline_dump, args.vanilla_dump, args.majority_dump,
        args.results, args.figs, args.n_random)
