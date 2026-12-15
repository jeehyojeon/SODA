"""Camera-ready IntCal reconciliation: one protocol, one RNG scheme, every table.

No training, no new inference: reads the saved Detect-bbox test dumps only.

WHAT IS FIXED HERE
------------------
Before this script the manuscript's IntCal numbers came from two scripts
(``ablation/interval_calib_strata.py``, ``ablation/intcal_contested_benchmark.py``)
that share ``risk-coverage/interval_coverage.eval_group`` and therefore:
  * PIT_DRAWS = 20
  * re-seed ``default_rng(20260720 + seed)`` for EVERY (seed, stratum) and draw the
    randomized PIT on that stratum's rows only, in raw dump-row order.
So the "all" column and the three partition columns of the same model/seed are built
from DIFFERENT auxiliary draws, and the all-set coverage is not the N-weighted average
of the partition coverages.  ``ablation/intcal_significance.py`` (an earlier analysis) already
switched to 200 draws and a per-instance scheme, giving e.g. contested 0.184 -> 0.189,
so two inconsistent sets of numbers existed.

CANONICAL PROTOCOL (camera-ready)
---------------------------------
  * Detect-bbox protocol: GT-train / YOLO-test, ConvNeXt-Tiny, TEST split, the
    640 instances that receive a YOLO crop (see detector_recall_test.py).
  * Seeds 0-4 as saved (checkpoint selection untouched; dumps are the selected
    checkpoints -- verified below against each run's headline_agg.csv).
  * Predictive vote distribution exactly as ``interval_coverage.predictive_pmf``:
    alpha,beta finite -> BetaBinomial(5, alpha, beta); else Binomial(5, score).
  * Randomized PIT u = F(n-1) + v P(n), v ~ U(0,1); PIT_DRAWS = 200.
    RNG: ``np.random.default_rng(20260720 + seed)``, ONE stream per (method, seed),
    instances sorted by instance_id, all 640 drawn at once.  Because every method
    sees the same seed, order and N, the auxiliary v's are IDENTICAL across methods
    (common random numbers) -- paired contrasts carry no draw noise of their own.
  * Per instance p_in = fraction of draws with a2 <= u <= 1-a2, a2 = (1-0.90)/2.
    Stratum coverage = mean(p_in[S]);  IntCal(S) = |coverage - 0.90|.
    Strata from the SAME draws, so all = N-weighted mean of the partition.
  * IntCal per seed, then mean +- std over the 5 seeds (std ddof = 1, as pandas).
  * Also recorded: the analytic draws->infinity limit of the same coverage
    (u is uniform on [F(n-1), F(n)], so P(u in band) is an interval overlap), the
    non-randomized equal-tailed 90% interval coverage, and its mean width.

VARIANTS (for the change log, not for the paper)
  legacy20      the old scripts, re-run verbatim (eval_group, PIT_DRAWS=20,
                per-stratum re-seeding, dump order)  -> must reproduce the manuscript
  canonical20   canonical scheme with 20 draws        -> isolates the RNG-scheme change
  canonical200  CAMERA-READY                          -> isolates the draw-count change
  exact         analytic limit                         -> residual Monte-Carlo error

    python camera_ready/intcal_unified.py
"""
from __future__ import annotations
# --- SODA release: put <repo>/soda (the core modules) on sys.path ---------
import os as _os, sys as _sys  # noqa: E402
_SODA = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../..", "soda"))
if _SODA not in _sys.path:
    _sys.path.insert(0, _SODA)
# ---------------------------------------------------------------------------

import glob
import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_THIS)
for _p in (_PARENT, os.path.join(_PARENT, "risk-coverage")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import interval_coverage as ic
from eval_two_layer import beta_binomial_nll, binomial_nll
from config import K_VOTES

LEVEL = 0.90
RNG_SEED = 20260720
SEEDS = [0, 1, 2, 3, 4]
CANON_DRAWS = 200
LEGACY_DRAWS = 20
OUT_RES = os.path.join(_THIS, "results")
OUT_TAB = os.path.join(_THIS, "tables")

ABL = os.path.join(_PARENT, "ablation", "outputs_convnext_tiny_gt_train_yolo_test")
HP = os.path.join(_PARENT, "ablation", "outputs_convnext_tiny_hp_sweep", "stage1",
                  "lr2e-05_wd1e-04_img224")
BASE = os.path.join(_PARENT, "baseline", "outputs_gt_train_yolo_test_convnext_tiny")

# key -> display, canonical run dir, alias run dirs (must be byte-identical
# predictions), role, how the predictive pmf is built.
METHODS = {
    "hard_bce": dict(
        name="Hard-binary BCE", run=f"{ABL}/label_binary_bce", alias=[f"{BASE}/majority_bce"],
        group="supervision", family="rho=0 (Binomial)",
        construction="sigmoid p on majority label; n ~ Binomial(5, p)"),
    "soft_bce": dict(
        name="Soft-label BCE", run=f"{ABL}/label_soft_bce", alias=[f"{BASE}/soft_label"],
        group="supervision", family="rho=0 (Binomial)",
        construction="sigmoid p trained on n/5; n ~ Binomial(5, p)"),
    "soda": dict(
        name="SODA (ours)", run=HP, alias=[],
        group="supervision", family="rho learned (Beta-Binomial)",
        construction="Beta head (alpha, beta); n ~ BetaBinomial(5, alpha, beta)"),
    "crowd_layer": dict(
        name="CrowdLayer", run=f"{BASE}/crowd_layer", alias=[],
        group="competitor", family="rho clamped ~1e-4 (PB moment-match)",
        construction="per-annotator probs -> Poisson-Binomial moment-matched to Beta "
                     "(Var[p] clamps, alpha+beta=1e4); n ~ BetaBinomial"),
    "confusion_matrix": dict(
        name="Confusion Matrix", run=f"{BASE}/confusion_matrix", alias=[],
        group="competitor", family="rho clamped ~1e-4 (PB moment-match)",
        construction="per-annotator confusion -> Poisson-Binomial moment-matched to "
                     "Beta (clamped); n ~ BetaBinomial"),
    "evidential": dict(
        name="Evidential", run=f"{BASE}/evidential", alias=[],
        group="competitor", family="rho learned (Beta-Binomial)",
        construction="binary Dirichlet evidence = Beta(alpha, beta); n ~ BetaBinomial"),
    "soda_mc": dict(
        name="SODA + MC-Dropout", run=f"{BASE}/mc_dropout", alias=[],
        group="wrapper", family="rho learned (Beta-Binomial)",
        construction="separately trained Beta head w/ dropout (same loss); T=30 passes "
                     "moment-matched to one Beta; n ~ BetaBinomial"),
    "soda_de": dict(
        name="SODA + Deep Ensemble", run=f"{BASE}/deep_ensemble", alias=[],
        group="wrapper", family="rho learned (Beta-Binomial)",
        construction="leave-one-out 4-member mixture of the 5 SODA seeds, moment-matched "
                     "to one Beta; 'seed' k = ensemble without seed k (spread is LOO, "
                     "not seed variance)"),
    # Appendix-only rows that the existing appendix table already carries.
    "mean_reg": dict(
        name="Mean regression", run=f"{BASE}/mean_reg", alias=[],
        group="appendix", family="rho=0 (Binomial)",
        construction="MSE regression of n/5 -> p; n ~ Binomial(5, p)"),
    "temperature": dict(
        name="Temperature scaling", run=f"{BASE}/temperature", alias=[],
        group="appendix", family="rho=0 (Binomial)",
        construction="majority-label sigmoid, scalar T fit on val; n ~ Binomial(5, p)"),
}

STRATA = {
    "all": lambda n: np.ones_like(n, dtype=bool),
    "unanimous": lambda n: np.isin(n, [0, K_VOTES]),
    "one_dissent": lambda n: np.isin(n, [1, K_VOTES - 1]),
    "contested": lambda n: np.isin(n, [2, 3]),
}
EXPECTED_N = {"all": 640, "unanimous": 486, "one_dissent": 90, "contested": 64}

# Values printed in the current manuscript sources (all identical across files):
#   ablation/tables/intcal_section_final.tex:137-150   (appendix, all strata)
#   ablation/tables/tab_ablation_supervision.tex       (panel b: all + footnote strata)
#   ablation/tables/tab_disagreement_comparison_with_intcal.tex (contested column)
# (all, unanimous, one_dissent, contested, contested width)
MANUSCRIPT = {
    "hard_bce":         (0.065, 0.009, 0.181, 0.321, 3.34),
    "soft_bce":         (0.052, 0.009, 0.128, 0.354, 3.30),
    "mean_reg":         (0.066, 0.015, 0.178, 0.512, 2.95),
    "crowd_layer":      (0.052, 0.008, 0.126, 0.351, 3.30),
    "confusion_matrix": (0.026, 0.005, 0.039, 0.293, 3.39),
    "temperature":      (0.035, 0.015, 0.040, 0.189, 3.68),
    "evidential":       (0.010, 0.012, 0.025, 0.158, 4.33),
    "soda":             (0.030, 0.009, 0.118, 0.184, 3.99),
    "soda_mc":          (0.024, 0.010, 0.094, 0.147, 4.17),
    "soda_de":          (0.018, 0.012, 0.073, 0.145, 4.11),
}


# --------------------------------------------------------------------------- #
def load_test(run: str) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(run, "dump.csv"))
    cond = list(pd.unique(df["condition"]))[0]   # same filter as the legacy scripts
    return df[(df["bbox_mode"] == "gt") & (df["condition"] == cond)
              & (df["split"] == "test")].copy()


def auc(label, sig):
    return float(roc_auc_score(label, sig)) if len(np.unique(label)) == 2 else float("nan")


# --------------------------------------------------------------------------- #
# 1. Protocol checks
# --------------------------------------------------------------------------- #
def protocol_checks(dumps: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ref = dumps["soda"][dumps["soda"].seed == 0].sort_values("instance_id")
    ref_ids, ref_n = ref.instance_id.to_numpy(), ref.n.to_numpy()
    ref_votes = ref.votes.astype(str).to_numpy()
    rows, prov, alias_rows = [], [], []
    for k, m in METHODS.items():
        df = dumps[k]
        seeds = sorted(int(s) for s in df.seed.unique())
        for s in seeds:
            g = df[df.seed == s].sort_values("instance_id")
            n = g.n.to_numpy()
            ids_ok = len(g) == len(ref_ids) and (g.instance_id.to_numpy() == ref_ids).all()
            rec = {"method": k, "seed": s, "N": len(g), "unique_ids": g.instance_id.nunique(),
                   "ids_match_ref": bool(ids_ok),
                   "n_match_ref": bool(ids_ok and (n == ref_n).all()),
                   "votes_match_ref": bool(ids_ok and (g.votes.astype(str).to_numpy() == ref_votes).all()),
                   "beta_head": bool(np.isfinite(g.alpha).all() and np.isfinite(g.beta).all())}
            for sn, f in STRATA.items():
                rec[f"N_{sn}"] = int(f(n).sum())
            rec["strata_ok"] = all(rec[f"N_{sn}"] == EXPECTED_N[sn] for sn in STRATA)
            rows.append(rec)
            # provenance: recompute headline metrics from the dump
            a, b = g.alpha.to_numpy(float), g.beta.to_numpy(float)
            if rec["beta_head"]:
                nll = beta_binomial_nll(a, b, n); p = a / (a + b)
            else:
                p = g.score.to_numpy(float); nll = binomial_nll(p, n)
            bd = -np.abs(p - 0.5)
            prim = np.isin(n, [0, 2, 3, 5])
            prov.append({"method": k, "seed": s, "NLL": nll,
                         "AUC_nonunanimous": auc(np.isin(n, [1, 2, 3, 4]).astype(int), bd),
                         "AUC_disagreement": auc(np.isin(n[prim], [2, 3]).astype(int), bd[prim]),
                         "rho_mean": float(np.mean(1 / (a + b + 1))) if rec["beta_head"] else 0.0})
        for al in m["alias"]:
            x = load_test(al).sort_values(["seed", "instance_id"])
            y = df.sort_values(["seed", "instance_id"])
            alias_rows.append({"method": k, "canonical": os.path.relpath(m["run"], _PARENT),
                               "alias": os.path.relpath(al, _PARENT),
                               "max_abs_score_diff": float(np.abs(x.score.to_numpy() - y.score.to_numpy()).max()),
                               "identical": bool(np.array_equal(x.instance_id.to_numpy(), y.instance_id.to_numpy())
                                                 and np.allclose(x.score.to_numpy(), y.score.to_numpy(), atol=0, rtol=0))})
    checks = pd.DataFrame(rows)
    prov = pd.DataFrame(prov)
    # compare with the run's own headline_agg.csv (the numbers the tables were built from)
    agg = prov.groupby("method")[["NLL", "AUC_nonunanimous", "AUC_disagreement", "rho_mean"]].agg(["mean", "std"])
    agg.columns = ["_".join(c) for c in agg.columns]
    agg = agg.reset_index()
    rep = []
    for k, m in METHODS.items():
        f = os.path.join(m["run"], "results", "headline_agg.csv")
        h = pd.read_csv(f).set_index("metric")["mean"] if os.path.exists(f) else None
        r = agg[agg.method == k].iloc[0].to_dict()
        for met in ("NLL", "AUC_nonunanimous", "AUC_disagreement"):
            r[f"{met}_reported"] = float(h[met]) if h is not None and met in h else np.nan
        r["headline_agg"] = os.path.relpath(f, _PARENT) if h is not None else "MISSING"
        r["n_checkpoints"] = len(glob.glob(os.path.join(m["run"], "checkpoints", "*.pt")))
        rep.append(r)
    prov_agg = pd.DataFrame(rep)
    return checks, prov_agg, pd.DataFrame(alias_rows)


# --------------------------------------------------------------------------- #
# 2. IntCal
# --------------------------------------------------------------------------- #
def exact_inside(pmf: np.ndarray, n: np.ndarray, lv: float) -> np.ndarray:
    """P_v(a2 <= u <= 1-a2) for u ~ U[F(n-1), F(n)]: the draws -> infinity limit."""
    a2 = (1 - lv) / 2
    cdf = np.cumsum(pmf, axis=1)
    idx = np.arange(len(n))
    lo = np.where(n > 0, cdf[idx, np.maximum(n - 1, 0)], 0.0)
    at = pmf[idx, n]
    hi = lo + at
    ov = np.clip(np.minimum(hi, 1 - a2) - np.maximum(lo, a2), 0, None)
    point = ((lo >= a2) & (lo <= 1 - a2)).astype(float)
    return np.where(at > 0, ov / np.where(at > 0, at, 1), point)


def canonical(df: pd.DataFrame, draws: int) -> list[dict]:
    out = []
    for s in SEEDS:
        g = df[df.seed == s].sort_values("instance_id").reset_index(drop=True)
        pmf, fam = ic.predictive_pmf(g)
        n = g.n.to_numpy(int)
        rng = np.random.default_rng(RNG_SEED + s)
        pits = np.stack([ic.randomized_pit(pmf, n, rng) for _ in range(draws)])
        a2 = (1 - LEVEL) / 2
        p_in = ((pits >= a2) & (pits <= 1 - a2)).mean(axis=0)
        p_ex = exact_inside(pmf, n, LEVEL)
        L, U = ic.equal_tailed_interval(pmf, LEVEL)
        inside = (n >= L) & (n <= U)
        width = U - L + 1
        for sn, f in STRATA.items():
            S = f(n)
            cov = float(p_in[S].mean())
            out.append({"seed": s, "stratum": sn, "N": int(S.sum()),
                        "pit_coverage": cov, "intcal": abs(cov - LEVEL),
                        "pit_coverage_exact": float(p_ex[S].mean()),
                        "intcal_exact": abs(float(p_ex[S].mean()) - LEVEL),
                        "interval_coverage": float(inside[S].mean()),
                        "interval_width": float(width[S].mean()),
                        "pmf_family": fam})
    return out


def legacy(df: pd.DataFrame) -> list[dict]:
    """Verbatim re-run of interval_calib_strata / intcal_contested_benchmark."""
    old = ic.PIT_DRAWS
    ic.PIT_DRAWS = LEGACY_DRAWS
    out = []
    try:
        for s in SEEDS:
            g = df[df.seed == s]
            n = g.n.to_numpy()
            for sn, f in STRATA.items():
                rng = np.random.default_rng(RNG_SEED + s)
                r = [x for x in ic.eval_group(g[f(n)], rng) if abs(x["level"] - LEVEL) < 1e-9][0]
                out.append({"seed": s, "stratum": sn, "N": int(f(n).sum()),
                            "pit_coverage": r["pit_coverage"],
                            "intcal": abs(r["pit_coverage"] - LEVEL),
                            "interval_coverage": r["empirical"],
                            "interval_width": r["width"], "pmf_family": r["family"]})
    finally:
        ic.PIT_DRAWS = old
    return out


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in ("intcal", "pit_coverage", "intcal_exact", "pit_coverage_exact",
                        "interval_coverage", "interval_width") if c in raw]
    agg = raw.groupby(["variant", "method", "stratum"], sort=False)[cols].agg(["mean", "std"])
    agg.columns = ["_".join(c) for c in agg.columns]
    agg = agg.reset_index()
    agg["N"] = raw.groupby(["variant", "method", "stratum"], sort=False)["N"].first().to_numpy()
    agg["n_seeds"] = raw.groupby(["variant", "method", "stratum"], sort=False)["seed"].nunique().to_numpy()
    agg.insert(2, "display", agg.method.map(lambda k: METHODS[k]["name"]))
    return agg


# --------------------------------------------------------------------------- #
# 3. Comparison with the manuscript, and paired supervision contrasts
# --------------------------------------------------------------------------- #
def r3(x: float) -> float:
    return float(f"{x:.3f}")


def compare(summ: pd.DataFrame) -> pd.DataFrame:
    piv = summ.set_index(["variant", "method", "stratum"])
    rows = []
    for k, vals in MANUSCRIPT.items():
        for i, sn in enumerate(STRATA):
            g = lambda v, c="intcal_mean": float(piv.loc[(v, k, sn), c])
            old = vals[i]
            leg, c20, c200 = g("legacy20"), g("canonical20"), g("canonical200")
            ex = g("canonical200", "intcal_exact_mean")
            std200 = g("canonical200", "intcal_std")
            d_scheme, d_draw = c20 - leg, c200 - c20
            if abs(r3(leg) - old) > 1e-9:
                cause = "NOT REPRODUCED -- investigate"
            elif r3(c200) == old:
                cause = "unchanged at 3 dp"
            else:
                parts = []
                if abs(d_scheme) >= 5e-4:
                    parts.append(f"RNG scheme {d_scheme:+.4f}")
                if abs(d_draw) >= 5e-4:
                    parts.append(f"PIT draws 20->200 {d_draw:+.4f}")
                cause = "; ".join(parts) or "sub-rounding Monte-Carlo shifts combined"
            rows.append({"method": k, "display": METHODS[k]["name"], "stratum": sn,
                         "manuscript": old, "legacy20_reproduced": leg,
                         "reproduced_3dp": abs(r3(leg) - old) < 1e-9,
                         "canonical20": c20, "camera_ready_200": c200,
                         "camera_ready_200_std": std200, "exact_limit": ex,
                         "delta_vs_manuscript": r3(c200) - old,
                         "d_rng_scheme": d_scheme, "d_pit_draws": d_draw,
                         "mc_err_200_vs_exact": c200 - ex,
                         "mc_err_20_vs_exact": c20 - ex,
                         "change_cause": cause})
        # contested width
        w_old = vals[4]
        w_new = float(piv.loc[("canonical200", k, "contested"), "interval_width_mean"])
        rows.append({"method": k, "display": METHODS[k]["name"], "stratum": "contested_width",
                     "manuscript": w_old, "legacy20_reproduced": float(piv.loc[("legacy20", k, "contested"), "interval_width_mean"]),
                     "reproduced_3dp": abs(round(float(piv.loc[("legacy20", k, "contested"), "interval_width_mean"]), 2) - w_old) < 1e-9,
                     "canonical20": np.nan, "camera_ready_200": w_new, "camera_ready_200_std": np.nan,
                     "exact_limit": np.nan, "delta_vs_manuscript": round(w_new, 2) - w_old,
                     "d_rng_scheme": np.nan, "d_pit_draws": np.nan,
                     "mc_err_200_vs_exact": np.nan, "mc_err_20_vs_exact": np.nan,
                     "change_cause": "deterministic (no PIT) -- must not change"})
    return pd.DataFrame(rows)


def paired(raw: pd.DataFrame, variant: str) -> pd.DataFrame:
    r = raw[raw.variant == variant]
    rows = []
    for ref in ("soft_bce", "hard_bce"):
        for sn in STRATA:
            a = r[(r.method == "soda") & (r.stratum == sn)].sort_values("seed").intcal.to_numpy()
            b = r[(r.method == ref) & (r.stratum == sn)].sort_values("seed").intcal.to_numpy()
            d = a - b
            rows.append({"variant": variant, "contrast": f"soda - {ref}", "stratum": sn,
                         "delta_mean": d.mean(), "delta_std": d.std(ddof=1),
                         "seed_wins": int((a < b).sum()), "n_seeds": len(a),
                         **{f"delta_seed{s}": d[i] for i, s in enumerate(SEEDS)}})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 4. LaTeX
# --------------------------------------------------------------------------- #
def pm(m, s, d=3):
    return f"{m:.{d}f} $\\pm$ {s:.{d}f}"


def write_tex(summ: pd.DataFrame, prov: pd.DataFrame, pair: pd.DataFrame) -> None:
    c = summ[summ.variant == "canonical200"].set_index(["method", "stratum"])
    P = prov.set_index("method")
    cell = lambda k, sn: pm(c.loc[(k, sn), "intcal_mean"], c.loc[(k, sn), "intcal_std"])
    wid = lambda k: f"{c.loc[(k, 'contested'), 'interval_width_mean']:.2f}"
    wins = pair[(pair.stratum == "contested")].set_index("contrast").seed_wins
    hdr = ("% AUTO-GENERATED by experiments/camera_ready/intcal_unified.py -- do not edit by hand.\n"
           "% Single source: camera_ready/results/intcal_summary.csv (variant=canonical200).\n"
           "% IntCal = |randomized-PIT coverage - 0.90|, PIT_DRAWS=200, rng=default_rng(20260720+seed),\n"
           "% one PIT stream per (method, seed) over all 640 test instances sorted by instance_id;\n"
           "% strata are subsets of the same draws.  5 seeds, mean +- std (ddof=1).\n")
    strata_hdr = ("& All & Unanimous & One dissent & \\textbf{Contested} & Contested \\\\\n"
                  "& \\footnotesize $N{=}640$ & \\footnotesize $n{\\in}\\{0,5\\}$, $N{=}486$ "
                  "& \\footnotesize $n{\\in}\\{1,4\\}$, $N{=}90$ "
                  "& \\footnotesize $n{\\in}\\{2,3\\}$, $\\mathbf{N{=}64}$ & \\footnotesize width (votes) \\\\\n")

    # ---- main: supervision target --------------------------------------------
    main = [hdr, "\\begin{table}[t]\n\\centering\n",
            "\\caption{Interval calibration of the predicted vote-count distribution across "
            "supervision targets (Detect-bbox protocol, ConvNeXt-Tiny, 5 seeds, mean $\\pm$ std). "
            "IntCal $=\\lvert \\hat{c}_{0.9}-0.9\\rvert$, where $\\hat{c}_{0.9}$ is the fraction of "
            "randomized-PIT values falling in the central $90\\%$ band (200 PIT draws per instance); "
            "lower is better. Strata partition the $640$ test instances by the number of normal "
            "votes $n$ out of $5$. Width is the mean size of the equal-tailed $90\\%$ count interval "
            "on the contested stratum.}\n",
            "\\label{tab:intcal_supervision}\n\\resizebox{\\linewidth}{!}{\n",
            "\\begin{tabular}{l ccccc}\n\\toprule\n",
            "& \\multicolumn{4}{c}{IntCal$\\downarrow$ by annotator consensus} & \\\\\n"
            "\\cmidrule(lr){2-5}\nSupervision target " + strata_hdr, "\\midrule\n"]
    for k, lab in (("hard_bce", "Hard-binary BCE (vote-blind)"),
                   ("soft_bce", "Soft-label BCE (vote mean)"),
                   ("soda", "\\algname{} (vote distribution)")):
        cells = [cell(k, sn) for sn in STRATA]
        if k == "soda":
            cells[3] = f"\\textbf{{{cells[3]}}}"
        main.append(f"{lab} & " + " & ".join(cells) + f" & {wid(k)} \\\\\n")
    main += ["\\bottomrule\n\\end{tabular}}\n\\\\[2pt]\n",
             "{\\footnotesize On contested instances \\algname{} has lower IntCal than soft-label "
             f"BCE on {wins['soda - soft_bce']}/5 seeds and than hard-binary BCE on "
             f"{wins['soda - hard_bce']}/5 seeds. Unanimous and one-dissent strata serve as "
             "negative controls.}\n\\end{table}\n"]
    open(os.path.join(OUT_TAB, "main_tab_intcal_supervision.tex"), "w").write("".join(main))

    # ---- main: disagreement comparison (IntCal_cont column) -------------------
    dc = [hdr, "% AUC_dis = AUC_nonunanimous ({1,2,3,4} vs {0,5}, N=640); AUC_dis and NLL recomputed\n"
          "% from the same dumps and checked against each run's results/headline_agg.csv.\n",
          "\\begin{table}[t]\n\\centering\n",
          "\\caption{Comparison with disagreement modeling approaches (Detect-bbox protocol, matched "
          "backbone and seeds, 5-seed mean $\\pm$ std). AUC$_{\\mathrm{dis}}$ (non-unanimous vs.\\ "
          "unanimous) and NLL use all $640$ test instances. IntCal$_{\\mathrm{cont}}$ is the "
          "randomized-PIT interval-calibration error at $90\\%$ restricted to the $64$ contested "
          "instances ($n\\in\\{2,3\\}$); full per-stratum results in Table~\\ref{tab:intcal_appendix}.}\n",
          "\\label{tab:disagreement_comparison}\n\\resizebox{\\linewidth}{!}{\n",
          "\\begin{tabular}{lcccc}\n\\toprule\n",
          "Method & $\\rho$ & AUC$_{\\mathrm{dis}}\\uparrow$ & NLL$\\downarrow$ & IntCal$_{\\mathrm{cont}}\\downarrow$ \\\\\n",
          "& & \\footnotesize $N{=}640$ & \\footnotesize $N{=}640$ & \\footnotesize contested, $N{=}64$ \\\\\n",
          "\\midrule\n\\multicolumn{5}{l}{\\textit{(a) Annotator disagreement modeling}} \\\\\n"]
    rho = {"crowd_layer": "$0$", "confusion_matrix": "$0$", "evidential": "learned",
           "soda": "learned", "soda_mc": "learned", "soda_de": "learned"}
    for k, lab in (("crowd_layer", "CrowdLayer~\\cite{rodrigues2018crowd}"),
                   ("confusion_matrix", "Confusion matrix~\\cite{tanno2019confusion}"),
                   ("evidential", "Evidential~\\cite{sensoy2018evidential}"),
                   ("soda", "\\algname{} (ours)"),
                   ("__sep__", ""),
                   ("soda_mc", "\\algname{} + MC-Dropout"),
                   ("soda_de", "\\algname{} + Deep Ensemble")):
        if k == "__sep__":
            dc.append("\\midrule\n\\multicolumn{5}{l}{\\textit{(b) Uncertainty wrappers of \\algname{}}} \\\\\n")
            continue
        p = P.loc[k]
        dc.append(f"{lab} & {rho[k]} & {pm(p.AUC_nonunanimous_mean, p.AUC_nonunanimous_std)} & "
                  f"{pm(p.NLL_mean, p.NLL_std)} & {cell(k, 'contested')} \\\\\n")
    dc += ["\\bottomrule\n\\end{tabular}}\n\\end{table}\n"]
    open(os.path.join(OUT_TAB, "main_tab_disagreement_comparison.tex"), "w").write("".join(dc))

    # ---- appendix: everything ------------------------------------------------
    blocks = [("$\\rho{=}0$ (Binomial)", ["hard_bce", "soft_bce", "mean_reg", "temperature"]),
              ("$\\rho$ clamped$^{\\ast}$", ["crowd_layer", "confusion_matrix"]),
              ("$\\rho$ learned", ["evidential", "soda"]),
              ("\\algname{} + compute", ["soda_mc", "soda_de"])]
    lab = {"hard_bce": "Hard-binary BCE", "soft_bce": "Soft-label BCE",
           "mean_reg": "Mean regression", "temperature": "Temperature scaling~\\cite{guo2017calibration}",
           "crowd_layer": "CrowdLayer~\\cite{rodrigues2018crowd}",
           "confusion_matrix": "Confusion matrix~\\cite{tanno2019confusion}",
           "evidential": "Evidential~\\cite{sensoy2018evidential}", "soda": "\\algname{} (ours)",
           "soda_mc": "+ MC-Dropout ($T$ passes)", "soda_de": "+ Deep Ensemble (LOO, 4 of 5)$^{\\dagger}$"}
    ap = [hdr, "\\begin{table*}[t]\n\\centering\n",
          "\\caption{IntCal by annotator-consensus stratum for all methods (Detect-bbox protocol, "
          "ConvNeXt-Tiny, 5 seeds, mean $\\pm$ std, 200 randomized-PIT draws, nominal $90\\%$). "
          "The three consensus strata partition the $640$ test instances and are computed from the "
          "same PIT draws as the All column. Width: mean equal-tailed $90\\%$ interval size on "
          "the contested stratum.}\n",
          "\\label{tab:intcal_appendix}\n\\resizebox{\\linewidth}{!}{\n",
          "\\begin{tabular}{ll ccccc}\n\\toprule\n",
          "& & \\multicolumn{4}{c}{IntCal$\\downarrow$} & \\\\\n\\cmidrule(lr){3-6}\n",
          "& Method " + strata_hdr.replace("\\\\\n& \\footnotesize $N{=}640$", "\\\\\n& & \\footnotesize $N{=}640$")]
    for bi, (bname, ks) in enumerate(blocks):
        ap.append("\\midrule\n")
        for j, k in enumerate(ks):
            first = f"\\multirow{{{len(ks)}}}{{*}}{{\\shortstack[l]{{{bname}}}}}" if j == 0 else ""
            ap.append(f"{first} & {lab[k]} & " + " & ".join(cell(k, sn) for sn in STRATA)
                      + f" & {wid(k)} \\\\\n")
    ap += ["\\bottomrule\n\\end{tabular}}\n\\\\[2pt]\n",
           "{\\footnotesize $^{\\ast}$CrowdLayer and confusion matrix reach a Beta-Binomial by "
           "moment-matching a Poisson-Binomial, whose variance clamps ($\\alpha{+}\\beta{=}10^4$, "
           "$\\rho\\approx10^{-4}$), so their predictive is effectively Binomial. "
           "$^{\\dagger}$Each of the 5 rows is a leave-one-out ensemble of 4 of the 5 \\algname{} "
           "seeds; its std is a sub-ensemble spread, not seed variance. MC-Dropout is a separately "
           "trained \\algname{} head with dropout (same loss).}\n\\end{table*}\n"]
    open(os.path.join(OUT_TAB, "appendix_tab_intcal_strata.tex"), "w").write("".join(ap))

    # ---- macros for in-text numbers (same source) ----------------------------
    mac = {"hard_bce": "HardBCE", "soft_bce": "SoftBCE", "soda": "Soda", "crowd_layer": "Crowd",
           "confusion_matrix": "Confusion", "evidential": "Evidential", "soda_mc": "SodaMC",
           "soda_de": "SodaDE", "mean_reg": "MeanReg", "temperature": "Temperature"}
    sm = {"all": "All", "unanimous": "Unan", "one_dissent": "Mild", "contested": "Cont"}
    lines = [hdr]
    for k, mk in mac.items():
        for sn, ss in sm.items():
            lines.append(f"\\newcommand{{\\IntCal{mk}{ss}}}{{{c.loc[(k, sn), 'intcal_mean']:.3f}}}\n")
            lines.append(f"\\newcommand{{\\IntCal{mk}{ss}Std}}{{{c.loc[(k, sn), 'intcal_std']:.3f}}}\n")
    open(os.path.join(OUT_TAB, "intcal_macros.tex"), "w").write("".join(lines))

    # ---- drop-in for tab:ablation panel (b): IntCal cells + footnote ---------
    v = lambda k, sn: f"{c.loc[(k, sn), 'intcal_mean']:.3f}"
    w = pair[pair.stratum == "contested"].set_index("contrast").seed_wins
    sn_ = [hdr,
           "% Replace the IntCal cells of tab:ablation panel (b) and its IntCal footnote.\n"
           "% Column header should read  IntCal$_{\\mathrm{all}}\\downarrow$  (N=640) so it cannot be\n"
           "% confused with IntCal$_{\\mathrm{cont}}$ (N=64) in tab:disagreement_comparison.\n",
           f"% Hard-binary BCE IntCal_all cell : {pm(c.loc[('hard_bce','all'),'intcal_mean'], c.loc[('hard_bce','all'),'intcal_std'])}\n",
           f"% Soft-label BCE  IntCal_all cell : {pm(c.loc[('soft_bce','all'),'intcal_mean'], c.loc[('soft_bce','all'),'intcal_std'])}\n",
           f"% SODA            IntCal_all cell : {pm(c.loc[('soda','all'),'intcal_mean'], c.loc[('soda','all'),'intcal_std'])}\n",
           "IntCal$_{\\mathrm{all}}$ is diluted by the instances on which the heads cannot differ. "
           "Partitioning the test set by how far the experts were from consensus gives, in the same "
           "hard-binary\\,/\\,soft-label\\,/\\,ours order: unanimous ($n\\in\\{0,5\\}$, $N{=}486$) "
           f"${v('hard_bce','unanimous')}$\\,/\\,${v('soft_bce','unanimous')}$\\,/\\,${v('soda','unanimous')}$; "
           "one dissenter ($n\\in\\{1,4\\}$, $N{=}90$) "
           f"${v('hard_bce','one_dissent')}$\\,/\\,${v('soft_bce','one_dissent')}$\\,/\\,${v('soda','one_dissent')}$; "
           "contested ($n\\in\\{2,3\\}$, $N{=}64$) "
           f"${v('hard_bce','contested')}$\\,/\\,${v('soft_bce','contested')}$\\,/\\,$\\mathbf{{{v('soda','contested')}}}$ "
           f"(ours lower than soft-label on {w['soda - soft_bce']}/5 seeds and than hard-binary on "
           f"{w['soda - hard_bce']}/5 seeds). The first two strata are statistical ties and act as "
           "built-in negative controls.\n"]
    open(os.path.join(OUT_TAB, "snippet_tab_ablation_panel_b.tex"), "w").write("".join(sn_))


# --------------------------------------------------------------------------- #
def main() -> None:
    os.makedirs(OUT_RES, exist_ok=True)
    os.makedirs(OUT_TAB, exist_ok=True)
    missing = [k for k, m in METHODS.items() if not os.path.exists(os.path.join(m["run"], "dump.csv"))]
    if missing:
        raise SystemExit(f"missing dumps, refusing to substitute: {missing}")
    dumps = {k: load_test(m["run"]) for k, m in METHODS.items()}

    checks, prov, alias = protocol_checks(dumps)
    checks.to_csv(os.path.join(OUT_RES, "protocol_checks_per_seed.csv"), index=False)
    prov.to_csv(os.path.join(OUT_RES, "provenance_headline_check.csv"), index=False)
    alias.to_csv(os.path.join(OUT_RES, "alias_identity_check.csv"), index=False)
    ok = (checks[["ids_match_ref", "n_match_ref", "votes_match_ref", "strata_ok"]].all().all()
          and set(checks.seed) == set(SEEDS) and (checks.N == 640).all())
    print("protocol checks pass:", ok)
    if not ok:
        raise SystemExit("protocol check failed -- see protocol_checks_per_seed.csv")

    reg = pd.DataFrame([{"method": k, "display": m["name"], "group": m["group"],
                         "family": m["family"], "predictive_construction": m["construction"],
                         "dump": os.path.relpath(os.path.join(m["run"], "dump.csv"), _PARENT),
                         "aliases": ";".join(os.path.relpath(a, _PARENT) for a in m["alias"])}
                        for k, m in METHODS.items()])
    reg = reg.merge(prov[["method", "rho_mean_mean", "n_checkpoints"]], on="method")
    reg.to_csv(os.path.join(OUT_RES, "method_registry.csv"), index=False)

    recs = []
    for k in METHODS:
        for v, rows in (("canonical200", canonical(dumps[k], CANON_DRAWS)),
                        ("canonical20", canonical(dumps[k], LEGACY_DRAWS)),
                        ("legacy20", legacy(dumps[k]))):
            for r in rows:
                recs.append({"variant": v, "method": k, "display": METHODS[k]["name"],
                             "level": LEVEL, **r})
    raw = pd.DataFrame(recs)
    raw.to_csv(os.path.join(OUT_RES, "intcal_raw_per_seed.csv"), index=False)
    summ = summarize(raw)
    summ.to_csv(os.path.join(OUT_RES, "intcal_summary_all_variants.csv"), index=False)
    cam = summ[summ.variant == "canonical200"].drop(columns="variant")
    cam.to_csv(os.path.join(OUT_RES, "intcal_summary.csv"), index=False)

    # sanity: partition consistency under the canonical scheme
    c = raw[raw.variant == "canonical200"]
    for (k, s), g in c.groupby(["method", "seed"]):
        g = g.set_index("stratum")
        wavg = sum(g.loc[sn, "pit_coverage"] * g.loc[sn, "N"]
                   for sn in ("unanimous", "one_dissent", "contested")) / 640
        assert abs(wavg - g.loc["all", "pit_coverage"]) < 1e-12, (k, s)

    cmp = compare(summ)
    cmp.to_csv(os.path.join(OUT_RES, "intcal_vs_manuscript.csv"), index=False)
    pair = pd.concat([paired(raw, "canonical200"), paired(raw, "legacy20"),
                      paired(raw, "canonical20")])
    pair.to_csv(os.path.join(OUT_RES, "supervision_paired_contrasts.csv"), index=False)
    write_tex(summ, prov, pair[pair.variant == "canonical200"])

    pd.set_option("display.width", 220)
    print(cmp[["display", "stratum", "manuscript", "legacy20_reproduced", "canonical20",
               "camera_ready_200", "exact_limit", "delta_vs_manuscript", "change_cause"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(pair.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))


if __name__ == "__main__":
    main()
