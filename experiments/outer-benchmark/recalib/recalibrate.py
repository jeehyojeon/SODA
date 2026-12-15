#!/usr/bin/env python3
"""Small-sample LOCAL RECALIBRATION of the operating point at a new site.

The zero-shot outer benchmark (../results_convnext_tiny/summary.md) found that
ranking transfers but the FROZEN operating point does not: Recall/F2 at the
in-domain val-F2 tau collapse on HuSHem/SCIAN/SMIDS even where AUC is healthy,
because the external score distributions sit far from the in-domain one.  That
is a negative result.  This script asks whether it is a CHEAPLY FIXABLE one:

    if a new site labels n = 30..50 cases and re-selects tau on just those,
    how much F2 is recovered on everything else?

PROTOCOL (per dataset, per seed, per draw)
------------------------------------------
Draw a random calibration subset of n_cal instances; the REMAINDER is the
evaluation set.  Every arm is scored on that same remainder, so the comparison
is paired -- no arm ever sees the evaluation instances.

  frozen    in-domain val-F2 tau, applied as-is (the current zero-shot result)
  local     tau = argmax F2 on the n_cal labelled calibration instances
  quantile  LABEL-FREE transfer: tau = the external score at the same QUANTILE
            that the frozen tau occupies in the in-domain val score
            distribution.  Included because the diagnostic showed much of the
            frozen tau's failure is a score-SCALE shift, which a quantile map
            corrects without spending a single external label.
  oracle    argmax F2 on the remainder itself -- an unattainable ceiling, used
            only to express recovery as a fraction of what is recoverable.

Calibration draws are random, not class-stratified: a clinic labels whatever
cases it sees, so a draw can contain zero positives (frequent on SCIAN, whose
prevalence is 8.8%).  With no positives, F2 is maximised by an arbitrary
threshold, so the protocol FALLS BACK to the frozen tau in that case and the
fallback rate is reported -- that is the deployable rule, not a fudge.

Run:
    python outer-benchmark/recalib/recalibrate.py
"""
from __future__ import annotations
# --- SODA release: put <repo>/soda (the core modules) on sys.path ---------
import os as _os, sys as _sys  # noqa: E402
_SODA = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..", "soda"))
if _SODA not in _sys.path:
    _sys.path.insert(0, _SODA)
# ---------------------------------------------------------------------------

import argparse
import os
import sys

import numpy as np
import pandas as pd

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_OUTER = os.path.dirname(_THIS_DIR)
_BINEXP = os.path.dirname(_OUTER)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
if _BINEXP not in sys.path:
    sys.path.insert(0, _BINEXP)

from metrics import f2_score, recall as recall_fn, precision as precision_fn  # noqa: E402
from fast_tau import best_tau_f2_fast as best_tau_f2  # noqa: E402  (verified identical)

DATASETS = ("HuSHem", "SCIAN", "SMIDS")
SEEDS = (0, 1, 2, 3, 4)
N_CALS = (20, 30, 50, 100, 200)
N_DRAWS = 500
MAJORITY_THRESHOLD = 3

INDOMAIN_DUMP = os.path.join(
    _BINEXP, "ablation", "outputs_convnext_tiny_hp_sweep", "stage1",
    "lr2e-05_wd1e-04_img224")


def load_indomain_val():
    """Return {seed: (frozen_tau, quantile_of_tau_in_val_scores)}."""
    out = {}
    for seed in SEEDS:
        df = pd.read_csv(os.path.join(INDOMAIN_DUMP, f"dump_seed{seed}.csv"))
        df["y"] = (df["n"] >= MAJORITY_THRESHOLD).astype(int)
        val = df[df.split == "val"]
        vs, vy = val["score"].to_numpy(), val["y"].to_numpy()
        tau, _ = best_tau_f2(vs, vy)
        q = float((vs < tau).mean())
        out[seed] = (float(tau), q)
    return out


def eval_at(tau, scores, y):
    pred = (scores >= tau).astype(int)
    return (f2_score(y, pred), recall_fn(y, pred), precision_fn(y, pred))


def run_dataset(name, scores_all, y, frozen, n_draws, n_cals, rng_seed=0):
    n = len(y)
    rows = []
    for si, seed in enumerate(SEEDS):
        scores = scores_all[si]
        tau_frozen, q = frozen[seed]
        tau_quant = float(np.quantile(scores, q))
        for n_cal in n_cals:
            if n_cal >= n:
                continue
            rng = np.random.default_rng(rng_seed + 1000 * si + n_cal)
            acc = {k: [] for k in ("frozen", "local", "quantile", "oracle",
                                   "local_rec", "frozen_rec", "local_prec",
                                   "frozen_prec", "tau_local")}
            n_zero_pos = 0
            for _ in range(n_draws):
                perm = rng.permutation(n)
                cal, rest = perm[:n_cal], perm[n_cal:]
                s_cal, y_cal = scores[cal], y[cal]
                s_ev, y_ev = scores[rest], y[rest]

                if y_cal.sum() == 0:
                    tau_local = tau_frozen      # deployable fallback
                    n_zero_pos += 1
                else:
                    tau_local, _ = best_tau_f2(s_cal, y_cal)

                f2_f, rec_f, prec_f = eval_at(tau_frozen, s_ev, y_ev)
                f2_l, rec_l, prec_l = eval_at(tau_local, s_ev, y_ev)
                f2_q, _, _ = eval_at(tau_quant, s_ev, y_ev)
                _, f2_o = best_tau_f2(s_ev, y_ev)

                acc["frozen"].append(f2_f); acc["local"].append(f2_l)
                acc["quantile"].append(f2_q); acc["oracle"].append(f2_o)
                acc["frozen_rec"].append(rec_f); acc["local_rec"].append(rec_l)
                acc["frozen_prec"].append(prec_f); acc["local_prec"].append(prec_l)
                acc["tau_local"].append(tau_local)

            a = {k: np.asarray(v) for k, v in acc.items()}
            denom = a["oracle"] - a["frozen"]
            recov = np.where(np.abs(denom) > 1e-9,
                             (a["local"] - a["frozen"]) / np.where(np.abs(denom) > 1e-9, denom, 1),
                             np.nan)
            rows.append(dict(
                dataset=name, seed=seed, n_cal=n_cal, n_eval=n - n_cal,
                tau_frozen=tau_frozen, tau_quantile=tau_quant,
                tau_local_med=float(np.median(a["tau_local"])),
                f2_frozen=a["frozen"].mean(), f2_frozen_sd=a["frozen"].std(ddof=1),
                f2_local=a["local"].mean(), f2_local_sd=a["local"].std(ddof=1),
                f2_quantile=a["quantile"].mean(),
                f2_oracle=a["oracle"].mean(),
                delta=(a["local"] - a["frozen"]).mean(),
                delta_sd=(a["local"] - a["frozen"]).std(ddof=1),
                win_rate=float((a["local"] > a["frozen"]).mean()),
                recovery=float(np.nanmean(np.clip(recov, -1, 2))),
                recall_frozen=a["frozen_rec"].mean(), recall_local=a["local_rec"].mean(),
                prec_frozen=a["frozen_prec"].mean(), prec_local=a["local_prec"].mean(),
                zero_pos_rate=n_zero_pos / n_draws,
            ))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score-dir", default=os.path.join(_THIS_DIR, "scores"))
    ap.add_argument("--out-dir", default=os.path.join(_THIS_DIR, "results"))
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--n-draws", type=int, default=N_DRAWS)
    ap.add_argument("--n-cals", nargs="+", type=int, default=list(N_CALS))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    frozen = load_indomain_val()
    print("frozen tau / in-domain val quantile per seed:")
    for s, (t, q) in frozen.items():
        print(f"  seed {s}: tau={t:.4f}  quantile={q:.4f}")

    all_df = []
    for name in args.datasets:
        z = np.load(os.path.join(args.score_dir, f"{name}.npz"), allow_pickle=True)
        scores_all, y = z["scores"], z["y"]
        print(f"\n[{name}] n={len(y)} pos={int(y.sum())} prevalence={y.mean():.3f}")
        df = run_dataset(name, scores_all, y, frozen, args.n_draws, args.n_cals)
        df.to_csv(os.path.join(args.out_dir, f"{name}_recalib.csv"), index=False)
        all_df.append(df)

        piv = df.groupby("n_cal")[["f2_frozen", "f2_local", "f2_quantile",
                                   "f2_oracle", "delta", "win_rate",
                                   "recovery", "zero_pos_rate"]].mean()
        print(piv.round(4).to_string())

    combined = pd.concat(all_df, ignore_index=True)
    combined.to_csv(os.path.join(args.out_dir, "all_recalib.csv"), index=False)
    print(f"\nWrote per-dataset + all_recalib.csv to {args.out_dir}")


if __name__ == "__main__":
    main()
