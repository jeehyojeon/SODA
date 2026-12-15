#!/usr/bin/env python3
"""Turn the recalibration result into a deployable protocol spec.

``recalibrate.py`` showed that re-selecting tau on n=30..50 local labels is not
uniformly good: it rescues a catastrophically mis-set frozen tau almost
completely, but costs a little F2 where the frozen tau already happened to land
well (SCIAN seeds 0-3, ~-0.045).  The per-seed split makes the mechanism plain:
what limits the local estimate is the number of POSITIVES in the calibration
draw, not its total size.  SCIAN's prevalence is 8.8%, so n=50 buys only ~4
positives and tau is fit to a 4-point step function.

This script therefore re-expresses everything against ``n_pos`` (positives
actually drawn) and evaluates GUARDED variants that decline to recalibrate when
the evidence is too thin:

  local          always adopt the locally selected tau (recalibrate.py's arm)
  minpos_k       adopt only if the draw contains >= k positives, else keep frozen
  margin_m       adopt only if the local tau beats the frozen tau ON THE
                 CALIBRATION SET by >= m F2.  Note this comparison is made on
                 the same points tau was fit to, so it is optimistically biased;
                 the number reported here is nonetheless the honest HELD-OUT
                 consequence of following that rule.
  ppr_guard      LABEL-FREE trigger + label-based fix: recalibrate only if the
                 frozen tau flags an implausible fraction of the UNLABELLED
                 local scans (predicted-positive rate outside [lo, hi]).  This
                 is the cheapest rule to deploy -- the trigger costs no labels
                 and fires exactly on the runaway cases the study found.

All arms are scored on the held-out remainder of the same draw, so every
comparison is paired.

Run:
    python outer-benchmark/recalib/protocol.py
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
for _p in (_THIS_DIR, _BINEXP):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from metrics import f2_score  # noqa: E402
from fast_tau import best_tau_f2_fast as best_tau_f2  # noqa: E402
from recalibrate import load_indomain_val, DATASETS, SEEDS  # noqa: E402

N_CALS = (10, 20, 30, 50, 75, 100, 150, 200, 300)
N_DRAWS = 300
PPR_LO, PPR_HI = 0.02, 0.60      # plausible predicted-positive rate for a slide


def draw_records(name, scores_all, y, frozen, n_cals, n_draws, rng_seed=0):
    n = len(y)
    recs = []
    for si, seed in enumerate(SEEDS):
        scores = scores_all[si]
        tau_frozen, _ = frozen[seed]
        ppr_all = float((scores >= tau_frozen).mean())   # label-free, whole local set
        for n_cal in n_cals:
            if n_cal >= n:
                continue
            rng = np.random.default_rng(rng_seed + 7919 * si + n_cal)
            for d in range(n_draws):
                perm = rng.permutation(n)
                cal, rest = perm[:n_cal], perm[n_cal:]
                s_cal, y_cal = scores[cal], y[cal]
                s_ev, y_ev = scores[rest], y[rest]
                n_pos = int(y_cal.sum())

                if n_pos == 0:
                    tau_local = tau_frozen
                else:
                    tau_local, _ = best_tau_f2(s_cal, y_cal)

                _, f2_o = best_tau_f2(s_ev, y_ev)
                recs.append(dict(
                    dataset=name, seed=seed, n_cal=n_cal, draw=d, n_pos=n_pos,
                    tau_frozen=tau_frozen, tau_local=tau_local, ppr_all=ppr_all,
                    f2_frozen=f2_score(y_ev, (s_ev >= tau_frozen).astype(int)),
                    f2_local=f2_score(y_ev, (s_ev >= tau_local).astype(int)),
                    f2_oracle=f2_o,
                    # calibration-set F2 of each tau (what a margin rule can see)
                    cal_f2_frozen=f2_score(y_cal, (s_cal >= tau_frozen).astype(int)),
                    cal_f2_local=f2_score(y_cal, (s_cal >= tau_local).astype(int)),
                ))
    return pd.DataFrame(recs)


def apply_arms(df):
    """Add held-out F2 for each guarded arm (choose tau_local or tau_frozen)."""
    out = {}
    out["local"] = df["f2_local"]
    for k in (1, 3, 5, 10):
        use = df["n_pos"] >= k
        out[f"minpos_{k}"] = np.where(use, df["f2_local"], df["f2_frozen"])
    for m in (0.0, 0.05, 0.10):
        use = (df["cal_f2_local"] - df["cal_f2_frozen"]) >= m
        out[f"margin_{m:.2f}"] = np.where(use, df["f2_local"], df["f2_frozen"])
    use = (df["ppr_all"] < PPR_LO) | (df["ppr_all"] > PPR_HI)
    out["ppr_guard"] = np.where(use, df["f2_local"], df["f2_frozen"])
    # ppr trigger AND enough positives -- the recommended composite
    use2 = use & (df["n_pos"] >= 3)
    out["ppr_guard+minpos3"] = np.where(use2, df["f2_local"], df["f2_frozen"])
    return pd.DataFrame(out, index=df.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score-dir", default=os.path.join(_THIS_DIR, "scores"))
    ap.add_argument("--out-dir", default=os.path.join(_THIS_DIR, "results"))
    ap.add_argument("--n-draws", type=int, default=N_DRAWS)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    frozen = load_indomain_val()
    parts = []
    for name in DATASETS:
        z = np.load(os.path.join(args.score_dir, f"{name}.npz"), allow_pickle=True)
        print(f"[{name}] drawing...")
        parts.append(draw_records(name, z["scores"], z["y"], frozen,
                                  N_CALS, args.n_draws))
    df = pd.concat(parts, ignore_index=True)
    arms = apply_arms(df)
    full = pd.concat([df, arms.add_prefix("arm_")], axis=1)
    full.to_csv(os.path.join(args.out_dir, "protocol_draws.csv.gz"),
                index=False, compression="gzip")

    pd.set_option("display.width", 250)

    print("\n=== held-out F2 by arm, pooled over seeds, at n_cal=50 ===")
    sub = full[full.n_cal == 50]
    cols = ["f2_frozen"] + [f"arm_{c}" for c in arms.columns] + ["f2_oracle"]
    print(sub.groupby("dataset")[cols].mean().round(4).to_string())

    print("\n=== how many POSITIVES does local recalibration need? ===")
    print("(delta = held-out F2(local) - F2(frozen), pooled all n_cal)")
    bins = [-1, 0, 1, 2, 4, 7, 12, 20, 10 ** 6]
    labs = ["0", "1", "2", "3-4", "5-7", "8-12", "13-20", "21+"]
    full["pos_bin"] = pd.cut(full["n_pos"], bins=bins, labels=labs)
    full["delta"] = full["arm_local"] - full["f2_frozen"]
    # split by whether the frozen tau was already broken on that seed/dataset
    full["frozen_broken"] = full["f2_frozen"] < 0.30
    for broken, lab in [(True, "frozen tau BROKEN (F2<0.30)"),
                        (False, "frozen tau OK (F2>=0.30)")]:
        s = full[full.frozen_broken == broken]
        g = s.groupby("pos_bin", observed=True).agg(
            n=("delta", "size"), delta=("delta", "mean"),
            win=("delta", lambda x: (x > 0).mean()))
        print(f"\n-- {lab} --")
        print(g.round(4).to_string())

    print("\n=== per-dataset x n_cal: recommended arm vs always-recalibrate ===")
    g = full.groupby(["dataset", "n_cal"])[
        ["f2_frozen", "arm_local", "arm_ppr_guard+minpos3", "f2_oracle"]].mean()
    print(g.round(4).to_string())

    g.to_csv(os.path.join(args.out_dir, "protocol_summary.csv"))
    print(f"\nWrote protocol_draws.csv.gz + protocol_summary.csv to {args.out_dir}")


if __name__ == "__main__":
    main()
