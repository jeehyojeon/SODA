#!/usr/bin/env python3
"""Aggregate fewshot_finetune.py draws into results/summary.md.

Deployable F2 = F2 at a tau chosen from the local labels only: the local-set
argmax for the zero-shot arms, the cross-fitted out-of-fold argmax (`f2_cv`)
for the fine-tuned arms.  Paired Δ vs zs_local per (seed, draw) unit; 95% CI by
bootstrap over seeds (draws nested inside their seed).
"""
from __future__ import annotations
# --- SODA release: put <repo>/soda (the core modules) on sys.path ---------
import os as _os, sys as _sys  # noqa: E402
_SODA = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..", "soda"))
if _SODA not in _sys.path:
    _sys.path.insert(0, _SODA)
# ---------------------------------------------------------------------------

import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = ["zs_frozen", "zs_local", "ft_head", "ft_full"]
LABEL = {"zs_frozen": "zero-shot, frozen tau", "zs_local": "zero-shot + local tau (recalib)",
         "ft_head": "fine-tune head only", "ft_full": "fine-tune full"}
REF = "zs_local"
N_BOOT = 4000
RNG = np.random.default_rng(20261028)


def seed_boot_ci(diff: pd.DataFrame) -> tuple[float, float]:
    seeds = diff["seed"].unique()
    by_seed = {s: diff[diff.seed == s]["d"].to_numpy() for s in seeds}
    stats = [np.mean(np.concatenate([by_seed[s] for s in RNG.choice(seeds, len(seeds))]))
             for _ in range(N_BOOT)]
    return tuple(np.percentile(stats, [2.5, 97.5]))


def main() -> None:
    df = pd.read_csv(os.path.join(HERE, "results", "fewshot_draws.csv"))
    df["f2_deploy"] = np.where(df["arm"].str.startswith("ft_"), df["f2_cv"], df["f2"])
    key = ["dataset", "seed", "n_local", "draw"]

    L = ["# Few-shot local fine-tuning at a new site", "",
         "Frozen headline SODA model (ConvNeXt-Tiny, Beta head), 5 seeds × "
         f"{df.draw.nunique()} label-stratified draws per budget.  Each draw: n local labelled "
         "crops → fine-tune / recalibrate; every arm scored on the SAME remainder.  "
         "Deployable F2 uses a tau chosen from the local labels only (cross-fitted for "
         "fine-tuned arms).  Δ = arm − zero-shot+local-tau, 95% CI = seed bootstrap.", ""]
    for name in df.dataset.unique():
        d = df[df.dataset == name]
        prev = d.groupby(key)["pos_local"].first().groupby("n_local").mean()
        L += [f"## {name}", "",
              "| n local (≈pos) | arm | AUC | ΔAUC (95% CI) | AP | F2 deployable | ΔF2 (95% CI) | F2 oracle-tau |",
              "|---|---|---|---|---|---|---|---|"]
        for n in sorted(d.n_local.unique()):
            dn = d[d.n_local == n]
            ref = dn[dn.arm == REF].set_index(key)
            for arm in ARMS:
                a = dn[dn.arm == arm].set_index(key)
                cells = []
                for m in ("auc", "f2_deploy"):
                    if arm == REF:
                        cells.append("—")
                        continue
                    diff = (a[m] - ref[m]).rename("d").reset_index()
                    lo, hi = seed_boot_ci(diff)
                    star = "**" if lo > 0 or hi < 0 else ""
                    cells.append(f"{star}{diff.d.mean():+.3f}{star} ({lo:+.3f}, {hi:+.3f})")
                L.append(f"| {n} ({prev[n]:.0f}) | {LABEL[arm]} | {a.auc.mean():.3f} | {cells[0]} | "
                         f"{a.ap.mean():.3f} | {a.f2_deploy.mean():.3f} | {cells[1]} | "
                         f"{a.f2_oracle.mean():.3f} |")
        L.append("")
    ins = df[df.arm.str.startswith("ft_")].groupby(["dataset", "arm"])[["f2", "f2_cv"]].mean()
    L += ["## Why the cross-fitted tau", "",
          "F2 of the fine-tuned arms with tau picked on the model's OWN training scores "
          "(in-sample) vs the cross-fitted tau, averaged over all budgets:", "",
          "| dataset | arm | F2 in-sample tau | F2 cross-fitted tau |", "|---|---|---|---|"]
    for (ds, arm), r in ins.iterrows():
        L.append(f"| {ds} | {LABEL[arm]} | {r.f2:.3f} | {r.f2_cv:.3f} |")
    with open(os.path.join(HERE, "results", "summary.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
