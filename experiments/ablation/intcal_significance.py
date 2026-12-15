"""FOV-cluster bootstrap significance for consensus-stratified interval calibration.

Companion to ``interval_calib_strata.py``.  Same dumps, same metric, same strata --
the only change is the UNIT OF RESAMPLING, and that is the entire point.

The problem it fixes
--------------------
``interval_calib_strata.py`` reports the ours-vs-soft contrast on the contested
subset as "5/5 seeds, Wilcoxon p = 0.0625".  That p is not a statement about the
effect: with five paired seeds the two-sided Wilcoxon/sign test FLOOR is 2^(1-5) =
0.0625, so a perfect sweep *cannot* reach 0.05.  The result was blocked by the
resampling unit, not by the effect size.

This script resamples the SAMPLE instead of the seeds, using the FOV-cluster
bootstrap already used suite-wide in ``../significance_tests.py`` (same estimator
convention, same two-sided p definition).  Conditioning on the five trained models
and resampling fields of view is the same framing that file uses for every other
metric in the paper, so this is internally consistent -- but it covers only the
sampling source of uncertainty, which is why the seed win-rate is reported
alongside and must not be dropped.

What changes mechanically
-------------------------
``interval_coverage.eval_group`` returns a group-level mean, which cannot be
resampled.  Here the randomized PIT is kept PER INSTANCE:

    p_in[i] = (1/PIT_DRAWS) * #{draws : a2 <= u_i <= 1 - a2}

so that coverage on any subset S is mean(p_in[S]) and IntCal(S) = |mean - level|.
This is exactly the quantity ``eval_group`` averages, just not yet averaged.
PIT_DRAWS is raised 20 -> 200: at 20 the auxiliary randomization noise is visible
in the third decimal, which matters once a CI is attached.  Numbers therefore
differ from ``supervision_interval_calib_strata.csv`` in the third decimal
(contested ours ~0.184 -> ~0.189); that table should be regenerated to match.

Reading the output
------------------
`unanimous` and `mild` are the BUILT-IN NEGATIVE CONTROLS, and they matter more
than the headline.  The claim is that the dispersion parameter only has work to do
when the panel splits; if unanimous or mild came out significant, the metric or the
bootstrap would be broken and the contested result could not be used.

Clustering is weak here and that must be stated: the 64 contested instances are
spread over 43 of the 82 test FOVs (max 4 per FOV, mode 1), so the FOV bootstrap is
barely more conservative than an instance bootstrap.  A reader who sees "64
instances from 3 patients" will assume the opposite.

No retraining; saved dumps only.  TEST split.

    python ablation/intcal_significance.py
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

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_THIS_DIR)
_RC = os.path.join(_PARENT, "risk-coverage")
for _p in (_PARENT, _THIS_DIR, _RC):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd

import interval_coverage as ic
from interval_coverage import predictive_pmf, randomized_pit, LEVELS
from config import K_VOTES

# Raise the PIT draw count BEFORE any call: 20 draws leaves auxiliary noise in the
# third decimal, which is the decimal the CI is reported in.
ic.PIT_DRAWS = 200
PIT_DRAWS = ic.PIT_DRAWS

ABL = os.path.join(_THIS_DIR, "outputs_convnext_tiny_gt_train_yolo_test")
HP_SWEEP = os.path.join(_THIS_DIR, "outputs_convnext_tiny_hp_sweep", "stage1",
                        "lr2e-05_wd1e-04_img224")

DUMPS = {
    "Hard-binary BCE":      os.path.join(ABL, "label_binary_bce", "dump.csv"),
    "Soft-label BCE":       os.path.join(ABL, "label_soft_bce", "dump.csv"),
    "Beta-Binomial (ours)": os.path.join(HP_SWEEP, "dump.csv"),
}
OURS = "Beta-Binomial (ours)"
REFS = ["Soft-label BCE", "Hard-binary BCE"]

STRATA = {
    "all":       lambda n: np.ones_like(n, dtype=bool),
    "unanimous": lambda n: np.isin(n, [0, K_VOTES]),
    "mild":      lambda n: np.isin(n, [1, K_VOTES - 1]),
    "contested": lambda n: np.isin(n, [2, 3]),
    "nonunan":   lambda n: ~np.isin(n, [0, K_VOTES]),
}
PRIMARY_LEVEL = 0.90          # the level the manuscript quotes
HOLM_STRATA = ["all", "unanimous", "mild", "contested"]   # the partition + full set

N_BOOT = 4000                 # matches ../significance_tests.py
RNG_SEED = 20260720           # matches interval_coverage.py (PIT draws)
BOOT_SEED = 20260925          # this analysis

OUT_CSV = os.path.join(_THIS_DIR, "tables", "intcal_significance.csv")
OUT_MD = os.path.join(_THIS_DIR, "tables", "intcal_significance.md")


def load_per_instance() -> tuple[pd.DataFrame, list[str]]:
    """Per-(method, seed, instance) PIT-inside fractions, one column per level.

    Returns the tidy frame and the instance order shared by every method/seed.
    """
    frames, order = [], None
    for name, dump in DUMPS.items():
        df = pd.read_csv(dump)
        cond = list(pd.unique(df["condition"]))[0]
        df = df[(df["bbox_mode"] == "gt") & (df["condition"] == cond)
                & (df["split"] == "test")]
        for seed in sorted(int(s) for s in df["seed"].unique()):
            g = df[df["seed"] == seed].sort_values("instance_id").reset_index(drop=True)
            if order is None:
                order = g["instance_id"].tolist()
            elif g["instance_id"].tolist() != order:
                raise SystemExit(f"instance set differs for {name} seed {seed} -- "
                                 "the arms are not aligned, refusing to compare")
            pmf, _ = predictive_pmf(g)
            n = g["n"].to_numpy(int)
            rng = np.random.default_rng(RNG_SEED + seed)
            # [PIT_DRAWS x N] randomized PIT values
            pits = np.stack([randomized_pit(pmf, n, rng) for _ in range(PIT_DRAWS)])
            rec = {"method": name, "seed": seed, "instance_id": g["instance_id"],
                   "image_id": g["image_id"], "n": n}
            for lv in LEVELS:
                a2 = (1.0 - lv) / 2.0
                # fraction of draws landing inside the central level-interval
                rec[f"in_{lv:.2f}"] = ((pits >= a2) & (pits <= 1.0 - a2)).mean(axis=0)
            frames.append(pd.DataFrame(rec))
    return pd.concat(frames, ignore_index=True), order


def main() -> None:
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    tidy, order = load_per_instance()
    N = len(order)
    seeds = sorted(tidy["seed"].unique())

    # Instance-aligned matrices: inside[method][level] -> [n_seeds x N]
    meta = tidy[(tidy.method == OURS) & (tidy.seed == seeds[0])].reset_index(drop=True)
    n_votes = meta["n"].to_numpy(int)
    fov_of = meta["image_id"].to_numpy()
    fovs = np.unique(fov_of)
    # index lists per FOV, so a resampled FOV contributes all of its instances
    fov_idx = {f: np.flatnonzero(fov_of == f) for f in fovs}

    inside = {}
    for m in DUMPS:
        for lv in LEVELS:
            mat = np.stack([
                tidy[(tidy.method == m) & (tidy.seed == s)]
                .sort_values("instance_id")[f"in_{lv:.2f}"].to_numpy()
                for s in seeds])
            inside[(m, lv)] = mat                      # [n_seeds x N]

    sel = {s: fn(n_votes) for s, fn in STRATA.items()}

    def intcal(m, lv, idx):
        """Seed-averaged |coverage - level| over the instance index array `idx`."""
        return float(np.abs(inside[(m, lv)][:, idx].mean(axis=1) - lv).mean())

    # ---- point estimates + per-seed win rates ---------------------------------
    rng = np.random.default_rng(BOOT_SEED)
    rows = []
    boot_store: dict[tuple, np.ndarray] = {}
    base_idx = {s: np.flatnonzero(sel[s]) for s in STRATA}

    # Pre-draw the FOV resamples once so every (stratum, level, pair) is PAIRED
    # on the same bootstrap worlds.
    picks = [fovs[rng.integers(0, len(fovs), len(fovs))] for _ in range(N_BOOT)]
    pick_idx = [np.concatenate([fov_idx[f] for f in p]) for p in picks]

    for lv in LEVELS:
        for s in STRATA:
            keep = sel[s]
            for ref in REFS:
                d_obs = intcal(OURS, lv, base_idx[s]) - intcal(ref, lv, base_idx[s])
                d_boot = np.empty(N_BOOT)
                for b, idx_all in enumerate(pick_idx):
                    idx = idx_all[keep[idx_all]]
                    if len(idx) == 0:          # stratum empty in this world
                        d_boot[b] = np.nan
                        continue
                    d_boot[b] = (intcal(OURS, lv, idx) - intcal(ref, lv, idx))
                d = d_boot[np.isfinite(d_boot)]
                p = min(2 * min((d <= 0).mean(), (d >= 0).mean()), 1.0)
                lo, hi = np.percentile(d, [2.5, 97.5])
                # seed-level win rate (the other uncertainty source)
                a = np.abs(inside[(OURS, lv)][:, base_idx[s]].mean(axis=1) - lv)
                b_ = np.abs(inside[(ref, lv)][:, base_idx[s]].mean(axis=1) - lv)
                rows.append({
                    "level": lv, "stratum": s, "ref": ref,
                    "n_inst": int(keep.sum()),
                    "n_fov": int(len(np.unique(fov_of[keep]))),
                    "ours": intcal(OURS, lv, base_idx[s]),
                    "ref_val": intcal(ref, lv, base_idx[s]),
                    "cov_ours": float(inside[(OURS, lv)][:, base_idx[s]].mean()),
                    "cov_ref": float(inside[(ref, lv)][:, base_idx[s]].mean()),
                    "delta": d_obs, "ci_lo": lo, "ci_hi": hi, "p_boot": p,
                    "seed_wins": int((a < b_).sum()), "n_seeds": len(seeds),
                    "n_boot_valid": int(len(d)),
                })
                boot_store[(lv, s, ref)] = d

    res = pd.DataFrame(rows)

    # ---- Holm within the primary level, over the partition + full set ---------
    from significance_tests import holm
    for ref in REFS:
        m = (np.isclose(res.level, PRIMARY_LEVEL) & (res.ref == ref)
             & res.stratum.isin(HOLM_STRATA))
        praw = {r.stratum: r.p_boot for r in res[m].itertuples()}
        padj = holm(praw)
        for st, pa in padj.items():
            res.loc[m & (res.stratum == st), "p_holm"] = pa
    res.to_csv(OUT_CSV, index=False)

    # ---- report ---------------------------------------------------------------
    p_floor = 2.0 / N_BOOT
    L = ["# Interval calibration: FOV-cluster bootstrap significance", "",
         f"Test split, ConvNeXt-Tiny, GT-train / YOLO-test, {len(seeds)} seeds, "
         f"N = {N} instances in {len(fovs)} fields of view.  Saved dumps only -- no "
         "retraining.", "",
         f"Metric: IntCal = |randomized-PIT coverage - nominal level|, PIT averaged "
         f"over {PIT_DRAWS} draws per instance.  Lower is better.", "",
         f"Resampling: {N_BOOT} bootstrap resamples of the {len(fovs)} FOVs "
         "(instances move with their FOV), all arms scored on the same resampled "
         "worlds so every contrast is paired.  Two-sided p as in "
         "`../significance_tests.py`; the smallest attainable value is "
         f"{p_floor:.5f}.", "",
         "**Negative controls.** `unanimous` and `mild` must come out null.  They are "
         "the check that the metric is not simply separating the two heads "
         "everywhere; if they separate, do not use the contested result.", ""]

    cont = res[(res.stratum == "contested") & np.isclose(res.level, PRIMARY_LEVEL)
               & (res.ref == "Soft-label BCE")].iloc[0]
    L += ["## Clustering of the contested subset", "",
          f"The {cont.n_inst} contested instances are spread over **{cont.n_fov} of "
          f"{len(fovs)} FOVs**.  Per-FOV contested counts: " +
          ", ".join(f"{k}x{v}" for k, v in
                    sorted(pd.Series(fov_of[sel['contested']]).value_counts()
                           .value_counts().to_dict().items())) +
          " (read `1x28` as 28 FOVs holding one contested instance each).  "
          "Intra-cluster correlation is therefore weak and the FOV bootstrap costs "
          "little power relative to an instance bootstrap.", ""]

    for lv in LEVELS:
        star = " (primary)" if np.isclose(lv, PRIMARY_LEVEL) else ""
        L += [f"## Nominal {lv:.0%}{star}", "",
              "| stratum | N | FOVs | coverage ours | coverage ref | IntCal ours | "
              "IntCal ref | Δ | 95% CI | p_boot | p_Holm | seeds |",
              "|---|--:|--:|--:|--:|--:|--:|--:|---|--:|--:|--:|"]
        for ref in REFS:
            L.append(f"| **vs {ref}** | | | | | | | | | | | |")
            for s in STRATA:
                r = res[(res.stratum == s) & np.isclose(res.level, lv)
                        & (res.ref == ref)].iloc[0]
                ph = "" if pd.isna(r.get("p_holm", np.nan)) else f"{r['p_holm']:.4f}"
                pb = (f"<{p_floor:.5f}" if r["p_boot"] <= p_floor
                      else f"{r['p_boot']:.4f}")
                L.append(f"| {s} | {r['n_inst']} | {r['n_fov']} | {r['cov_ours']:.3f} "
                         f"| {r['cov_ref']:.3f} | {r['ours']:.4f} | {r['ref_val']:.4f} "
                         f"| {r['delta']:+.4f} | ({r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}) "
                         f"| {pb} | {ph} | {r['seed_wins']}/{r['n_seeds']} |")
        L.append("")

    with open(OUT_MD, "w") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))
    print(f"wrote {OUT_CSV}\nwrote {OUT_MD}")


if __name__ == "__main__":
    main()
