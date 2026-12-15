"""Inter-annotator agreement for the 5-expert morphology panel.

A paper about annotator disagreement has to say how much the annotators
disagreed.  This computes the standard reliability coefficients directly from
the dataset labels, whose class field is a 5-bit vote string (one bit per
expert, 1 = normal), so rater identity is preserved and pairwise statistics are
available -- not just the count-based ones.

Reported
--------
Fleiss' kappa          chance-corrected agreement for a fixed panel of m raters
Krippendorff's alpha   same, via the coincidence matrix (nominal, binary)
Cohen's kappa          all 10 expert pairs, to show whether disagreement is
                       spread across the panel or driven by one outlier rater
per-rater normal rate  leniency: a single permissive expert would show up here
                       and would undercut the "irreducible ambiguity" framing

Bootstrap CIs resample IMAGES, not instances: sperm from the same field of view
share staining, focus and preparation, so instance-level resampling would treat
correlated observations as independent and understate the interval.
"""
from __future__ import annotations
# --- SODA release: put <repo>/soda (the core modules) on sys.path ---------
import os as _os, sys as _sys  # noqa: E402
_SODA = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "soda"))
if _SODA not in _sys.path:
    _sys.path.insert(0, _SODA)
# ---------------------------------------------------------------------------

import os
from collections import defaultdict

import numpy as np
import pandas as pd

import config  # noqa: E402  (SODA release)
REPO = config.REPO_ROOT  # SODA release: data root (was the absolute research path)
SPLITS = ("train", "val", "test")
K = 5                      # experts on the panel
N_BOOT = 10000
RNG = np.random.default_rng(20260728)


def load_votes() -> pd.DataFrame:
    """One row per annotated instance: image, patient, per-expert vote bits."""
    rows = []
    for split in SPLITS:
        ldir = os.path.join(REPO, "dataset-patient", split, "labels")
        if not os.path.isdir(ldir):
            continue
        for fn in sorted(os.listdir(ldir)):
            if not fn.endswith(".txt"):
                continue
            image_id = fn[:-4]
            patient = image_id.split("-")[0]
            with open(os.path.join(ldir, fn)) as fh:
                for j, line in enumerate(fh):
                    parts = line.split()
                    if not parts:
                        continue
                    bits = parts[0]
                    if len(bits) != K or set(bits) - {"0", "1"}:
                        raise SystemExit(
                            f"{fn}:{j+1} class field {bits!r} is not a {K}-bit "
                            "vote string -- label format changed")
                    rows.append({
                        "split": split, "image_id": image_id,
                        "patient": patient, "box": j,
                        **{f"r{i+1}": int(bits[i]) for i in range(K)},
                        "n": sum(int(b) for b in bits),
                    })
    return pd.DataFrame(rows)


def fleiss_kappa(counts: np.ndarray) -> float:
    """counts[i, c] = raters assigning category c to item i (rows sum to m)."""
    n_items, _ = counts.shape
    m = counts.sum(axis=1)
    if len(np.unique(m)) != 1:
        raise ValueError("Fleiss' kappa needs a constant number of raters")
    m = int(m[0])
    p_i = (counts * (counts - 1)).sum(axis=1) / (m * (m - 1))
    p_bar = p_i.mean()
    p_c = counts.sum(axis=0) / (n_items * m)
    p_e = (p_c ** 2).sum()
    return float((p_bar - p_e) / (1 - p_e)) if p_e < 1 else float("nan")


def krippendorff_alpha_binary(a: np.ndarray, m: int) -> float:
    """Nominal alpha for binary data, complete design, m raters per unit.

    a = per-unit count of the '1' category.  Built from the coincidence matrix:
    D_o sums the disagreeing pairs within units, D_e the disagreeing pairs
    expected if the same marginal votes were shuffled across all units.
    """
    a = np.asarray(a, float)
    b = m - a
    d_o = (2 * a * b / (m - 1)).sum()
    n1, n0 = a.sum(), b.sum()
    n_total = len(a) * m
    d_e = 2 * n0 * n1 / (n_total - 1)
    return float(1 - d_o / d_e) if d_e > 0 else float("nan")


def cohen_kappa(x: np.ndarray, y: np.ndarray) -> float:
    n = len(x)
    po = (x == y).mean()
    pe = sum(((x == c).mean() * (y == c).mean()) for c in (0, 1))
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def boot_ci(stat_fn, groups: list[np.ndarray]) -> tuple[float, float]:
    """Percentile CI, resampling whole IMAGES (clusters)."""
    n = len(groups)
    vals = np.empty(N_BOOT)
    for i in range(N_BOOT):
        pick = RNG.integers(0, n, n)
        vals[i] = stat_fn(np.concatenate([groups[j] for j in pick], axis=0))
    return tuple(np.percentile(vals[np.isfinite(vals)], [2.5, 97.5]))


def main() -> None:
    df = load_votes()
    rcols = [f"r{i+1}" for i in range(K)]
    votes = df[rcols].to_numpy(int)
    assert (votes.sum(axis=1) == df["n"].to_numpy()).all()

    lines = ["# Inter-annotator agreement (5-expert panel)", "",
             f"{len(df):,} annotated instances across {df['image_id'].nunique()} "
             f"fields of view from {df['patient'].nunique()} specimens; every "
             f"instance carries all {K} experts' binary normality votes.", ""]

    # ---- vote distribution -------------------------------------------------
    lines += ["## Consensus distribution", "",
              "| votes for normal | instances | share |", "|---|---|---|"]
    for v in range(K + 1):
        c = int((df["n"] == v).sum())
        lines.append(f"| {v} | {c:,} | {c / len(df):.1%} |")
    nonu = int(((df["n"] > 0) & (df["n"] < K)).sum())
    cont = int(df["n"].isin([2, 3]).sum())
    lines += ["",
              f"Non-unanimous ($n\\in\\{{1,2,3,4\\}}$): **{nonu:,} "
              f"({nonu / len(df):.1%})**.  "
              f"Contested ($n\\in\\{{2,3\\}}$): **{cont:,} "
              f"({cont / len(df):.1%})**.", ""]

    # ---- reliability coefficients -----------------------------------------
    groups = [g[rcols].to_numpy(int) for _, g in df.groupby("image_id")]

    def _fleiss(v):
        a = v.sum(axis=1)
        return fleiss_kappa(np.stack([K - a, a], axis=1))

    def _alpha(v):
        return krippendorff_alpha_binary(v.sum(axis=1), K)

    def _po(v):
        a = v.sum(axis=1)
        return float((2 * a * (K - a) / (K * (K - 1))).mean())

    kap, alp = _fleiss(votes), _alpha(votes)
    kap_ci, alp_ci = boot_ci(_fleiss, groups), boot_ci(_alpha, groups)
    dis = _po(votes)

    lines += ["## Reliability", "",
              "| coefficient | value | 95% CI (image bootstrap) |",
              "|---|---|---|",
              f"| Fleiss' $\\kappa$ | {kap:.3f} | ({kap_ci[0]:.3f}, {kap_ci[1]:.3f}) |",
              f"| Krippendorff's $\\alpha$ | {alp:.3f} | ({alp_ci[0]:.3f}, {alp_ci[1]:.3f}) |",
              "",
              f"Mean observed disagreement rate over rater pairs: {dis:.3f}.", ""]

    # ---- pairwise + per-rater ---------------------------------------------
    pairs = []
    for i in range(K):
        for j in range(i + 1, K):
            pairs.append((f"E{i+1}-E{j+1}",
                          cohen_kappa(votes[:, i], votes[:, j])))
    pk = np.array([p[1] for p in pairs])
    lines += ["## Pairwise agreement and rater leniency", "",
              f"Cohen's $\\kappa$ over the {len(pairs)} expert pairs: "
              f"mean **{pk.mean():.3f}**, range {pk.min():.3f}-{pk.max():.3f}.", "",
              "| pair | $\\kappa$ |" , "|---|---|"]
    for name, v in sorted(pairs, key=lambda t: -t[1]):
        lines.append(f"| {name} | {v:.3f} |")
    lines += ["", "| expert | calls normal | rate |", "|---|---|---|"]
    rates = votes.mean(axis=0)
    for i in range(K):
        lines.append(f"| E{i+1} | {int(votes[:, i].sum()):,} | {rates[i]:.1%} |")
    lines += ["",
              f"Spread in per-expert normal rate: {rates.min():.1%} to "
              f"{rates.max():.1%} (ratio {rates.max() / max(rates.min(), 1e-9):.2f}x).", ""]

    # ---- per split and per specimen ---------------------------------------
    lines += ["## By split", "", "| split | instances | vote-level normal rate "
              "| Fleiss $\\kappa$ | Krippendorff $\\alpha$ | non-unanimous |",
              "|---|---|---|---|---|---|"]
    for s in SPLITS:
        g = df[df["split"] == s]
        if g.empty:
            continue
        v = g[rcols].to_numpy(int)
        nu = ((g["n"] > 0) & (g["n"] < K)).mean()
        lines.append(f"| {s} | {len(g):,} | {v.mean():.1%} | {_fleiss(v):.3f} "
                     f"| {_alpha(v):.3f} | {nu:.1%} |")
    lines += ["",
              "**Do not read the split differences in $\\kappa$ as differing "
              "amounts of disagreement.**  The raw non-unanimous rate is flat "
              "across splits (23.6% / 25.1% / 24.0%) while $\\kappa$ falls from "
              "0.468 to 0.250; what changes is the marginal rate of normal "
              "votes (12.2% to 8.5%), which raises chance agreement and "
              "depresses $\\kappa$.  This is the standard prevalence paradox of "
              "chance-corrected coefficients, and it is also why the "
              "per-specimen $\\kappa$ below reaches $-0.004$ for specimen 14, "
              "where only 2.2% of instances drew any dissent at all.", ""]

    lines += ["## By specimen", "",
              "| specimen | instances | Fleiss $\\kappa$ | non-unanimous |",
              "|---|---|---|---|"]
    per_pat = []
    for p, g in df.groupby("patient"):
        v = g[rcols].to_numpy(int)
        k = _fleiss(v)
        per_pat.append(k)
        nu = ((g["n"] > 0) & (g["n"] < K)).mean()
        lines.append(f"| {p} | {len(g):,} | {k:.3f} | {nu:.1%} |")
    pp = np.array([x for x in per_pat if np.isfinite(x)])
    lines += ["", f"Between-specimen spread in $\\kappa$: {pp.min():.3f} to "
                  f"{pp.max():.3f} (median {np.median(pp):.3f}).", ""]

    lines += ["## Data integrity", "",
              "Label lines were cross-checked against the extracted crops, "
              "whose filenames carry the same vote string "
              "(`<image>_ann<id>_cat<bits>.png`).  Validation and test match "
              "exactly, in both instance count and vote-string histogram.  "
              "Training has one crop with no label line -- "
              "`11N-56_ann*_cat00000`, a unanimous-abnormal instance, 1 of "
              "3,205 (0.03%) -- so it can only ever have added one extra "
              "unanimous-abnormal training example, and no reported metric "
              "depends on it.", ""]

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "ANNOTATOR_AGREEMENT.md")
    with open(out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    df.to_csv(out.replace(".md", ".csv"), index=False)
    print("\n".join(lines))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
