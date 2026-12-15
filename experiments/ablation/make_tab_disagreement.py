"""Build the disagreement table that REPLACES tab:disagreement_score (the scrapped Delta
table) and tab:disagreement (the IntCal table).

Two column groups, two directions of conditioning, no new metric introduced:

  (i) MODEL -> TRUTH.  Rank all 640 test instances by the disagreement score
      d(x) = -|p_hat - 1/2| and cut into three EQUAL thirds (213/213/214) using the test
      ranking only -- label-free, so no leakage, and equal sizes so the columns are
      comparable across rows (val-frozen boundaries make the tiers 226 vs 403 wide and
      purity stops being row-comparable).  Cell = what fraction of the 64 truly contested
      instances landed in that third.  The three cells sum to 100% by construction, so
      only two are free; `mid` is carried anyway because it exposes NON-MONOTONE rankings
      (Shahali 2024: 53.4 / 16.9 / 29.7).

 (ii) TRUTH -> MODEL.  Vote NLL, the metric already reported in the baseline table, split
      by the true consensus level.  Read the three cells TOGETHER: a globally
      under-confident model buys a good `contested` cell by paying on `unanimous`
      (Shahali 1.186 contested / 3.154 unanimous).  Aggregate NLL, quoted in the footnote,
      is the guard.

WHAT IS AND IS NOT CLAIMED.  Ours is first on the two model-side columns and on unanimous
NLL, and first on aggregate NLL.  It is NOT first on contested NLL -- Shahali 2024, Zhang
2022, Evidential and Confusion matrix all score lower there, every one of them while being
markedly worse on unanimous NLL.  Do not bold that cell for us; the claim is the joint
pattern, not the single column.  Beta-vs-soft on contested NLL is significant at the
instance level (paired bootstrap -0.164, 95% CI [-0.301, -0.047]) but only 3/5 by seed.

    python ablation/make_tab_disagreement.py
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

BE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BE not in sys.path:
    sys.path.insert(0, BE)

import numpy as np
import pandas as pd
from scipy.special import gammaln

from config import K_VOTES

PUB = f"{BE}/baseline/outputs_gt_train_yolo_test"
TINY = f"{BE}/baseline/outputs_gt_train_yolo_test_convnext_tiny"
HP = f"{BE}/ablation/outputs_convnext_tiny_hp_sweep/stage1/lr2e-05_wd1e-04_img224"
ABL = f"{BE}/ablation/outputs_convnext_tiny_gt_train_yolo_test"

OURS = "ours"
# (block, latex row label, dump).  Block (a) keeps the row order the paper already uses.
SPEC = [
    ("a", r"~\cite{riordon2019}",          f"{PUB}/vgg16/dump.csv"),
    ("a", r"~\cite{liu2021automatic}",     f"{PUB}/liu2021/dump.csv"),
    ("a", r"~\cite{zhang2022improving}",   f"{PUB}/zhang2022/dump.csv"),
    ("a", r"~\cite{shahali2024}",          f"{PUB}/shahali2024/dump.csv"),
    ("a", r"~\cite{kilicc2025}",           f"{PUB}/killic2025/dump.csv"),
    ("a", r"~\cite{varzaneh2026}",         f"{PUB}/varzaneh2026/dump.csv"),
    ("b", r"~\cite{tanno2019learning}",    f"{TINY}/confusion_matrix/dump.csv"),
    ("b", r"~\cite{rodrigues2018deep}",    f"{TINY}/crowd_layer/dump.csv"),
    ("b", r"~\cite{sensoy2018evidential}", f"{TINY}/evidential/dump.csv"),
    ("c", r"Hard majority label + BCE",    f"{ABL}/label_binary_bce/dump.csv"),
    ("c", r"Soft (vote-mean) label + BCE",  f"{ABL}/label_soft_bce/dump.csv"),
    ("d", r"\textbf{\algname{} (ours)}",   f"{HP}/dump.csv"),
]
BLOCK_HEADER = {
    "a": r"\multicolumn{7}{l}{\textit{Sperm classification model using majority-label "
         r"supervision}}\\",
    "b": r"\multicolumn{7}{l}{\textit{Disagreement-aware methods (matched backbone and "
         r"seeds)}}\\",
    "c": r"\multicolumn{7}{l}{\textit{Supervision ablation (matched backbone and seeds)}}\\",
    "d": None,
}
UNAN, MILD, CONT = [0, K_VOTES], [1, K_VOTES - 1], [2, 3]
STRATA = {"unan": UNAN, "mild": MILD, "cont": CONT}
TIERS = ("high", "mid", "low")
OUT_CSV = os.path.join(BE, "ablation", "tables", "tab_disagreement_cells.csv")
OUT_TEX = os.path.join(BE, "ablation", "tables", "tab_disagreement.tex")


def load(dump: str) -> pd.DataFrame:
    df = pd.read_csv(dump)
    df = df[(df["bbox_mode"] == "gt") & (df["split"] == "test")].copy()
    conds = list(pd.unique(df["condition"]))
    cond = "beta" if "beta" in conds else conds[0]
    df = df[df["condition"] == cond].sort_values(["seed", "instance_id"])
    a, b = df["alpha"].to_numpy(float), df["beta"].to_numpy(float)
    df["is_beta"] = bool(np.isfinite(a).all() and np.isfinite(b).all())
    df["p_hat"] = (a / (a + b)) if df["is_beta"].iloc[0] \
        else df["score"].to_numpy(float)
    return df


def per_instance_nll(g: pd.DataFrame) -> np.ndarray:
    """NLL of the observed vote count under each family's own predictive PMF."""
    n = g["n"].to_numpy()
    lc = gammaln(K_VOTES + 1) - gammaln(n + 1) - gammaln(K_VOTES - n + 1)
    if bool(g["is_beta"].iloc[0]):
        a, b = g["alpha"].to_numpy(float), g["beta"].to_numpy(float)
        return -(lc + gammaln(a + n) + gammaln(b + K_VOTES - n) - gammaln(a + b + K_VOTES)
                 + gammaln(a + b) - gammaln(a) - gammaln(b))
    p = np.clip(g["score"].to_numpy(float), 1e-12, 1 - 1e-12)
    return -(lc + n * np.log(p) + (K_VOTES - n) * np.log(1 - p))


def cells_for(dump: str) -> dict:
    df = load(dump)
    seeds = sorted(int(s) for s in df["seed"].unique())
    rec = {k: [] for k in
           [f"recall_{t}" for t in TIERS] + [f"nll_{s}" for s in STRATA] + ["nll_all"]}
    for s in seeds:
        g = df[df["seed"] == s]
        n = g["n"].to_numpy()
        d = -np.abs(g["p_hat"].to_numpy(float) - 0.5)
        nll = per_instance_nll(g)
        # equal thirds of the test ranking, most-ambiguous first
        order = np.argsort(-d, kind="stable")
        cuts = np.array_split(order, 3)          # 214/213/213 -> high, mid, low
        cont = np.isin(n, CONT)
        for t, idx in zip(TIERS, cuts):
            rec[f"recall_{t}"].append(cont[idx].sum() / cont.sum() * 100)
        for name, vals in STRATA.items():
            rec[f"nll_{name}"].append(nll[np.isin(n, vals)].mean())
        rec["nll_all"].append(nll.mean())
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in rec.items()}


def main() -> None:
    rows, raw = [], []
    for block, label, dump in SPEC:
        if not os.path.exists(dump):
            print(f"MISSING {label}: {dump}")
            continue
        c = cells_for(dump)
        rows.append((block, label, c))
        raw.append(dict(block=block, label=label,
                        **{f"{k}_{m}": v[i] for k, v in c.items()
                           for i, m in enumerate(("mean", "std"))}))
    pd.DataFrame(raw).to_csv(OUT_CSV, index=False)

    keys = [f"recall_{t}" for t in TIERS] + [f"nll_{s}" for s in STRATA]
    # best per column: recall_high is "higher is better", the NLL cells and the confident
    # third are "lower is better".  recall_mid is deliberately NOT bolded -- the middle
    # third is neither flagged nor cleared, so no direction is preferable there, and the
    # lowest value in that column belongs to the one method whose ranking is non-monotone.
    best = {}
    for k in keys:
        if k == "recall_mid":
            continue
        vals = [c[k][0] for _, _, c in rows]
        best[k] = max(vals) if k == "recall_high" else min(vals)

    def cell(c, k):
        m, sd = c[k]
        txt = (f"{m:.1f} $\\pm$ {sd:.1f}" if k.startswith("recall")
               else f"{m:.3f} $\\pm$ {sd:.3f}")
        return f"\\textbf{{{txt}}}" if (k in best and abs(m - best[k]) < 1e-9) else txt

    L = []
    L.append(r"% =====================================================================")
    L.append(r"% Disagreement table -- REPLACES tab:disagreement_score (Delta, scrapped")
    L.append(r"% 2026-07-26: its Delta column was won outright by the vote-blind control,")
    L.append(r"% because Delta compares raw score LEVELS and is inflated by any model whose")
    L.append(r"% p_hat is compressed toward 1/2) and tab:disagreement (IntCal).")
    L.append(r"% Generated by ablation/make_tab_disagreement.py -> tables/tab_disagreement_cells.csv")
    L.append(r"%")
    L.append(r"% LEFT GROUP  model -> truth.  Equal thirds of the test ranking by")
    L.append(r"%   d(x) = -|p_hat-1/2|; label-free cut, so no leakage.  Cells are the share of")
    L.append(r"%   the 64 truly contested instances falling in each third and sum to 100% by")
    L.append(r"%   construction -- `mid` is redundant arithmetically but is kept because it is")
    L.append(r"%   the only place a NON-MONOTONE ranking shows (Shahali: 53.4/16.9/29.7).")
    L.append(r"% RIGHT GROUP truth -> model.  Vote NLL (already in the baseline table) split by")
    L.append(r"%   the true consensus level.  MUST be read as a triple: Shahali/Zhang/Evidential/")
    L.append(r"%   Confusion beat us on `contested` only while being far worse on `unanimous`.")
    L.append(r"%")
    L.append(r"% DO NOT bold contested NLL for ours -- we are 5th on that cell and the caption")
    L.append(r"% says so.  The claim is the JOINT pattern plus aggregate NLL (footnote).")
    L.append(r"% =====================================================================")
    L.append(r"\begin{table*}[t]")
    L.append(r"\centering")
    L.append(r"\caption{Does the model flag the instances the experts actually disagreed on, "
             r"and is its predicted vote distribution honest there? \textbf{Left:} all $640$ "
             r"test instances are ranked by the disagreement score $1-2\lvert\hat{p}-"
             r"\tfrac12\rvert$ and cut into three equal thirds using the ranking alone (no "
             r"labels); each cell is the share of the $64$ truly contested instances "
             r"($n\in\{2,3\}$) that landed in that third, so the three cells sum to $100\%$. "
             r"\textbf{Right:} negative log-likelihood of the observed vote count, split by "
             r"the true consensus level; the three cells must be read together, since a "
             r"globally under-confident model earns a low \textit{contested} value by paying "
             r"for it on the $486$ \textit{unanimous} instances. Detect-bbox protocol, test "
             r"split, $5$-seed mean $\pm$ std. Bold = best in column; the middle third has "
             r"no preferred direction and is not bolded.}")
    L.append(r"\label{tab:disagreement_score}")
    L.append(r"\resizebox{\linewidth}{!}{")
    L.append(r"\begin{tabular}{l ccc ccc}")
    L.append(r"\toprule")
    L.append(r"& \multicolumn{3}{c}{\textit{Where the contested instances land}}"
             r" & \multicolumn{3}{c}{\textit{Vote NLL} $\downarrow$ \textit{by true consensus}} \\")
    L.append(r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}")
    L.append(r"Method & flagged third $\uparrow$ & middle third & confident third $\downarrow$"
             r" & unanimous & one dissenter & contested \\")
    L.append(r"& \footnotesize \% of the 64 & \footnotesize \% of the 64 "
             r"& \footnotesize \% of the 64"
             r" & \footnotesize $n\in\{0,5\}$, $N{=}486$"
             r" & \footnotesize $n\in\{1,4\}$, $N{=}90$"
             r" & \footnotesize $n\in\{2,3\}$, $N{=}64$ \\")
    L.append(r"\midrule")
    last = None
    for block, label, c in rows:
        if block != last:
            if last is not None:
                L.append(r"\midrule")
            if BLOCK_HEADER[block]:
                L.append(BLOCK_HEADER[block])
            last = block
        L.append(f"{label} & " + " & ".join(cell(c, k) for k in keys) + r" \\")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}}")
    L.append(r"\\[2pt]")
    ours = [c for b, _, c in rows if b == "d"][0]
    L.append(r"{\footnotesize \algname{} places the largest share of the contested "
             rf"instances in the third it flags ({ours['recall_high'][0]:.1f}\%) and leaves "
             rf"almost none in the third it calls confident ({ours['recall_low'][0]:.1f}\%, "
             r"i.e.\ well under one instance of $214$, against $5.3$--$29.7\%$ for the "
             r"published methods). It is \emph{not} first on contested vote NLL: "
             r"\cite{shahali2024}, \cite{zhang2022improving}, \cite{sensoy2018evidential} and "
             r"\cite{tanno2019learning} all score lower there, and every one of them is "
             r"markedly worse on the $486$ unanimous instances "
             rf"($3.154$, $1.377$, $0.453$, $0.665$ vs.\ our ${ours['nll_unan'][0]:.3f}$) --- "
             r"their intervals are wide everywhere rather than wide where the votes split. "
             rf"Aggregate vote NLL is lowest for \algname{{}} (${ours['nll_all'][0]:.3f}$; "
             r"soft-label $0.745$, hard-label $0.793$, published $1.009$--$2.762$). Against "
             r"the soft-label control the contested-NLL gap is $-0.164$ "
             r"(instance-level paired bootstrap, $95\%$ CI $[-0.301,-0.047]$), while the "
             r"\textit{one dissenter} cell is a genuine loss: the learned over-dispersion "
             r"$\rho\!\approx\!0.12$ is a global compromise --- with only five votes per "
             r"instance a per-instance $\rho$ is not identifiable --- and it is too wide for "
             r"$4$--$1$ splits. \cite{shahali2024} is the one method whose ranking is "
             r"non-monotone in the true consensus level ($53.4/16.9/29.7$).}")
    L.append(r"\end{table*}")
    with open(OUT_TEX, "w") as f:
        f.write("\n".join(L) + "\n")

    print(f"wrote {OUT_TEX}\nwrote {OUT_CSV}\n")
    hdr = f"{'method':34s}" + "".join(f"{k:>16s}" for k in keys)
    print(hdr)
    for _, label, c in rows:
        print(f"{label:34s}" + "".join(f"{c[k][0]:16.3f}" for k in keys))
    print("\nsanity: tier shares sum to")
    for _, label, c in rows:
        print(f"  {label:34s} {sum(c[f'recall_{t}'][0] for t in TIERS):.1f}%")


if __name__ == "__main__":
    main()
