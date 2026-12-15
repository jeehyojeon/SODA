"""The whole disagreement table as one two-panel figure, five methods.

Panel (a) MODEL -> TRUTH.  All 640 test instances are ranked by the disagreement score
d(x) = -|p_hat-1/2| and cut into three equal thirds using the ranking alone (no labels).
y = what share of the 64 truly contested instances landed in that third.  The three points
of a line sum to 100%, and 33.3% is where a random ranking would put them, so the slope IS
the detection performance.  x runs CONFIDENT -> MIDDLE -> FLAGGED so that a good curve rises
to the right in both panels: ours 0.6 -> 19.1 -> 80.3.
`Shahali 2024` is the one non-monotone line (29.7 -> 16.9 -> 53.4): it puts MORE contested
instances in the third it calls confident than in its own middle third.  Riordon 2019 (VGG16)
replaces Kilic 2025 as the published majority-label representative (user choice, 2026-07-26).

Panel (b) TRUTH -> MODEL.  Vote NLL by the true consensus level; the sign of the slope is
the message (see fig_nll_trend.py, which is this panel standalone).

ENCODINGS, shared by both panels.  Colour = method (ours on the paper accent #B3202C);
SOLID = sperm-morphology model, DASHED = general-purpose uncertainty method; marker shape is
redundant with colour so the figure survives greyscale printing.  One shared legend below.
The five hues were checked ALL-PAIRS under normal vision and simulated protanopia /
deuteranopia / tritanopia (min dE 16.3 normal, 9.3 CVD, both passing); the reference
palette's slots 1-5 taken in order would FAIL (orange vs yellow, dE 1.4 under deuteranopia),
hence slots 1/3/7/4.

NOTE ON SCOPE.  Five of the twelve methods are drawn.  If this figure replaces
tab:disagreement_score in the body, keep the full 12-row table (all six columns) in the
appendix -- the figure shows the shape of the result, the table is the record.

    python ablation/fig_disagreement_panels.py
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
for p in (BE, os.path.join(BE, "ablation")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import K_VOTES
from make_tab_disagreement import SPEC, STRATA, CONT, load, per_instance_nll
from fig_nll_tradeoff import ACCENT, NEUTRAL, check_colours
from fig_nll_trend import COLOUR, PICK

OUT_DIR = os.path.join(BE, "ablation", "figures")
CHANCE = 100.0 / 3.0
# x runs confident -> flagged so that, as in panel (b), a GOOD curve RISES to the right
XTICK_TIER = ["confident\n" r"$N{=}213$", "middle\n" r"$N{=}213$",
              "flagged\n" r"$N{=}214$"]
XTICK_STRAT = [r"$n\in\{0,5\}$" "\n" r"$N{=}486$",
               r"$n\in\{1,4\}$" "\n" r"$N{=}90$",
               r"$n\in\{2,3\}$" "\n" r"$N{=}64$"]


def series() -> list:
    """Per-method tier shares (panel a) and stratified NLL (panel b), 5-seed mean/std."""
    by_label = {lab: dump for _, lab, dump in SPEC}
    out = []
    for key, name, sperm, mk, _ in PICK:
        dump = by_label[key]
        if not os.path.exists(dump):
            raise SystemExit(f"MISSING {name}: {dump}")
        df = load(dump)
        seeds = sorted(int(s) for s in df["seed"].unique())
        tier, nll = [], []
        for s in seeds:
            g = df[df["seed"] == s]
            n = g["n"].to_numpy()
            d = -np.abs(g["p_hat"].to_numpy(float) - 0.5)
            cont = np.isin(n, CONT)
            order = np.argsort(-d, kind="stable")
            tier.append([cont[idx].sum() / cont.sum() * 100
                         for idx in np.array_split(order, 3)])
            per = per_instance_nll(g)
            nll.append([per[np.isin(n, v)].mean() for v in STRATA.values()])
        # tier is built most-ambiguous-first; flip it to match XTICK_TIER's
        # confident -> flagged order
        tier, nll = np.array(tier)[:, ::-1], np.array(nll)
        out.append(dict(name=name, mk=mk, ours=name.startswith("SODA"),
                        ls="-" if sperm else (0, (5, 2.2)),
                        tm=tier.mean(0), tsd=tier.std(0),
                        nm=nll.mean(0), nsd=nll.std(0)))
    return out


def draw(ax, S, mkey, skey, ylab, xticks, ylim):
    x = np.arange(3)
    for s in S:
        col = COLOUR[s["name"]]
        ax.errorbar(x, s[mkey], yerr=s[skey], fmt="none", ecolor=col,
                    elinewidth=1.0, alpha=.85 if s["ours"] else .55, capsize=1.8,
                    zorder=3)
        ax.plot(x, s[mkey], ls=s["ls"], color=col,
                lw=2.4 if s["ours"] else 1.6, alpha=1.0 if s["ours"] else .9,
                marker=s["mk"], ms=9 if s["ours"] else 6.5,
                mfc=col if s["ours"] else "white", mec=col,
                mew=1.8 if s["ours"] else 1.1, zorder=6 if s["ours"] else 4,
                clip_on=False)
    ax.set_xticks(x)
    ax.set_xticklabels(xticks)
    ax.set_xlim(-0.22, 2.22)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylab)
    ax.grid(True, axis="y", lw=.4, color="#d8d8d4", alpha=.8, zorder=0)
    ax.set_axisbelow(True)


def main() -> None:
    check_colours()
    S = series()
    os.makedirs(OUT_DIR, exist_ok=True)
    plt.rcParams.update({"font.size": 10.2, "axes.labelsize": 10.8,
                         "xtick.labelsize": 9.6, "ytick.labelsize": 9.6,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 4.15))

    draw(a, S, "tm", "tsd",
         "share of the 64 contested\ninstances (%)", XTICK_TIER, (-3, 100))
    a.axhline(CHANCE, color="#4a4a46", lw=1.5, ls=":", zorder=1)
    a.annotate("random ranking", (-0.18, CHANCE + 3.0), ha="left", fontsize=11.6,
               style="italic", color="#3a3a37")
    a.set_xlabel("third of the model's own disagreement ranking", labelpad=6)
    a.set_title(r"(a) does it flag the contested instances?", fontsize=10.8,
                loc="left", pad=8)

    draw(b, S, "nm", "nsd", "vote NLL  $\\rightarrow$ worse", XTICK_STRAT, (0, 5.6))
    b.set_xlabel("how far the five experts were from consensus  $\\rightarrow$",
                 labelpad=6)
    b.set_title(r"(b) is its vote distribution honest there?", fontsize=10.8,
                loc="left", pad=8)

    handles = [plt.Line2D([], [], ls=s["ls"], color=COLOUR[s["name"]],
                          lw=2.4 if s["ours"] else 1.6, marker=s["mk"],
                          ms=9 if s["ours"] else 6.5,
                          mfc=COLOUR[s["name"]] if s["ours"] else "white",
                          mec=COLOUR[s["name"]], mew=1.8 if s["ours"] else 1.1)
               for s in S]
    order = [4, 0, 1, 3, 2]          # ours first, then sperm models, then generic
    fig.legend([handles[i] for i in order], [S[i]["name"] for i in order],
               loc="lower center", ncol=5, frameon=False, fontsize=9.6,
               handlelength=2.6, handletextpad=.6, columnspacing=1.6,
               bbox_to_anchor=(0.5, -0.015))
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"disagreement_panels.{ext}"), dpi=200,
                    bbox_inches="tight")
    print(f"\nwrote {OUT_DIR}/disagreement_panels.pdf (+ .png)\n")
    print(f"{'method':17s}{'confident':>11s}{'middle':>8s}{'flagged':>9s}"
          f"{'  |':>4s}{'unan':>8s}{'mild':>8s}{'cont':>8s}")
    for s in S:
        print(f"{s['name']:17s}" + "".join(f"{v:11.1f}" if i == 0 else f"{v:8.1f}"
                                           for i, v in enumerate(s["tm"]))
              + "   " + "".join(f"{v:8.3f}" for v in s["nm"]))


if __name__ == "__main__":
    main()
