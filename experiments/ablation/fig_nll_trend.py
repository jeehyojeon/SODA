"""Figure: vote NLL across the three consensus strata, as a trend.

REPLACES the unanimous-vs-contested scatter in fig_nll_tradeoff.py, which had two defects:
it used only two of the three strata, and the one it dropped -- `one dissenter` -- is the
single cell where we LOSE, so the scatter quietly hid our weak spot.

Putting the ordered strata on x makes the SIGN OF THE SLOPE the message:

  ours          0.203 -> 2.181 -> 2.547   rises: the harder the panel split, the harder the
                                          instance, which is the shape a calibrated vote
                                          distribution must have
  Shahali 2024  3.154 -> 1.761 -> 1.186   FALLS monotonically -- its likelihood improves on
                                          the instances the experts could not agree on,
                                          which is only possible if its distribution is wide
                                          everywhere rather than wide where the votes split
  Rodrigues / Sensoy                      rise too, but start above us and CROSS our line:
                                          that crossing is the trade-off, drawn
  Riordon 2019 (VGG16)                    rises steeply to the worst contested NLL (4.347)

Five methods only, chosen by the user: the pathological one (Shahali), the two that cross us
(Rodrigues, Sensoy), the strongest published majority-label baseline (Riordon/VGG16), and ours.  The full 12-row numbers stay in
tab:disagreement_score.

ENCODINGS.  Colour = method identity, one hue per model, ours on the paper accent #B3202C.
Line style = model class: SOLID for a sperm-morphology model (ours, Shahali, Riordon), DASHED
for a general-purpose uncertainty method (Rodrigues, Sensoy) -- a second channel the reader
cannot guess, so it gets its own two-entry legend.  Marker shape is redundant with colour so
identity survives greyscale printing, and every series is end-labelled in ink (never in its
series colour -- the coloured line beside the text carries the identity).

The five hues were checked ALL-PAIRS under normal vision and simulated protanopia /
deuteranopia / tritanopia: min dE 16.3 normal, 9.3 CVD, both passing.  Note that the naive
choice -- the reference palette's slots 1-5 in order -- FAILS (orange vs yellow, dE 1.4
under deuteranopia), which is why slots 1/3/7/4 are used instead of 1/2/3/4.
Bars are +-1 SD over the 5 seeds.

    python ablation/fig_nll_trend.py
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

from make_tab_disagreement import SPEC, STRATA, load, per_instance_nll
from fig_nll_tradeoff import ACCENT, NEUTRAL, check_colours

OUT_DIR = os.path.join(BE, "ablation", "figures")
# validated all-pairs (see module docstring); slots 1/3/7/4 of the reference palette
COLOUR = {"SODA (ours)": ACCENT, "Shahali '24": "#2a78d6", "Riordon '19": "#1baf7a",
          "Rodrigues '18": "#4a3aa7", "Sensoy '18": "#eda100"}
# (dump key in SPEC, short label, sperm-specific model?, marker, label y-nudge in points)
PICK = [
    (r"~\cite{shahali2024}",          "Shahali '24",    True,  "s", 0),
    (r"~\cite{riordon2019}",          "Riordon '19",    True,  "v", 0),
    (r"~\cite{sensoy2018evidential}", "Sensoy '18",     False, "^", -17),
    (r"~\cite{rodrigues2018deep}",    "Rodrigues '18",  False, "D", -4),
    (r"\textbf{\algname{} (ours)}",   "SODA (ours)", True,  "o", 8),
]
XTICK = [r"$n\in\{0,5\}$" "\n" r"$N{=}486$",
         r"$n\in\{1,4\}$" "\n" r"$N{=}90$",
         r"$n\in\{2,3\}$" "\n" r"$N{=}64$"]


def series() -> list:
    by_label = {lab: dump for _, lab, dump in SPEC}
    out = []
    for key, name, sperm, mk, nudge in PICK:
        dump = by_label[key]
        if not os.path.exists(dump):
            raise SystemExit(f"MISSING {name}: {dump}")
        df = load(dump)
        seeds = sorted(int(s) for s in df["seed"].unique())
        m, sd = [], []
        for vals in STRATA.values():
            per_seed = []
            for s in seeds:
                g = df[df["seed"] == s]
                nll = per_instance_nll(g)
                per_seed.append(nll[np.isin(g["n"].to_numpy(), vals)].mean())
            m.append(float(np.mean(per_seed)))
            sd.append(float(np.std(per_seed)))
        out.append(dict(name=name, ls="-" if sperm else (0, (5, 2.2)),
                        mk=mk, nudge=nudge,
                        m=np.array(m), sd=np.array(sd),
                        ours=name.startswith("SODA")))
    return out


def main() -> None:
    check_colours()
    S = series()
    os.makedirs(OUT_DIR, exist_ok=True)
    plt.rcParams.update({"font.size": 10.2, "axes.labelsize": 10.8,
                         "xtick.labelsize": 9.6, "ytick.labelsize": 9.6,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    x = np.arange(3)

    for s in S:
        col = COLOUR[s["name"]]
        ax.errorbar(x, s["m"], yerr=s["sd"], fmt="none", ecolor=col,
                    elinewidth=1.0, alpha=.85 if s["ours"] else .55,
                    capsize=1.8, zorder=3)
        ax.plot(x, s["m"], ls=s["ls"], color=col,
                lw=2.4 if s["ours"] else 1.6,
                alpha=1.0 if s["ours"] else .9,
                marker=s["mk"], ms=9 if s["ours"] else 6.5,
                mfc=col if s["ours"] else "white", mec=col,
                mew=1.8 if s["ours"] else 1.1,
                zorder=6 if s["ours"] else 4,
                clip_on=False)
        ax.annotate(s["name"], (x[-1], s["m"][-1]), textcoords="offset points",
                    xytext=(11, s["nudge"]), ha="left", va="center",
                    fontsize=9.6 if s["ours"] else 8.9,
                    color="#0b0b0b" if s["ours"] else "#52514e",
                    fontweight="bold" if s["ours"] else "normal", zorder=7)

    ax.set_xticks(x)
    ax.set_xticklabels(XTICK)
    ax.set_xlim(-0.18, 2.06)
    ax.set_ylim(0.0, 5.6)    # clears our 0.203 point and Riordon's 4.347+SD bar
    ax.set_ylabel("vote NLL  $\\rightarrow$ worse")
    ax.set_xlabel("how far the five experts were from consensus  $\\rightarrow$",
                  labelpad=6)
    ax.grid(True, axis="y", lw=.4, color="#d8d8d4", alpha=.8, zorder=0)
    ax.set_axisbelow(True)
    # line style is an encoding the reader cannot guess, so it is the only legend
    style_keys = [plt.Line2D([], [], ls="-", color=NEUTRAL, lw=1.8),
                  plt.Line2D([], [], ls=(0, (5, 2.2)), color=NEUTRAL, lw=1.8)]
    ax.legend(style_keys, ["sperm-morphology model", "general-purpose method"],
              loc="upper left", frameon=False, fontsize=8.9,
              handlelength=2.4, handletextpad=.6, labelspacing=.3, borderpad=.1)
    fig.subplots_adjust(right=0.72)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"nll_trend.{ext}"), dpi=200,
                    bbox_inches="tight")
    print(f"\nwrote {OUT_DIR}/nll_trend.pdf (+ .png)\n")
    for s in S:
        arrow = "rises" if s["m"][2] > s["m"][0] else "FALLS"
        print(f"   {s['name']:16s} " +
              " -> ".join(f"{v:.3f}" for v in s["m"]) + f"   ({arrow})")


if __name__ == "__main__":
    main()
