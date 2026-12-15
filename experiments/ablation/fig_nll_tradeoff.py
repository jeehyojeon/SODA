"""Figure: the vote-NLL trade-off that tab:disagreement_score's right half encodes.

WHY A FIGURE AND NOT JUST THE COLUMNS.  The table's single largest misreading risk is
someone reading the `contested` NLL column alone, where four methods score lower than we
do.  The defence -- every one of them is far worse on the 486 unanimous instances -- is a
CROSS-COLUMN relationship, which a table cannot show and a scatter shows immediately.
Plotting unanimous NLL against contested NLL puts the under-confident methods on the right
edge and turns the footnote into geometry.

WHAT IS DELIBERATELY NOT CLAIMED.  Ours has the lowest mean on both axes among the
matched-backbone rows, but per seed it beats soft-label / crowd-layer on BOTH axes in only
3/5 seeds.  So no dominance region is shaded and no arrow says "we win"; instead every
point carries +-1 SD over the 5 seeds, which lets the reader see that soft/crowd overlap us
while Shahali/Zhang/Kilic/Varzaneh plainly do not.  The honest message of the figure is the
TRADE-OFF STRUCTURE, not a victory.

Colour: one accent for ours (#B3202C, the accent already used by
figures_intcal/disagreement_vs_published.pdf) plus neutral grey for everyone else, with
marker SHAPE carrying the method block so identity is never colour-alone, and every point
directly labelled (only 12).  The accent/neutral pair is checked below under normal vision
and simulated protanopia/deuteranopia/tritanopia (Vienot 1999 linear matrices, OKLab dE)
rather than eyeballed.

    python ablation/fig_nll_tradeoff.py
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

from make_tab_disagreement import SPEC, UNAN, CONT, load, per_instance_nll

ACCENT = "#B3202C"
NEUTRAL = "#5A5A5A"
OUT_DIR = os.path.join(BE, "ablation", "figures")

# short label + block marker.  Blocks: a = published majority-label, b = disagreement-aware
# (matched), c = supervision ablation (matched), d = ours.
LABEL = {
    r"~\cite{riordon2019}":          ("Riordon '19", "a"),
    r"~\cite{liu2021automatic}":     ("Liu '21", "a"),
    r"~\cite{zhang2022improving}":   ("Zhang '22", "a"),
    r"~\cite{shahali2024}":          ("Shahali '24", "a"),
    r"~\cite{kilicc2025}":           ("Kilic '25", "a"),
    r"~\cite{varzaneh2026}":         ("Varzaneh '26", "a"),
    r"~\cite{tanno2019learning}":    ("Tanno '19", "b"),
    r"~\cite{rodrigues2018deep}":    ("Rodrigues '18", "b"),
    r"~\cite{sensoy2018evidential}": ("Sensoy '18", "b"),
    r"Hard majority label + BCE":    ("Hard-label BCE", "c"),
    r"Soft (vote-mean) label + BCE":  ("Soft-label BCE", "c"),
    r"\textbf{\algname{} (ours)}":   ("SODA (ours)", "d"),
}
MARKER = {"a": "s", "b": "^", "c": "D", "d": "o"}
BLOCK_NAME = {"a": "published, majority label", "b": "disagreement-aware (matched)",
              "c": "supervision ablation (matched)", "d": "SODA (ours)"}
# manual label offsets in points, to keep 12 labels from colliding
NUDGE = {"Riordon '19": (9, -3), "Liu '21": (9, -3), "Zhang '22": (9, 2),
         "Shahali '24": (-10, -12), "Kilic '25": (-9, -12), "Varzaneh '26": (9, -1),
         "Tanno '19": (10, -3), "Rodrigues '18": (5, 12), "Sensoy '18": (-8, -12),
         "Hard-label BCE": (11, -10), "Soft-label BCE": (0, 0),
         "SODA (ours)": (11, -3)}
# Rodrigues '18 and Soft-label BCE land on the SAME point (0.286, 2.700) vs
# (0.285, 2.711): the crowd layer's p_hat is numerically the soft-label p_hat
# (per-seed Pearson 0.99999), so they are one predictor on any p_hat-driven axis.
# Both markers are drawn; one carries the joint label and the other is left unlabelled.
RELABEL = {"Rodrigues '18": r"Rodrigues '18 $\equiv$ Soft-BCE"}
UNLABELLED = {"Soft-label BCE"}


# ---------------------------------------------------------------- colour check
def _srgb_to_lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _hex_to_lin(h):
    h = h.lstrip("#")
    return _srgb_to_lin([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])


_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])
# Vienot (1999) dichromacy simulation, acting on linear sRGB
_CVD = {
    "protanopia": np.array([[0.0, 1.05118294, -0.05116099],
                            [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    "deuteranopia": np.array([[1.0, 0.0, 0.0],
                              [0.9513092, 0.0, 0.04866992], [0.0, 0.0, 1.0]]),
    "tritanopia": np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                            [-0.86744736, 1.86727089, 0.0]]),
}


def _oklab(lin):
    lms = np.cbrt(_M1 @ lin)
    return _M2 @ lms


def _de(h1, h2, sim=None):
    a, b = _hex_to_lin(h1), _hex_to_lin(h2)
    if sim is not None:
        a, b = np.clip(sim @ a, 0, 1), np.clip(sim @ b, 0, 1)
    return float(np.linalg.norm(_oklab(a) - _oklab(b)) * 100)


def check_colours() -> None:
    print("colour check  accent vs neutral  (OKLab dE x100; >=8 target, <6 fail)")
    rows = [("normal", _de(ACCENT, NEUTRAL))]
    rows += [(k, _de(ACCENT, NEUTRAL, m)) for k, m in _CVD.items()]
    for k, v in rows:
        flag = "PASS" if v >= 8 else ("FLOOR" if v >= 6 else "FAIL")
        print(f"   {k:14s} dE = {v:5.1f}   {flag}")
    worst = min(v for _, v in rows)
    if worst < 6:
        raise SystemExit("palette FAILS -- fix before shipping")
    print("   (identity is additionally carried by marker shape and direct labels)")


# ---------------------------------------------------------------- data + figure
def collect() -> list:
    pts = []
    for block, label, dump in SPEC:
        if not os.path.exists(dump):
            print(f"MISSING {label}")
            continue
        df = load(dump)
        u, c = [], []
        for s in sorted(int(x) for x in df["seed"].unique()):
            g = df[df["seed"] == s]
            n, nll = g["n"].to_numpy(), per_instance_nll(g)
            u.append(nll[np.isin(n, UNAN)].mean())
            c.append(nll[np.isin(n, CONT)].mean())
        name, blk = LABEL[label]
        pts.append(dict(name=name, block=blk, ux=np.mean(u), usd=np.std(u),
                        cy=np.mean(c), csd=np.std(c)))
    return pts


def main() -> None:
    check_colours()
    pts = collect()
    os.makedirs(OUT_DIR, exist_ok=True)
    plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(5.4, 4.0))

    ours = [p for p in pts if p["block"] == "d"][0]
    # recessive crosshair at our coordinates: reference lines, NOT a dominance claim
    ax.axvline(ours["ux"], color=ACCENT, lw=.7, ls=":", alpha=.45, zorder=1)
    ax.axhline(ours["cy"], color=ACCENT, lw=.7, ls=":", alpha=.45, zorder=1)

    for p in pts:
        me = p["block"] == "d"
        col = ACCENT if me else NEUTRAL
        ax.errorbar(p["ux"], p["cy"], xerr=p["usd"], yerr=p["csd"],
                    fmt="none", ecolor=col, elinewidth=.9,
                    alpha=.9 if me else .45, capsize=1.6, zorder=3)
        ax.plot(p["ux"], p["cy"], MARKER[p["block"]], ms=9 if me else 6,
                mfc=col if me else "white", mec=col,
                mew=1.9 if me else 1.1, zorder=5 if me else 4)
        if p["name"] in UNLABELLED:
            continue
        dx, dy = NUDGE[p["name"]]
        ax.annotate(RELABEL.get(p["name"], p["name"]), (p["ux"], p["cy"]),
                    textcoords="offset points",
                    xytext=(dx, dy), ha="left" if dx > 0 else "right",
                    fontsize=8 if me else 7.4,
                    color="#0b0b0b" if me else "#52514e",
                    fontweight="bold" if me else "normal", zorder=6)

    ax.set_xscale("log")
    ax.set_xlabel("vote NLL on the 486 unanimous instances  "
                  r"($n\in\{0,5\}$)  $\rightarrow$ worse")
    ax.set_ylabel("vote NLL on the 64 contested instances\n"
                  r"($n\in\{2,3\}$)  $\rightarrow$ worse")
    ax.set_xlim(0.16, 5.2)
    ax.set_ylim(0.85, 5.45)          # headroom so the legend clears Kilic's error bar
    ax.set_xticks([0.2, 0.3, 0.5, 1.0, 2.0, 3.0])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.grid(True, which="major", lw=.4, color="#d8d8d4", alpha=.8, zorder=0)
    ax.set_axisbelow(True)
    # one orientation cue only; the right-hand side is explained in the caption, and a
    # second annotation there collided with the Shahali label
    ax.annotate("honest at both ends", (0.175, 0.95), fontsize=7.4, style="italic",
                color="#7a7a76")

    handles = [plt.Line2D([], [], marker=MARKER[b], ls="none",
                          mfc=ACCENT if b == "d" else "white",
                          mec=ACCENT if b == "d" else NEUTRAL,
                          ms=8 if b == "d" else 6, mew=1.6 if b == "d" else 1.1)
               for b in ("a", "b", "c", "d")]
    ax.legend(handles, [BLOCK_NAME[b] for b in ("a", "b", "c", "d")],
              loc="upper right", frameon=False, fontsize=7.4,
              handletextpad=.6, labelspacing=.35, borderpad=.2)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"nll_tradeoff.{ext}"), dpi=200,
                    bbox_inches="tight")
    print(f"\nwrote {OUT_DIR}/nll_tradeoff.pdf (+ .png)")
    for p in sorted(pts, key=lambda z: z["cy"]):
        print(f"   {p['name']:16s} unan {p['ux']:.3f}±{p['usd']:.3f}   "
              f"cont {p['cy']:.3f}±{p['csd']:.3f}")


if __name__ == "__main__":
    main()
