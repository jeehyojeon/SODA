"""Mean-based disagreement score and Confident / Caution / Warning review tiers.

Disagreement score (paper, Eq. "score")::

    d = 1 - 2 * |p_hat - 1/2|   in [0, 1],     p_hat = alpha / (alpha + beta)

``p_hat`` is the mean of the predicted Beta distribution (the predicted fraction
of the five experts who would call the sperm normal).  ``d`` uses ONLY this mean:
the concentration ``alpha + beta`` of the Beta-Binomial head does not enter the
score or the tiers.  (The concentration shapes the predicted vote distribution,
i.e. the vote NLL and IntCal metrics, not the review ranking.)

Because ``d`` is a strictly decreasing function of ``|p_hat - 1/2|``, ranking by
``d`` (descending) and ranking by ``|p_hat - 1/2|`` (ascending) are identical, as
are tiers defined on either scale.  The research code expresses everything in
``|p_hat - 1/2|``; the functions below keep that form so the deployed rule is
reproduced bit-for-bit, and convert to the ``d`` scale only for reporting.

Tier rule used by the pilot reader-study interface (moved verbatim from the
pilot setup code, ``setup_pilot.ambiguity_of``)::

    |p - 0.5| <  cut_low              -> "warning"    (d >  1 - 2*cut_low)
    cut_low <= |p - 0.5| < cut_high   -> "caution"
    |p - 0.5| >= cut_high             -> "confident"  (d <= 1 - 2*cut_high)

with ``cut_low`` / ``cut_high`` = tertiles of ``|p - 0.5|`` over a VALIDATION set
(``tertile_cuts``, moved verbatim from ``prepare_manifest_yolo.tertile_cuts``),
never over the cases being reviewed.  The paper's tier tables are produced by
``experiments/tiers/ambiguity_tiers.py`` (per seed, ``numpy.quantile`` cut points
on the validation split, ``<=`` comparisons); the two conventions differ only
for scores exactly equal to a cut point.

The decision threshold ``tau`` of the normality classifier is a separate quantity
(chosen on validation by maximal F2); it does not define the tiers.
"""
from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np

TIERS = ("confident", "caution", "warning")


def disagreement_score(p_hat):
    """d = 1 - 2|p_hat - 1/2| (elementwise; accepts scalars or arrays)."""
    return 1.0 - 2.0 * np.abs(np.asarray(p_hat, dtype=float) - 0.5)


def tertile_cuts(vals: Iterable[float]) -> Tuple[float, float]:
    """Tertile cut points of |p - 0.5| over a reference (validation) set.

    Verbatim from the pilot's ``prepare_manifest_yolo.tertile_cuts``: order
    statistics at len//3 and 2*len//3, rounded to 4 decimals.
    """
    d = sorted(vals)
    return round(d[len(d) // 3], 4), round(d[2 * len(d) // 3], 4)


def ambiguity_of(abs_p, lo, hi) -> str:
    """Map |p-0.5| to a tertile grade using the injected cutpoints.
    Smaller |p-0.5| (closer to the 0.5 boundary) = more likely experts disagree."""
    if abs_p < lo:
        return "warning"
    if abs_p < hi:
        return "caution"
    return "confident"


def cuts_on_d_scale(cut_low: float, cut_high: float) -> Tuple[float, float]:
    """Express the |p-0.5| cut points on the d scale: (warning above, confident at/below)."""
    return 1.0 - 2.0 * cut_low, 1.0 - 2.0 * cut_high
