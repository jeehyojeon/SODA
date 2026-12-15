"""Generate 16 leave-one-patient-out (LOPO) folds on the YOLO-crop MAIN
dataset (structurally mirrors ``patient-fold/generate_folds.py``, but the test
split is forced to be exactly one patient instead of a chosen subset).

For each of the 16 (merged) patients P: test = {P}; the remaining 15 patients
are re-split into train/val with the SAME histogram-matching balanced random
search as ``patient-fold/generate_folds.py`` (match each split's normalised
vote-count histogram, over n = number-of-normal-votes 0..5, to the histogram
of the REMAINING pool -- i.e. excluding the held-out patient), at the ratio
train=0.70/0.85≈0.8235 / val=0.15/0.85≈0.1765 (preserves the original 70:15
train:val proportion once test is removed).

A val/train split is needed per fold because checkpoint selection (min val
Beta-Binomial NLL) and tau (argmax val-F2) both require a val split -- LOPO
only fixes the TEST assignment; train/val is freshly balanced per fold.

Patient 14 has ZERO normal-vote (y=n>=3) instances in the whole dataset
(0/265); when it is the held-out test patient, AUC_normality / Recall /
Precision / F1 are structurally undefined (single-class test set) -- this is
flagged in the printed report, not treated as a bug.

No files are moved: folds are consumed on-the-fly by ``run_lopo.py``.
This script only writes ``lopo_folds.json`` (+ a readable summary).

    python lopo/generate_lopo_folds.py
"""
from __future__ import annotations
# --- SODA release: put <repo>/soda (the core modules) on sys.path ---------
import os as _os, sys as _sys  # noqa: E402
_SODA = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../..", "soda"))
if _SODA not in _sys.path:
    _sys.path.insert(0, _SODA)
# ---------------------------------------------------------------------------

import json
import os
import random
import sys
from collections import defaultdict

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_THIS_DIR)                       # binomial-exp/
_PF_DIR = os.path.join(_PARENT, "patient-fold")
for _p in (_PARENT, _PF_DIR, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import config
# Reuse the YOLO pool scanner + merged-patient key verbatim (crop-source and
# patient-merge logic must stay identical across patient-fold and lopo).
from generate_folds import YOLO_SPLIT_DIRS, NVALS, pkey, scan_patients  # noqa: F401

SPLITS = ["train", "val"]
# Preserve the original 70:15 train:val proportion once the held-out test
# patient is removed from the pool.
TARGET_RATIO = {"train": 0.70 / 0.85, "val": 0.15 / 0.85}
SEED = 20260713
N_ITERS = 200_000
SIZE_WEIGHT = 2.0


def remaining_hist(pats, held_out):
    g = {n: 0 for n in NVALS}
    tot = 0
    for p, d in pats.items():
        if p == held_out:
            continue
        tot += d["inst"]
        for n in NVALS:
            g[n] += d["hist"][n]
    return {n: g[n] / tot for n in NVALS}, tot


def split_totals(assign, pats):
    t = {s: {"inst": 0, "hist": {n: 0 for n in NVALS}} for s in SPLITS}
    for p, s in assign.items():
        t[s]["inst"] += pats[p]["inst"]
        for n in NVALS:
            t[s]["hist"][n] += pats[p]["hist"][n]
    return t


def feasible(assign, pats) -> bool:
    """val holds >=2 patients; no split empty. (Positive/contested/unanimous
    coverage is best-effort only -- with 15 patients some folds may not admit
    a feasible layout under the strict guard, so this stays permissive; the
    degenerate patient14-as-test case is handled separately and expected.)"""
    t = split_totals(assign, pats)
    npat = defaultdict(int)
    for s in assign.values():
        npat[s] += 1
    for s in SPLITS:
        if t[s]["inst"] == 0:
            return False
    return npat.get("val", 0) >= 2


def cost(assign, pats, total, ghist) -> float:
    t = split_totals(assign, pats)
    if any(t[s]["inst"] == 0 for s in SPLITS):
        return 1e9
    dist = 0.0
    for s in SPLITS:
        inst = t[s]["inst"]
        for n in NVALS:
            dist += abs(t[s]["hist"][n] / inst - ghist[n])
    sizedev = sum(abs(t[s]["inst"] / total - TARGET_RATIO[s]) for s in SPLITS)
    return dist + SIZE_WEIGHT * sizedev


def search_train_val(pats, held_out, seed) -> dict:
    """Best-cost feasible train/val assignment of the 15 remaining patients."""
    pids = sorted((p for p in pats if p != held_out), key=lambda x: (len(x), x))
    ghist, total = remaining_hist(pats, held_out)
    rng = random.Random(seed)
    weights = [TARGET_RATIO[s] for s in SPLITS]
    best = None
    best_feasible = None
    for _ in range(N_ITERS):
        assign = {p: rng.choices(SPLITS, weights=weights)[0] for p in pids}
        c = cost(assign, pats, total, ghist)
        if best is None or c < best[0]:
            best = (c, dict(assign))
        if feasible(assign, pats) and (best_feasible is None or c < best_feasible[0]):
            best_feasible = (c, dict(assign))
    chosen = best_feasible if best_feasible is not None else best
    return chosen[1], chosen[0], (best_feasible is not None)


def main():
    pats = scan_patients()
    patient_ids = sorted(pats, key=lambda x: (len(x), x))
    print(f"[lopo] {len(patient_ids)} merged patients, "
          f"{sum(d['inst'] for d in pats.values())} pooled YOLO-crop instances")

    records = []
    for p in patient_ids:
        assign15, c, was_feasible = search_train_val(pats, p, seed=SEED)
        assign = dict(assign15)
        assign[p] = "test"
        t = {**split_totals(assign15, pats),
             "test": {"inst": pats[p]["inst"], "hist": pats[p]["hist"]}}
        by_split = {s: sorted((pp for pp, ss in assign.items() if ss == s),
                              key=lambda x: (len(x), x)) for s in ("train", "val", "test")}
        pos_test = sum(pats[p]["hist"][n] for n in NVALS
                       if n >= config.MAJORITY_THRESHOLD)
        degenerate = pos_test == 0 or pos_test == pats[p]["inst"]
        flag = "  [DEGENERATE: single-class test]" if degenerate else ""
        print(f"\n=== patient{p}  (cost={c:.4f}; feasible={was_feasible}){flag} ===")
        print(f"{'split':>6} {'inst':>6} {'ratio':>6}  patients")
        total_all = sum(t[s]["inst"] for s in ("train", "val", "test"))
        for s in ("train", "val", "test"):
            inst = t[s]["inst"]
            print(f"{s:>6} {inst:>6} {100*inst/total_all:>5.1f}%  "
                  f"{','.join(by_split[s])}")
        records.append({
            "name": f"patient{p}",
            "held_out_patient": p,
            "cost": round(c, 6),
            "feasible": was_feasible,
            "degenerate_test": degenerate,
            "test_pos_count": pos_test,
            "assignment": by_split,
            "sizes": {s: t[s]["inst"] for s in ("train", "val", "test")},
        })

    out = os.path.join(_THIS_DIR, "lopo_folds.json")
    with open(out, "w") as fh:
        json.dump({"seed": SEED, "target_ratio": TARGET_RATIO,
                   "crop_source": "dataset-patient-yolo (MAIN, YOLO-detected + head-aligned)",
                   "objective": "leave-one-patient-out test; balanced re-split "
                                "of remaining 15 patients into train/val",
                   "n_patients": len(patient_ids),
                   "designs": records}, fh, indent=2)
    n_degenerate = sum(1 for r in records if r["degenerate_test"])
    print(f"\n[lopo] wrote {out}  ({n_degenerate} degenerate single-class test fold(s))")


if __name__ == "__main__":
    main()
