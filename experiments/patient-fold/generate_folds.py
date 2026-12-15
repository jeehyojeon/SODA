"""Generate 5 DISTINCT patient-wise train/val/test folds on the YOLO-crop MAIN
dataset (rebase of ``patient-designs/generate_designs.py`` onto
``dataset-patient-yolo`` now that YOLO-detected + head-aligned crops are the
MAIN input).

Each fold = a whole-patient assignment of the 16 (merged) patients to
train/val/test at ~70/15/15 (by YOLO-crop instance count). The balancing
objective is to make the **full vote-count distribution** identical across the
three splits: each split's normalised histogram over n = number-of-normal-votes
(0..5) should match the global histogram as closely as possible.

The five folds are required to have FIVE DIFFERENT HELD-OUT TEST SETS, so the
sweep probes robustness to *which* patients are unseen at test time.

Fold 1 is pinned to the current canonical ``dataset-patient`` / ``dataset-
patient-yolo`` split (train {3,5,6,7,9,11,13,14,16} / val {1,4,12,15} / test
{2,8,10}) for continuity with ``ablation/outputs_atto/baseline`` and the older
GT-crop ``patient-designs/`` sweep; folds 2-5 are the four lowest-cost distinct-
test feasible layouts over the YOLO-crop instance pool.

No files are moved: folds are consumed on-the-fly by ``run_patient_fold.py``.
This script only writes ``folds.json`` (+ a readable summary).

    python patient-fold/generate_folds.py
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
_PARENT = os.path.dirname(_THIS_DIR)  # binomial-exp/
for _p in (_PARENT, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import config
from data import scan_split

SPLITS = ["train", "val", "test"]
TARGET_RATIO = {"train": 0.70, "val": 0.15, "test": 0.15}
NVALS = list(range(config.K_VOTES + 1))          # 0..5
SEED = 20260713
N_ITERS = 400_000
SIZE_WEIGHT = 2.0                                # size-ratio penalty weight

# YOLO-crop mirror of the patient-wise dataset (dataset-patient-yolo), the MAIN
# input as of the 2026-07-07 rebase.
YOLO_SPLIT_DIRS = {
    s: os.path.join(config.REPO_ROOT, "dataset-patient-yolo", s, "obb")
    for s in ("train", "val", "test")
}

# Canonical current split (pinned as fold1) -- identical patient membership to
# dataset-patient, which dataset-patient-yolo mirrors 1:1.
CANONICAL = {
    "train": ["3", "5", "6", "7", "9", "11", "13", "14", "16"],
    "val": ["1", "4", "12", "15"],
    "test": ["2", "8", "10"],
}


def pkey(image_id: str) -> str:
    """Merged patient key: prefix before first '-', trailing 'N' stripped."""
    p = image_id.split("-", 1)[0]
    return p[:-1] if p.endswith("N") else p


def scan_patients():
    """Return {patient: {"inst": int, "hist": {n: count for n in 0..5}}}."""
    pats = defaultdict(lambda: {"inst": 0, "hist": {n: 0 for n in NVALS}})
    for d in YOLO_SPLIT_DIRS.values():
        for inst in scan_split(d):
            p = pkey(inst.image_id)
            pats[p]["inst"] += 1
            pats[p]["hist"][inst.n] += 1
    return dict(pats)


def split_totals(assign, pats):
    """split -> {"inst": int, "hist": {n: count}}."""
    t = {s: {"inst": 0, "hist": {n: 0 for n in NVALS}} for s in SPLITS}
    for p, s in assign.items():
        t[s]["inst"] += pats[p]["inst"]
        for n in NVALS:
            t[s]["hist"][n] += pats[p]["hist"][n]
    return t


def global_hist(pats):
    g = {n: 0 for n in NVALS}
    tot = 0
    for p in pats:
        tot += pats[p]["inst"]
        for n in NVALS:
            g[n] += pats[p]["hist"][n]
    return {n: g[n] / tot for n in NVALS}, tot


def feasible(assign, pats) -> bool:
    """val & test each hold >=2 patients and >=1 of {positive (n>=3),
    contested (2,3), unanimous (0,5)} so every held-out AUROC and both binary
    classes are defined; train has >=1 positive; no split empty."""
    t = split_totals(assign, pats)
    npat = defaultdict(int)
    for s in assign.values():
        npat[s] += 1
    for s in SPLITS:
        if t[s]["inst"] == 0:
            return False
    thr = config.MAJORITY_THRESHOLD
    for s in ("val", "test"):
        if npat[s] < 2:
            return False
        h = t[s]["hist"]
        pos = sum(h[n] for n in NVALS if n >= thr)
        contested = h[2] + h[3]
        unanimous = h[0] + h[config.K_VOTES]
        if pos < 1 or contested < 1 or unanimous < 1:
            return False
    if sum(t["train"]["hist"][n] for n in NVALS if n >= thr) < 1:
        return False
    return True


def cost(assign, pats, total, ghist) -> float:
    """L1 distance of each split's normalised vote-count histogram to the global
    histogram (summed over splits and n), plus a size-ratio penalty."""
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


def search_distinct_test(pats, total, ghist, n_designs=4, exclude_tests=()):
    """Best-cost feasible assignment per distinct test set; return the
    ``n_designs`` lowest-cost ones whose test set is not in ``exclude_tests``."""
    pids = sorted(pats, key=lambda x: (len(x), x))
    rng = random.Random(SEED)
    weights = [TARGET_RATIO[s] for s in SPLITS]
    best = {}
    for _ in range(N_ITERS):
        assign = {p: rng.choices(SPLITS, weights=weights)[0] for p in pids}
        if not feasible(assign, pats):
            continue
        c = cost(assign, pats, total, ghist)
        sig = frozenset(p for p, s in assign.items() if s == "test")
        if sig not in best or c < best[sig][0]:
            best[sig] = (c, dict(assign))
    ranked = sorted(((c, a, sig) for sig, (c, a) in best.items()),
                    key=lambda x: x[0])
    out = []
    for c, a, sig in ranked:
        if sig in exclude_tests:
            continue
        out.append((c, a))
        if len(out) >= n_designs:
            break
    return out


def to_assign(design_dict):
    return {p: s for s, ps in design_dict.items() for p in ps}


def main():
    pats = scan_patients()
    ghist, total = global_hist(pats)
    print(f"[folds] {len(pats)} merged patients, {total} pooled YOLO-crop instances")
    print("[folds] global vote-count shares: "
          + "  ".join(f"n{n}={100*ghist[n]:.1f}%" for n in NVALS))

    canon_assign = to_assign(CANONICAL)
    assert set(canon_assign) == set(pats), (
        f"canonical patients {sorted(canon_assign)} != scanned {sorted(pats)}")
    canon_test = frozenset(CANONICAL["test"])
    canon_cost = cost(canon_assign, pats, total, ghist)

    extra = search_distinct_test(pats, total, ghist, n_designs=4,
                                 exclude_tests={canon_test})

    designs = [("design1_canonical", canon_cost, canon_assign)]
    for i, (c, a) in enumerate(extra, start=2):
        designs.append((f"design{i}", c, a))

    # Report: per-fold, print each split's vote-count shares (should match).
    records = []
    for name, c, assign in designs:
        t = split_totals(assign, pats)
        by_split = {s: sorted((p for p, ss in assign.items() if ss == s),
                              key=lambda x: (len(x), x)) for s in SPLITS}
        print(f"\n=== {name}  (cost={c:.4f}; L1-hist+{SIZE_WEIGHT}*size) ===")
        print(f"{'split':>6} {'inst':>6} {'ratio':>6} | "
              + " ".join(f"n{n:>5}" for n in NVALS) + "  patients")
        for s in SPLITS:
            inst = t[s]["inst"]
            shares = " ".join(f"{100*t[s]['hist'][n]/inst:>5.1f}" for n in NVALS)
            print(f"{s:>6} {inst:>6} {100*inst/total:>5.1f}% | {shares}  "
                  f"{','.join(by_split[s])}")
        records.append({
            "name": name,
            "cost": round(c, 6),
            "assignment": by_split,
            "sizes": {s: t[s]["inst"] for s in SPLITS},
            "vote_count_pct": {
                s: {str(n): round(100 * t[s]["hist"][n] / t[s]["inst"], 2)
                    for n in NVALS} for s in SPLITS},
        })

    out = os.path.join(_THIS_DIR, "folds.json")
    with open(out, "w") as fh:
        json.dump({"seed": SEED, "target_ratio": TARGET_RATIO,
                   "crop_source": "dataset-patient-yolo (MAIN, YOLO-detected + head-aligned)",
                   "objective": "match full vote-count (n=0..5) distribution across splits",
                   "global_vote_count_pct": {str(n): round(100 * ghist[n], 2)
                                             for n in NVALS},
                   "n_patients": len(pats), "n_instances": total,
                   "designs": records}, fh, indent=2)
    print(f"\n[folds] wrote {out}")


if __name__ == "__main__":
    main()
