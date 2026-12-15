"""Backfill AUC_nonunanimous into every already-evaluated run's result tables.

Context
-------
`eval_two_layer.py` gained a second disagreement metric

    AUC_nonunanimous : label = non-unanimous {1,2,3,4} vs unanimous {0,5} over
                       the FULL test set (nothing excluded)
    AUC_disagreement : label = contested {2,3} vs unanimous {0,5}, with
                       n in {1,4} EXCLUDED
    signal (both)    : boundary distance  -|p_pred - 0.5|

but only 2 of 225 run directories were re-evaluated afterwards, so every
rendered table still carries the OLD metric alone.  That is the source of the
0.873 (old) vs 0.828 (new) mismatch between manuscript tables.

This script recomputes both AUCs from each run's saved per-seed dumps -- no
retraining and no GPU inference, the dumps already hold the predictions.

Self-validation (the reason this is safe)
-----------------------------------------
Each tree has its own dump conventions: how the test split is named
("test", or "test_gt"/"test_yolo" in the multi-protocol trees), which
`bbox_mode` rows are the reported ones, which `condition` is the headline arm,
and whether p comes from the Beta head (alpha/(alpha+beta)) or a plain sigmoid
`score`.  Rather than hardcode a guess per tree, we enumerate every
(split, bbox_mode, condition) combination present in the dump and keep the one
whose recomputed AUC_disagreement REPRODUCES the value already stored in
headline_agg.csv.  A run that no combination reproduces is reported as FAILED
and left untouched -- never silently overwritten.

Two conventions the enumeration has to respect, both discovered by this check:
  * the canonical seed set lives in `dump.csv`.  One tree
    (hp_sweep/.../lr2e-05_wd1e-04_img224, the headline model) also carries a
    stray `dump_seed5.csv` that was never part of the reported 5-seed mean, so
    concatenating dump_seed*.csv silently averages six seeds.  dump.csv is
    therefore preferred whenever it exists.
  * degenerate LOPO folds (patient14: test votes are all n in {0,1}) have no
    contested {2,3} instances at all, so their stored AUC_disagreement is NaN
    and cannot identify a combination.  Those runs inherit the combination that
    the sibling folds of the same tree agreed on.  Note the new metric is
    DEFINED on such folds -- {1} vs {0} is a valid split -- so patient14 stops
    being degenerate under AUC_nonunanimous.

Usage
-----
    python backfill_nonunanimous.py              # audit only, writes nothing
    python backfill_nonunanimous.py --write      # patch the validated runs
"""
from __future__ import annotations
# --- SODA release: put <repo>/soda (the core modules) on sys.path ---------
import os as _os, sys as _sys  # noqa: E402
_SODA = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "soda"))
if _SODA not in _sys.path:
    _sys.path.insert(0, _SODA)
# ---------------------------------------------------------------------------

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

BINEXP = os.path.dirname(os.path.abspath(__file__))

# stored-vs-recomputed AUC_disagreement must agree to this to accept a run
TOL = 1e-6


def _auc(label, signal) -> float:
    label = np.asarray(label)
    if len(np.unique(label)) < 2 or not np.all(np.isfinite(signal)):
        return float("nan")
    return float(roc_auc_score(label, signal))


def _p_pred(sub: pd.DataFrame) -> np.ndarray:
    """Replicate eval_two_layer's p rule: Beta head if present, else sigmoid."""
    alpha = sub["alpha"].to_numpy(dtype=float)
    beta = sub["beta"].to_numpy(dtype=float)
    if np.isfinite(alpha).all() and np.isfinite(beta).all():
        return alpha / (alpha + beta)
    return sub["score"].to_numpy(dtype=float)


def _seed_aucs(sub: pd.DataFrame) -> tuple[float, float]:
    """(AUC_disagreement, AUC_nonunanimous) for one seed's test rows."""
    n = sub["n"].to_numpy()
    bd05 = -np.abs(_p_pred(sub) - 0.5)
    prim = np.isin(n, [0, 2, 3, 5])
    auc_dis = _auc(np.isin(n[prim], [2, 3]).astype(int), bd05[prim])
    auc_nun = _auc(np.isin(n, [1, 2, 3, 4]).astype(int), bd05)
    return auc_dis, auc_nun


def _load_dumps(run_dir: str) -> pd.DataFrame | None:
    """Load this run's predictions, preferring the canonical `dump.csv`.

    dump.csv holds exactly the seeds the reported mean was taken over; the
    per-seed files can include strays (see module docstring).
    """
    canonical = os.path.join(run_dir, "dump.csv")
    if os.path.exists(canonical):
        df = pd.read_csv(canonical)
        if "seed" in df.columns:
            df = df.copy()
            df["_seed"] = df["seed"]
            return df

    frames = []
    for s in range(16):
        path = os.path.join(run_dir, f"dump_seed{s}.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        df["_seed"] = s
        frames.append(df)
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


def _stored_disagreement(agg_path: str) -> float | None:
    agg = pd.read_csv(agg_path)
    row = agg[agg["metric"] == "AUC_disagreement"]
    return float(row["mean"].iloc[0]) if len(row) else None


def _score_combo(dumps: pd.DataFrame, split: str, bm, cond) -> dict | None:
    sel = dumps[(dumps["split"] == split) & (dumps["bbox_mode"] == bm)
                & (dumps["condition"] == cond)]
    if sel.empty:
        return None
    dis, nun = [], []
    for _, grp in sel.groupby("_seed"):
        d, u = _seed_aucs(grp)
        dis.append(d)
        nun.append(u)
    dis, nun = np.array(dis, float), np.array(nun, float)
    return {"split": split, "bbox_mode": bm, "condition": cond,
            "n_seeds": len(dis),
            "recomp_dis": float(np.nanmean(dis)) if np.isfinite(dis).any() else float("nan"),
            "nun_mean": float(np.nanmean(nun)) if np.isfinite(nun).any() else float("nan"),
            "nun_std": float(np.nanstd(nun, ddof=1)) if len(nun) > 1 else 0.0,
            "nun_per_seed": nun,
            "seeds": sorted(int(s) for s in pd.unique(sel["_seed"]))}


def solve_run(run_dir: str, agg_path: str, forced: tuple | None = None) -> dict:
    """Find the (split, bbox_mode, condition) combo reproducing the stored metric.

    `forced` short-circuits the search with a combination validated elsewhere --
    used for degenerate folds whose stored AUC_disagreement is NaN and therefore
    cannot discriminate between combinations on its own.
    """
    out = {"run": os.path.relpath(run_dir, BINEXP), "status": "FAIL",
           "split": None, "bbox_mode": None, "condition": None, "n_seeds": 0,
           "stored_dis": None, "recomp_dis": None, "nonunanimous": None,
           "nonunanimous_std": None, "delta": None, "err": None}

    stored = _stored_disagreement(agg_path)
    out["stored_dis"] = stored
    if stored is None:
        out["err"] = "no AUC_disagreement row in headline_agg.csv"
        return out

    dumps = _load_dumps(run_dir)
    if dumps is None:
        out["err"] = "no dump.csv / dump_seed*.csv"
        return out

    splits = [s for s in pd.unique(dumps["split"].dropna()) if str(s).startswith("test")]
    bmodes = list(pd.unique(dumps["bbox_mode"].dropna()))
    conds = list(pd.unique(dumps["condition"].dropna()))

    if forced is not None:
        best = _score_combo(dumps, *forced)
        if best is None:
            out["err"] = f"inherited combo {forced} absent from dump"
            return out
        inherited = True
    else:
        inherited = False
        best = None
        for split in splits:
            for bm in bmodes:
                for cond in conds:
                    cand = _score_combo(dumps, split, bm, cond)
                    if cand is None:
                        continue
                    cand["err"] = abs(cand["recomp_dis"] - stored)
                    if best is None or (np.isfinite(cand["err"])
                                        and not np.isfinite(best.get("err", np.nan))) \
                            or (np.isfinite(cand["err"]) and cand["err"] < best["err"]):
                        best = cand

    if best is None:
        out["err"] = "no (split, bbox_mode, condition) rows"
        return out

    out.update(split=best["split"], bbox_mode=best["bbox_mode"],
               condition=best["condition"], n_seeds=best["n_seeds"],
               recomp_dis=best["recomp_dis"], nonunanimous=best["nun_mean"],
               nonunanimous_std=best["nun_std"],
               delta=best["nun_mean"] - best["recomp_dis"])
    out["_per_seed"] = best["nun_per_seed"]
    out["_seeds"] = best["seeds"]

    if inherited:
        # stored metric is undefined here, so the combination is taken on trust
        # from sibling folds; validity of the value itself still requires that
        # the new metric be defined (non-degenerate under {1,2,3,4} vs {0,5}).
        if np.isfinite(best["nun_mean"]):
            out["status"] = "OK_INHERITED"
        else:
            out["err"] = "AUC_nonunanimous also undefined (single-class test)"
    elif np.isfinite(best["err"]) and best["err"] <= TOL:
        out["status"] = "OK"
    else:
        out["err"] = (f"best |recomputed-stored| = {best['err']:.3e} > {TOL:.0e}"
                      if np.isfinite(best["err"]) else
                      "stored AUC_disagreement is NaN (degenerate fold)")
    return out


def patch_run(results: str, res: dict) -> list[str]:
    """Insert AUC_nonunanimous into this run's agg + per-seed result tables."""
    touched = []

    for name in ("headline_agg.csv", "dist_metrics_agg.csv"):
        path = os.path.join(results, name)
        if not os.path.exists(path):
            continue
        agg = pd.read_csv(path)
        if "AUC_nonunanimous" in set(agg["metric"]):
            agg = agg[agg["metric"] != "AUC_nonunanimous"]
        row = pd.DataFrame([{"metric": "AUC_nonunanimous",
                             "mean": res["nonunanimous"],
                             "std": res["nonunanimous_std"]}])
        # keep it directly after AUC_disagreement for readability
        idx = agg.index[agg["metric"] == "AUC_disagreement"]
        pos = (int(idx[0]) + 1) if len(idx) else len(agg)
        agg = pd.concat([agg.iloc[:pos], row, agg.iloc[pos:]], ignore_index=True)
        agg.to_csv(path, index=False)
        touched.append(name)

    per_seed_vals = dict(zip(res["_seeds"], res["_per_seed"]))
    for name in ("headline_per_seed.csv", "dist_metrics_per_seed.csv"):
        path = os.path.join(results, name)
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        if "seed" not in df.columns:
            continue
        df["AUC_nonunanimous"] = df["seed"].map(per_seed_vals)
        cols = list(df.columns)
        cols.remove("AUC_nonunanimous")
        anchor = cols.index("AUC_disagreement") + 1 if "AUC_disagreement" in cols else len(cols)
        cols = cols[:anchor] + ["AUC_nonunanimous"] + cols[anchor:]
        df[cols].to_csv(path, index=False)
        touched.append(name)

    return touched


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true",
                    help="patch validated runs (default: audit only)")
    ap.add_argument("--root", default=BINEXP)
    args = ap.parse_args()

    # a run may carry more than one results dir (the jitter tree reports both
    # `results/` = YOLO-test and `results_gt_test/` = GT-test off one dump)
    aggs = []
    for dirpath, dirnames, filenames in os.walk(args.root):
        dirnames[:] = [d for d in dirnames if d != "archive"]
        if os.path.basename(dirpath).startswith("results") \
                and "headline_agg.csv" in filenames:
            aggs.append((os.path.dirname(dirpath), dirpath,
                         os.path.join(dirpath, "headline_agg.csv")))
    aggs.sort(key=lambda t: t[1])

    # ---- pass 1: solve every run independently ------------------------------
    solved = {}
    for run_dir, res_dir, agg_path in aggs:
        solved[res_dir] = solve_run(run_dir, agg_path)

    # ---- pass 2: degenerate folds inherit their siblings' combination -------
    by_parent: dict[str, list[str]] = {}
    run_of = {res_dir: run_dir for run_dir, res_dir, _ in aggs}
    for res_dir, run_dir in run_of.items():
        by_parent.setdefault(os.path.dirname(run_dir), []).append(res_dir)

    for run_dir, res_dir, agg_path in aggs:
        if solved[res_dir]["status"] == "OK":
            continue
        siblings = [solved[s] for s in by_parent[os.path.dirname(run_dir)]
                    if s != res_dir and solved[s]["status"] == "OK"]
        if not siblings:
            continue
        combos = pd.Series([(s["split"], s["bbox_mode"], s["condition"])
                            for s in siblings])
        modal = combos.mode()
        if len(modal) != 1:          # siblings disagree -> refuse to guess
            continue
        solved[res_dir] = solve_run(run_dir, agg_path, forced=tuple(modal.iloc[0]))

    rows, failed = [], []
    for run_dir, res_dir, _ in aggs:
        res = solved[res_dir]
        res["results_dir"] = os.path.relpath(res_dir, BINEXP)
        if res["status"].startswith("OK") and args.write:
            res["patched"] = ",".join(patch_run(res_dir, res))
        rows.append({k: v for k, v in res.items() if not k.startswith("_")})
        if not res["status"].startswith("OK"):
            failed.append(res)

    df = pd.DataFrame(rows)
    out = os.path.join(BINEXP, "nonunanimous_backfill_audit.csv")
    df.to_csv(out, index=False)

    n_ok = int((df["status"] == "OK").sum())
    n_inh = int((df["status"] == "OK_INHERITED").sum())
    print("=" * 78)
    print(f"AUC_nonunanimous backfill  ({'WRITE' if args.write else 'AUDIT ONLY'})")
    print("=" * 78)
    print(f"  runs found         : {len(df)}")
    print(f"  validated (OK)     : {n_ok}   (recomputed AUC_disagreement matches stored)")
    print(f"  inherited combo    : {n_inh}  (degenerate fold, combo from siblings)")
    print(f"  failed validation  : {len(df) - n_ok - n_inh}")
    ok = df[df["status"] == "OK"]
    if len(ok):
        print(f"\n  delta (nonunanimous - disagreement) over validated runs:")
        print(f"    mean {ok['delta'].mean():+.4f}   min {ok['delta'].min():+.4f}"
              f"   max {ok['delta'].max():+.4f}")
    if failed:
        print(f"\n  FAILED runs (left untouched):")
        for r in failed[:40]:
            print(f"    {r['run']:<62} {r['err']}")
        if len(failed) > 40:
            print(f"    ... and {len(failed) - 40} more (see audit csv)")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
