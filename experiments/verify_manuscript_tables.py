"""Check every number in the manuscript's four result tables against the repo.

The manuscript writes one column name, AUC_dis, but DEFINES it as the
non-unanimous contrast ({1,2,3,4} vs {0,5}, full test set) -- i.e.
`AUC_nonunanimous` in the code, NOT `AUC_disagreement` (contested {2,3} vs
{0,5} with n in {1,4} dropped).  This script re-reads each cell from the run
that produced it, under the metric the text actually describes, and prints
PASS/FIX per cell.

Run after backfill_nonunanimous.py, which is what put AUC_nonunanimous into
every run's headline_agg.csv.

The expected values below are the CORRECTED table (2026-07-28), so a clean run
is all-PASS and any future drift shows up immediately.  What the first run
caught: tab:disagreement_comparison's whole AUC_dis column had been filled from
`AUC_disagreement` while the text defines the non-unanimous contrast, and
tab:robustness's two relative changes had been computed from 3-decimal rounded
inputs rather than the raw means.
"""
from __future__ import annotations
# --- SODA release: put <repo>/soda (the core modules) on sys.path ---------
import os as _os, sys as _sys  # noqa: E402
_SODA = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "soda"))
if _SODA not in _sys.path:
    _sys.path.insert(0, _SODA)
# ---------------------------------------------------------------------------

import os

import pandas as pd

BINEXP = os.path.dirname(os.path.abspath(__file__))

# The metric the manuscript's "AUC_dis" column is defined as, in code terms.
AUC_DIS = "AUC_nonunanimous"

HP = "ablation/outputs_convnext_tiny_hp_sweep/stage1/lr2e-05_wd1e-04_img224"
ABL = "ablation/outputs_convnext_tiny_gt_train_yolo_test"
DETECT = "baseline/outputs_gt_train_yolo_test_convnext_tiny"
GT = "baseline/outputs_gt_test_convnext_tiny"


def head(run_dir: str) -> dict[str, tuple[float, float]]:
    path = os.path.join(BINEXP, run_dir, "results", "headline_agg.csv")
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)
    return {str(r["metric"]): (float(r["mean"]), float(r["std"]))
            for _, r in df.iterrows()}


# (table, row label, run dir, {manuscript column -> (code metric, printed mean, printed std or None)})
TABLES = [
    ("tab:disagreement_comparison", [
        ("sensoy2018evidential (evidential)", f"{DETECT}/evidential",
         [("AUC_dis", AUC_DIS, 0.785, 0.036), ("NLL", "NLL", 0.800, 0.071)]),
        ("rodrigues2018crowd (crowd_layer)", f"{DETECT}/crowd_layer",
         [("AUC_dis", AUC_DIS, 0.829, 0.009), ("NLL", "NLL", 0.744, 0.029)]),
        ("tanno2019confusion (confusion_matrix)", f"{DETECT}/confusion_matrix",
         [("AUC_dis", AUC_DIS, 0.805, 0.014), ("NLL", "NLL", 0.929, 0.017)]),
        ("SODA (ours)", HP,
         [("AUC_dis", AUC_DIS, 0.828, 0.007), ("NLL", "NLL", 0.716, 0.029)]),
    ]),
    ("tab:ablation (a)", [
        ("SODA (full)", HP,
         [("AUC_nor", "AUC_normality", 0.913, 0.004), ("F2", "F2", 0.506, 0.020),
          ("AUC_dis", AUC_DIS, 0.828, 0.007), ("NLL", "NLL", 0.716, 0.029)]),
        ("w/o augmentation", f"{ABL}/no_augment",
         [("AUC_nor", "AUC_normality", 0.833, 0.009), ("F2", "F2", 0.278, 0.049),
          ("AUC_dis", AUC_DIS, 0.737, 0.018), ("NLL", "NLL", 0.885, 0.070)]),
        ("w/o head align", "ablation/outputs_convnext_tiny_noalign_test",
         [("AUC_nor", "AUC_normality", 0.890, 0.011), ("F2", "F2", 0.432, 0.037),
          ("AUC_dis", AUC_DIS, 0.824, 0.014), ("NLL", "NLL", 0.731, 0.051)]),
    ]),
    ("tab:ablation (b)", [
        ("Hard-binary BCE", f"{ABL}/label_binary_bce",
         [("AUC_nor", "AUC_normality", 0.925, 0.007), ("F2", "F2", 0.392, 0.048),
          ("AUC_dis", AUC_DIS, 0.810, 0.009), ("NLL", "NLL", 0.793, 0.016)]),
        ("Soft-label BCE", f"{ABL}/label_soft_bce",
         [("AUC_nor", "AUC_normality", 0.923, 0.007), ("F2", "F2", 0.503, 0.016),
          ("AUC_dis", AUC_DIS, 0.829, 0.009), ("NLL", "NLL", 0.745, 0.029)]),
    ]),
    ("tab:lopo", [
        ("Instance split", f"{ABL}/split_instance",
         [("AUC_nor", "AUC_normality", 0.903, 0.016),
          ("AUC_dis", AUC_DIS, 0.854, 0.024), ("NLL", "NLL", 0.864, 0.136)]),
        ("Original split", HP,
         [("AUC_nor", "AUC_normality", 0.913, 0.004),
          ("AUC_dis", AUC_DIS, 0.828, 0.007), ("NLL", "NLL", 0.716, 0.029)]),
    ]),
    ("tab:robustness (GT-bbox)", [
        ("kilicc2025", "baseline/outputs_gt_test_killic2025/killic2025",
         [("AUC_nor", "AUC_normality", 0.765, None),
          ("AUC_dis", AUC_DIS, 0.620, None), ("NLL", "NLL", 1.344, None)]),
        ("shahali2024", "baseline/outputs_gt_test_shahali2024/shahali2024",
         [("AUC_nor", "AUC_normality", 0.911, None),
          ("AUC_dis", AUC_DIS, 0.587, None), ("NLL", "NLL", 2.768, None)]),
        ("SODA", "ablation/outputs_convnext_tiny_gt_test",
         [("AUC_nor", "AUC_normality", 0.954, None),
          ("AUC_dis", AUC_DIS, 0.865, None), ("NLL", "NLL", 0.651, None)]),
    ]),
]

# tab:robustness also prints a relative change vs the Detect-bbox protocol
REL_CHANGE = [
    ("kilicc2025", "baseline/outputs_gt_test_killic2025/killic2025",
     f"{DETECT.replace('_convnext_tiny', '')}/killic2025",
     {"AUC_nor": -3.9, "AUC_dis": -15.9, "NLL": +66.3}),
    ("shahali2024", "baseline/outputs_gt_test_shahali2024/shahali2024",
     f"{DETECT.replace('_convnext_tiny', '')}/shahali2024",
     {"AUC_nor": -3.4, "AUC_dis": -0.6, "NLL": -0.2}),
    ("SODA", "ablation/outputs_convnext_tiny_gt_test", HP,
     {"AUC_nor": -4.3, "AUC_dis": -4.3, "NLL": +10.0}),
]

COL2METRIC = {"AUC_nor": "AUC_normality", "AUC_dis": AUC_DIS, "NLL": "NLL"}


def main() -> None:
    n_fix = 0
    for table, rows in TABLES:
        print("=" * 84)
        print(table)
        print("=" * 84)
        for label, run, cells in rows:
            h = head(run)
            if not h:
                print(f"  !! {label}: no headline_agg.csv at {run}")
                continue
            for col, metric, want_m, want_s in cells:
                if metric not in h:
                    print(f"  !! {label:<38} {col:<8} metric {metric} absent")
                    continue
                got_m, got_s = h[metric]
                ok_m = abs(round(got_m, 3) - want_m) < 5e-4
                ok_s = want_s is None or abs(round(got_s, 3) - want_s) < 5e-4
                if ok_m and ok_s:
                    print(f"  PASS {label:<38} {col:<8} {want_m:.3f}")
                else:
                    n_fix += 1
                    shown = f"{want_m:.3f}" + (f" ± {want_s:.3f}" if want_s is not None else "")
                    correct = f"{got_m:.3f}" + (f" ± {got_s:.3f}" if want_s is not None else "")
                    print(f"  FIX  {label:<38} {col:<8} paper {shown:>16}  ->  {correct}")
        print()

    print("=" * 84)
    print("tab:robustness -- relative change vs Detect-bbox  (recomputed)")
    print("=" * 84)
    for label, gt_run, det_run, printed in REL_CHANGE:
        g, d = head(gt_run), head(det_run)
        if not g or not d:
            print(f"  !! {label}: missing run ({gt_run if not g else det_run})")
            continue
        for col, pct in printed.items():
            m = COL2METRIC[col]
            if m not in g or m not in d:
                print(f"  !! {label:<14} {col:<8} metric absent")
                continue
            # printed as "GT value (relative change for Detect-bbox)"
            rel = (d[m][0] - g[m][0]) / g[m][0] * 100.0
            ok = abs(rel - pct) < 0.05
            print(f"  {'PASS' if ok else 'FIX '} {label:<14} {col:<8} "
                  f"paper {pct:+6.1f}%  ->  {rel:+6.1f}%   "
                  f"(GT {g[m][0]:.3f} vs Detect {d[m][0]:.3f})")
            n_fix += 0 if ok else 1
    print()
    print(f"cells needing correction: {n_fix}")


if __name__ == "__main__":
    main()
