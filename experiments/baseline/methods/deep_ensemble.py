"""Deep Ensemble (Lakshminarayanan et al., 2017) applied to OUR Beta model.

Members = the existing 5 headline Beta seeds (``ablation/outputs_atto/train_gt_test_yolo``,
the corrected GT-train/YOLO-test SODA headline as of 2026-07-15).
The ensemble predictive (a mixture of member Betas over the rate) is collapsed to a
single Beta by moment-matching its mean+variance.

To keep the 5-seed +/- std table shape, we emit 5 LEAVE-ONE-OUT ensembles (4 members
each) as the per-seed rows.  IMPORTANT: that spread is a correlated LOO
sub-ensemble spread, NOT seed variance -- labelled as such in the summary.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

import common
import config

KIND = "assemble"
CONDITION = "deep_ensemble"

_KEEP = ["instance_id", "image_id", "patient_id", "box_id", "split", "n", "votes"]
_DEFAULT_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "ablation", "outputs_atto", "train_gt_test_yolo")
# Overridable so a non-atto SODA candidate (e.g. a different headline
# backbone) can be ensembled from its own 5-seed dumps without editing this
# file. Default preserves the exact atto behavior.
_SRC = os.environ.get("BASELINE_ENSEMBLE_SRC", _DEFAULT_SRC)


def _member(seed: int) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(_SRC, f"dump_seed{seed}.csv"))
    return df.sort_values(["split", "instance_id"]).reset_index(drop=True)


def assemble(cfg, device):
    members = {k: _member(k) for k in range(5)}
    lengths = {len(v) for v in members.values()}
    if len(lengths) != 1:
        raise SystemExit(f"[deep_ensemble] member dumps differ in length: {lengths}")
    base_ids = members[0][_KEEP]
    for k in range(1, 5):
        if not members[k][["split", "instance_id"]].equals(
                members[0][["split", "instance_id"]]):
            raise SystemExit("[deep_ensemble] member instance ordering mismatch")

    for hold in range(5):
        keep = [k for k in range(5) if k != hold]
        A = np.array([members[k]["alpha"].to_numpy() for k in keep])   # (4, N)
        B = np.array([members[k]["beta"].to_numpy() for k in keep])
        alpha, beta = common.moment_match_mixture(A, B)
        score = alpha / (alpha + beta)
        df = base_ids.copy()
        df["bbox_mode"] = "gt"
        df["condition"] = CONDITION
        df["seed"] = hold
        df["score"] = score
        df["alpha"] = alpha
        df["beta"] = beta
        df["unc_native"] = np.nan
        cols = ["instance_id", "image_id", "patient_id", "box_id", "split",
                "bbox_mode", "condition", "seed", "n", "votes", "score",
                "alpha", "beta", "unc_native"]
        df[cols].to_csv(os.path.join(config.OUTPUT_DIR, f"dump_seed{hold}.csv"),
                        index=False)
    print(f"[deep_ensemble] wrote 5 LOO (4-member) ensembles from {_SRC}")
