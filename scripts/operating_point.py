#!/usr/bin/env python3
"""Derive the deployment operating point (tau and review-tier cut points) from validation crops.

This reproduces how the operating point of the pilot reader study
(``configs/inference_seed2.json``) was obtained, with the same
rules as the pilot preparation code:

    p_hat      = alpha / (alpha + beta) of one checkpoint, for every validation crop
    tau        = argmax validation F2 of (p_hat >= tau) against the majority label
                 (n >= 3 of 5 normal votes), ``metrics.best_tau_f2``, rounded to 4 dp
    cut points = tertiles of |p_hat - 1/2| over the same crops
                 (``disagreement.tertile_cuts``: order statistics, rounded to 4 dp)

The pilot used the seed-2 headline checkpoint and the DETECTOR crops of the
validation split (``dataset-patient-yolo/val/obb``, made by
``experiments/ablation/gen_yolo_crops.py``) so that the reference crops are of the
same kind as the crops shown to readers.  Recorded values: tau = 0.0932
(validation F2 0.4575), cut points 0.4447 / 0.4931.

These are NOT the operating points of the paper's tables: there, tau is chosen per
seed on the ground-truth validation crops inside ``eval_two_layer`` (headline mean
0.2395), and the tier tables use ``experiments/tiers/ambiguity_tiers.py``.

    python scripts/operating_point.py                       # seed 2, detector val crops
    python scripts/operating_point.py --crops data/dataset-patient/val/obb
"""
from __future__ import annotations

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "soda"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import config  # noqa: E402
from data import _build_transform, scan_split  # noqa: E402
from disagreement import cuts_on_d_scale, tertile_cuts  # noqa: E402
from metrics import best_tau_f2  # noqa: E402
from pipeline import load_classifier  # noqa: E402


@torch.no_grad()
def score(model, device, paths, batch_size=32):
    tf = _build_transform(224)
    out = []
    for s in range(0, len(paths), batch_size):
        x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[s:s + batch_size]]).to(device)
        a, b = model(x)
        a, b = a.double(), b.double()           # as the pilot code: float(alpha), float(beta)
        out.append((a / (a + b)).cpu().numpy())
    return np.concatenate(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=os.path.join(config.CHECKPOINT_ROOT, "classifier", "beta_seed2.pt"))
    ap.add_argument("--crops", default=os.path.join(config.DATA_ROOT, "dataset-patient-yolo", "val", "obb"),
                    help="folder of {instance_id}_cat{votes}.png crops (default: detector val crops)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    insts = scan_split(args.crops)
    if not insts:
        raise SystemExit(f"no crops in {args.crops}")
    model, device = load_classifier(args.checkpoint, args.device)
    p = score(model, device, [i.path for i in insts])
    y = np.array([1 if i.n >= 3 else 0 for i in insts])
    tau, f2 = best_tau_f2(p, y)
    lo, hi = tertile_cuts([abs(float(v) - 0.5) for v in p])
    d_warn, d_conf = cuts_on_d_scale(lo, hi)
    print(f"[operating_point] {len(insts)} crops from {args.crops}")
    print(f"  tau          = {round(float(tau), 4)}   (validation F2 = {f2:.4f})")
    print(f"  amb_cut_low  = {lo}   amb_cut_high = {hi}   (on |p_hat - 1/2|)")
    print(f"  on the d scale: warning if d > {d_warn:.4f}; confident if d <= {d_conf:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
