#!/usr/bin/env python3
"""Quick-start: run SODA on full field-of-view micrographs.

For every image: detect sperm, crop and head-align each detection, predict the
normality probability p_hat, the decision (p_hat >= tau), the disagreement score
d = 1 - 2|p_hat - 1/2| and the review tier (confident / caution / warning).

Outputs (per image, in --out):
    <stem>_predictions.csv   one row per detected sperm
    <stem>_predictions.json  same, plus the predicted vote distribution P(n = 0..5)
    <stem>_overlay.png       boxes coloured by tier (green / amber / red), label N/A + p_hat
    <stem>_crops/            aligned crops (with --save-crops)

Research use only: SODA supports, and does not replace, expert morphology assessment.

    python scripts/infer_fov.py data/SODA_v1.0/images/fov/8-27.png --out outputs/example
    python scripts/infer_fov.py path/to/folder --config configs/inference_seed2.json --device cpu
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "soda"))

import cv2  # noqa: E402

import pipeline  # noqa: E402

TIER_BGR = {"confident": (80, 175, 76), "caution": (0, 176, 255), "warning": (60, 20, 220)}


def resolve(p: str) -> str:
    import config
    return p if os.path.isabs(p) else os.path.join(config.CHECKPOINT_ROOT, p)


def draw(img, preds):
    out = img.copy()
    for p in preds:
        x1, y1, x2, y2 = (int(round(v)) for v in p.bbox_xyxy)
        col = TIER_BGR[p.tier]
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 5)
        txt = f"{'N' if p.predicted_label == 'normal' else 'A'} {p.p_normal:.2f}"
        cv2.putText(out, txt, (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, col, 3, cv2.LINE_AA)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="FOV image file(s) or folder(s)")
    ap.add_argument("--config", default=os.path.join(_ROOT, "configs", "inference_seed2.json"))
    ap.add_argument("--out", default=os.path.join(_ROOT, "outputs", "inference"))
    ap.add_argument("--device", default=None, help="cpu / cuda (default: cuda if available)")
    ap.add_argument("--tau", type=float, default=None, help="override the decision threshold")
    ap.add_argument("--save-crops", action="store_true")
    args = ap.parse_args()

    cfg = json.load(open(args.config))
    tau = cfg["tau"] if args.tau is None else args.tau
    detector = pipeline.load_detector(resolve(cfg["detector"]))
    model, device = pipeline.load_classifier(resolve(cfg["classifier"]), args.device,
                                             backbone=cfg["backbone"], use_cbam=cfg["use_cbam"])
    files = []
    for x in args.inputs:
        if os.path.isdir(x):
            files += sorted(os.path.join(x, f) for f in os.listdir(x)
                            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")))
        else:
            files.append(x)
    os.makedirs(args.out, exist_ok=True)
    for path in files:
        img = cv2.imread(path)
        if img is None:
            print(f"[skip] cannot read {path}")
            continue
        preds, crops = pipeline.predict_fov(img, detector, model, device, tau=tau,
                                            cut_low=cfg["tier_cut_low"], cut_high=cfg["tier_cut_high"],
                                            det_conf=cfg["det_conf"], align=cfg["align"])
        stem = os.path.splitext(os.path.basename(path))[0]
        cols = ["index", "x1", "y1", "x2", "y2", "det_conf", "alpha", "beta", "p_normal",
                "predicted_label", "disagreement", "tier"]
        with open(os.path.join(args.out, f"{stem}_predictions.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for p in preds:
                w.writerow([p.index, *[round(v, 1) for v in p.bbox_xyxy], round(p.det_conf, 4),
                            round(p.alpha, 6), round(p.beta, 6), round(p.p_normal, 6),
                            p.predicted_label, round(p.disagreement, 6), p.tier])
        meta = {"image": os.path.basename(path), "tau": tau, "det_conf": cfg["det_conf"],
                "tier_cut_low_abs_p": cfg["tier_cut_low"], "tier_cut_high_abs_p": cfg["tier_cut_high"],
                "note": "Research use only; not a diagnostic device.",
                "sperm": [p.to_dict() for p in preds]}
        json.dump(meta, open(os.path.join(args.out, f"{stem}_predictions.json"), "w"), indent=1)
        cv2.imwrite(os.path.join(args.out, f"{stem}_overlay.png"), draw(img, preds))
        if args.save_crops:
            cdir = os.path.join(args.out, f"{stem}_crops")
            os.makedirs(cdir, exist_ok=True)
            for p, c in zip(preds, crops):
                cv2.imwrite(os.path.join(cdir, f"{stem}_det{p.index}_{p.tier}.png"), c)
        n_norm = sum(p.predicted_label == "normal" for p in preds)
        tiers = {t: sum(p.tier == t for p in preds) for t in ("confident", "caution", "warning")}
        print(f"[infer] {stem}: {len(preds)} sperm, predicted normal {n_norm}, tiers {tiers}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
