#!/usr/bin/env python3
"""YOLO-detected crop generation: build a YOLO-crop MIRROR of dataset-patient.

Builds a YOLO-crop MIRROR of the patient-wise dataset so the classifier can be
trained/evaluated on YOLO-detected crops instead of the curated oriented GT (obb)
crops.  Now that YOLO crops are the MAIN input, this script also builds the two
detector/alignment ABLATION mirrors via CLI flags:

  * default (finetuned detector + head-align)  -> dataset-patient-yolo   [MAIN]
  * --weights models/yolo11n.pt                -> dataset-patient-yolo-untrained
  * --no-align                                 -> dataset-patient-yolo-noalign

Faithful to the paper's YOLO pipeline (yolo_new/new_yolo_eval/evaluate_pipeline_v4.py):
  1. YOLO detect over each FOV image (conf=0.25) with the given detector
     (default = the working 1-class sperm localizer loc_exp12_best_combo_best.pt).
  2. Greedily IoU-match detections to GT boxes; a match needs IoU >= 0.5.
  3. For each matched GT (which carries the 5-bit votes from labels/*.txt col 0),
     crop the DETECTION box; unless --no-align, tail-align it
     (detect_tail_peak + orient_by_tail_vector254).
  4. Save as {image_id}_{box_id}_cat{votes}.png so binomial-exp's data.scan_split /
     parse_filename picks it up unchanged.  GT boxes YOLO MISSES are EXCLUDED (no
     crop written) -- the agreed design.  The printed per-split
     recall=matched/GT is the detector-recall headline (esp. for the untrained row).

Run:
  CUDA_VISIBLE_DEVICES=0 python ablation/gen_yolo_crops.py                        # MAIN
  CUDA_VISIBLE_DEVICES=0 python ablation/gen_yolo_crops.py \
      --weights models/yolo11n.pt --dst dataset-patient-yolo-untrained           # untrained
  CUDA_VISIBLE_DEVICES=0 python ablation/gen_yolo_crops.py \
      --no-align --dst dataset-patient-yolo-noalign                              # no head-align
"""
from __future__ import annotations
# --- SODA release: put <repo>/soda (the core modules) on sys.path ---------
import os as _os, sys as _sys  # noqa: E402
_SODA = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../..", "soda"))
if _SODA not in _sys.path:
    _sys.path.insert(0, _SODA)
# ---------------------------------------------------------------------------

import argparse
import os
import sys

import cv2
import numpy as np
from ultralytics import YOLO

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_THIS_DIR)                      # binomial-exp
sys.path.insert(0, _PARENT)
import config  # noqa: E402  (for K_VOTES only)

# SODA release: data folders resolve against the data root (config.REPO_ROOT ==
# config.DATA_ROOT) and the detector against the checkpoint root; in the research
# tree both were siblings of binomial-exp/ (detector: yolo_new/loc_exp12_best_combo_best.pt,
# md5 439ef7671276b8a21dac6515bd51a0d8).
_REPO = config.REPO_ROOT
DEFAULT_DETECTOR = os.path.join(config.CHECKPOINT_ROOT, "detector", "soda_detector_yolo11n.pt")
SRC = os.path.join(_REPO, "dataset-patient")
DEFAULT_DST = os.path.join(_REPO, "dataset-patient-yolo")
CONF = 0.25
IOU_MATCH = 0.5
SPLITS = ("train", "val", "test")


# --- geometry / alignment helpers (ported verbatim from evaluate_pipeline_v4) --
# SODA release: the four helpers now live in soda/detect_align.py (moved verbatim).
from detect_align import (xywhn_to_xyxy, iou_xyxy, detect_tail_peak,  # noqa: E402,F401
                          orient_by_tail_vector254)


def load_gt(label_path, W, H):
    """Return list of (votes_str, xyxy) for each GT box; votes = labels col 0."""
    out = []
    if not os.path.exists(label_path):
        return out
    with open(label_path) as f:
        for line in f:
            p = line.strip().split()
            if len(p) < 5:
                continue
            code = p[0]
            if len(code) != config.K_VOTES or any(c not in "01" for c in code):
                continue                                   # skip non-vote / unknown
            xyxy = xywhn_to_xyxy([float(v) for v in p[1:5]], W, H)
            out.append((code, xyxy))
    return out


def process_split(split, detector, dst, align=True):
    img_dir = os.path.join(SRC, split, "images")
    lbl_dir = os.path.join(SRC, split, "labels")
    out_dir = os.path.join(dst, split, "obb")
    os.makedirs(out_dir, exist_ok=True)
    imgs = sorted(f for f in os.listdir(img_dir)
                  if f.lower().endswith((".png", ".jpg", ".jpeg")))
    n_gt = n_matched = 0
    for fn in imgs:
        stem = os.path.splitext(fn)[0]
        img = cv2.imread(os.path.join(img_dir, fn))
        if img is None:
            continue
        H, W = img.shape[:2]
        gts = load_gt(os.path.join(lbl_dir, f"{stem}.txt"), W, H)
        n_gt += len(gts)
        if not gts:
            continue
        res = detector(img, verbose=False, conf=CONF)
        dets = res[0].boxes if res else []
        nd, ng = len(dets), len(gts)
        if nd == 0:
            continue
        d_xyxy = [dets[i].xyxy[0].cpu().numpy() for i in range(nd)]
        ious = np.zeros((nd, ng))
        for i in range(nd):
            for j in range(ng):
                ious[i, j] = iou_xyxy(d_xyxy[i], gts[j][1])
        while True:
            mv = np.max(ious)
            if mv < IOU_MATCH:
                break
            di, gj = np.unravel_index(ious.argmax(), ious.shape)
            x1, y1, x2, y2 = d_xyxy[di]
            crop = img[max(0, int(y1)):min(H, int(y2)),
                       max(0, int(x1)):min(W, int(x2))]
            if crop.size > 0:
                # MAIN pipeline tail-aligns to a canonical 254x254; the
                # yolo_noalign ablation keeps the raw detection-box crop (the
                # classifier's SquarePad+Resize(224) handles sizing).
                out_img = (orient_by_tail_vector254(crop, detect_tail_peak(crop))
                           if align else crop)
                votes = gts[gj][0]
                out_name = f"{stem}_g{gj}_cat{votes}.png"
                cv2.imwrite(os.path.join(out_dir, out_name), out_img)
                n_matched += 1
            ious[di, :] = -1
            ious[:, gj] = -1
    print(f"[{split}] FOV={len(imgs)}  GT={n_gt}  matched(kept)={n_matched}  "
          f"missed(excluded)={n_gt - n_matched}  recall={n_matched/max(n_gt,1):.3f}",
          flush=True)
    return n_gt, n_matched


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default=DEFAULT_DETECTOR,
                    help="YOLO detector weights (default = finetuned sperm localizer). "
                         "Relative paths are resolved against the repository root.")
    ap.add_argument("--dst", default=DEFAULT_DST,
                    help="Output dataset root (default = dataset-patient-yolo). "
                         "Relative paths are resolved against the data root (SODA_DATA_ROOT).")
    ap.add_argument("--no-align", dest="align", action="store_false",
                    help="Skip head/tail alignment; write the raw detection-box crop.")
    args = ap.parse_args()

    weights = args.weights if os.path.isabs(args.weights) else os.path.join(config.CODE_ROOT, args.weights)  # SODA release: relative to repo
    dst = args.dst if os.path.isabs(args.dst) else os.path.join(_REPO, args.dst)

    print(f"[gen] detector={weights}\n[gen] src={SRC}\n[gen] dst={dst}\n"
          f"[gen] align={args.align}", flush=True)
    detector = YOLO(weights)
    tot_gt = tot_m = 0
    for s in SPLITS:
        g, m = process_split(s, detector, dst, align=args.align)
        tot_gt += g
        tot_m += m
    print(f"[gen] TOTAL GT={tot_gt}  kept={tot_m}  overall detector recall="
          f"{tot_m/max(tot_gt,1):.3f}")


if __name__ == "__main__":
    main()
