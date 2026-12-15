"""Why the Detect-bbox test set has 640 instances, and where 644/645 can come from.

Inference only (no training).  Re-runs the SAME detector, confidence threshold and
greedy 1:1 IoU>=0.5 matching as ``ablation/gen_yolo_crops.py`` (helpers imported,
not re-implemented) on the patient-split TEST images, and additionally records for
every GT box the best IoU any detection achieves with it, independent of matching.
That separates three numbers that are easy to conflate:

  standalone recall      GT boxes with ANY detection at IoU >= t     (detector quality)
  greedy 1:1 matched     GT boxes that receive a crop                (= evaluation set)
  detected at IoU > 0    GT boxes overlapped by some detection at all

Also checks that the greedy matched set reproduces the 640 instance IDs in the
saved test dumps (crop name ``{stem}_g{j}`` -> instance ``{stem}__g{j}``).

    python camera_ready/detector_recall_test.py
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

_THIS = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_THIS)
sys.path.insert(0, _PARENT)
sys.path.insert(0, os.path.join(_PARENT, "ablation"))

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from gen_yolo_crops import DEFAULT_DETECTOR, SRC, CONF, IOU_MATCH, iou_xyxy, load_gt

SPLIT = "test"
CONFS = (0.25, 0.10, 0.05, 0.01)
OUT = os.path.join(_THIS, "results")
DUMP = os.path.join(_PARENT, "ablation", "outputs_convnext_tiny_hp_sweep", "stage1",
                    "lr2e-05_wd1e-04_img224", "dump.csv")


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    det = YOLO(DEFAULT_DETECTOR)
    img_dir = os.path.join(SRC, SPLIT, "images")
    lbl_dir = os.path.join(SRC, SPLIT, "labels")
    imgs = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    rows = []
    for fn in imgs:
        stem = os.path.splitext(fn)[0]
        img = cv2.imread(os.path.join(img_dir, fn))
        H, W = img.shape[:2]
        gts = load_gt(os.path.join(lbl_dir, f"{stem}.txt"), W, H)
        if not gts:
            continue
        # one low-conf pass; thresholds applied afterwards (identical boxes, NMS aside)
        res = det(img, verbose=False, conf=min(CONFS), device="cpu")
        boxes = res[0].boxes
        d_xyxy = [boxes[i].xyxy[0].cpu().numpy() for i in range(len(boxes))]
        d_conf = np.array([float(boxes[i].conf[0]) for i in range(len(boxes))])
        for c in CONFS:
            keep = [i for i in range(len(d_xyxy)) if d_conf[i] >= c]
            ious = np.zeros((len(keep), len(gts)))
            for a, i in enumerate(keep):
                for j in range(len(gts)):
                    ious[a, j] = iou_xyxy(d_xyxy[i], gts[j][1])
            best = ious.max(axis=0) if len(keep) else np.zeros(len(gts))
            matched = np.zeros(len(gts), dtype=bool)
            m = ious.copy()
            while m.size and m.max() >= IOU_MATCH:          # gen_yolo_crops greedy rule
                di, gj = np.unravel_index(m.argmax(), m.shape)
                matched[gj] = True
                m[di, :] = -1
                m[:, gj] = -1
            for j, (votes, _) in enumerate(gts):
                rows.append({"conf": c, "image_id": stem, "gt_index": j,
                             "instance_id": f"{stem}__g{j}", "votes": votes,
                             "n": votes.count("1"), "n_det": len(keep),
                             "best_iou": float(best[j]), "greedy_matched": bool(matched[j])})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "detector_recall_test_per_gt.csv"), index=False)

    summ = []
    for c, g in df.groupby("conf", sort=False):
        summ.append({"conf": c, "n_fov": g.image_id.nunique(), "n_gt": len(g),
                     "iou_gt0": int((g.best_iou > 0).sum()),
                     "iou_ge_0.3": int((g.best_iou >= 0.3).sum()),
                     "iou_ge_0.5_any": int((g.best_iou >= 0.5).sum()),
                     "greedy_matched_iou0.5": int(g.greedy_matched.sum()),
                     "mean_best_iou": g.best_iou.mean()})
    s = pd.DataFrame(summ)
    s.to_csv(os.path.join(OUT, "detector_recall_test_summary.csv"), index=False)
    print(s.to_string(index=False))

    # does the production setting reproduce the evaluation set?
    d = pd.read_csv(DUMP)
    ids = set(d[(d.split == "test") & (d.seed == 0)].instance_id)
    prod = df[(df.conf == CONF) & df.greedy_matched]
    print(f"\nconf={CONF} greedy matched = {len(prod)}; dump test IDs = {len(ids)}; "
          f"set-equal = {set(prod.instance_id) == ids}")
    miss = df[(df.conf == CONF) & ~df.greedy_matched]
    print("unmatched GT at production setting:")
    print(miss[["instance_id", "votes", "n", "n_det", "best_iou"]].to_string(index=False))


if __name__ == "__main__":
    main()
