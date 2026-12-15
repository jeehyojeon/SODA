"""Detection-box geometry and head alignment used by the SODA pipeline.

The four functions below are moved VERBATIM from the research script
``binomial-exp/ablation/gen_yolo_crops.py`` (which ported them from the earlier
YOLO pipeline ``evaluate_pipeline_v4.py``); only their location changed so the
crop generator and the full-FOV inference entry point share one copy.

Head alignment (``detect_tail_peak`` + ``orient_by_tail_vector254``)
-------------------------------------------------------------------
The crop of a detection box is resized to 254 x 254 and rotated so that the
estimated tail direction points toward the lower-right corner (45 degrees):

1. ``detect_tail_peak``: within a border ring of the crop (width = 18% of the
   short side, at least 6 px) take the pixel with the largest BLUE-channel value
   (BGR order) as the tail exit point.
2. ``orient_by_tail_vector254``: rotate about the crop centre so the vector
   centre -> tail point lies at +45 degrees; if the rotated tail point does not
   fall in the lower-right quadrant, rotate a further 180 degrees.
   Rotation fills with white (255).

Note: this is a border-ring brightest-pixel heuristic on the blue channel; it is
not a principal-component (PCA) fit of the sperm shape.  It assumes the
staining of the SODA micrographs; on grayscale data with dark sperm (e.g. SCIAN)
it does not find the tail (see experiments/outer-benchmark/README.md).
"""
from __future__ import annotations

import cv2
import numpy as np

__all__ = ["xywhn_to_xyxy", "iou_xyxy", "detect_tail_peak", "orient_by_tail_vector254"]


def xywhn_to_xyxy(box, W, H):
    x, y, w, h = box
    xc, yc, wp, hp = x * W, y * H, w * W, h * H
    return [xc - wp / 2, yc - hp / 2, xc + wp / 2, yc + hp / 2]


def iou_xyxy(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def detect_tail_peak(img_bgr, ring_ratio=0.18, min_ring_px=6):
    h, w = img_bgr.shape[:2]
    ring = max(min_ring_px, int(round(min(h, w) * ring_ratio)))
    if min(h, w) // 2 <= 1:
        ring = 1
    else:
        ring = min(ring, min(h, w) // 2 - 1)
    mask = np.ones((h, w), dtype=bool)
    if h > 2 * ring and w > 2 * ring:
        mask[ring:-ring, ring:-ring] = False
    blue = img_bgr[:, :, 0].astype(np.float32)
    masked = np.where(mask, blue, -np.inf)
    idx = int(np.argmax(masked))
    y, x = divmod(idx, w)
    if not np.isfinite(masked[y, x]):
        return (w - ring - 1, h - ring - 1)
    return (x, y)


def orient_by_tail_vector254(crop, tail_xy, target_deg=45.0, out_size=254):
    h, w = crop.shape[:2]
    resized = cv2.resize(crop, (out_size, out_size))
    sx, sy = out_size / float(w), out_size / float(h)
    tail = (float(tail_xy[0]) * sx, float(tail_xy[1]) * sy)
    cx, cy = out_size / 2.0, out_size / 2.0
    vx, vy = tail[0] - cx, tail[1] - cy
    if abs(vx) + abs(vy) < 1e-6:
        return resized
    delta = target_deg - np.degrees(np.arctan2(vy, vx))
    M = cv2.getRotationMatrix2D((cx, cy), delta, 1.0)
    rot = cv2.warpAffine(resized, M, (out_size, out_size), borderValue=(255, 255, 255))
    tx = M[0, 0] * tail[0] + M[0, 1] * tail[1] + M[0, 2]
    ty = M[1, 0] * tail[0] + M[1, 1] * tail[1] + M[1, 2]
    if not (tx >= out_size / 2 and ty >= out_size / 2):
        M2 = cv2.getRotationMatrix2D((out_size / 2, out_size / 2), 180.0, 1.0)
        rot = cv2.warpAffine(rot, M2, (out_size, out_size), borderValue=(255, 255, 255))
    return rot
