"""End-to-end SODA inference on one full field of view (FOV).

    FOV image --YOLO (conf 0.25)--> sperm boxes
              --crop + head alignment (254 x 254)--> aligned crops
              --SquarePad / Resize 224 / ImageNet norm--> ConvNeXt-Tiny + Beta head
              --> (alpha, beta) per sperm
              --> p_hat = alpha / (alpha + beta)          normality probability
                  normal  = p_hat >= tau                  decision (tau from validation F2)
                  d       = 1 - 2 |p_hat - 1/2|           disagreement score
                  tier    = confident / caution / warning (validation tertiles of |p_hat - 1/2|)

Every step reuses the research code unchanged:
  * detection + crop:   same detector call, confidence and crop slicing as
                        ``experiments/ablation/gen_yolo_crops.py``
  * alignment:          ``detect_align.detect_tail_peak`` + ``orient_by_tail_vector254``
  * preprocessing:      ``data._build_transform`` (the training/evaluation transform)
  * model:              ``models.SpermClassifier("beta", backbone="convnext_tiny", use_cbam=False)``
  * score / tiers:      ``disagreement`` (pilot rule)

The paper's evaluation additionally matches detections to ground-truth boxes
(greedy one-to-one, IoU >= 0.5) to attach expert votes; ``greedy_match`` below is
that rule.  At inference time there are no ground-truth boxes, so every detection
at or above the confidence threshold is classified.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.special import gammaln

from data import _build_transform
from detect_align import detect_tail_peak, iou_xyxy, orient_by_tail_vector254
from disagreement import ambiguity_of, disagreement_score
from models import SpermClassifier

DET_CONF = 0.25        # detector confidence used to build every detector crop in the paper
IOU_MATCH = 0.5        # greedy one-to-one GT matching threshold (evaluation only)
IMG_SIZE = 224
K_VOTES = 5


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_detector(path: str):
    from ultralytics import YOLO
    if not os.path.exists(path):
        raise FileNotFoundError(f"detector weights not found: {path} (see docs/CHECKPOINTS.md)")
    return YOLO(path)


def load_classifier(path: str, device: Optional[str] = None,
                    backbone: str = "convnext_tiny", use_cbam: bool = False) -> Tuple[SpermClassifier, str]:
    """Load a Beta-head checkpoint saved by ``train.run_one`` (a plain state_dict)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if not os.path.exists(path):
        raise FileNotFoundError(f"classifier checkpoint not found: {path} (see docs/CHECKPOINTS.md)")
    model = SpermClassifier("beta", pretrained=False, backbone=backbone, use_cbam=use_cbam).to(device)
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model, device


# --------------------------------------------------------------------------- #
# Detection, matching, cropping
# --------------------------------------------------------------------------- #
def detect(detector, img_bgr: np.ndarray, conf: float = DET_CONF) -> Tuple[List[np.ndarray], List[float]]:
    """Run the detector exactly as gen_yolo_crops.py does; return xyxy boxes and confidences."""
    res = detector(img_bgr, verbose=False, conf=conf)
    dets = res[0].boxes if res else []
    xyxy = [dets[i].xyxy[0].cpu().numpy() for i in range(len(dets))]
    confs = [float(dets[i].conf[0]) for i in range(len(dets))]
    return xyxy, confs


def greedy_match(det_xyxy: Sequence, gt_xyxy: Sequence, thr: float = IOU_MATCH) -> List[Tuple[int, int]]:
    """Greedy one-to-one matching by descending IoU (>= thr), as in gen_yolo_crops.py.

    Returns (detection index, gt index) pairs in the order they are matched.
    """
    nd, ng = len(det_xyxy), len(gt_xyxy)
    if nd == 0 or ng == 0:
        return []
    ious = np.zeros((nd, ng))
    for i in range(nd):
        for j in range(ng):
            ious[i, j] = iou_xyxy(det_xyxy[i], gt_xyxy[j])
    pairs = []
    while True:
        mv = np.max(ious)
        if mv < thr:
            break
        di, gj = np.unravel_index(ious.argmax(), ious.shape)
        pairs.append((int(di), int(gj)))
        ious[di, :] = -1
        ious[:, gj] = -1
    return pairs


def crop_box(img_bgr: np.ndarray, xyxy, align: bool = True) -> Optional[np.ndarray]:
    """Crop a detection box and (by default) head-align it to 254 x 254 (BGR)."""
    H, W = img_bgr.shape[:2]
    x1, y1, x2, y2 = xyxy
    crop = img_bgr[max(0, int(y1)):min(H, int(y2)), max(0, int(x1)):min(W, int(x2))]
    if crop.size == 0:
        return None
    return orient_by_tail_vector254(crop, detect_tail_peak(crop)) if align else crop


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #
@torch.no_grad()
def classify(model: SpermClassifier, device: str, crops_bgr: Sequence[np.ndarray],
             batch_size: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    """Return (alpha, beta) for BGR crops, with the training/evaluation transform.

    A crop saved as PNG and re-read with PIL (the research pipeline) has the same
    pixels as the in-memory BGR->RGB conversion used here.
    """
    tf = _build_transform(IMG_SIZE)
    alphas, betas = [], []
    for s in range(0, len(crops_bgr), batch_size):
        xs = [tf(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))) for c in crops_bgr[s:s + batch_size]]
        if not xs:
            continue
        a, b = model(torch.stack(xs).to(device))
        alphas.append(a.cpu().numpy())
        betas.append(b.cpu().numpy())
    if not alphas:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(alphas), np.concatenate(betas)


def vote_pmf(alpha: float, beta: float, k: int = K_VOTES) -> np.ndarray:
    """Predicted Beta-Binomial distribution of the number of 'normal' votes n = 0..k."""
    n = np.arange(k + 1, dtype=float)
    lnB = lambda x, y: gammaln(x) + gammaln(y) - gammaln(x + y)
    log_p = (gammaln(k + 1) - gammaln(n + 1) - gammaln(k - n + 1)
             + lnB(alpha + n, beta + k - n) - lnB(alpha, beta))
    return np.exp(log_p)


# --------------------------------------------------------------------------- #
# One FOV
# --------------------------------------------------------------------------- #
@dataclass
class SpermPrediction:
    index: int
    bbox_xyxy: List[float]
    det_conf: float
    alpha: float
    beta: float
    p_normal: float                 # p_hat = alpha / (alpha + beta)
    predicted_label: str            # "normal" if p_hat >= tau else "abnormal"
    disagreement: float             # d = 1 - 2|p_hat - 1/2|
    tier: str                       # confident / caution / warning
    vote_pmf: List[float] = field(default_factory=list)   # P(n = 0..5), Beta-Binomial

    def to_dict(self) -> Dict:
        return asdict(self)


def predict_fov(img_bgr: np.ndarray, detector, model, device: str, tau: float,
                cut_low: float, cut_high: float, det_conf: float = DET_CONF,
                align: bool = True) -> Tuple[List[SpermPrediction], List[np.ndarray]]:
    """Detect, align and classify every sperm in one FOV.  Returns predictions and aligned crops."""
    boxes, confs = detect(detector, img_bgr, det_conf)
    kept, crops = [], []
    for i, b in enumerate(boxes):
        c = crop_box(img_bgr, b, align=align)
        if c is not None:
            kept.append(i)
            crops.append(c)
    alpha, beta = classify(model, device, crops)
    preds = []
    for k, i in enumerate(kept):
        a, bt = float(alpha[k]), float(beta[k])
        p = a / (a + bt)
        preds.append(SpermPrediction(
            index=i, bbox_xyxy=[float(v) for v in boxes[i]], det_conf=confs[i],
            alpha=a, beta=bt, p_normal=p,
            predicted_label="normal" if p >= tau else "abnormal",
            disagreement=float(disagreement_score(p)),
            tier=ambiguity_of(abs(p - 0.5), cut_low, cut_high),
            vote_pmf=[float(v) for v in vote_pmf(a, bt)]))
    return preds, crops
