"""Hierarchical Pseudo-Mask (HPM) generation for Zhang et al. (ISBI 2022).

Reimplements Sec. 2.1 of "Improving Human Sperm Head Morphology Classification
with Unsupervised Anatomical Feature Distillation" (arXiv:2202.07191): a classical
CV pipeline that (1) denoises + thresholds to get a coarse foreground mask
``m1``, (2) rescales foreground intensity / whitens background to get ``I1``,
(3) k-means (k=3) clusters ``I1`` and keeps the darkest cluster as a tentative
nuclear mask, (4) removes the thin tail/mid-piece by keeping only the largest
*compact* (high solidity) component to get the nuclear mask ``n1``, (5) fuses
``n1`` with a coarse acrosome mask (the leading half of ``m1``) to produce the
single most-confident mask ``M0``.

Two DOCUMENTED deviations from the paper:
  * **No re-orientation step.**  The paper's HPM also fits an ellipse to ``n1``
    to detect head direction and rotates every crop to face right (needed
    because its source crops are randomly oriented).  Our crops are already
    produced by a head-aligned detector (YOLO-detect + head-align, see
    the main dataset notes) for the YOLO tree, and are OBB-cropped along
    the annotated head axis for the GT tree, so a further right-facing rotation
    would only need to disambiguate a possible 180 deg flip.  We skip it: the
    acrosome fusion below assumes the coarse foreground itself is already
    reasonably head-centered, and the downstream AID stage's rotation-prediction
    pretext task (see ``zhang2022.py``) is defined on 0/90/180/270 SYMMETRIES of
    the aligned crop, not a canonical right-facing pose, so exact right-facing
    alignment is not required for AID to still learn useful features.
  * **Single hierarchy level (h=1).**  The paper uses h=1 for its "cleaner"
    HuSHeM data and h=2 only for the noisier low-res SCIAN crops; our crops are
    single-instance, reasonably clean microscopy crops (closer to HuSHeM), so we
    always emit one confident foreground mask ``M0`` with no ignored ring of
    pixels, matching the h=1 case's `Lseg` (which has no ignored region).

Masks are cached per split under ``baseline/outputs/<method>/_mask_cache/
{split}_{size}_hpm.pt`` (suffixed ``_hpm`` to not collide with SHMC-Net's
single-tier Otsu pseudo-mask cache, which shares the same directory).
"""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_BASE = os.path.dirname(os.path.dirname(_HERE))            # baseline/
_PARENT = os.path.dirname(_BASE)                           # binomial-exp/
for _p in (_PARENT, _BASE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cv2
import numpy as np
import torch
from PIL import Image

import common
import config
from data import SquarePad, scan_split

IMG_SIZE = 224
_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def _largest_component(binimg: np.ndarray) -> np.ndarray:
    num, lab, stats, _ = cv2.connectedComponentsWithStats(binimg, 8)
    if num <= 1:
        return binimg
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(lab == largest, 255, 0).astype(np.uint8)


def _most_compact_component(binimg: np.ndarray) -> np.ndarray:
    """Keep the component with the highest solidity (area / convex-hull area).

    Stands in for the paper's distance-threshold tail/mid-piece removal: a
    round/oval nuclear blob has solidity close to 1, while a thin tail or an
    elongated mid-piece sliver has low solidity, so this reliably isolates the
    compact nuclear region from thin connected appendages.
    """
    num, lab, stats, _ = cv2.connectedComponentsWithStats(binimg, 8)
    if num <= 1:
        return binimg
    best_idx, best_solidity = None, -1.0
    for k in range(1, num):
        comp = np.where(lab == k, 255, 0).astype(np.uint8)
        area = float(stats[k, cv2.CC_STAT_AREA])
        if area < 4:
            continue
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        hull_area = cv2.contourArea(cv2.convexHull(contours[0]))
        solidity = area / max(hull_area, 1.0)
        if solidity > best_solidity:
            best_idx, best_solidity = k, solidity
    if best_idx is None:
        return binimg
    return np.where(lab == best_idx, 255, 0).astype(np.uint8)


def hpm_for_path(path: str, size: int = IMG_SIZE) -> np.ndarray:
    """Single-hierarchy (h=1) HPM foreground mask ``M0`` in {0,1}, aligned to
    the standard SquarePad+Resize-to-``size`` image transform."""
    img = Image.open(path).convert("RGB")
    img = SquarePad()(img).resize((size, size), Image.BILINEAR)
    g = np.array(img.convert("L"))

    # (1) coarse foreground m1: denoise + Otsu (foreground darker than the
    # white SquarePad background).
    den = cv2.fastNlMeansDenoising(g, h=10)
    _, m1 = cv2.threshold(den, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    m1 = cv2.morphologyEx(m1, cv2.MORPH_CLOSE, _KERNEL)
    m1 = _largest_component(m1)
    fg = m1 > 0
    if not fg.any():
        return np.zeros((size, size), dtype=np.float32)

    # (2) intensity rescale within the foreground, whiten the background -> I1.
    fg_vals = g[fg].astype(np.float32)
    lo, hi = float(fg_vals.min()), float(fg_vals.max())
    rng = max(hi - lo, 1.0)
    i1 = np.full_like(g, 255, dtype=np.uint8)
    i1[fg] = np.clip((g[fg].astype(np.float32) - lo) / rng * 255.0, 0, 255).astype(np.uint8)

    # (3) k-means (k=3) on I1 foreground pixels -> darkest cluster = tentative
    # nuclear mask.
    samples = i1[fg].astype(np.float32).reshape(-1, 1)
    k = min(3, len(np.unique(samples)))
    if k < 2:
        n_tentative = m1.copy()
    else:
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
        _, labels, centers = cv2.kmeans(samples, k, None, crit, 5,
                                        cv2.KMEANS_PP_CENTERS)
        darkest = int(np.argmin(centers.ravel()))
        mask_flat = np.zeros(g.shape, dtype=np.uint8)
        mask_flat[fg] = np.where(labels.ravel() == darkest, 255, 0).astype(np.uint8)
        n_tentative = mask_flat

    # (4) remove thin tail / mid-piece connectivity -> reliable nuclear mask n1.
    n_tentative = cv2.morphologyEx(n_tentative, cv2.MORPH_OPEN, _KERNEL)
    n1 = _most_compact_component(n_tentative)
    if not (n1 > 0).any():
        n1 = m1.copy()                                      # fallback

    # (5) acrosome fusion: eroded m1 (the coarse foreground, tighter than the
    # denoised outline) unioned with n1 -> M0, the single most-confident mask.
    m1_eroded = cv2.erode(m1, _KERNEL, iterations=1)
    m0 = cv2.bitwise_or(n1, m1_eroded)
    m0 = cv2.morphologyEx(m0, cv2.MORPH_CLOSE, _KERNEL)
    m0 = _largest_component(m0)
    return (m0 / 255.0).astype(np.float32)


def build_split(split: str, insts, size: int = IMG_SIZE) -> torch.Tensor:
    os.makedirs(common.MASK_CACHE_DIR, exist_ok=True)
    cache = os.path.join(common.MASK_CACHE_DIR, f"{split}_{size}_hpm.pt")
    ids = [i.instance_id for i in insts]
    if os.path.exists(cache):
        blob = torch.load(cache)
        if blob.get("ids") == ids:
            return blob["masks"]
    if not insts:
        masks = torch.empty(0)
    else:
        masks = torch.stack([torch.from_numpy(hpm_for_path(i.path, size))[None]
                             for i in insts])          # (N,1,H,W)
    torch.save({"ids": ids, "masks": masks}, cache)
    return masks


def build_all(size: int = IMG_SIZE):
    insts = {s: scan_split(d) for s, d in config.SPLIT_DIRS.items()}
    masks = {s: build_split(s, il, size) for s, il in insts.items()}
    _preview(insts, masks)
    return insts, masks


def _preview(insts, masks, n: int = 10) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    il = insts["test"][:n]
    mk = masks["test"][:n]
    if len(il) == 0:
        return
    fig, ax = plt.subplots(2, len(il), figsize=(2 * len(il), 4))
    for j, (inst, m) in enumerate(zip(il, mk)):
        img = SquarePad()(Image.open(inst.path).convert("RGB")).resize((IMG_SIZE, IMG_SIZE))
        ax[0, j].imshow(img); ax[0, j].axis("off")
        ax[1, j].imshow(m[0].numpy(), cmap="gray"); ax[1, j].axis("off")
    ax[0, 0].set_ylabel("crop"); ax[1, 0].set_ylabel("HPM mask (M0)")
    fig.suptitle("Zhang et al. 2022 HPM quality (top: crop, bottom: M0)")
    fig.tight_layout()
    out = os.path.join(common.MASK_CACHE_DIR, "preview_hpm.png")
    fig.savefig(out, dpi=110, bbox_inches="tight"); plt.close(fig)
    print(f"[hpm] preview -> {out}")


if __name__ == "__main__":
    insts, masks = build_all()
    for s in ("train", "val", "test"):
        cov = float(masks[s].mean()) if len(masks[s]) else 0.0
        print(f"[hpm] {s}: {len(insts[s])} masks, mean foreground {cov:.3f}")
