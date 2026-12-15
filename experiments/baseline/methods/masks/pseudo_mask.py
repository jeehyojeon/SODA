"""Classical-CV pseudo-mask generation (the documented deviation for mask papers).

No ground-truth part/pose masks exist, so SHMC-Net's mask stream is fed a
foreground pseudo-mask produced per crop: SquarePad+Resize to 224 (identical to the
image transform, so mask and image align), grayscale, Otsu threshold (background is
white ~255, sperm darker), morphological open/close, largest connected component.

Masks are cached per split under ``baseline/outputs/_mask_cache/{split}_224.pt`` and
a ``preview.png`` grid is written for the quality mini-ablation (anti-strawman).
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


def mask_for_path(path: str, size: int = IMG_SIZE) -> np.ndarray:
    """Foreground pseudo-mask in {0,1}, aligned to the 224 image transform."""
    img = Image.open(path).convert("RGB")
    img = SquarePad()(img).resize((size, size), Image.BILINEAR)
    g = np.array(img.convert("L"))
    # foreground = darker than the white pad/background -> INV + Otsu
    _, binimg = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    binimg = cv2.morphologyEx(binimg, cv2.MORPH_OPEN, _KERNEL)
    binimg = cv2.morphologyEx(binimg, cv2.MORPH_CLOSE, _KERNEL)
    num, lab, stats, _ = cv2.connectedComponentsWithStats(binimg, 8)
    if num > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        binimg = np.where(lab == largest, 255, 0).astype(np.uint8)
    return (binimg / 255.0).astype(np.float32)


def build_split(split: str, insts, size: int = IMG_SIZE) -> torch.Tensor:
    os.makedirs(common.MASK_CACHE_DIR, exist_ok=True)
    cache = os.path.join(common.MASK_CACHE_DIR, f"{split}_{size}.pt")
    ids = [i.instance_id for i in insts]
    if os.path.exists(cache):
        blob = torch.load(cache)
        if blob.get("ids") == ids:
            return blob["masks"]
    if not insts:
        masks = torch.empty(0)
    else:
        masks = torch.stack([torch.from_numpy(mask_for_path(i.path, size))[None]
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
    ax[0, 0].set_ylabel("crop"); ax[1, 0].set_ylabel("pseudo-mask")
    fig.suptitle("SHMC-Net pseudo-mask quality (top: crop, bottom: mask)")
    fig.tight_layout()
    out = os.path.join(common.MASK_CACHE_DIR, "preview.png")
    fig.savefig(out, dpi=110, bbox_inches="tight"); plt.close(fig)
    print(f"[pseudo_mask] preview -> {out}")


if __name__ == "__main__":
    insts, masks = build_all()
    for s in ("train", "val", "test"):
        cov = float(masks[s].mean()) if len(masks[s]) else 0.0
        print(f"[pseudo_mask] {s}: {len(insts[s])} masks, mean foreground {cov:.3f}")
