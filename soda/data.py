"""Cached-crop dataset, filename parsing, stable instance ids and sampler.

The crops live as PNGs under ``dataset/{split}/obb/`` and are named

    {image_id}_{box_id}_cat{5bit}.png        e.g. 8-21_ann186_cat01101.png

The 5-bit ``cat`` field encodes the five embryologist votes (one bit each), so

    votes  = "01101"
    n      = number of '1' bits          (0..5)          # "normal" votes
    y_maj  = int(n >= MAJORITY_THRESHOLD)                 # majority binary label

IMPORTANT: the ``class`` column of ``obb_labels.csv`` is the *binary* label, NOT
the vote count, so ``n`` must be parsed from the filename, never from the CSV.

``instance_id = f"{image_id}__{box_id}"`` is STABLE across every run / seed /
condition, which is how the evaluation aligns predictions.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler
import torchvision.transforms as T
from torchvision.transforms import InterpolationMode, functional as TF

from config import K_VOTES, MAJORITY_THRESHOLD

# Matches "..._cat01101.png".  Five characters, each 0/1; "catXXXXX" (unknown
# votes) deliberately fails this pattern and is skipped.
_CAT_RE = re.compile(r"_cat([01]{%d})\.[^.]+$" % K_VOTES)
# image_id and box_id: everything before the "_cat...".  box_id is the LAST
# underscore-separated token, image_id is the remainder.
_NAME_RE = re.compile(r"^(?P<image_id>.+)_(?P<box_id>[^_]+)_cat[01X]{%d}\.[^.]+$"
                      % K_VOTES)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass(frozen=True)
class Instance:
    """One labelled crop."""

    instance_id: str
    image_id: str
    patient_id: str
    box_id: str
    votes: str        # 5-char "01101"
    n: int            # number of normal votes (0..5)
    path: str

    @property
    def y(self) -> int:
        """Majority binary label y = (n >= MAJORITY_THRESHOLD)."""
        return int(self.n >= MAJORITY_THRESHOLD)


class SquarePad:
    """Pad a PIL image to a square with white (255) borders."""

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        max_wh = max(w, h)
        pad_left = (max_wh - w) // 2
        pad_top = (max_wh - h) // 2
        pad_right = max_wh - w - pad_left
        pad_bottom = max_wh - h - pad_top
        return TF.pad(img, (pad_left, pad_top, pad_right, pad_bottom), fill=255)


def parse_filename(fname: str) -> Optional[Instance]:
    """Parse one crop filename into an :class:`Instance`.

    Returns ``None`` when the votes are unknown (e.g. ``catXXXXX``) so callers
    can simply skip those crops.
    """
    base = os.path.basename(fname)
    cat = _CAT_RE.search(base)
    name = _NAME_RE.match(base)
    if cat is None or name is None:
        return None
    votes = cat.group(1)
    n = votes.count("1")
    image_id = name.group("image_id")
    box_id = name.group("box_id")
    # patient_id: prefix of image_id before the first '-' (e.g. "8-21" -> "8").
    patient_id = image_id.split("-", 1)[0]
    instance_id = f"{image_id}__{box_id}"
    return Instance(
        instance_id=instance_id,
        image_id=image_id,
        patient_id=patient_id,
        box_id=box_id,
        votes=votes,
        n=n,
        path=fname,
    )


def scan_split(split_dir: str) -> List[Instance]:
    """Return all parseable instances in ``split_dir`` sorted by instance_id."""
    insts: List[Instance] = []
    if not os.path.isdir(split_dir):
        return insts
    for f in sorted(os.listdir(split_dir)):
        if os.path.splitext(f)[1].lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        inst = parse_filename(os.path.join(split_dir, f))
        if inst is not None:
            insts.append(inst)
    insts.sort(key=lambda i: i.instance_id)
    return insts


def _build_transform(img_size: int) -> T.Compose:
    return T.Compose([
        SquarePad(),
        T.Resize((img_size, img_size), interpolation=InterpolationMode.BILINEAR),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class CachedCropDataset(Dataset):
    """Dataset over cached GT crops.

    The expensive ``SquarePad+Resize+ToTensor+Normalize`` transform is computed
    ONCE per crop and cached in memory (and optionally on disk) so every
    condition/seed trains on the *identical* preprocessed tensor.  Only the
    cheap, seeded h/v-flip augmentation is applied on the fly.

    Parameters
    ----------
    instances:
        Pre-scanned list (so train/val/test share one scan and identical ids).
    img_size:
        Square input size.
    augment:
        Apply seeded h/v flips (train only).
    flip_generator:
        A ``torch.Generator`` whose seed is fixed per run, giving reproducible
        augmentation shared across conditions.
    disk_cache:
        Optional ``.pt`` path to persist the preprocessed tensor stack.
    """

    def __init__(
        self,
        instances: List[Instance],
        img_size: int = 224,
        augment: bool = False,
        flip_generator: Optional[torch.Generator] = None,
        disk_cache: Optional[str] = None,
    ) -> None:
        self.instances = instances
        self.augment = augment
        self.flip_generator = flip_generator
        self._transform = _build_transform(img_size)
        self._tensors = self._load_or_build_cache(disk_cache)

    # -- caching ----------------------------------------------------------- #
    def _build_tensors(self) -> torch.Tensor:
        tens = []
        for inst in self.instances:
            img = Image.open(inst.path).convert("RGB")
            tens.append(self._transform(img))
        if not tens:
            return torch.empty(0)
        return torch.stack(tens, dim=0)

    def _load_or_build_cache(self, disk_cache: Optional[str]) -> torch.Tensor:
        if disk_cache and os.path.exists(disk_cache):
            blob = torch.load(disk_cache)
            if blob.get("ids") == [i.instance_id for i in self.instances]:
                return blob["tensors"]
        tensors = self._build_tensors()
        if disk_cache:
            os.makedirs(os.path.dirname(disk_cache), exist_ok=True)
            torch.save(
                {"ids": [i.instance_id for i in self.instances],
                 "tensors": tensors},
                disk_cache,
            )
        return tensors

    # -- Dataset protocol -------------------------------------------------- #
    def __len__(self) -> int:
        return len(self.instances)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        x = self._tensors[idx].clone()
        if self.augment:
            g = self.flip_generator
            if torch.rand((), generator=g).item() < 0.5:
                x = torch.flip(x, dims=[2])  # horizontal
            if torch.rand((), generator=g).item() < 0.5:
                x = torch.flip(x, dims=[1])  # vertical
        inst = self.instances[idx]
        return {
            "x": x,
            "y": torch.tensor(float(inst.y), dtype=torch.float32),
            "n": torch.tensor(inst.n, dtype=torch.long),
            "idx": torch.tensor(idx, dtype=torch.long),
        }

    # -- convenience ------------------------------------------------------- #
    @property
    def labels(self) -> np.ndarray:
        return np.array([i.y for i in self.instances], dtype=np.int64)


def make_weighted_sampler(
    instances: List[Instance], generator: Optional[torch.Generator] = None
) -> WeightedRandomSampler:
    """Equal-class-ratio sampler shared by ALL conditions.

    NOTE: DISABLED.  Training now uses plain shuffling (no class balancing).
    This sampler balanced minibatches by the majority label ``y`` and is kept
    only for reference / potential reuse.

    Each class contributes the same total probability mass, so minibatches are
    (in expectation) balanced despite the ~8% positive base rate.
    """
    labels = np.array([i.y for i in instances], dtype=np.int64)
    class_count = np.bincount(labels, minlength=2).astype(np.float64)
    # Inverse-frequency weight per sample.
    inv = np.where(class_count > 0, 1.0 / class_count, 0.0)
    weights = inv[labels]
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(instances),
        replacement=True,
        generator=generator,
    )
