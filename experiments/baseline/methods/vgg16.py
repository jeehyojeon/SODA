"""VGG16 transfer learning (Riordon et al., Comp. Biol. Med. 2019).

The standard sperm-morphology reference baseline: ImageNet-pretrained VGG16,
fine-tuned as a binary classifier.  No official repo -> direct torchvision impl.
Fits the headline machinery exactly (sigmoid head + hard-binary BCE on y), so it
reuses ``train.run_one`` verbatim with backbone="vgg16".  Point output.
"""
from __future__ import annotations

import dataclasses
import os

import config
import train

KIND = "train"


def make_cfg(base):
    cfg = dataclasses.replace(base, backbone="vgg16", use_cbam=False,
                              condition="bce")
    ep = os.environ.get("BASELINE_MAX_EPOCHS")
    if ep:
        cfg = dataclasses.replace(cfg, max_epochs=int(ep))
    return cfg


def train_seed(cfg, seed, device):
    ms = os.environ.get("BASELINE_MAX_STEPS")
    insts, datasets = train.build_datasets(cfg)
    return train.run_one(cfg.condition, seed, insts, datasets, cfg, device,
                         max_steps_per_epoch=int(ms) if ms else None)
