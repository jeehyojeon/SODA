"""MobileNet transfer learning (Ilhan, Sigirci, Serbes & Aydin, Med. Biol. Eng.
Comput. 2020, 58:1047-1068 -- creators of the SMIDS dataset).

Reimplemented from "A fully automated hybrid human sperm detection and
classification system based on mobile-net and the performance comparison with
conventional methods" (no public code). The paper is a two-stage pipeline: (1) a
classical ROI-detection/segmentation front end (wavelet group-sparse denoising +
Fuzzy C-Means clustering) that finds sperm/non-sperm patches in a full microscope
slide, and (2) a classifier over the resulting crops, for which the paper's own
recommended "optimum framework" (Fig. 1-2, Sec 2.6.3/4) is a plain ImageNet-
pretrained MobileNet fine-tuned end-to-end (Adamax, lr 1e-4, batch 5), beating
their own hand-crafted-feature + SVM/ensemble pipelines (highest conventional
accuracy 83.8%) and the other two CNNs they tried (InceptionV3, VGG19).

Stage (1) is OUT OF SCOPE here: our crops already arrive pre-detected/pre-cropped
from an upstream YOLO pipeline, so there is no
raw multi-sperm slide to segment. Only stage (2) -- the MobileNet classifier
itself -- is reproduced. Since this is "apply a stock pretrained CNN" (the
paper's own contribution here is the segmentation front end and the empirical
CNN-vs-conventional-features comparison, not a bespoke classifier head), it is
wired in the same lightweight way as ``vgg16.py`` (Riordon et al. 2019): a new
entry in the shared backbone registry (``models.py``) plus the suite's generic
single-Linear sigmoid head, fine-tuned end-to-end via the shared
``train.run_one``/``train_generic`` machinery -- IDENTICAL optimiser/epoch
budget/early-stop to every other baseline.

DEVIATION: torchvision ships no MobileNetV1 (the paper's own citation, Howard et
al. 2017); we substitute the already-integrated ``mobilenet_v3_small`` (same
"lightweight depthwise-separable-conv mobile network" family/spirit, ImageNet-
pretrained). Collapsed to 1 sigmoid logit (hard-binary BCE on our majority label
y) instead of the paper's 3-way non-sperm/normal/abnormal softmax (non-sperm is
not a class in our task -- filtered upstream by the detector). Point output.
"""
from __future__ import annotations

import dataclasses
import os

import config
import train

KIND = "train"


def make_cfg(base):
    cfg = dataclasses.replace(base, backbone="mobilenet_v3_small", use_cbam=False,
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
