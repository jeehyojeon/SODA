"""SHMC-Net (Sapkota et al., ISBI 2024) -- mask-guided feature fusion.

Ported from the official repo github.com/nsapkota417/SHMC-Net (arXiv 2402.03697):
two ShuffleNetV2-x2.0 streams (image + mask), gated Mask->Image (M2I) fusion at
stages 3 and 4 (``fuse_direction=[-,-,M2I,M2I,-]``, sum-merge), conv5 -> GAP ->
linear, trained with same-class Soft-Mixup (Beta(0.5)).  Binary adaptation for our
normal/abnormal task.  Point output.

Two documented deviations:
  * the mask stream is fed our CV PSEUDO-MASKS (no GT parts exist);
  * the mask stream is scratch-initialised rather than ImageNet-initialised --
    ImageNet init made training diverge (see ``SHMCNet.__init__``).

Fairness note (anti-strawman): report SHMC-Net's published HuSHeM/SCIAN numbers in
the paper and label this row "SHMC-Net (pseudo-mask, no GT parts)".
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

_HERE = os.path.dirname(os.path.abspath(__file__))
_BASE = os.path.dirname(_HERE)                             # baseline/
if _BASE not in sys.path:
    sys.path.insert(0, _BASE)

import common
from data import CachedCropDataset
from methods.masks import pseudo_mask

KIND = "train"
CONDITION = "shmc_net"
MIXUP_ALPHA = 0.5


# --------------------------------------------------------------------------- #
# Dataset: image (3ch) + aligned pseudo-mask (1ch) -> 4-channel x
# --------------------------------------------------------------------------- #
class MaskCropDataset(CachedCropDataset):
    """CachedCropDataset that appends the aligned pseudo-mask as a 4th channel.

    Flips are applied identically to image and mask (fused before augmentation),
    keeping SHMC-Net's two streams spatially aligned.
    """

    def set_masks(self, masks: torch.Tensor) -> None:
        assert len(masks) == len(self.instances), "mask/instance count mismatch"
        self._masks = masks

    def __getitem__(self, idx: int):
        x = self._tensors[idx].clone()                # (3,H,W)
        m = self._masks[idx].clone()                  # (1,H,W)
        if self.augment:
            g = self.flip_generator
            if torch.rand((), generator=g).item() < 0.5:
                x = torch.flip(x, dims=[2]); m = torch.flip(m, dims=[2])
            if torch.rand((), generator=g).item() < 0.5:
                x = torch.flip(x, dims=[1]); m = torch.flip(m, dims=[1])
        inst = self.instances[idx]
        return {
            "x": torch.cat([x, m], dim=0),            # (4,H,W)
            "y": torch.tensor(float(inst.y), dtype=torch.float32),
            "n": torch.tensor(inst.n, dtype=torch.long),
            "idx": torch.tensor(idx, dtype=torch.long),
        }


# --------------------------------------------------------------------------- #
# Two-stream ShuffleNetV2-x2.0 with gated M2I fusion at stages 3 & 4
# --------------------------------------------------------------------------- #
def _shufflenet(pretrained: bool) -> nn.Module:
    try:
        w = tvm.ShuffleNet_V2_X2_0_Weights.IMAGENET1K_V1 if pretrained else None
        return tvm.shufflenet_v2_x2_0(weights=w)
    except Exception as e:                            # offline / no weights
        print(f"[shmc_net] pretrained weights unavailable ({e}); using scratch init")
        return tvm.shufflenet_v2_x2_0(weights=None)


class SHMCNet(nn.Module):
    # x2_0 stage output channels: conv1=24, stage2=244, stage3=488, stage4=976
    _CH = {"stage3": 488, "stage4": 976}

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        self.img = _shufflenet(pretrained)            # model1: 3-ch image stream
        # model2: 1-ch mask stream -- ALWAYS scratch-initialised, never ImageNet.
        #
        # Initialising this stream from ImageNet made training diverge.  A binary
        # {0,1} mask is far off the manifold the pretrained conv1/BN were fitted
        # for, so the mask stream's activations grew without bound (stage2 |max|
        # 25 -> 1093, stage3 15 -> 83814 within one epoch) while BN chased that
        # moving target with momentum 0.1.  Batch statistics renormalised it in
        # train mode -- training loss fell normally, 0.74 -> 0.13 -- but the lagging
        # running statistics never matched at eval, so the fused logits blew up to
        # ~-9e3 and sigmoid underflowed to exactly 0.0 on 578 of 640 test crops.
        # That is what produced the previously reported AUC 0.486 / NLL 6.03: a
        # chance AUC read off a 578-way tie, not a measurement of the method.
        # Scratch-initialising this stream keeps the paper's architecture intact
        # and restores sane val BCE (~0.21-0.34) with <=3/698 saturated logits.
        self.msk = _shufflenet(False)
        old = self.msk.conv1[0]
        self.msk.conv1[0] = nn.Conv2d(1, old.out_channels,
                                      kernel_size=old.kernel_size,
                                      stride=old.stride, padding=old.padding,
                                      bias=False)
        # M2I gated fusion convs (1x1) after stage3 and stage4
        self.fusion_conv3 = nn.Conv2d(self._CH["stage3"], self._CH["stage3"], 1)
        self.fusion_conv4 = nn.Conv2d(self._CH["stage4"], self._CH["stage4"], 1)
        self.dropout = nn.Dropout(0.2)
        self.linear = nn.Linear(2048, 1)

    @staticmethod
    def _f1(net, x):
        return net.maxpool(net.conv1(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        image, mask = x[:, :3], x[:, 3:4]
        fi = self._f1(self.img, image); fm = self._f1(self.msk, mask)
        fi = self.img.stage2(fi);       fm = self.msk.stage2(fm)
        fi = self.img.stage3(fi);       fm = self.msk.stage3(fm)
        # ---- M2I fusion after stage3 ----
        fi = self.fusion_conv3((fi + fm) / 2.0)
        fi = self.img.stage4(fi);       fm = self.msk.stage4(fm)
        # ---- M2I fusion after stage4 ----
        fi = self.fusion_conv4((fi + fm) / 2.0)
        fi = self.img.conv5(fi)
        feat = self.dropout(fi.mean([2, 3]))          # GAP
        return self.linear(feat).squeeze(1)           # (B,) logit


# --------------------------------------------------------------------------- #
# Prebuild masks; train with Soft-Mixup
# --------------------------------------------------------------------------- #
def prebuild(cfg, device):
    pseudo_mask.build_all()


def _make_masked_datasets(cfg):
    _, datasets = common.build_datasets(cfg, dataset_cls=MaskCropDataset)
    insts, masks = pseudo_mask.build_all()
    for split, ds in datasets.items():
        ds.set_masks(masks[split])
    return datasets


def _mixup(x, y, alpha):
    """Same-class Soft-Mixup (mixup_by='C'): mix each sample with a random
    same-class sample.  Same-class -> y_a == y_b, so the loss is BCE on mixed x."""
    lam = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
    idx = torch.arange(x.size(0))
    y_np = y.detach().cpu().numpy()
    perm = idx.clone()
    for c in (0.0, 1.0):
        members = np.where(y_np == c)[0]
        if len(members):
            perm[members] = torch.as_tensor(
                np.random.permutation(members), dtype=torch.long)
    mixed = lam * x + (1.0 - lam) * x[perm]
    return mixed, y, y[perm], lam


def train_seed(cfg, seed, device):
    datasets = _make_masked_datasets(cfg)

    def build():
        return SHMCNet(pretrained=cfg.pretrained)

    def compute_loss(model, batch, dev):
        x = batch["x"].to(dev); y = batch["y"].to(dev)
        if model.training:
            x, ya, yb, lam = _mixup(x, y, MIXUP_ALPHA)
            logit = model(x)
            return (lam * F.binary_cross_entropy_with_logits(logit, ya)
                    + (1.0 - lam) * F.binary_cross_entropy_with_logits(logit, yb))
        return F.binary_cross_entropy_with_logits(model(x), y)

    def predict(model, loader, dev):
        model.eval()
        scores, idxs = [], []
        with torch.no_grad():
            for b in loader:
                scores.append(torch.sigmoid(model(b["x"].to(dev))).cpu().numpy())
                idxs.append(b["idx"].numpy())
        return common.order_preds(np.concatenate(idxs),
                                  score=np.concatenate(scores))

    _, preds, _ = common.train_generic(build, compute_loss, predict,
                                       seed, datasets, cfg, device,
                                       condition=CONDITION)
    return common.make_rows(datasets, preds, CONDITION, seed)
