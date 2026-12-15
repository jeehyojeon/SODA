"""Anatomical Information Distillation (Zhang et al., ISBI 2022).

Reimplemented from "Improving Human Sperm Head Morphology Classification with
Unsupervised Anatomical Feature Distillation" (arXiv:2202.07191, D. Chen group,
Univ. of Notre Dame). NO public code is released; this follows Sec. 2 of the
paper directly (all architecture/loss/hyperparameter details are stated in the
text and were previously judged too vague from a corrupted copy of the PDF --
re-read from a clean copy, they are in fact fully specified). Was tracked in
``methods/_deferred/README.md``; removed from there now that it is implemented.

Three stages (paper Fig. 2), all self-contained in this module:

  1. **HPM** (``methods/masks/hpm.py``) -- hierarchical pseudo-mask generation,
     producing one confident foreground mask ``M0`` per crop (see that module's
     docstring for the two documented deviations: no re-orientation step, and
     single hierarchy level h=1).

  2. **AID** -- a DenseNet-201 mean-teacher (EMA) pair of fully-convolutional
     encoder-decoder networks (``_DenseNetSegRot``).  Fine distillation trains
     the student's segmentation head against the HPM mask (``Lseg``, Eq. 1) plus
     a consistency loss between de-warped student/teacher predictions under two
     random views (``Lcon``, Eq. 2); coarse distillation trains a 4-way
     rotation-classification head off the pooled bottleneck feature (``Lrot``,
     Eq. 3).  Trained JOINTLY (Lseg+Lcon+Lrot every step) rather than the paper's
     literal "fine-then-coarse" phrasing -- Table 2's final ablation row has all
     six components active simultaneously and reproduces the paper's headline
     number, so a joint objective reaches the same configuration; documented
     simplification.  Runs with the PAPER's own recipe (batch 128, Adam 1e-4,
     step-decay x0.1 at epoch 12/19, 25 epochs, alpha=beta=1) since this stage is
     self-supervised (uses no labels) and is not part of the cross-baseline
     "same protocol" fairness comparison.
     Two further documented deviations from Sec. 3.2's augmentation recipe:
       * T1/T2 (fine-distillation views) are restricted to an EXACTLY invertible
         subset -- {h-flip, v-flip, random rotation in [-10,10] deg} -- dropping
         the paper's shift/scale/aspect-ratio jitter so ``Lcon``'s de-warp
         (``T^-1``) is exact rather than approximate.
       * The rotation-pretext view (0/90/180/270) is a SEPARATE forward pass
         through the encoder only (not through T1/T2's mild-jitter branch),
         matching Gidaris et al. 2018 (the paper's own citation for this task).
       * The paper doesn't state the EMA momentum; the standard Mean Teacher
         (Tarvainen & Valpola 2017, the paper's own citation) ramp-to-0.999
         schedule is used.

  3. **Soft-tuning** -- the trained teacher's encoder is transferred (NOT
     frozen) to a classification head (GAP + Linear -> 1 sigmoid logit) and
     fine-tuned via the shared ``common.train_generic`` protocol (same
     optimiser/epochs/early-stop as every other baseline -- this stage IS the
     classification comparison, so it keeps the suite's fairness convention),
     with three of the paper's own regularisers layered on top of
     ``compute_loss``/``predict``:
       * **Curriculum background masking** (Sec. 2.3): the teacher's own
         predicted mask is dilated by a count linearly annealed from 15 (epoch 0,
         ~entire image kept) to 0 (final epoch, only the head kept) each TRAIN
         step; VAL loss and TEST/VAL prediction always use the undilated (d=0)
         mask, since by the end of training the schedule has converged there.
       * **Soft label loss** (Eq. 4): collapsed to our binary setup, ``c1``/
         ``c2`` are (majority, minority) = (y, 1-y), giving a label-smoothed BCE
         target ``lambda*y + (1-lambda)*(1-y)`` with the paper's lambda=0.85.
       * **Shape-invariant TTA**: predictions are averaged over {identity,
         v-flip, rot90, rot180, rot270}.
     NOT reproduced: the paper's own soft-tuning optimiser/batch/schedule
     (Adam 1.5e-4, batch 512/256, 30 epochs, step-decay) and its milder
     ``T_c`` training augmentation (kept at the suite's standard seeded h/v-flip).

Point output (sigmoid).
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
import torchvision.transforms.functional as TF

_HERE = os.path.dirname(os.path.abspath(__file__))
_BASE = os.path.dirname(_HERE)                              # baseline/
if _BASE not in sys.path:
    sys.path.insert(0, _BASE)

import common
from data import CachedCropDataset, IMAGENET_MEAN, IMAGENET_STD
from methods.masks import hpm

KIND = "train"
CONDITION = "zhang2022"

# ---- AID (paper's own recipe; self-supervised, not part of the fair-protocol
# classification comparison) ----
# AID_BATCH = 128 matches the paper exactly.  At our 224x224 (vs. the paper's
# 64x64) this peaks at ~58 GB for a single seed (two DenseNet-201
# encoder-decoders, student+teacher, held live simultaneously) -- unrunnable
# 5-way parallel on a shared GPU, so zhang2022 seeds are run SEQUENTIALLY (not
# in parallel like every other method) instead of shrinking the batch size --
# see run scripts.
AID_BATCH = 128
AID_LR = 1e-4
AID_EPOCHS = 25
AID_STEP_MILESTONES = (12, 19)
AID_ALPHA, AID_BETA, AID_GAMMA = 1.0, 1.0, 1.0        # Lseg, Lcon, Lrot weights
EMA_FINAL_MOMENTUM = 0.999

# ---- soft-tuning regularisers ----
SOFT_LAMBDA = 0.85
CURRICULUM_MAX_DILATION = 15


# --------------------------------------------------------------------------- #
# DenseNet-201 encoder + FCN segmentation decoder + rotation head
# --------------------------------------------------------------------------- #
class _DenseEncoder(nn.Module):
    """Exposes the 4 DenseNet-201 taps needed for the decoder's skip fusion."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = tvm.DenseNet201_Weights.IMAGENET1K_V1 if pretrained else None
        f = tvm.densenet201(weights=weights).features
        self.stem = nn.Sequential(f.conv0, f.norm0, f.relu0, f.pool0)
        self.db1, self.tr1 = f.denseblock1, f.transition1
        self.db2, self.tr2 = f.denseblock2, f.transition2
        self.db3, self.tr3 = f.denseblock3, f.transition3
        self.db4, self.norm5 = f.denseblock4, f.norm5

    def forward(self, x: torch.Tensor):
        x = self.stem(x)
        s4 = self.db1(x)
        s8 = self.db2(self.tr1(s4))
        s16 = self.db3(self.tr2(s8))
        s32 = F.relu(self.norm5(self.db4(self.tr3(s16))), inplace=True)
        return s4, s8, s16, s32


class _DecoderBlock(nn.Module):
    """Bilinear-upsample the deep feature, 1x1-project both branches to
    ``out_ch``, and ADDITIVELY fuse (paper: "bilinear upsampling and additive
    fusion layers")."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.reduce_in = nn.Conv2d(in_ch, out_ch, 1)
        self.reduce_skip = nn.Conv2d(skip_ch, out_ch, 1)
        self.refine = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear",
                          align_corners=False)
        return self.refine(self.reduce_in(x) + self.reduce_skip(skip))


class DenseNetSegRot(nn.Module):
    """Student/teacher network: encoder -> {segmentation decoder, rotation head}."""

    FEATURE_DIM = 1920

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        self.encoder = _DenseEncoder(pretrained)
        self.dec3 = _DecoderBlock(1920, 1792, 256)
        self.dec2 = _DecoderBlock(256, 512, 128)
        self.dec1 = _DecoderBlock(128, 256, 64)
        self.seg_head = nn.Conv2d(64, 1, 3, padding=1)
        self.rot_head = nn.Linear(self.FEATURE_DIM, 4)

    def forward_seg(self, x: torch.Tensor) -> torch.Tensor:
        s4, s8, s16, s32 = self.encoder(x)
        d = self.dec1(self.dec2(self.dec3(s32, s16), s8), s4)
        seg = F.interpolate(d, size=x.shape[-2:], mode="bilinear",
                            align_corners=False)
        return self.seg_head(seg).squeeze(1)                # (B,H,W) raw logit

    def forward_rot(self, x: torch.Tensor) -> torch.Tensor:
        *_, s32 = self.encoder(x)
        pooled = F.adaptive_avg_pool2d(s32, 1).flatten(1)
        return self.rot_head(pooled)                        # (B,4) logit


class DenseNetClsHead(nn.Module):
    """Soft-tuning classifier: a (deep-copied) trained encoder + fresh head."""

    def __init__(self, encoder: _DenseEncoder) -> None:
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(0.2)
        self.linear = nn.Linear(DenseNetSegRot.FEATURE_DIM, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        *_, s32 = self.encoder(x)
        pooled = self.dropout(F.adaptive_avg_pool2d(s32, 1).flatten(1))
        return self.linear(pooled).squeeze(1)                # (B,) raw logit


# --------------------------------------------------------------------------- #
# EMA teacher update (ramp-to-``EMA_FINAL_MOMENTUM``, Tarvainen & Valpola 2017)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _ema_update(teacher: nn.Module, student: nn.Module, step: int) -> None:
    m = min(EMA_FINAL_MOMENTUM, 1.0 - 1.0 / (step + 1))
    for pt, ps in zip(teacher.parameters(), student.parameters()):
        pt.mul_(m).add_(ps.detach(), alpha=1.0 - m)
    for bt, bs in zip(teacher.buffers(), student.buffers()):
        bt.copy_(bs)


# --------------------------------------------------------------------------- #
# Exactly-invertible random view transform: h-flip, v-flip, small rotation.
# Applied identically to image + mask (mask has no color jitter).
# --------------------------------------------------------------------------- #
def _rand_view(x: torch.Tensor, m: torch.Tensor, gen: torch.Generator):
    B = x.shape[0]
    hflip = torch.rand(B, generator=gen) < 0.5
    vflip = torch.rand(B, generator=gen) < 0.5
    angle = (torch.rand(B, generator=gen) * 20.0 - 10.0)      # [-10, 10] deg
    xo, mo = x.clone(), m.clone()
    for i in range(B):
        xi, mi = x[i:i + 1], m[i:i + 1]
        if hflip[i]:
            xi, mi = torch.flip(xi, dims=[-1]), torch.flip(mi, dims=[-1])
        if vflip[i]:
            xi, mi = torch.flip(xi, dims=[-2]), torch.flip(mi, dims=[-2])
        a = float(angle[i])
        xi = TF.rotate(xi, a, interpolation=TF.InterpolationMode.BILINEAR,
                       fill=[0.0] * xi.shape[1])
        mi = TF.rotate(mi, a, interpolation=TF.InterpolationMode.NEAREST)
        xo[i], mo[i] = xi[0], mi[0]
    return xo, mo, (hflip, vflip, angle)


def _invert_view(y: torch.Tensor, spec) -> torch.Tensor:
    """Undo ``_rand_view``'s spatial transform on a (B,H,W) prediction map."""
    hflip, vflip, angle = spec
    y = y.unsqueeze(1)                                        # (B,1,H,W)
    out = y.clone()
    for i in range(y.shape[0]):
        yi = TF.rotate(y[i:i + 1], -float(angle[i]),
                       interpolation=TF.InterpolationMode.BILINEAR)
        if vflip[i]:
            yi = torch.flip(yi, dims=[-2])
        if hflip[i]:
            yi = torch.flip(yi, dims=[-1])
        out[i] = yi[0]
    return out.squeeze(1)


def _rand_rotation_view(x: torch.Tensor, gen: torch.Generator):
    """4-way {0,90,180,270} rotation pretext view (separate from ``_rand_view``,
    matching Gidaris et al. 2018's discrete rotation-prediction task)."""
    B = x.shape[0]
    k = torch.randint(0, 4, (B,), generator=gen)
    out = x.clone()
    for i in range(B):
        if int(k[i]) != 0:
            out[i] = torch.rot90(x[i], int(k[i]), dims=[-2, -1])
    return out, k


# --------------------------------------------------------------------------- #
# Stage 2: AID mean-teacher pretraining (bespoke loop -- doesn't fit
# common.train_generic's single-model/single-loss shape).
# --------------------------------------------------------------------------- #
def _run_aid(train_ds: CachedCropDataset, hpm_masks: torch.Tensor, seed: int,
            device: str) -> DenseNetSegRot:
    max_epochs = int(os.environ.get("BASELINE_MAX_EPOCHS", AID_EPOCHS))
    max_steps = os.environ.get("BASELINE_MAX_STEPS")
    max_steps = int(max_steps) if max_steps else None

    gen = torch.Generator().manual_seed(2000 + seed)
    student = DenseNetSegRot(pretrained=True).to(device)
    teacher = DenseNetSegRot(pretrained=True).to(device)
    teacher.load_state_dict(student.state_dict())
    for p in teacher.parameters():
        p.requires_grad_(False)

    x_all = train_ds._tensors                                  # (N,3,H,W), CPU
    m_all = hpm_masks                                          # (N,1,H,W), CPU

    optim = torch.optim.Adam(student.parameters(), lr=AID_LR)
    sched = torch.optim.lr_scheduler.MultiStepLR(
        optim, milestones=list(AID_STEP_MILESTONES), gamma=0.1)

    n = x_all.shape[0]
    step = 0
    for epoch in range(max_epochs):
        order = torch.randperm(n, generator=gen)
        student.train()
        for b0 in range(0, n, AID_BATCH):
            if max_steps is not None and (b0 // AID_BATCH) >= max_steps:
                break
            idx = order[b0:b0 + AID_BATCH]
            x = x_all[idx].to(device)
            m = m_all[idx].to(device)

            x1, m1, spec1 = _rand_view(x.cpu(), m.cpu(), gen)
            x2, m2, spec2 = _rand_view(x.cpu(), m.cpu(), gen)
            x1, x2 = x1.to(device), x2.to(device)

            yhat_s = torch.sigmoid(student.forward_seg(x1))
            with torch.no_grad():
                yhat_t = torch.sigmoid(teacher.forward_seg(x2))

            m1_fg = m1.squeeze(1).to(device)                   # M0 (foreground GT)
            eps = 1e-6
            l_seg = -(m1_fg * torch.log(yhat_s.clamp_min(eps))
                     + (1 - m1_fg) * torch.log((1 - yhat_s).clamp_min(eps))).mean()

            ys_aligned = _invert_view(yhat_s, spec1)
            yt_aligned = _invert_view(yhat_t.detach(), spec2)
            l_con = F.mse_loss(ys_aligned, yt_aligned)

            xr, yrot = _rand_rotation_view(x.cpu(), gen)
            xr, yrot = xr.to(device), yrot.to(device)
            rot_logit = student.forward_rot(xr)
            l_rot = F.cross_entropy(rot_logit, yrot)

            loss = AID_ALPHA * l_seg + AID_BETA * l_con + AID_GAMMA * l_rot
            optim.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            optim.step()
            _ema_update(teacher, student, step)
            step += 1
        sched.step()
        print(f"    [AID seed {seed}] epoch {epoch:02d} "
             f"Lseg={l_seg.detach().item():.4f} Lcon={l_con.detach().item():.4f} "
             f"Lrot={l_rot.detach().item():.4f}", flush=True)
    return teacher


# --------------------------------------------------------------------------- #
# Curriculum background masking (soft-tuning)
# --------------------------------------------------------------------------- #
def _predict_masks(teacher: DenseNetSegRot, tensors: torch.Tensor,
                   device: str, batch: int = 64) -> torch.Tensor:
    teacher.eval()
    out = []
    with torch.no_grad():
        for b0 in range(0, tensors.shape[0], batch):
            x = tensors[b0:b0 + batch].to(device)
            prob = torch.sigmoid(teacher.forward_seg(x))
            out.append((prob > 0.5).float().cpu())
    return torch.cat(out, dim=0).unsqueeze(1) if out else torch.empty(0, 1, 0, 0)


def _dilate_batch(masks: torch.Tensor, d: int) -> torch.Tensor:
    if d <= 0:
        return masks
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    out = np.empty(masks.shape, dtype=np.float32)
    for i in range(masks.shape[0]):
        img = (masks[i, 0].numpy() * 255).astype(np.uint8)
        out[i, 0] = cv2.dilate(img, kernel, iterations=d).astype(np.float32) / 255.0
    return torch.from_numpy(out)


def _bg_const(device: str) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return ((1.0 - mean) / std).to(device)                     # normalized "white"


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def prebuild(cfg, device):
    hpm.build_all(size=cfg.img_size)


def train_seed(cfg, seed, device):
    insts, datasets = common.build_datasets(cfg)
    _, hpm_by_split = hpm.build_all(size=cfg.img_size)

    # ---- Stage 2: AID mean-teacher pretraining on the TRAIN split only ----
    train_ds = datasets["train"]
    teacher = _run_aid(train_ds, hpm_by_split["train"], seed, device)
    teacher_encoder = teacher.encoder

    # ---- teacher-predicted masks for soft-tuning's curriculum masking ----
    base_masks = {
        split: _predict_masks(teacher, datasets[split]._tensors, device)
        for split in ("train", "val", "test")
    }
    bg = _bg_const(device)
    max_epochs_env = os.environ.get("BASELINE_MAX_EPOCHS")
    schedule_epochs = int(max_epochs_env) if max_epochs_env else cfg.max_epochs

    _train_dilate_cache = {"d": None, "masks": None}

    def _dilation_for_epoch(epoch: int) -> int:
        frac = min(epoch, max(schedule_epochs - 1, 1)) / max(schedule_epochs - 1, 1)
        return round(CURRICULUM_MAX_DILATION * max(0.0, 1.0 - frac))

    def build():
        import copy
        return DenseNetClsHead(copy.deepcopy(teacher_encoder)).to(device)

    def compute_loss(model, batch, dev):
        x = batch["x"].to(dev); y = batch["y"].to(dev); idx = batch["idx"]
        if model.training:
            d = _dilation_for_epoch(int(getattr(model, "_cur_epoch", 0)))
            if _train_dilate_cache["d"] != d:
                _train_dilate_cache["masks"] = _dilate_batch(base_masks["train"], d)
                _train_dilate_cache["d"] = d
            m = _train_dilate_cache["masks"][idx].to(dev)
        else:
            m = base_masks["val"][idx].to(dev)
        x_in = m * x + (1.0 - m) * bg
        logit = model(x_in)
        y_soft = SOFT_LAMBDA * y + (1.0 - SOFT_LAMBDA) * (1.0 - y)
        return F.binary_cross_entropy_with_logits(logit, y_soft)

    def predict(model, loader, dev):
        model.eval()
        ds = loader.dataset
        split = "test" if ds is datasets["test"] else "val"
        m_full = base_masks[split]
        scores, idxs = [], []
        with torch.no_grad():
            for b in loader:
                x = b["x"].to(dev); idx = b["idx"]
                m = m_full[idx].to(dev)
                x_in = m * x + (1.0 - m) * bg
                views = [x_in, torch.flip(x_in, dims=[-2])] + \
                       [torch.rot90(x_in, k, dims=[-2, -1]) for k in (1, 2, 3)]
                probs = torch.stack([torch.sigmoid(model(v)) for v in views], 0)
                scores.append(probs.mean(0).cpu().numpy())
                idxs.append(idx.numpy())
        return common.order_preds(np.concatenate(idxs), score=np.concatenate(scores))

    _, preds, _ = common.train_generic(build, compute_loss, predict,
                                       seed, datasets, cfg, device,
                                       condition=CONDITION)
    return common.make_rows(datasets, preds, CONDITION, seed)
