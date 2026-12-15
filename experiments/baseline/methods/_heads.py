"""Baseline-local model heads on the shared same-backbone-as-headline encoder.

Every disagreement / uncertainty method is a *head/loss swap on the identical
backbone* (same-backbone control).  The backbone is built with
``models._make_backbone(backbone, pretrained)`` -- the SAME factory the
headline model uses -- so nothing in the shared ``models.py`` is edited.
``backbone`` defaults to ``"convnext_atto"`` for backward compatibility but is
threaded through from ``cfg.backbone`` by each method module (promoted to
convnext_tiny 2026-07-17).

All heads share ``AttoBase`` (backbone -> GAP -> optional dropout -> feature vec),
matching the headline's no-CBAM pooling (``_HeadBase`` with ``use_cbam=False``).
"""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(os.path.dirname(_HERE))          # binomial-exp/
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

import torch
import torch.nn as nn
import torch.nn.functional as F

import models

SOFTPLUS_EPS = 1e-4


class AttoBase(nn.Module):
    """Same-backbone-as-headline conv features -> global average pool -> (optional)
    dropout. Named for its original ConvNeXt-Atto default; ``backbone`` is
    overridable so this stays the "same backbone as whatever the headline model
    currently is" control (promoted to convnext_tiny 2026-07-17)."""

    def __init__(self, pretrained: bool = True, dropout: float = 0.0,
                backbone: str = "convnext_atto") -> None:
        super().__init__()
        self.backbone, self.in_ch = models._make_backbone(backbone, pretrained)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        f = self.backbone(x)                    # (B, C, H, W)
        f = torch.flatten(self.pool(f), 1)      # (B, C)
        return self.dropout(f)


class MeanRegHead(AttoBase):
    """Point mean-rate regressor: sigmoid(Linear) predicts n/K (MSE target)."""

    def __init__(self, pretrained: bool = True, backbone: str = "convnext_atto") -> None:
        super().__init__(pretrained, backbone=backbone)
        self.fc = nn.Linear(self.in_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.fc(self.features(x)).squeeze(1))    # (B,) in (0,1)


class SigmoidHead(AttoBase):
    """1-logit classifier (for temperature scaling's base model)."""

    def __init__(self, pretrained: bool = True, backbone: str = "convnext_atto") -> None:
        super().__init__(pretrained, backbone=backbone)
        self.fc = nn.Linear(self.in_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.features(x)).squeeze(1)                   # raw logit (B,)


class EvidentialHead(AttoBase):
    """Sensoy EDL: two non-negative evidences -> Dirichlet/Beta (alpha, beta).

    Binary Dirichlet == Beta.  ``alpha = evidence_normal + 1``,
    ``beta = evidence_abnormal + 1`` (evidence via softplus, >= 0).
    """

    def __init__(self, pretrained: bool = True, backbone: str = "convnext_atto") -> None:
        super().__init__(pretrained, backbone=backbone)
        self.fc = nn.Linear(self.in_ch, 2)          # [evidence_abnormal, evidence_normal]

    def forward(self, x: torch.Tensor):
        evidence = F.softplus(self.fc(self.features(x)))     # (B, 2) >= 0
        # class 1 = normal (matches y = normal-majority); alpha over "normal".
        alpha = evidence[:, 1] + 1.0
        beta = evidence[:, 0] + 1.0
        return alpha, beta


class BetaDropoutHead(AttoBase):
    """Beta head with head-trunk dropout, for MC-Dropout (T stochastic passes)."""

    def __init__(self, pretrained: bool = True, dropout: float = 0.2,
                backbone: str = "convnext_atto") -> None:
        super().__init__(pretrained, dropout=dropout, backbone=backbone)
        self.fc = nn.Linear(self.in_ch, 2)

    def forward(self, x: torch.Tensor):
        raw = self.fc(self.features(x))
        params = F.softplus(raw) + SOFTPLUS_EPS
        return params[:, 0], params[:, 1]           # (alpha, beta)


class CrowdLayerHead(AttoBase):
    """Rodrigues Crowd Layer (binary): shared base logit + per-annotator affine.

    Base network predicts the (latent) ground-truth normal-logit ``z``.  Each of
    the ``n_annot`` annotators has a learned scale+bias mapping ``z`` to that
    annotator's logit ``a_j*z + b_j`` (the binary analogue of the per-annotator
    weight matrix).  Training maximises the per-annotator Bernoulli likelihood of
    the observed votes; at test the *base* prob ``sigmoid(z)`` is the consensus,
    and ``sigmoid(a_j*z + b_j)`` gives each ``p_j`` for the Poisson-Binomial signal.
    """

    def __init__(self, pretrained: bool = True, n_annot: int = 5,
                backbone: str = "convnext_atto") -> None:
        super().__init__(pretrained, backbone=backbone)
        self.n_annot = n_annot
        self.base = nn.Linear(self.in_ch, 1)
        # init as identity mapping (scale=1, bias=0) so it starts unbiased.
        self.scale = nn.Parameter(torch.ones(n_annot))
        self.bias = nn.Parameter(torch.zeros(n_annot))

    def base_logit(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(self.features(x)).squeeze(1)               # (B,)

    def annotator_logits(self, z: torch.Tensor) -> torch.Tensor:
        return z.unsqueeze(1) * self.scale + self.bias              # (B, n_annot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.annotator_logits(self.base_logit(x))           # (B, n_annot)


class ConfusionHead(AttoBase):
    """Tanno annotator-confusion model (binary): true-class prob + per-annotator
    2x2 confusion matrices.

    Base network predicts the true normal-prob ``p = sigmoid(z)``.  Each annotator
    ``j`` has a learned confusion matrix ``C_j`` (rows = true class, cols = observed
    class, row-softmax so each row is a valid distribution).  The modelled prob that
    annotator ``j`` labels "normal" is ``P(obs=normal) = C_j[abn->norm]*(1-p) +
    C_j[norm->norm]*p``.  Trained by the per-annotator Bernoulli NLL + a trace
    regulariser on ``C_j`` (Tanno: minimise trace to avoid the identity trivial
    solution).  Test consensus = ``p``; ``p_j`` per annotator feeds the PB signal.
    """

    def __init__(self, pretrained: bool = True, n_annot: int = 5,
                backbone: str = "convnext_atto") -> None:
        super().__init__(pretrained, backbone=backbone)
        self.n_annot = n_annot
        self.base = nn.Linear(self.in_ch, 1)
        # logits of 2x2 confusion per annotator; init diagonal-dominant (~identity).
        init = torch.zeros(n_annot, 2, 2)
        init[:, 0, 0] = 2.0        # true abnormal -> observed abnormal
        init[:, 1, 1] = 2.0        # true normal   -> observed normal
        self.conf_logits = nn.Parameter(init)

    def confusion(self) -> torch.Tensor:
        return torch.softmax(self.conf_logits, dim=2)              # (n_annot, 2, 2)

    def true_prob(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.base(self.features(x)).squeeze(1))   # (B,)

    def annotator_normal_prob(self, p: torch.Tensor) -> torch.Tensor:
        """P(annotator_j = normal) for each instance: (B, n_annot)."""
        C = self.confusion()                       # (J, 2, 2); col 1 = observed normal
        c_norm_from_abn = C[:, 0, 1]               # true abnormal -> normal  (J,)
        c_norm_from_norm = C[:, 1, 1]              # true normal   -> normal  (J,)
        p = p.unsqueeze(1)                         # (B, 1)
        return (1.0 - p) * c_norm_from_abn + p * c_norm_from_norm      # (B, J)
