"""The three losses, implemented EXACTLY as specified.

Only the head + loss differ between conditions; everything else is shared.

- orig : sigmoid head + PUBLISHED binary-focal x U-shaped per-instance weight.
- soft : sigmoid head + soft-target BCE with q = n/K; per-instance class weight.
- beta : Beta head + Beta-Binomial NLL on n; per-instance class weight.

Class weighting via ``w_cls`` has been removed: the 'soft'/'beta' losses are now
trained unweighted (``w_cls`` defaults to ``None`` => uniform weight).  The
optional ``w_cls`` argument is kept only for backward-compatible unit tests.
'orig' keeps its published focal alpha and U-weights.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import K_VOTES


class OrigFocalUWeightLoss(nn.Module):
    """Published 'orig' loss: binary focal (class alpha) x U-shaped weight.

    For each instance with logit z, label y in {0,1} and vote count n:

        p        = sigmoid(z)
        p_t      = p       if y else 1 - p
        alpha_t  = alpha_n if y else 1 - alpha_n
        FL       = -alpha_t * (1 - p_t) ** gamma * log(p_t)
        loss     = mean_batch( W[n] * FL )
    """

    def __init__(self, gamma: float, alpha_normal: float,
                 u_weights: Sequence[float]) -> None:
        super().__init__()
        self.gamma = gamma
        self.alpha_normal = alpha_normal
        self.register_buffer(
            "u_weights", torch.tensor(list(u_weights), dtype=torch.float32))

    def forward(self, logits: torch.Tensor, y: torch.Tensor,
                n: torch.Tensor) -> torch.Tensor:
        logits = logits.view(-1)
        y = y.view(-1)
        n = n.view(-1).long()

        # log(p_t) and (1 - p_t) computed stably via log-sigmoid.
        # log p_t = y*logsig(z) + (1-y)*logsig(-z)
        log_pt = y * F.logsigmoid(logits) + (1.0 - y) * F.logsigmoid(-logits)
        # 1 - p_t = sigmoid(-z) if y else sigmoid(z)
        one_minus_pt = y * torch.sigmoid(-logits) + (1.0 - y) * torch.sigmoid(logits)

        alpha_t = self.alpha_normal * y + (1.0 - self.alpha_normal) * (1.0 - y)
        fl = -alpha_t * (one_minus_pt ** self.gamma) * log_pt
        w = self.u_weights[n]
        return (w * fl).mean()


class SoftBCELoss(nn.Module):
    """Soft-target BCE: q = n / K, no U-weight, optional per-instance w_cls."""

    def __init__(self, k_votes: int = K_VOTES) -> None:
        super().__init__()
        self.k = float(k_votes)

    def forward(self, logits: torch.Tensor, n: torch.Tensor,
                w_cls: Optional[torch.Tensor] = None) -> torch.Tensor:
        logits = logits.view(-1)
        n = n.view(-1).float()
        q = n / self.k
        # L = -[q*log p + (1-q)*log(1-p)] (stable via log-sigmoid).
        log_p = F.logsigmoid(logits)
        log_1mp = F.logsigmoid(-logits)
        loss = -(q * log_p + (1.0 - q) * log_1mp)
        if w_cls is None:
            return loss.mean()
        return (w_cls.view(-1) * loss).mean()


class BinaryBCELoss(nn.Module):
    """Hard-target BCE against the majority binary label y = (n >= threshold).

    Label-formulation ablation variant A: sigmoid head + BCE on the binary
    majority-vote label (contrast with ``SoftBCELoss``, which uses the soft
    vote-fraction target q = n/K).
    """

    def __init__(self) -> None:
        super().__init__()

    def forward(self, logits: torch.Tensor, y: torch.Tensor,
                w_cls: Optional[torch.Tensor] = None) -> torch.Tensor:
        logits = logits.view(-1)
        y = y.view(-1).float()
        # L = -[y*log p + (1-y)*log(1-p)] (stable via log-sigmoid).
        log_p = F.logsigmoid(logits)
        log_1mp = F.logsigmoid(-logits)
        loss = -(y * log_p + (1.0 - y) * log_1mp)
        if w_cls is None:
            return loss.mean()
        return (w_cls.view(-1) * loss).mean()


class BetaBinomialNLL(nn.Module):
    """Beta-Binomial negative log-likelihood of observing n normals out of K.

        log P(n | a,b) = log C(K,n) + lnB(a+n, b+K-n) - lnB(a, b)
        lnB(x,y)       = lgamma(x)+lgamma(y)-lgamma(x+y)

    Loss = mean_batch( w_cls * (-log P) ).
    """

    def __init__(self, k_votes: int = K_VOTES) -> None:
        super().__init__()
        self.k = k_votes
        # log C(K, n) for n = 0..K (constant w.r.t. parameters).
        log_comb = [math.lgamma(k_votes + 1) - math.lgamma(i + 1)
                    - math.lgamma(k_votes - i + 1) for i in range(k_votes + 1)]
        self.register_buffer("log_comb",
                             torch.tensor(log_comb, dtype=torch.float32))

    @staticmethod
    def _lnbeta(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.lgamma(x) + torch.lgamma(y) - torch.lgamma(x + y)

    def forward(self, alpha: torch.Tensor, beta: torch.Tensor,
                n: torch.Tensor,
                w_cls: Optional[torch.Tensor] = None) -> torch.Tensor:
        alpha = alpha.view(-1)
        beta = beta.view(-1)
        n_long = n.view(-1).long()
        n_f = n_long.float()
        k = float(self.k)

        log_p = (self.log_comb[n_long]
                 + self._lnbeta(alpha + n_f, beta + (k - n_f))
                 - self._lnbeta(alpha, beta))
        nll = -log_p
        if w_cls is None:
            return nll.mean()
        return (w_cls.view(-1) * nll).mean()
