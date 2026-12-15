"""Baseline-local losses (do NOT edit the shared ``losses.py``).

Only losses that are non-trivial or reused across methods live here.  Simple
losses (MSE, per-annotator BCE) are inlined in their method modules.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def dirichlet_kl_to_uniform(alpha: torch.Tensor) -> torch.Tensor:
    """KL( Dir(alpha) || Dir(1..1) ) for a batch of Dirichlet params (B, C)."""
    C = alpha.shape[1]
    S = alpha.sum(dim=1, keepdim=True)                      # (B,1)
    ln_num = torch.lgamma(S.squeeze(1)) - torch.lgamma(alpha).sum(dim=1)
    ln_den = -torch.lgamma(torch.tensor(float(C), device=alpha.device))  # lgamma(C*1)=lgamma(C)
    # KL = ln B(1)/B(alpha) + sum (alpha_k-1)(psi(alpha_k)-psi(S))
    term = ((alpha - 1.0) * (torch.digamma(alpha) - torch.digamma(S))).sum(dim=1)
    return ln_num + ln_den + term


def edl_loss(alpha_normal: torch.Tensor, beta_abnormal: torch.Tensor,
             y: torch.Tensor, anneal: float) -> torch.Tensor:
    """Sensoy (2018) Evidential Deep Learning loss for the binary case.

    Dirichlet over classes [abnormal, normal] with params [beta_abnormal,
    alpha_normal] (each = evidence + 1).  ``y`` in {0,1}, 1 = normal-majority.

      * expected cross-entropy  E_Dir[-log p_true] = psi(S) - psi(param_true)
      * annealed KL of the *misleading* evidence to the uniform Dirichlet
        (evidence on the true class removed), coefficient ``anneal`` in [0,1].
    """
    a_norm = alpha_normal.view(-1)
    a_abn = beta_abnormal.view(-1)
    y = y.view(-1).float()
    S = a_norm + a_abn
    param_true = y * a_norm + (1.0 - y) * a_abn
    ce = torch.digamma(S) - torch.digamma(param_true)          # (B,)

    # remove evidence from the TRUE class -> alpha_tilde
    tilde_norm = torch.where(y > 0.5, torch.ones_like(a_norm), a_norm)
    tilde_abn = torch.where(y > 0.5, a_abn, torch.ones_like(a_abn))
    alpha_tilde = torch.stack([tilde_abn, tilde_norm], dim=1)   # (B,2)
    kl = dirichlet_kl_to_uniform(alpha_tilde)
    return (ce + anneal * kl).mean()
