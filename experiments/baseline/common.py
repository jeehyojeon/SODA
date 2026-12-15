"""Shared plumbing for the baseline suite.

Everything a baseline method needs that is NOT specific to its paper lives here:

  * output routing (``_route_outputs``) -- isolates each method's outputs under
    ``baseline/outputs/<method>/`` by monkey-patching the ``config`` paths, exactly
    like ``ablation/run_ablation_atto._route_outputs``.
  * ``AnnotatorCropDataset`` -- exposes the 5 per-annotator vote bits (needed by
    Crowd Layer / Confusion Matrix) WITHOUT touching the shared ``data.py``.
  * ``train_generic`` -- a single training loop that mirrors ``train.train_trial``
    (same optimiser / schedule / seeded flips / min-val-loss selection) but accepts
    custom model / loss / predict callables, so an Atto head/loss swap needs no new
    training loop and no edit to ``train.py``.
  * dump-row assembly (``make_rows``) matching the 13-column ``dump.csv`` schema.
  * Poisson-Binomial helpers + Beta moment-matching for the crowd / ensemble
    methods ("native PB disagreement" and "moment-match").

The parent ``binomial-exp`` dir is put on ``sys.path`` so ``config``/``train``/
``models``/``data``/``eval_two_layer`` import verbatim.
"""
from __future__ import annotations
# --- SODA release: put <repo>/soda (the core modules) on sys.path ---------
import os as _os, sys as _sys  # noqa: E402
_SODA = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../..", "soda"))
if _SODA not in _sys.path:
    _sys.path.insert(0, _SODA)
# ---------------------------------------------------------------------------

import os
import sys
from typing import Callable, Dict, List, Optional, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_THIS_DIR)                       # binomial-exp/
for _p in (_PARENT, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
from torch.utils.data import DataLoader

import config
from config import K_VOTES, TrainConfig
from data import CachedCropDataset, Instance, scan_split
from train import set_seed

# Output root is overridable via ``BASELINE_OUTPUT_ROOT`` so a YOLO-crop run writes
# to a sibling tree (e.g. ``baseline/outputs_yolo``) and leaves the GT ``outputs``
# untouched.
BASELINE_ROOT = os.environ.get(
    "BASELINE_OUTPUT_ROOT", os.path.join(_THIS_DIR, "outputs"))
MASK_CACHE_DIR = os.path.join(BASELINE_ROOT, "_mask_cache")


# --------------------------------------------------------------------------- #
# Output routing (per-method isolated output tree)
# --------------------------------------------------------------------------- #
def route_outputs(method: str) -> str:
    """Point the global ``config`` output paths at ``baseline/outputs/<method>``.

    Mirrors ``run_ablation_atto._route_outputs``; the shared GT-crop cache
    (``config.CACHE_DIR``) is intentionally left untouched (img_size unchanged).
    """
    vdir = os.path.join(BASELINE_ROOT, method)
    config.OUTPUT_DIR = vdir
    config.CKPT_DIR = os.path.join(vdir, "checkpoints")
    config.RUNS_META_DIR = os.path.join(vdir, "runs_meta")
    config.RESULTS_DIR = os.path.join(vdir, "results")
    config.FIGURES_DIR = os.path.join(vdir, "figures")
    config.DUMP_CSV = os.path.join(vdir, "dump.csv")
    config.ensure_dirs()
    return vdir


# --------------------------------------------------------------------------- #
# Per-annotator dataset (adds the 5 vote bits to each item)
# --------------------------------------------------------------------------- #
class AnnotatorCropDataset(CachedCropDataset):
    """``CachedCropDataset`` + a ``votes`` tensor of the 5 per-annotator bits.

    ``Instance.votes`` is the positional 5-bit string (one bit per embryologist);
    Crowd Layer / Confusion Matrix train against these individual labels.
    """

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = super().__getitem__(idx)
        inst = self.instances[idx]
        item["votes"] = torch.tensor([int(b) for b in inst.votes],
                                     dtype=torch.float32)          # (5,)
        return item


def build_datasets(cfg: TrainConfig, dataset_cls=CachedCropDataset
                   ) -> Tuple[Dict[str, List[Instance]],
                              Dict[str, CachedCropDataset]]:
    """Same scan/cache as ``train.build_datasets`` but with a swappable dataset
    class (so annotator-aware methods get the vote bits).  Shares the GT-crop
    disk cache so preprocessing is identical to the headline model."""
    instances = {s: scan_split(d) for s, d in config.SPLIT_DIRS.items()}
    datasets: Dict[str, CachedCropDataset] = {}
    for split, insts in instances.items():
        cache = os.path.join(config.CACHE_DIR, f"{split}_{cfg.img_size}.pt")
        datasets[split] = dataset_cls(
            insts, img_size=cfg.img_size,
            augment=(split == "train" and cfg.augment),
            disk_cache=cache)
    return instances, datasets


# --------------------------------------------------------------------------- #
# Poisson-Binomial helpers + Beta moment matching
# --------------------------------------------------------------------------- #
def poisson_binomial_pmf(p_vec: np.ndarray) -> np.ndarray:
    """PMF of ``n = sum_i Bernoulli(p_i)`` over n = 0..len(p) (exact convolution)."""
    p_vec = np.asarray(p_vec, dtype=np.float64).ravel()
    pmf = np.array([1.0])
    for p in p_vec:
        p = float(min(max(p, 0.0), 1.0))
        pmf = np.convolve(pmf, [1.0 - p, p])
    return pmf                                          # length len(p)+1


def pb_contested_prob(p_vec: np.ndarray, contested=(2, 3)) -> float:
    """P(n in contested set) under the Poisson-Binomial -- the native crowd
    disagreement score.  Directly matches the eval's contested{2,3} label and,
    unlike variance, does not conflate "confidently split" with "all unsure"."""
    pmf = poisson_binomial_pmf(p_vec)
    return float(sum(pmf[k] for k in contested if 0 <= k < len(pmf)))


def pb_entropy(p_vec: np.ndarray) -> float:
    """Shannon entropy (nats) of the Poisson-Binomial count distribution."""
    pmf = poisson_binomial_pmf(p_vec)
    nz = pmf[pmf > 0]
    return float(-np.sum(nz * np.log(nz)))


def mean_match_beta(mean_rate: np.ndarray, var_rate: np.ndarray,
                    s_max: float = 1e4, s_min: float = 1e-3
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """Match a Beta(alpha, beta) on the RATE to (mean, var), clamped.

    For a Beta on p in (0,1): mean = m, var = m(1-m)/(s+1) with s = alpha+beta,
    so s = m(1-m)/var - 1.  When the target is under-dispersed relative to any
    Beta (var too small -> s huge), we clamp s to ``s_max`` (near-point).  Used
    ONLY to give crowd methods an honest best-Beta fit for the NLL column; their
    disagreement signal comes from the native PB probability instead.
    """
    m = np.clip(np.asarray(mean_rate, dtype=np.float64), 1e-6, 1 - 1e-6)
    v = np.clip(np.asarray(var_rate, dtype=np.float64), 1e-12, None)
    s = m * (1.0 - m) / v - 1.0
    s = np.clip(s, s_min, s_max)
    alpha = m * s
    beta = (1.0 - m) * s
    return alpha, beta


def crowd_pb_outputs(p_matrix: np.ndarray
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Turn per-annotator normal-probs (N, K) into dump fields for a crowd method.

    ``n`` = observed vote count is exactly ``sum_j Bernoulli(p_j)`` (Poisson-Binomial),
    so this is the honest model of the count:
      * score = PB mean rate = mean_j p_j
      * (alpha,beta) = best-Beta fit to the LATENT RATE -> honest NLL/ECE
        (clamped; its beta_width is legitimately small -- PB is under-dispersed)
      * unc_native = P_PB(n in {2,3}) -> the native disagreement ranking signal
        (does NOT collapse to a point; not variance, which mis-ranks confident splits)

    Variance bookkeeping (FIXED 2026-07-20; the previous version double-counted).
    ``eval_two_layer`` scores this row with the Beta-Binomial NLL, i.e. it assumes
    p ~ Beta(alpha,beta) and then n|p ~ Binomial(K,p).  That model's count
    variance is

        Var[n] = K*m*(1-m) + K*(K-1)*Var[p],

    so the quantity that must be matched is the variance of the LATENT RATE
    ``Var[p]``, NOT ``var_n/K**2``.  ``var_n/K**2`` is the variance of the
    observed count over K and therefore ALREADY contains the Bernoulli sampling
    noise that the Binomial layer re-adds -- feeding it in made the fitted
    Beta-Binomial over-dispersed by exactly (2K-1)/K = 1.8 at K=5, and pinned
    s = alpha+beta at K-1 = 4 instead of ever reaching the intended ``s_max``
    clamp.  Inverting the identity above gives the correct target.

    Because a Poisson-Binomial is always UNDER-dispersed relative to a Binomial
    with the same mean (var_n = sum_j p_j(1-p_j) <= K*m*(1-m), equality iff all
    p_j are equal), the solved ``Var[p]`` is <= 0 and clamps to ~0, i.e.
    s -> s_max.  That is the correct and expected outcome, not a fallback: no
    Beta-Binomial can represent under-dispersion, so the best available fit is
    the degenerate one, which IS Binomial(K, m).
    """
    p = np.clip(np.asarray(p_matrix, dtype=np.float64), 0.0, 1.0)
    K = p.shape[1]
    mean_n = p.sum(axis=1)
    var_n = (p * (1.0 - p)).sum(axis=1)
    rate_mean = mean_n / K
    # Var[p] implied by matching the Beta-Binomial count variance to the PB one.
    rate_var = (var_n - K * rate_mean * (1.0 - rate_mean)) / (K * (K - 1.0))
    alpha, beta = mean_match_beta(rate_mean, rate_var)
    unc = np.array([pb_contested_prob(row) for row in p])
    return rate_mean, alpha, beta, unc


def moment_match_mixture(alphas: np.ndarray, betas: np.ndarray
                         ) -> Tuple[np.ndarray, np.ndarray]:
    """Collapse a mixture of member Beta(alpha_k, beta_k) over the rate p into a
    single Beta by matching the predictive mean and variance.

    ``alphas``/``betas`` are (M, N): M members, N instances.  Returns (alpha, beta)
    of length N.  Used by Deep Ensemble and MC-Dropout.
    """
    a = np.asarray(alphas, dtype=np.float64)
    b = np.asarray(betas, dtype=np.float64)
    s = a + b
    mean_k = a / s                                     # (M, N) member means
    var_k = a * b / (s ** 2 * (s + 1.0))               # (M, N) member vars
    m = mean_k.mean(axis=0)                             # predictive mean
    # law of total variance: E[var] + Var[mean]
    v = var_k.mean(axis=0) + mean_k.var(axis=0)
    return mean_match_beta(m, v)


# --------------------------------------------------------------------------- #
# Dump-row assembly (13-column schema shared with train.run_one)
# --------------------------------------------------------------------------- #
def _rows_for_split(instances: List[Instance], p: Dict[str, np.ndarray],
                    split: str, condition: str, seed: int) -> List[dict]:
    n_inst = len(instances)
    score = np.broadcast_to(np.asarray(p["score"], dtype=float), (n_inst,))
    alpha = np.broadcast_to(np.asarray(p.get("alpha", np.nan), dtype=float), (n_inst,))
    beta = np.broadcast_to(np.asarray(p.get("beta", np.nan), dtype=float), (n_inst,))
    unc = np.broadcast_to(np.asarray(p.get("unc_native", np.nan), dtype=float), (n_inst,))
    out = []
    for i, inst in enumerate(instances):
        out.append({
            "instance_id": inst.instance_id, "image_id": inst.image_id,
            "patient_id": inst.patient_id, "box_id": inst.box_id,
            "split": split, "bbox_mode": "gt", "condition": condition, "seed": seed,
            "n": inst.n, "votes": inst.votes,
            "score": float(score[i]), "alpha": float(alpha[i]),
            "beta": float(beta[i]), "unc_native": float(unc[i]),
        })
    return out


def make_rows(datasets: Dict[str, CachedCropDataset],
              preds: Dict[str, Dict[str, np.ndarray]],
              condition: str, seed: int,
              splits=("val", "test")) -> List[dict]:
    """Build dump rows for the given splits (dataset order).

    ``preds[split]`` has key ``score`` (required), ``alpha``/``beta`` (NaN for
    point methods), and optional ``unc_native`` (crowd PB disagreement score).
    """
    rows: List[dict] = []
    for split in splits:
        rows += _rows_for_split(datasets[split].instances, preds[split],
                                split, condition, seed)
    return rows


def make_rows_insts(insts_by_split: Dict[str, List[Instance]],
                    preds: Dict[str, Dict[str, np.ndarray]],
                    condition: str, seed: int,
                    splits=("val", "test")) -> List[dict]:
    """Same as ``make_rows`` but from raw instance lists (for assemble-kind methods
    that never build a dataset)."""
    rows: List[dict] = []
    for split in splits:
        rows += _rows_for_split(insts_by_split[split], preds[split],
                                split, condition, seed)
    return rows


# --------------------------------------------------------------------------- #
# Generic Atto training loop (mirrors train.train_trial)
# --------------------------------------------------------------------------- #
def train_generic(
    build_model: Callable[[], torch.nn.Module],
    compute_loss: Callable[[torch.nn.Module, dict, str], torch.Tensor],
    predict_fn: Callable[[torch.nn.Module, DataLoader, str], Dict[str, np.ndarray]],
    seed: int,
    datasets: Dict[str, CachedCropDataset],
    cfg: TrainConfig,
    device: str,
    val_loss_fn: Optional[Callable[[torch.nn.Module, DataLoader, str], float]] = None,
    max_steps_per_epoch: Optional[int] = None,
    condition: Optional[str] = None,
) -> Tuple[torch.nn.Module, Dict[str, Dict[str, np.ndarray]], dict]:
    """Train one model with a custom head/loss and return (best_model, preds, meta).

    Recipe is byte-for-byte the headline recipe: Adam(lr, wd), batch, <=max_epochs,
    patience early-stop on the MIN validation loss, grad-clip, seeded h/v flips.
    ``val_loss_fn`` defaults to the mean training loss over the val loader.
    ``preds`` holds val+test per-instance arrays from ``predict_fn``.

    ``condition`` (pass the method's CONDITION constant) makes this ALWAYS persist
    the best checkpoint to ``config.CKPT_DIR/{condition}_seed{seed}.pt`` -- mirrors
    ``train.run_one``. Without a saved checkpoint, re-scoring a method on a new
    test-crop source later (e.g. the GT-train/YOLO-test protocol) requires a full
    retrain instead of a cheap re-inference pass; every baseline method should keep
    its weights around for exactly that reason.
    """
    # Smoke-test overrides: cap steps/epochs via env for a fast end-to-end check.
    if max_steps_per_epoch is None:
        _env = os.environ.get("BASELINE_MAX_STEPS")
        max_steps_per_epoch = int(_env) if _env else None
    _env_ep = os.environ.get("BASELINE_MAX_EPOCHS")
    max_epochs = int(_env_ep) if _env_ep else cfg.max_epochs

    set_seed(seed)
    datasets["train"].flip_generator = torch.Generator().manual_seed(1000 + seed)
    set_seed(seed)                                     # deterministic init

    model = build_model().to(device)
    optim = torch.optim.Adam(model.parameters(), lr=cfg.lr,
                             weight_decay=cfg.weight_decay)
    train_loader = DataLoader(datasets["train"], batch_size=cfg.batch_size,
                              shuffle=True,
                              generator=torch.Generator().manual_seed(seed),
                              num_workers=cfg.num_workers, drop_last=False)
    val_loader = DataLoader(datasets["val"], batch_size=cfg.batch_size,
                            shuffle=False, num_workers=cfg.num_workers)

    def _default_val_loss(m, loader, dev) -> float:
        m.eval()
        tot, k = 0.0, 0
        with torch.no_grad():
            for batch in loader:
                tot += float(compute_loss(m, batch, dev)); k += 1
        return tot / max(k, 1)

    val_fn = val_loss_fn or _default_val_loss
    best_val, best_state, patience, best_epoch = float("inf"), None, 0, -1
    history: List[dict] = []
    for epoch in range(max_epochs):
        model.train()
        model._cur_epoch = epoch          # visible to compute_loss (e.g. EDL KL anneal)
        for step, batch in enumerate(train_loader):
            if max_steps_per_epoch is not None and step >= max_steps_per_epoch:
                break
            loss = compute_loss(model, batch, device)
            optim.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optim.step()
        vloss = val_fn(model, val_loader, device)
        history.append({"epoch": epoch, "val_loss": vloss})
        print(f"    [seed {seed}] epoch {epoch:02d} val_loss={vloss:.4f}", flush=True)
        if vloss < best_val:
            best_val, best_epoch = vloss, epoch
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= cfg.patience:
                break
    if best_state is None:
        best_state = {k: v.detach().cpu().clone()
                      for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    if condition is not None:
        ckpt_path = os.path.join(config.CKPT_DIR, f"{condition}_seed{seed}.pt")
        os.makedirs(config.CKPT_DIR, exist_ok=True)
        torch.save(best_state, ckpt_path)

    preds: Dict[str, Dict[str, np.ndarray]] = {}
    for split in ("val", "test"):
        loader = DataLoader(datasets[split], batch_size=cfg.batch_size,
                            shuffle=False, num_workers=cfg.num_workers)
        preds[split] = predict_fn(model, loader, device)
    meta = {"best_val_loss": best_val, "best_epoch": best_epoch,
            "history": history}
    return model, preds, meta


def order_preds(idx: np.ndarray, **arrays) -> Dict[str, np.ndarray]:
    """Reorder concatenated batch arrays back to dataset order via the ``idx`` key
    (same trick as ``train.predict``)."""
    inv = np.argsort(idx)
    return {k: np.asarray(v)[inv] for k, v in arrays.items()}
