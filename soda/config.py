"""Central configuration for the SODA 3-head uncertainty experiment.

Everything here is HELD IDENTICAL across the three conditions ('orig', 'soft',
'beta').  The ONLY things that differ between conditions are (a) the final layer
(1 logit vs 2 outputs) and (b) the loss.  Those differences live in ``models.py``
and ``losses.py`` respectively, *not* here.

All paths are anchored relative to this file so the pipeline is location
independent.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Tuple

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
# SODA release: in the original research tree REPO_ROOT was the repository root,
# and every script located the data folders (dataset-patient, dataset-patient-yolo,
# ...) directly under it.  In the release the data live under DATA_ROOT
# (env SODA_DATA_ROOT, default <repo>/data); REPO_ROOT keeps its name and its role
# ("the folder that holds dataset-patient/") so the experiment scripts that use
# config.REPO_ROOT resolve unchanged.  CODE_ROOT is the repository root.
CODE_ROOT = os.path.abspath(os.path.join(THIS_DIR, os.pardir))
DATA_ROOT = os.path.abspath(
    os.environ.get("SODA_DATA_ROOT", os.path.join(CODE_ROOT, "data")))
REPO_ROOT = DATA_ROOT
CHECKPOINT_ROOT = os.path.abspath(
    os.environ.get("SODA_CHECKPOINT_ROOT", os.path.join(CODE_ROOT, "checkpoints")))

# Cached ground-truth (OBB) crops, one directory per split.  These are the
# SHARED, NON-retrained, already-cropped GT instances every condition/seed
# trains on (decision: use existing obb crops as-is, no extra alignment).
#
# MAIN DATASET = "dataset-patient": the PATIENT-WISE split (train/val/test share
# NO patient), which removes the patient leakage present in the older random
# "dataset" split.  This is now the default for model selection / reporting.
# To reproduce the legacy leakage-prone numbers, set DATASET_DIR back to
# os.path.join(REPO_ROOT, "dataset"); its outputs are archived under
# archive/outputs_dataset_legacy/.
# The dataset root can be overridden per-run via ``BINEXP_DATASET_DIR`` (e.g. the
# YOLO-crop mirror ``dataset-patient-yolo``) WITHOUT editing this file, so the GT
# default below stays the reproducible reference.
DATASET_DIR = os.environ.get(
    "BINEXP_DATASET_DIR", os.path.join(REPO_ROOT, "dataset-patient"))
SPLIT_DIRS: Dict[str, str] = {
    "train": os.path.join(DATASET_DIR, "train", "obb"),
    "val": os.path.join(DATASET_DIR, "val", "obb"),
    "test": os.path.join(DATASET_DIR, "test", "obb"),
}

# Output locations (created on demand by the scripts).
# SODA release: was <binomial-exp>/outputs; experiments/ mirrors binomial-exp/.
OUTPUT_DIR = os.path.join(CODE_ROOT, "experiments", "outputs")
DUMP_CSV = os.path.join(OUTPUT_DIR, "dump.csv")
RUNS_META_DIR = os.path.join(OUTPUT_DIR, "runs_meta")
CKPT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
# Crop cache is keyed only by ``{split}_{img_size}.pt``, so a YOLO run MUST use a
# separate cache dir (via ``BINEXP_CACHE_DIR``) or it would silently reload the GT
# crops cached here.
CACHE_DIR = os.environ.get(
    "BINEXP_CACHE_DIR", os.path.join(OUTPUT_DIR, "crop_cache"))
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")

# --------------------------------------------------------------------------- #
# Conditions and seeds
# --------------------------------------------------------------------------- #
# Only the Beta-Binomial ('beta') condition is trained/evaluated now; the
# 'orig'/'soft' baselines are deactivated (loss/head code kept but not run).
CONDITIONS: Tuple[str, ...] = ("beta",)
SEEDS: Tuple[int, ...] = (0, 1, 2, 3, 4)

# Number of embryologist votes per instance.
K_VOTES = 5

# Majority binary label: y = (n >= MAJORITY_THRESHOLD).
MAJORITY_THRESHOLD = 3


@dataclass
class TrainConfig:
    """Optimiser / schedule held identical across all conditions."""

    # Condition = which head + loss to train.  "beta" (Beta head + Beta-Binomial
    # NLL) is the headline model; "soft"/"bce" (sigmoid head + soft/binary BCE)
    # are the label-formulation ablation variants.  The main pipeline never
    # changes this; only ablation variants override it.
    condition: str = "beta"

    # Backbone / input
    backbone: str = "densenet121"
    pretrained: bool = True
    img_size: int = 224

    # Architecture / recipe ablation knobs (defaults = the best-model recipe, so
    # the main pipeline is unchanged).  ``use_cbam`` toggles the CBAM attention
    # block in the head; ``augment`` toggles the seeded h/v-flip on the train
    # split.  Both are held True for the headline model.
    use_cbam: bool = True
    augment: bool = True

    # Optimiser
    lr: float = 2e-5
    weight_decay: float = 0.0
    batch_size: int = 32
    max_epochs: int = 30
    patience: int = 10          # early-stop patience on val Adjusted Recall
    grad_clip: float = 5.0      # max-norm gradient clipping

    # DataLoader.  The cached-crop dataset lives fully in RAM (preprocessed
    # tensors), so worker processes add no speed but DO push large tensors
    # through /dev/shm -> "bus error / insufficient shared memory".  Keep 0.
    num_workers: int = 0

    # Checkpoint selection / early-stop metric: validation Beta-Binomial NLL
    # (lower is better).  Count-based: scores the predicted vote distribution
    # against the observed count n, with NO majority-label thresholding --
    # removing the previous AdjRecall selection contamination.
    selection_metric: str = "val_beta_binomial_nll"

    # --- Published 'orig' loss hyper-parameters (kept as-is, the reference) ---
    orig_gamma: float = 6.0
    orig_alpha_normal: float = 0.98
    # U-shaped per-instance soft weight, indexed by n (0..5).
    orig_u_weights: Tuple[float, ...] = (3.5, 1.0, 0.3, 0.3, 0.4, 0.5)

    # NOTE: class weighting (w_cls) has been removed.  The Beta-Binomial NLL is
    # trained unweighted (w = 1); imbalance is no longer handled via a tunable
    # class weight or a weighted sampler.

    def to_dict(self) -> Dict:
        return asdict(self)


DEFAULT = TrainConfig()


def ensure_dirs() -> None:
    """Create all output directories (idempotent)."""
    for d in (OUTPUT_DIR, RUNS_META_DIR, CKPT_DIR, CACHE_DIR, RESULTS_DIR,
              FIGURES_DIR):
        os.makedirs(d, exist_ok=True)
