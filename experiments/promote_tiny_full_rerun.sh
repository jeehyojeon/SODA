#!/usr/bin/env bash
# Re-run ablation / LOPO / baseline / outer-benchmark for the promoted
# ConvNeXt-Tiny headline (lr=2e-5, weight_decay=1e-4, img_size=224; promoted 2026-07-17).
# Chains 4 stages in order (ablation/LOPO must precede baseline so
# soft_label/deep_ensemble can source the freshly-rebuilt tiny dumps):
#   0) outer-benchmark  -- zero-shot eval only, no training, fast sanity check
#   1) ablation          -- 5-axis component ablation, 5 seeds each
#   2) LOPO               -- 16-fold leave-one-patient-out, 5 seeds each
#   3) baseline           -- AttoBase-family competitor methods only
#      (mean_reg/temperature/evidential/mc_dropout/crowd_layer/confusion_matrix
#      + assemble-kind constant/soft_label/deep_ensemble). Literature-faithful
#      methods (vgg16/killic2025/varzaneh2026/zhang2022/liu2021/shmc_net/
#      ilhan2020mobilenet) keep their own paper backbone -- NOT re-run.
#
#   cd experiments && nohup ./promote_tiny_full_rerun.sh > /dev/null 2>&1 &
set -euo pipefail

PY="${PY:-python}"
GPU="${GPU:-0}"
BINEXP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

TINY_DIR="${BINEXP}/ablation/outputs_convnext_tiny_hp_sweep/stage1/lr2e-05_wd1e-04_img224"
TINY_CKPT="${TINY_DIR}/checkpoints"
TINY_TAU="${TINY_DIR}/results/headline_per_seed.csv"
TINY_HEADLINE_AGG="${TINY_DIR}/results/headline_agg.csv"
OUTER_RESULTS="${BINEXP}/outer-benchmark/results_convnext_tiny"

LOG_DIR="${BINEXP}/promote_tiny_logs"
mkdir -p "${LOG_DIR}"
STAMP="$(date +%Y%m%d_%H%M%S)"
MAIN_LOG="${LOG_DIR}/promote_tiny_${STAMP}.log"

cd "${BINEXP}"

{
  echo "=================================================================="
  echo "[promote-tiny] start : $(date)"
  echo "[promote-tiny] recipe: convnext_tiny lr=2e-5 weight_decay=1e-4 img_size=224"
  echo "=================================================================="

  echo "[promote-tiny] >>> STAGE 0/4: outer-benchmark (zero-shot, no training) ..."
  mkdir -p "${OUTER_RESULTS}"
  GPU="${GPU}" PY="${PY}" CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" outer-benchmark/evaluate_outer.py \
    --backbone convnext_tiny --ckpt-dir "${TINY_CKPT}" --tau-csv "${TINY_TAU}" \
    --results-dir "${OUTER_RESULTS}"
  CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" outer-benchmark/generate_summary.py \
    --results-dir "${OUTER_RESULTS}" --in-domain-headline "${TINY_HEADLINE_AGG}" \
    --model-label "ConvNeXt-Tiny, no CBAM, Beta head, lr=2e-5/wd=1e-4/img=224 (promoted 2026-07-17)"
  echo "[promote-tiny] STAGE 0/4 done."

  echo "=================================================================="
  echo "[promote-tiny] >>> STAGE 1/4: ablation (5 axes x 5 seeds) ..."
  BACKBONE=convnext_tiny WEIGHT_DECAY=1e-4 GPU="${GPU}" PY="${PY}" \
    ./ablation/run_ablation_atto_gt_train_yolo_test.sh
  echo "[promote-tiny] STAGE 1/4 done."

  echo "=================================================================="
  echo "[promote-tiny] >>> STAGE 2/4: LOPO (16 folds x 5 seeds) ..."
  BACKBONE=convnext_tiny WEIGHT_DECAY=1e-4 GPU="${GPU}" PY="${PY}" \
    ./lopo/run_lopo_gt_train_yolo_test.sh
  echo "[promote-tiny] STAGE 2/4 done."

  echo "=================================================================="
  echo "[promote-tiny] >>> STAGE 3/4: baseline (AttoBase-family competitors only) ..."
  BACKBONE=convnext_tiny WEIGHT_DECAY=1e-4 GPU="${GPU}" PY="${PY}" \
    ./baseline/run_baseline_gt_train_yolo_test.sh
  echo "[promote-tiny] STAGE 3/4 done."

  echo "=================================================================="
  echo "[promote-tiny] ALL STAGES DONE : $(date)"
  echo "=================================================================="
} 2>&1 | tee "${MAIN_LOG}"
