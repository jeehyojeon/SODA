#!/usr/bin/env bash
# Backbone sweep (10 backbones, convnext_atto excluded/reused), GT-train /
# YOLO-test protocol. See run_ablation_backbones_gt_train_yolo_test.py's
# docstring for the full rationale.
#
#   cd experiments && nohup ./ablation/run_ablation_backbones_gt_train_yolo_test.sh > /dev/null 2>&1 &
#
# Env: PY, GPU, VARIANTS (subset of the 10 backbones), FRESH.
set -euo pipefail

PY="${PY:-python}"
GPU="${GPU:-0}"
ABL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # binomial-exp/ablation
BINEXP="$(dirname "${ABL_DIR}")"                          # binomial-exp
OUT="${ABL_DIR}/outputs_backbones_gt_train_yolo_test"
LOG_DIR="${OUT}/logs"
mkdir -p "${LOG_DIR}"
STAMP="$(date +%Y%m%d_%H%M%S)"
MAIN_LOG="${LOG_DIR}/ablation_backbones_gtyolo_${STAMP}.log"

BACKBONES="densenet121 resnet50 efficientnet_b0 convnext_tiny densenet169 mobilenet_v3_small deit_small convnext_femto convnext_pico convnext_nano"
VARIANTS="${VARIANTS:-${BACKBONES}}"
FRESH="${FRESH:-1}"

export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTHONUNBUFFERED=1
THREADS="${THREADS:-6}"
export OMP_NUM_THREADS="${THREADS}" MKL_NUM_THREADS="${THREADS}"
export OPENBLAS_NUM_THREADS="${THREADS}" NUMEXPR_NUM_THREADS="${THREADS}"

cd "${BINEXP}"

{
  echo "=================================================================="
  echo "[bb-gtyolo] start   : $(date)"
  echo "[bb-gtyolo] python  : ${PY}"
  echo "[bb-gtyolo] GPU     : ${GPU}"
  echo "[bb-gtyolo] backbones: ${VARIANTS}"
  echo "=================================================================="

  for v in ${VARIANTS}; do
    echo "=================================================================="
    if [ "${FRESH}" -eq 1 ]; then
      echo "[bb-gtyolo] >>> FRESH: wiping ${OUT}/${v} ..."
      rm -rf "${OUT}/${v}"
    fi
    echo "[bb-gtyolo] >>> ${v}: launching 5 seeds in parallel ..."
    pids=()
    for s in 0 1 2 3 4; do
      "${PY}" ablation/run_ablation_backbones_gt_train_yolo_test.py --variant "${v}" --seed "${s}" \
        > "${LOG_DIR}/${v}_seed${s}_${STAMP}.log" 2>&1 &
      pids+=($!)
      echo "[bb-gtyolo]   ${v} seed ${s} -> pid $!"
    done
    fail=0
    for i in "${!pids[@]}"; do
      if wait "${pids[$i]}"; then echo "[bb-gtyolo]   ${v} seed ${i} OK";
      else echo "[bb-gtyolo]   ${v} seed ${i} FAILED"; fail=1; fi
    done
    [ "${fail}" -eq 0 ] || { echo "[bb-gtyolo] ABORT: ${v} seed failed"; exit 1; }
    echo "[bb-gtyolo] >>> ${v}: merge + eval ..."
    "${PY}" ablation/run_ablation_backbones_gt_train_yolo_test.py --variant "${v}" --merge
    "${PY}" ablation/run_ablation_backbones_gt_train_yolo_test.py --variant "${v}" --eval
  done

  echo "=================================================================="
  echo "[bb-gtyolo] done    : $(date)"
  echo "=================================================================="
} 2>&1 | tee "${MAIN_LOG}"
