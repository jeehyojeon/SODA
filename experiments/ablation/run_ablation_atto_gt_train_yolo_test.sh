#!/usr/bin/env bash
# Component-ablation sweep (5 recipe axes only), GT-train / YOLO-test protocol.
# See run_ablation_atto_gt_train_yolo_test.py's docstring for the full rationale.
#
#   cd experiments && nohup ./ablation/run_ablation_atto_gt_train_yolo_test.sh > /dev/null 2>&1 &
#   cd experiments && BACKBONE=convnext_tiny AXIS_CONCURRENCY=5 nohup ./ablation/run_ablation_atto_gt_train_yolo_test.sh > /dev/null 2>&1 &
#
# Env: PY, GPU, VARIANTS (subset of the 5 axes), FRESH, BACKBONE (default
# convnext_atto -- output path unchanged from before when left at default),
# AXIS_CONCURRENCY (axes run concurrently, each internally 5-seed parallel).
set -euo pipefail

PY="${PY:-python}"
GPU="${GPU:-0}"
ABL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # binomial-exp/ablation
BINEXP="$(dirname "${ABL_DIR}")"                          # binomial-exp
BACKBONE="${BACKBONE:-convnext_atto}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"
if [ "${BACKBONE}" = "convnext_atto" ]; then
  OUT="${ABL_DIR}/outputs_atto_gt_train_yolo_test"
else
  OUT="${ABL_DIR}/outputs_${BACKBONE}_gt_train_yolo_test"
fi
LOG_DIR="${OUT}/logs"
mkdir -p "${LOG_DIR}"
STAMP="$(date +%Y%m%d_%H%M%S)"
MAIN_LOG="${LOG_DIR}/ablation_gtyolo_${STAMP}.log"

AXES="no_augment label_binary_bce label_soft_bce no_pretrain split_instance"
VARIANTS="${VARIANTS:-${AXES}}"
FRESH="${FRESH:-1}"
# Default 1 (axes sequential, same as pre-parallelization behavior): measured
# GPU util already hits ~94% with just 2 concurrent convnext_tiny training
# processes (heavier than atto/femto), so stacking more axes concurrently
# risks VRAM exhaustion (5 seeds/axis * ~5GB = ~24GB/axis; 5 axes at once
# would be ~120GB > the 98GB card) for little compute speedup. Track-level
# parallelism (this script + lopo running together) is the main GPU-usage
# lever; bump this only if profiling on your workload shows headroom.
AXIS_CONCURRENCY="${AXIS_CONCURRENCY:-1}"

export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTHONUNBUFFERED=1
THREADS="${THREADS:-6}"
export OMP_NUM_THREADS="${THREADS}" MKL_NUM_THREADS="${THREADS}"
export OPENBLAS_NUM_THREADS="${THREADS}" NUMEXPR_NUM_THREADS="${THREADS}"

cd "${BINEXP}"

run_axis() {
  local v="$1"
  local vlog="${LOG_DIR}/axis_${v}_${STAMP}.log"
  {
    if [ "${FRESH}" -eq 1 ]; then
      echo "[ablation-gtyolo] >>> FRESH: wiping ${OUT}/${v} ..."
      rm -rf "${OUT}/${v}"
    fi
    if [ "${v}" = "split_instance" ]; then
      echo "[ablation-gtyolo] >>> ${v}: prebuilding GT+YOLO instance pools (avoid parallel race) ..."
      "${PY}" ablation/run_ablation_atto_gt_train_yolo_test.py --variant "${v}" --backbone "${BACKBONE}" --weight-decay "${WEIGHT_DECAY}" --prebuild
    fi
    echo "[ablation-gtyolo] >>> ${v}: launching 5 seeds in parallel (backbone=${BACKBONE} wd=${WEIGHT_DECAY}) ..."
    pids=()
    for s in 0 1 2 3 4; do
      "${PY}" ablation/run_ablation_atto_gt_train_yolo_test.py --variant "${v}" --seed "${s}" --backbone "${BACKBONE}" --weight-decay "${WEIGHT_DECAY}" \
        > "${LOG_DIR}/${v}_seed${s}_${STAMP}.log" 2>&1 &
      pids+=($!)
      echo "[ablation-gtyolo]   ${v} seed ${s} -> pid $!"
    done
    fail=0
    for i in "${!pids[@]}"; do
      if wait "${pids[$i]}"; then echo "[ablation-gtyolo]   ${v} seed ${i} OK";
      else echo "[ablation-gtyolo]   ${v} seed ${i} FAILED"; fail=1; fi
    done
    if [ "${fail}" -ne 0 ]; then echo "[ablation-gtyolo] AXIS ${v} ABORTED (seed failure)"; exit 1; fi
    echo "[ablation-gtyolo] >>> ${v}: merge + eval ..."
    "${PY}" ablation/run_ablation_atto_gt_train_yolo_test.py --variant "${v}" --merge --backbone "${BACKBONE}"
    "${PY}" ablation/run_ablation_atto_gt_train_yolo_test.py --variant "${v}" --eval --backbone "${BACKBONE}"
    echo "[ablation-gtyolo] >>> AXIS ${v} DONE"
  } > "${vlog}" 2>&1
}

{
  echo "=================================================================="
  echo "[ablation-gtyolo] start          : $(date)"
  echo "[ablation-gtyolo] python         : ${PY}"
  echo "[ablation-gtyolo] GPU            : ${GPU}"
  echo "[ablation-gtyolo] backbone       : ${BACKBONE}"
  echo "[ablation-gtyolo] outroot        : ${OUT}"
  echo "[ablation-gtyolo] axes           : ${VARIANTS}"
  echo "[ablation-gtyolo] axis-concurrency: ${AXIS_CONCURRENCY}"
  echo "=================================================================="

  axis_pids=()
  axis_names=()
  n_running=0
  for v in ${VARIANTS}; do
    run_axis "${v}" &
    axis_pids+=($!)
    axis_names+=("${v}")
    n_running=$((n_running + 1))
    echo "[ablation-gtyolo] launched axis ${v} -> pid $! (running batch: ${n_running}/${AXIS_CONCURRENCY})"
    if [ "${n_running}" -ge "${AXIS_CONCURRENCY}" ]; then
      for i in "${!axis_pids[@]}"; do
        if ! wait "${axis_pids[$i]}"; then
          echo "[ablation-gtyolo] ABORT: axis ${axis_names[$i]} failed (see ${LOG_DIR}/axis_${axis_names[$i]}_${STAMP}.log)"
          exit 1
        fi
      done
      echo "[ablation-gtyolo] batch complete (${n_running} axes)."
      axis_pids=()
      axis_names=()
      n_running=0
    fi
  done
  if [ "${n_running}" -gt 0 ]; then
    for i in "${!axis_pids[@]}"; do
      if ! wait "${axis_pids[$i]}"; then
        echo "[ablation-gtyolo] ABORT: axis ${axis_names[$i]} failed (see ${LOG_DIR}/axis_${axis_names[$i]}_${STAMP}.log)"
        exit 1
      fi
    done
    echo "[ablation-gtyolo] final batch complete (${n_running} axes)."
  fi

  echo "=================================================================="
  echo "[ablation-gtyolo] >>> building summary ..."
  "${PY}" ablation/ablation_summary_atto_gt_train_yolo_test.py --backbone "${BACKBONE}"
  echo "[ablation-gtyolo] done    : $(date)"
  echo "=================================================================="
} 2>&1 | tee "${MAIN_LOG}"
