#!/usr/bin/env bash
# Leave-one-patient-out (LOPO) sweep, GT-train / YOLO-test protocol (see
# run_lopo_gt_train_yolo_test.py docstring for the pipeline rationale). For
# EACH of the 16 folds in lopo_folds.json, launch all 5 seeds (0-4) in
# parallel on one GPU. Folds themselves are ALSO run in parallel, batched by
# FOLD_CONCURRENCY (default 4) to keep the single GPU busy without blowing up
# CPU/disk contention from concurrent crop-cache builds.
#
#   cd experiments && nohup ./lopo/run_lopo_gt_train_yolo_test.sh > /dev/null 2>&1 &
#   cd experiments && BACKBONE=convnext_tiny FOLD_CONCURRENCY=4 nohup ./lopo/run_lopo_gt_train_yolo_test.sh > /dev/null 2>&1 &
#
# Env: PY (torch+cuda interpreter), GPU (device index), DESIGNS (fold subset
# override), BACKBONE (default convnext_atto -- output tree unchanged from
# before when left at default), FOLD_CONCURRENCY (folds run concurrently).
set -euo pipefail

PY="${PY:-python}"
GPU="${GPU:-0}"
LP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # lopo
BINEXP="$(dirname "${LP_DIR}")"                           # binomial-exp
BACKBONE="${BACKBONE:-convnext_atto}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"
if [ "${BACKBONE}" = "convnext_atto" ]; then
  OUT_ROOT="${LP_DIR}/outputs_gt_train_yolo_test"
else
  OUT_ROOT="${LP_DIR}/outputs_${BACKBONE}_gt_train_yolo_test"
fi
export LOPO_OUT_ROOT="${OUT_ROOT}"
export LOPO_BACKBONE_LABEL="${BACKBONE}"
LOG_DIR="${OUT_ROOT}/logs"
mkdir -p "${LOG_DIR}"
STAMP="$(date +%Y%m%d_%H%M%S)"
MAIN_LOG="${LOG_DIR}/lopo_gt_train_yolo_test_${STAMP}.log"

if [ ! -f "${LP_DIR}/lopo_folds.json" ]; then
  echo "[lopo-gtyolo] lopo_folds.json missing -- run generate_lopo_folds.py first" >&2
  exit 1
fi

ALL_DESIGNS="$("${PY}" -c "import json; print(' '.join(d['name'] for d in json.load(open('${LP_DIR}/lopo_folds.json'))['designs']))")"
DESIGNS="${DESIGNS:-${ALL_DESIGNS}}"
FRESH="${FRESH:-1}"
# Default 1 (folds sequential, same as pre-parallelization behavior) -- see
# AXIS_CONCURRENCY's comment in the ablation .sh: measured GPU util already
# hits ~94% with 2 concurrent convnext_tiny training processes, so stacking
# more folds concurrently mostly just risks VRAM exhaustion for little
# speedup. Track-level parallelism (this script + ablation running together)
# is the main GPU-usage lever.
FOLD_CONCURRENCY="${FOLD_CONCURRENCY:-1}"

export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTHONUNBUFFERED=1
THREADS="${THREADS:-6}"
export OMP_NUM_THREADS="${THREADS}" MKL_NUM_THREADS="${THREADS}"
export OPENBLAS_NUM_THREADS="${THREADS}" NUMEXPR_NUM_THREADS="${THREADS}"

cd "${BINEXP}"

run_fold() {
  local d="$1"
  local flog="${LOG_DIR}/fold_${d}_${STAMP}.log"
  {
    if [ "${FRESH}" -eq 1 ]; then
      echo "[lopo-gtyolo] >>> FRESH: wiping ${OUT_ROOT}/${d} ..."
      rm -rf "${OUT_ROOT}/${d}"
    fi
    echo "[lopo-gtyolo] >>> FOLD ${d}: launching 5 seeds in parallel (backbone=${BACKBONE} wd=${WEIGHT_DECAY}) ..."
    pids=()
    for s in 0 1 2 3 4; do
      "${PY}" lopo/run_lopo_gt_train_yolo_test.py --fold "${d}" --seed "${s}" --backbone "${BACKBONE}" --weight-decay "${WEIGHT_DECAY}" \
        > "${LOG_DIR}/${d}_seed${s}_${STAMP}.log" 2>&1 &
      pids+=($!)
      echo "[lopo-gtyolo]   ${d} seed ${s} -> pid $!"
    done
    fail=0
    for i in "${!pids[@]}"; do
      if wait "${pids[$i]}"; then echo "[lopo-gtyolo]   ${d} seed ${i} OK";
      else echo "[lopo-gtyolo]   ${d} seed ${i} FAILED"; fail=1; fi
    done
    if [ "${fail}" -ne 0 ]; then echo "[lopo-gtyolo] FOLD ${d} ABORTED (seed failure)"; exit 1; fi
    echo "[lopo-gtyolo] >>> ${d}: merge + eval ..."
    "${PY}" lopo/run_lopo_gt_train_yolo_test.py --fold "${d}" --merge --backbone "${BACKBONE}"
    "${PY}" lopo/run_lopo_gt_train_yolo_test.py --fold "${d}" --eval --backbone "${BACKBONE}"
    echo "[lopo-gtyolo] >>> FOLD ${d} DONE"
  } > "${flog}" 2>&1
}

{
  echo "=================================================================="
  echo "[lopo-gtyolo] start           : $(date)"
  echo "[lopo-gtyolo] python          : ${PY}"
  echo "[lopo-gtyolo] GPU             : ${GPU}"
  echo "[lopo-gtyolo] backbone        : ${BACKBONE}"
  echo "[lopo-gtyolo] outroot         : ${OUT_ROOT}"
  echo "[lopo-gtyolo] folds           : ${DESIGNS}"
  echo "[lopo-gtyolo] fold-concurrency: ${FOLD_CONCURRENCY}"
  echo "=================================================================="

  echo "[lopo-gtyolo] >>> prebuilding shared GT + YOLO pooled caches (backbone-independent, img_size=224) ..."
  "${PY}" lopo/run_lopo_gt_train_yolo_test.py --prebuild-pool

  fold_pids=()
  fold_names=()
  n_running=0
  for d in ${DESIGNS}; do
    run_fold "${d}" &
    fold_pids+=($!)
    fold_names+=("${d}")
    n_running=$((n_running + 1))
    echo "[lopo-gtyolo] launched fold ${d} -> pid $! (running batch: ${n_running}/${FOLD_CONCURRENCY})"
    if [ "${n_running}" -ge "${FOLD_CONCURRENCY}" ]; then
      for i in "${!fold_pids[@]}"; do
        if ! wait "${fold_pids[$i]}"; then
          echo "[lopo-gtyolo] ABORT: fold ${fold_names[$i]} failed (see ${LOG_DIR}/fold_${fold_names[$i]}_${STAMP}.log)"
          exit 1
        fi
      done
      echo "[lopo-gtyolo] batch complete (${n_running} folds)."
      fold_pids=()
      fold_names=()
      n_running=0
    fi
  done
  if [ "${n_running}" -gt 0 ]; then
    for i in "${!fold_pids[@]}"; do
      if ! wait "${fold_pids[$i]}"; then
        echo "[lopo-gtyolo] ABORT: fold ${fold_names[$i]} failed (see ${LOG_DIR}/fold_${fold_names[$i]}_${STAMP}.log)"
        exit 1
      fi
    done
    echo "[lopo-gtyolo] final batch complete (${n_running} folds)."
  fi

  echo "=================================================================="
  echo "[lopo-gtyolo] >>> building summary ..."
  LOPO_OUT_ROOT="${OUT_ROOT}" LOPO_BACKBONE_LABEL="${BACKBONE}" "${PY}" lopo/summarize_lopo.py
  echo "[lopo-gtyolo] done    : $(date)"
  echo "=================================================================="
} 2>&1 | tee "${MAIN_LOG}"
