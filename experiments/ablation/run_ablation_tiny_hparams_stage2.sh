#!/usr/bin/env bash
# ConvNeXt-Tiny HP sweep, Stage 2: img_size sweep at a fixed (lr, weight_decay).
# Requires Stage 1 to be finished and summarized first (needs
# outputs_convnext_tiny_hp_sweep/stage1/winner.json).
#
#   cd experiments && nohup ./ablation/run_ablation_tiny_hparams_stage2.sh > /dev/null 2>&1 &
#
#   # override (lr, wd) instead of the Stage-1 val-NLL winner (both required together):
#   TINY_HP_LR=2e-5 TINY_HP_WD=1e-4 nohup ./ablation/run_ablation_tiny_hparams_stage2.sh > /dev/null 2>&1 &
#
# Env: PY, GPU, VARIANTS (subset of img160/img192/img256/img288), FRESH, TINY_HP_LR/TINY_HP_WD.
set -euo pipefail

PY="${PY:-python}"
GPU="${GPU:-0}"
ABL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # binomial-exp/ablation
BINEXP="$(dirname "${ABL_DIR}")"                          # binomial-exp

export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTHONUNBUFFERED=1
THREADS="${THREADS:-6}"
export OMP_NUM_THREADS="${THREADS}" MKL_NUM_THREADS="${THREADS}"
export OPENBLAS_NUM_THREADS="${THREADS}" NUMEXPR_NUM_THREADS="${THREADS}"
# TINY_HP_LR/TINY_HP_WD (if the caller set them) are already exported/inherited
# by the python calls below -- STAGE_ROOT there resolves per-(lr,wd) tag.

cd "${BINEXP}"

OUT="$("${PY}" -c 'import ablation.run_ablation_tiny_hparams_stage2 as m; print(m.STAGE_ROOT)')"
LOG_DIR="${OUT}/logs"
mkdir -p "${LOG_DIR}"
STAMP="$(date +%Y%m%d_%H%M%S)"
MAIN_LOG="${LOG_DIR}/tiny_hp_stage2_${STAMP}.log"

ALL_VARIANTS="$("${PY}" -c 'import ablation.run_ablation_tiny_hparams_stage2 as m; print(" ".join(m.VARIANTS))')"
VARIANTS="${VARIANTS:-${ALL_VARIANTS}}"
FRESH="${FRESH:-1}"

{
  echo "=================================================================="
  echo "[tiny-hp-s2] start   : $(date)"
  echo "[tiny-hp-s2] python  : ${PY}"
  echo "[tiny-hp-s2] GPU     : ${GPU}"
  echo "[tiny-hp-s2] variants: ${VARIANTS}"
  echo "=================================================================="

  for v in ${VARIANTS}; do
    echo "=================================================================="
    if [ "${FRESH}" -eq 1 ]; then
      echo "[tiny-hp-s2] >>> FRESH: wiping ${OUT}/${v} ..."
      rm -rf "${OUT}/${v}"
    fi
    echo "[tiny-hp-s2] >>> ${v}: prebuilding crop cache (single process, avoids race) ..."
    "${PY}" ablation/run_ablation_tiny_hparams_stage2.py --variant "${v}" --prebuild
    echo "[tiny-hp-s2] >>> ${v}: launching 5 seeds in parallel ..."
    pids=()
    for s in 0 1 2 3 4; do
      "${PY}" ablation/run_ablation_tiny_hparams_stage2.py --variant "${v}" --seed "${s}" \
        > "${LOG_DIR}/${v}_seed${s}_${STAMP}.log" 2>&1 &
      pids+=($!)
      echo "[tiny-hp-s2]   ${v} seed ${s} -> pid $!"
    done
    fail=0
    for i in "${!pids[@]}"; do
      if wait "${pids[$i]}"; then echo "[tiny-hp-s2]   ${v} seed ${i} OK";
      else echo "[tiny-hp-s2]   ${v} seed ${i} FAILED"; fail=1; fi
    done
    [ "${fail}" -eq 0 ] || { echo "[tiny-hp-s2] ABORT: ${v} seed failed"; exit 1; }
    echo "[tiny-hp-s2] >>> ${v}: merge + eval ..."
    "${PY}" ablation/run_ablation_tiny_hparams_stage2.py --variant "${v}" --merge
    "${PY}" ablation/run_ablation_tiny_hparams_stage2.py --variant "${v}" --eval
  done

  echo "[tiny-hp-s2] >>> summarizing (folds in this (lr,wd) pair's Stage-1 grid cell as the img224 row) ..."
  "${PY}" ablation/summarize_tiny_hparams_stage2.py

  echo "=================================================================="
  echo "[tiny-hp-s2] done    : $(date)"
  echo "=================================================================="
} 2>&1 | tee "${MAIN_LOG}"
