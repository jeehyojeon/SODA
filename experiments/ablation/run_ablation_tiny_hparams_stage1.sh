#!/usr/bin/env bash
# ConvNeXt-Tiny HP sweep, Stage 1: learning_rate x weight_decay grid @ img_size=224.
# See run_ablation_tiny_hparams_stage1.py's docstring for the full rationale.
#
#   cd experiments && nohup ./ablation/run_ablation_tiny_hparams_stage1.sh > /dev/null 2>&1 &
#
# Env: PY, GPU, VARIANTS (subset of the 16 lr/wd combos), FRESH.
set -euo pipefail

PY="${PY:-python}"
GPU="${GPU:-0}"
ABL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # binomial-exp/ablation
BINEXP="$(dirname "${ABL_DIR}")"                          # binomial-exp
OUT="${ABL_DIR}/outputs_convnext_tiny_hp_sweep/stage1"
LOG_DIR="${OUT}/logs"
mkdir -p "${LOG_DIR}"
STAMP="$(date +%Y%m%d_%H%M%S)"
MAIN_LOG="${LOG_DIR}/tiny_hp_stage1_${STAMP}.log"

export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTHONUNBUFFERED=1
THREADS="${THREADS:-6}"
export OMP_NUM_THREADS="${THREADS}" MKL_NUM_THREADS="${THREADS}"
export OPENBLAS_NUM_THREADS="${THREADS}" NUMEXPR_NUM_THREADS="${THREADS}"

cd "${BINEXP}"

# Discover the 16 variant names straight from the Python VARIANTS dict so this
# script never drifts out of sync with the grid definition.
ALL_VARIANTS="$("${PY}" -c 'import ablation.run_ablation_tiny_hparams_stage1 as m; print(" ".join(m.VARIANTS))')"
VARIANTS="${VARIANTS:-${ALL_VARIANTS}}"
FRESH="${FRESH:-1}"

{
  echo "=================================================================="
  echo "[tiny-hp-s1] start   : $(date)"
  echo "[tiny-hp-s1] python  : ${PY}"
  echo "[tiny-hp-s1] GPU     : ${GPU}"
  echo "[tiny-hp-s1] variants: ${VARIANTS}"
  echo "=================================================================="

  echo "[tiny-hp-s1] >>> prebuilding shared img224 crop cache once ..."
  "${PY}" ablation/run_ablation_tiny_hparams_stage1.py --prebuild

  for v in ${VARIANTS}; do
    echo "=================================================================="
    if [ "${FRESH}" -eq 1 ]; then
      echo "[tiny-hp-s1] >>> FRESH: wiping ${OUT}/${v} ..."
      rm -rf "${OUT}/${v}"
    fi
    echo "[tiny-hp-s1] >>> ${v}: launching 5 seeds in parallel ..."
    pids=()
    for s in 0 1 2 3 4; do
      "${PY}" ablation/run_ablation_tiny_hparams_stage1.py --variant "${v}" --seed "${s}" \
        > "${LOG_DIR}/${v}_seed${s}_${STAMP}.log" 2>&1 &
      pids+=($!)
      echo "[tiny-hp-s1]   ${v} seed ${s} -> pid $!"
    done
    fail=0
    for i in "${!pids[@]}"; do
      if wait "${pids[$i]}"; then echo "[tiny-hp-s1]   ${v} seed ${i} OK";
      else echo "[tiny-hp-s1]   ${v} seed ${i} FAILED"; fail=1; fi
    done
    [ "${fail}" -eq 0 ] || { echo "[tiny-hp-s1] ABORT: ${v} seed failed"; exit 1; }
    echo "[tiny-hp-s1] >>> ${v}: merge + eval ..."
    "${PY}" ablation/run_ablation_tiny_hparams_stage1.py --variant "${v}" --merge
    "${PY}" ablation/run_ablation_tiny_hparams_stage1.py --variant "${v}" --eval
  done

  echo "[tiny-hp-s1] >>> summarizing (ranks by val Beta-Binomial NLL) ..."
  "${PY}" ablation/summarize_tiny_hparams_stage1.py

  echo "=================================================================="
  echo "[tiny-hp-s1] done    : $(date)"
  echo "=================================================================="
} 2>&1 | tee "${MAIN_LOG}"
