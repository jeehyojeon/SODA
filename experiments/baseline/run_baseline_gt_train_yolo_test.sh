#!/usr/bin/env bash
# GT-train / YOLO-test rerun of the baseline comparison suite.
#
# Corrects the fairness gap found 2026-07-15: the SODA headline was
# repointed to `ablation/outputs_atto/train_gt_test_yolo` (trains on GT crops,
# scores on YOLO-detected + head-aligned crops -- the real deployment
# condition, since a deployed system never has GT boxes), but the 16
# competitor methods were still YOLO-trained/YOLO-tested (matched
# distribution, no domain-shift cost) -- an apples-to-oranges comparison that
# unfairly penalized SODA's calibration metrics. This script retrains every
# "train"-kind competitor under the SAME GT-train/YOLO-test protocol so the
# comparison table is fair again.
#
#   cd experiments && nohup ./baseline/run_baseline_gt_train_yolo_test.sh > /dev/null 2>&1 &
#
# What is / isn't retrained:
#   * SODA (ours)   -> NOT retrained; sourced from
#     ablation/outputs_atto/train_gt_test_yolo/results (already computed).
#   * deep_ensemble    -> assemble-kind; repointed (methods/deep_ensemble.py) to
#     reuse train_gt_test_yolo's 5 seed dumps instead of the stale `baseline` ones.
#   * constant         -> assemble-kind; recomputed instance-wise (crop-source
#     independent for constant's train-mean-only logic, but test *labels* do
#     depend on which 640 YOLO instances are actually detected).
#   * soft_label       -> EXCLUDED for now: it reuses the `label_soft_bce`
#     ablation dump, which itself hasn't been rebuilt under this protocol yet
#     (still YOLO/YOLO). Left stale on purpose rather than silently mixing
#     protocols -- rerun once that ablation variant is redone.
#   * hyper_evidential -> EXCLUDED (optional method, same as the other two rosters).
#   * the other 14 methods -> retrained (5 seeds) with train/val on GT crops,
#     test scored on YOLO crops.
#
# NOTE: deliberately does NOT delegate to run_baseline.sh's `run_parallel.py
# --prebuild` step -- that call rebuilds the *GT* test cache and would SILENTLY
# clobber our GT-train/YOLO-test cache's test_224.pt (CachedCropDataset only
# skips a rebuild when the cached instance-id list matches exactly; YOLO vs GT
# ids never match, so it would overwrite unconditionally). This script's own
# `_prebuild_gt_train_yolo_test_cache.py` step is the ONLY prebuild for the
# shared main-recipe cache; per-method `--prebuild` (masks / assemble reuse)
# still runs as usual since those don't touch config.SPLIT_DIRS.
#
# GPU note: same as run_baseline_yolo.sh -- 5 seeds parallel per method, methods
# sequential; zhang2022 (memory-heavy AID stage) and shahali2024 (four base
# CNNs per seed) run their 5 seeds SEQUENTIALLY.
set -euo pipefail

PY="${PY:-python}"
GPU="${GPU:-0}"
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # binomial-exp/baseline
BINEXP="$(dirname "${BASE_DIR}")"                          # binomial-exp
REPO_ROOT="${SODA_DATA_ROOT:-$(dirname "${BINEXP}")/data}"  # data root (SODA release: $SODA_DATA_ROOT or <repo>/data)

# --- GT-train / YOLO-test overrides ---------------------------------------
# Leave BINEXP_DATASET_DIR UNSET so config.SPLIT_DIRS starts as GT
# (dataset-patient) for train+val; only the test split is swapped to YOLO.
export BASELINE_TEST_SPLIT_DIR="${REPO_ROOT}/dataset-patient-yolo/test/obb"
BACKBONE="${BACKBONE:-convnext_atto}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"
if [ "${BACKBONE}" = "convnext_atto" ]; then
  export BINEXP_CACHE_DIR="${BINEXP}/outputs_gt_train_yolo_test_cache"   # fresh cache
  export BASELINE_OUTPUT_ROOT="${BASE_DIR}/outputs_gt_train_yolo_test"   # separate tree
  export BASELINE_SODA_RESULTS="${BINEXP}/ablation/outputs_atto/train_gt_test_yolo/results"
  # BASELINE_ENSEMBLE_SRC / BASELINE_SOFT_LABEL_SRC left unset -> their own
  # atto defaults (methods/deep_ensemble.py, methods/soft_label.py).
  METHODS="${METHODS:-constant mean_reg temperature deep_ensemble \
evidential mc_dropout crowd_layer confusion_matrix shmc_net vgg16 killic2025 \
varzaneh2026 liu2021 ilhan2020mobilenet zhang2022 shahali2024}"
else
  # Backbone-keyed cache/output tree (img_size=224 unchanged, but a distinct
  # crop cache avoids any risk of cross-backbone id-mismatch surprises).
  export BINEXP_CACHE_DIR="${BINEXP}/outputs_gt_train_yolo_test_cache"
  export BASELINE_OUTPUT_ROOT="${BASE_DIR}/outputs_gt_train_yolo_test_${BACKBONE}"
  export BASELINE_SODA_RESULTS="${BINEXP}/ablation/outputs_convnext_tiny_hp_sweep/stage1/lr2e-05_wd1e-04_img224/results"
  export BASELINE_ENSEMBLE_SRC="${BINEXP}/ablation/outputs_convnext_tiny_hp_sweep/stage1/lr2e-05_wd1e-04_img224"
  export BASELINE_SOFT_LABEL_SRC="${BINEXP}/ablation/outputs_${BACKBONE}_gt_train_yolo_test/label_soft_bce"
  # Same-backbone-control subset only (see baseline/methods/_heads.py) --
  # literature-faithful methods (vgg16/killic2025/varzaneh2026/zhang2022/
  # liu2021/shmc_net/ilhan2020mobilenet) keep their own paper backbone
  # regardless and are NOT re-run here (their results are backbone-of-headline
  # -independent; decided 2026-07-17).
  METHODS="${METHODS:-constant mean_reg temperature soft_label deep_ensemble \
evidential mc_dropout crowd_layer confusion_matrix}"
fi
FRESH="${FRESH:-1}"

[ -d "${REPO_ROOT}/dataset-patient-yolo/test/obb" ] || {
  echo "[gt_train_yolo_test] MISSING ${REPO_ROOT}/dataset-patient-yolo/test/obb" >&2
  exit 1
}

OUT_ROOT="${BASELINE_OUTPUT_ROOT}"
LOG_DIR="${OUT_ROOT}/logs"
mkdir -p "${LOG_DIR}"
STAMP="$(date +%Y%m%d_%H%M%S)"
MAIN_LOG="${LOG_DIR}/baseline_${STAMP}.log"

export CUDA_VISIBLE_DEVICES="${GPU}" PYTHONUNBUFFERED=1
THREADS="${THREADS:-6}"
export OMP_NUM_THREADS="${THREADS}" MKL_NUM_THREADS="${THREADS}"
export OPENBLAS_NUM_THREADS="${THREADS}" NUMEXPR_NUM_THREADS="${THREADS}"

cd "${BINEXP}"

{
  echo "=================================================================="
  echo "[gt_train_yolo_test] start   : $(date)"
  echo "[gt_train_yolo_test] train/val: GT (dataset-patient)"
  echo "[gt_train_yolo_test] test     : ${BASELINE_TEST_SPLIT_DIR}"
  echo "[gt_train_yolo_test] cache    : ${BINEXP_CACHE_DIR}"
  echo "[gt_train_yolo_test] outroot  : ${OUT_ROOT}"
  echo "[gt_train_yolo_test] methods  : ${METHODS}"
  if [ "${SKIP_CACHE_PREBUILD:-0}" -eq 1 ]; then
    echo "[gt_train_yolo_test] >>> SKIP_CACHE_PREBUILD=1, assuming cache already built"
  else
    echo "[gt_train_yolo_test] >>> prebuilding shared cache (single process) ..."
    "${PY}" baseline/_prebuild_gt_train_yolo_test_cache.py
  fi
  echo "=================================================================="

  for m in ${METHODS}; do
    echo "=================================================================="
    if [ "${FRESH}" -eq 1 ]; then
      echo "[gt_train_yolo_test] >>> FRESH: wiping ${OUT_ROOT}/${m} ..."
      rm -rf "${OUT_ROOT}/${m}"
    fi
    echo "[gt_train_yolo_test] >>> ${m}: prebuild (masks / assemble reuse dumps) ..."
    "${PY}" baseline/run_baseline.py --method "${m}" --backbone "${BACKBONE}" --weight-decay "${WEIGHT_DECAY}" --prebuild \
      > "${LOG_DIR}/${m}_prebuild_${STAMP}.log" 2>&1

    if [ "${m}" = "zhang2022" ] || [ "${m}" = "shahali2024" ]; then
      echo "[gt_train_yolo_test] >>> ${m}: running 5 seeds SEQUENTIALLY (memory-heavy) ..."
      fail=0
      for s in 0 1 2 3 4; do
        if "${PY}" baseline/run_baseline.py --method "${m}" --backbone "${BACKBONE}" --weight-decay "${WEIGHT_DECAY}" --seed "${s}" \
            > "${LOG_DIR}/${m}_seed${s}_${STAMP}.log" 2>&1; then
          echo "[gt_train_yolo_test]   ${m} seed ${s} OK";
        else
          echo "[gt_train_yolo_test]   ${m} seed ${s} FAILED (see ${LOG_DIR}/${m}_seed${s}_${STAMP}.log)"; fail=1; fi
      done
      [ "${fail}" -eq 0 ] || { echo "[gt_train_yolo_test] ABORT: ${m} seed failed"; exit 1; }
    else
      echo "[gt_train_yolo_test] >>> ${m}: launching 5 seeds in parallel (backbone=${BACKBONE} wd=${WEIGHT_DECAY}) ..."
      pids=()
      for s in 0 1 2 3 4; do
        "${PY}" baseline/run_baseline.py --method "${m}" --backbone "${BACKBONE}" --weight-decay "${WEIGHT_DECAY}" --seed "${s}" \
          > "${LOG_DIR}/${m}_seed${s}_${STAMP}.log" 2>&1 &
        pids+=($!)
        echo "[gt_train_yolo_test]   ${m} seed ${s} -> pid $!"
      done
      fail=0
      for i in "${!pids[@]}"; do
        if wait "${pids[$i]}"; then echo "[gt_train_yolo_test]   ${m} seed ${i} OK";
        else echo "[gt_train_yolo_test]   ${m} seed ${i} FAILED (see ${LOG_DIR}/${m}_seed${i}_${STAMP}.log)"; fail=1; fi
      done
      [ "${fail}" -eq 0 ] || { echo "[gt_train_yolo_test] ABORT: ${m} seed failed"; exit 1; }
    fi

    echo "[gt_train_yolo_test] >>> ${m}: merge + eval ..."
    "${PY}" baseline/run_baseline.py --method "${m}" --merge
    "${PY}" baseline/run_baseline.py --method "${m}" --eval \
      > "${LOG_DIR}/${m}_eval_${STAMP}.log" 2>&1
    echo "[gt_train_yolo_test]   ${m} done."
  done

  echo "=================================================================="
  echo "[gt_train_yolo_test] >>> building consolidated summary ..."
  "${PY}" baseline/baseline_summary.py
  echo "[gt_train_yolo_test] done    : $(date)"
  echo "=================================================================="
} 2>&1 | tee "${MAIN_LOG}"
