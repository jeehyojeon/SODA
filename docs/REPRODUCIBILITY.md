# Reproducing the paper

This page maps every result of the paper to the code that produces it, states the
exact definitions behind the reported metrics, and records what was re-checked
for this release. Paths are relative to the repository root.

- [Three levels of reproduction](#three-levels-of-reproduction)
- [Results → scripts](#results--scripts)
- [Metric definitions](#metric-definitions)
- [Operating points](#operating-points)
- [Detector crops](#detector-crops)
- [What was verified](#what-was-verified)
- [Known differences and caveats](#known-differences-and-caveats)

## Three levels of reproduction

| level | needs | re-creates |
|---|---|---|
| **A. From saved predictions** | the prediction files of the paper's runs (release asset, see below) | every table number, the IntCal tables, tiers, workload and significance analyses — CPU only, minutes |
| **B. From released checkpoints** | dataset + checkpoints | the headline prediction files (`scripts/predict_dump.py`), then level A for the headline model; FOV inference |
| **C. From scratch** | dataset + GPU | every training run (5 seeds per configuration) |

**Prediction files (level A).** Every analysis script reads the per-instance
prediction files (`dump.csv`, `dump_seed{S}.csv`) and per-run result tables
(`results/*.csv`) of the paper's runs. They are published as a separate release
file, `soda_predictions_v1.0.zip` (22 MB; 73 MB unpacked; CSV/JSON/Markdown only;
MD5 `bf377e5599592b03d0b6fb2a31fe23dc`), on the
[v1.0 release](https://github.com/jeehyojeon/SODA/releases/tag/v1.0). Unzip it at the
repository root: it fills `experiments/` with the paths used below.

The prediction file format (one row per instance and seed) is

```
instance_id, image_id, patient_id, box_id, split, bbox_mode, condition, seed, n, votes, score, alpha, beta
```

`split` is `val` (expert-box crops of the validation split) or `test` (detector crops
of the test split, 640 rows); `score` = `p_hat`; `alpha`, `beta` = Beta parameters
(empty for models without a Beta head); `n` = number of normal votes; `bbox_mode` is a
constant written by the training code and does not describe the crop source.

## Results → scripts

The manuscript tables are referred to by their LaTeX labels.
`python experiments/verify_manuscript_tables.py` re-reads every printed cell of
these tables from the run that produced it and prints PASS/FIX.

### Headline model (SODA; `tab:ablation` (a) "full", `tab:lopo` "original split", `tab:disagreement_comparison` "ours")

| step | command | output |
|---|---|---|
| train (C) | `python experiments/ablation/run_ablation_tiny_hparams_stage1.py --prebuild`<br>`python experiments/ablation/run_ablation_tiny_hparams_stage1.py --variant lr2e-05_wd1e-04_img224 --seed S` for S = 0..4<br>`python experiments/ablation/run_ablation_tiny_hparams_stage1.py --variant lr2e-05_wd1e-04_img224 --merge` | `experiments/ablation/outputs_convnext_tiny_hp_sweep/stage1/lr2e-05_wd1e-04_img224/{checkpoints,dump*.csv,runs_meta}` |
| or predict from checkpoints (B) | `python scripts/predict_dump.py` | same `dump_seed{S}.csv`, `dump.csv` |
| evaluate | `python experiments/ablation/run_ablation_tiny_hparams_stage1.py --variant lr2e-05_wd1e-04_img224 --eval` | `.../results/headline_agg.csv`, `headline_per_seed.csv`, `dist_metrics_*.csv`, `binary_metrics_*.csv`, `controlled_*.csv` |

Recorded values (5 seeds, mean ± std): Beta-Binomial NLL 0.716 ± 0.029,
AUC_normality 0.913 ± 0.004, F2 0.506 ± 0.020, Recall 0.664 ± 0.060,
disagreement AUC (non-unanimous) 0.828 ± 0.007.

The 16-configuration learning-rate × weight-decay sweep that selected this
configuration (lowest mean validation Beta-Binomial NLL) is the same script without
`--variant` restrictions (`experiments/ablation/run_ablation_tiny_hparams_stage1.sh`,
summary: `summarize_tiny_hparams_stage1.py`); the image-size stage is
`run_ablation_tiny_hparams_stage2.*`.

### Component ablation and label formulation (`tab:ablation` (a), (b); `tab:lopo` "instance split")

| row | how | output folder (under `experiments/ablation/`) |
|---|---|---|
| w/o augmentation | `BACKBONE=convnext_tiny WEIGHT_DECAY=1e-4 ./experiments/ablation/run_ablation_atto_gt_train_yolo_test.sh` (all five axes; the runner's name is historical, the backbone is set by `BACKBONE`) | `outputs_convnext_tiny_gt_train_yolo_test/no_augment` |
| Hard-binary BCE | same runner | `outputs_convnext_tiny_gt_train_yolo_test/label_binary_bce` |
| Soft-label BCE | same runner | `outputs_convnext_tiny_gt_train_yolo_test/label_soft_bce` |
| instance split | same runner | `outputs_convnext_tiny_gt_train_yolo_test/split_instance` |
| (no ImageNet pre-training) | same runner | `outputs_convnext_tiny_gt_train_yolo_test/no_pretrain` |
| w/o head alignment | `python experiments/ablation/gen_yolo_crops.py --no-align --dst dataset-patient-yolo-noalign`, then `python experiments/ablation/eval_tiny_noalign_test.py` (headline checkpoints, unaligned detector crops; no training) | `outputs_convnext_tiny_noalign_test` |
| IntCal cells of (b) | `python experiments/camera_ready/intcal_unified.py` | `experiments/camera_ready/tables/snippet_tab_ablation_panel_b.tex` |

### Disagreement-modelling comparison (`tab:disagreement_comparison`)

| step | command | output |
|---|---|---|
| train the same-backbone competitors (C) | `BACKBONE=convnext_tiny WEIGHT_DECAY=1e-4 ./experiments/baseline/run_baseline_gt_train_yolo_test.sh` (Evidential, CrowdLayer, Confusion Matrix, MC-Dropout, Deep Ensemble, mean regression, temperature scaling, …) | `experiments/baseline/outputs_gt_train_yolo_test_convnext_tiny/<method>/` |
| table (AUC_dis, NLL, IntCal_cont) | `python experiments/camera_ready/intcal_unified.py` | `experiments/camera_ready/tables/main_tab_disagreement_comparison.tex` |
| all metrics per method (summary) | `BASELINE_OUTPUT_ROOT=experiments/baseline/outputs_gt_train_yolo_test_convnext_tiny BASELINE_SODA_RESULTS=experiments/ablation/outputs_convnext_tiny_hp_sweep/stage1/lr2e-05_wd1e-04_img224/results python experiments/baseline/baseline_summary.py` (without these variables it reads an older default tree that is not distributed) | `summary.csv`, `performance.md` in that folder |

Notes: the Deep Ensemble row is assembled from the five headline seeds (for "seed" k:
the moment-matched mixture of the other four; no extra training). MC-Dropout uses
T = 30 stochastic passes (code default). CrowdLayer and Confusion Matrix dumps written
before a fix in `baseline/common.py` were repaired with
`experiments/baseline/repair_crowd_beta.py --apply` (only `alpha`/`beta` change); new
runs do not need it. `experiments/backfill_nonunanimous.py --write` added the
`AUC_nonunanimous` column to runs evaluated before that metric existed; the current
evaluator writes it directly.

### Robustness to the crop source (`tab:robustness`)

| row | command | output |
|---|---|---|
| SODA, expert boxes | `python experiments/ablation/eval_tiny_gt_test.py` (headline checkpoints on expert-box test crops) | `experiments/ablation/outputs_convnext_tiny_gt_test` |
| SODA, detector | headline run | see above |
| Kılıç et al. 2025, Shahali et al. 2024, expert boxes | `python experiments/baseline/rescore_gt_test_killic.py`, `python experiments/baseline/rescore_gt_test_shahali.py` (no retraining) | `experiments/baseline/outputs_gt_test_{killic2025,shahali2024}/` |
| same, detector | trained by `./experiments/baseline/run_baseline_gt_train_yolo_test.sh` (default `BACKBONE`; literature methods keep their published backbones) | `experiments/baseline/outputs_gt_train_yolo_test/{killic2025,shahali2024}/` |

### Interval calibration (IntCal) and detector coverage

| result | command | output |
|---|---|---|
| IntCal by agreement group, all methods | `python experiments/camera_ready/intcal_unified.py` | `experiments/camera_ready/results/intcal_summary.csv`, `tables/*.tex` |
| bootstrap CIs / p-values for IntCal | `python experiments/ablation/intcal_significance.py` | `experiments/ablation/tables/intcal_significance.csv` |
| why 640 test instances (and 644/645) | `python experiments/camera_ready/detector_recall_test.py` (needs the detector) | `experiments/camera_ready/results/detector_recall_test_*.csv` |

### Further analyses

| analysis | command |
|---|---|
| review tiers (Confident / Caution / Warning) | `python experiments/tiers/ambiguity_tiers.py`; tier table `python experiments/ablation/make_tab_tier.py` |
| recall–workload trade-off | `python experiments/workload/recall_workload.py` |
| selective prediction (risk–coverage) | `python experiments/risk-coverage/risk_coverage.py` |
| prediction-interval coverage | `python experiments/risk-coverage/interval_coverage.py` |
| does α+β carry ranking information? | `python experiments/risk-coverage/dispersion_signal_probe.py` |
| paired tests / FOV-bootstrap intervals | `python experiments/significance_tests.py` |
| ECE table and reliability diagram | `python experiments/calibration_appendix.py` |
| inter-annotator agreement | `python experiments/annotator_agreement.py` (needs the prepared labels) |
| leave-one-patient-out (16 folds × 5 seeds) | `BACKBONE=convnext_tiny WEIGHT_DECAY=1e-4 ./experiments/lopo/run_lopo_gt_train_yolo_test.sh`; summary `LOPO_OUT_ROOT=experiments/lopo/outputs_convnext_tiny_gt_train_yolo_test python experiments/lopo/summarize_lopo.py` |
| figures | `python experiments/ablation/fig_disagreement_panels.py`, `fig_nll_trend.py`, `fig_nll_tradeoff.py` |
| backbone sweep | `./experiments/ablation/run_ablation_backbones_gt_train_yolo_test.sh` |
| cross-dataset, zero-shot | `python experiments/outer-benchmark/prepare_crops.py`<br>`python experiments/outer-benchmark/evaluate_outer.py --backbone convnext_tiny --ckpt-dir checkpoints/classifier --tau-csv experiments/ablation/outputs_convnext_tiny_hp_sweep/stage1/lr2e-05_wd1e-04_img224/results/headline_per_seed.csv --results-dir experiments/outer-benchmark/results_convnext_tiny`<br>`python experiments/outer-benchmark/generate_summary.py --results-dir experiments/outer-benchmark/results_convnext_tiny --in-domain-headline experiments/ablation/outputs_convnext_tiny_hp_sweep/stage1/lr2e-05_wd1e-04_img224/results/headline_agg.csv` |
| cross-dataset recalibration / few-shot fine-tuning | `experiments/outer-benchmark/recalib/`, `experiments/outer-benchmark/finetune/` |

`experiments/promote_tiny_full_rerun.sh` chains the cross-dataset evaluation, the
component ablation, LOPO and the competitor baselines for the headline configuration
in the order the paper's runs were made.

## Metric definitions

All metrics are on the 640 detector-crop test instances unless stated otherwise, and
are averaged over the five seeds (mean ± standard deviation).

- **Agreement groups**: unanimous `n ∈ {0,5}` (486 test instances), one dissent
  `n ∈ {1,4}` (90), contested `n ∈ {2,3}` (64). **Non-unanimous** = one dissent ∪
  contested (154). Non-unanimous and contested are different sets.
- **Disagreement score**: `d = 1 − 2|p_hat − 1/2|` (`soda/disagreement.py`), a function
  of the predicted mean `p_hat = α/(α+β)` only. The concentration `α+β` does not enter
  `d`, the review ranking or the tiers.
- **Disagreement AUC (manuscript "AUC_dis")** = `AUC_nonunanimous` in the code:
  ROC-AUC of `d` (equivalently `−|p_hat − 1/2|`) for non-unanimous `{1,2,3,4}` against
  unanimous `{0,5}` on the full test set. The code also reports `AUC_disagreement`
  (contested `{2,3}` against unanimous `{0,5}`, `n ∈ {1,4}` excluded), a different
  contrast (headline 0.873); it is not the manuscript's AUC_dis.
- **AUC_normality**: ROC-AUC of `p_hat` for the majority label (`n ≥ 3`); threshold-free.
- **F2, Recall, Precision**: at the decision threshold τ chosen per seed on the
  validation split (expert-box crops) by maximal F2 (`soda/metrics.py: best_tau_f2`,
  ties → smaller τ), frozen and applied to the test split.
- **NLL**: Beta-Binomial negative log-likelihood of the observed vote count `n` out
  of 5 (Binomial for models without a Beta head) — the model-selection loss form.
- **ECE on votes**: expected calibration error (10 bins) of `p_hat` against the observed vote fraction `n/5`.
- **IntCal** (`experiments/camera_ready/intcal_unified.py`): predictive distribution of
  `n` (Beta-Binomial, or Binomial from `p_hat`); randomized PIT
  `u = F(n−1) + v·P(n)`, 200 draws of `v ~ U(0,1)` per instance with one RNG stream per
  (method, seed) `numpy.random.default_rng(20260720 + seed)`; coverage = share of draws
  inside the central 90 % band [0.05, 0.95]; **IntCal(S) = |coverage(S) − 0.90|** for
  the group S. IntCal_cont (contested, N = 64) and IntCal_all (N = 640) must not be
  confused. Headline IntCal_cont 0.189 ± 0.088.

## Operating points

Two different thresholds exist; do not mix them up.

| use | τ | how it is chosen |
|---|---|---|
| paper tables (5 seeds) | per seed; mean 0.2395, seed 2: 0.2516 | max validation F2 on the expert-box validation crops, inside `eval_two_layer` |
| single-model deployment: FOV inference, pilot reader study (`configs/inference_seed2.json`) | 0.0932 | max validation F2 of seed 2 on the **detector** crops of the validation split (F2 0.4575); `python scripts/operating_point.py` |

The **review tiers** are separate from τ. For the deployed model, the cut points are
the tertiles of `|p_hat − 1/2|` of seed 2 on the detector validation crops:
0.4447 and 0.4931 (`scripts/operating_point.py`, rule of `soda/disagreement.py`):
Warning if `|p_hat − 1/2| < 0.4447` (`d > 0.1106`), Caution up to 0.4931, Confident if
`|p_hat − 1/2| ≥ 0.4931` (`d ≤ 0.0138`). The paper's tier tables use
`experiments/tiers/ambiguity_tiers.py`: per seed, `numpy.quantile` tertiles on the
validation split and `<=` comparisons (identical to the deployed rule except for
values exactly at a cut point). `experiments/ablation/make_tab_tier.py` instead splits
the test ranking into equal thirds (a descriptive composition table).

## Detector crops

`experiments/ablation/gen_yolo_crops.py`: YOLO at confidence 0.25 on every FOV, greedy
one-to-one matching of detections to expert boxes by descending IoU (IoU ≥ 0.5),
crop of the detection box, head alignment (below). Test split: 640 of 645 expert boxes
matched (train 3,158 of 3,205, val 692 of 698). Unmatched boxes are absent from the
detector-crop evaluation; of the 5 missing test instances four are unanimous-abnormal
(`n = 0`) and one is contested (`n = 3`). The localisation analysis of
`camera_ready/detector_recall_test.py` uses confidence 0.10 and the best IoU per
expert box, which gives 644 of 645 — a different criterion, not a contradiction.

**Head alignment** (`soda/detect_align.py`, unchanged from the research code): the
brightest blue-channel pixel inside a border ring of the crop (18 % of the shorter side,
at least 6 px) is taken as the tail direction; the crop is resized to 254 × 254 and
rotated so that this direction points to the lower right (45°), with white fill. It is
a heuristic, not a principal-axis (PCA) fit.

## What was verified

All checks were run for this release on CPU (Linux, Python 3.10, package versions in
`requirements.txt`); no model was retrained.

| check | result |
|---|---|
| `scripts/prepare_data.py` vs the paper's folders | crops byte-identical (3,205 / 698 / 645), FOV images pixel-identical, label files identical in content |
| `scripts/predict_dump.py` on the paper's own crops vs the paper's `dump.csv` | 6,690 rows, same ids/votes; max \|Δ score\| 1.6e-4 (GPU vs CPU arithmetic); headline metrics within 6e-4 (F2 0.5055 vs 0.5060 because the validation-F2 τ of one seed moved by 1.6e-4) |
| full chain from the dataset (`prepare_data` → `gen_yolo_crops` → `predict_dump`) | same 640 / 692 / 3,158 matched instances and crop ids; 39 of 640 test crops differ visibly (±1 px box or a different tail peak; OpenCV / Ultralytics / CPU differences); test score mean \|Δ\| 0.0004, max 0.053; NLL 0.7167 (paper 0.7159), AUC_nonunanimous 0.8270 (0.8276), AUC_normality 0.9131 (0.9128), F2 0.5060 (0.5060), Recall 0.6643 (0.6643) |
| `experiments/verify_manuscript_tables.py` with the prediction files | 52 / 52 cells PASS |
| `experiments/camera_ready/intcal_unified.py` with the prediction files | `intcal_summary.csv` max \|Δ\| 2e-16; all five LaTeX tables identical apart from the generator line in their header |
| the analysis scripts under "Further analyses" (tiers, workload, risk–coverage, interval coverage, dispersion probe, significance tests, IntCal significance, calibration appendix, tier and disagreement tables, LOPO summary, annotator agreement, competitor summary) with the prediction files | all ran; result tables identical to the paper's runs (largest numeric difference 1e-13), except that `interval_coverage.py` now also lists the majority-label BCE model and renames one family label (the stored results of the original run predate that edit, so the pooled per-family rows differ; the values of every individual method are identical); figures regenerated with the same content |
| `scripts/operating_point.py` | τ 0.0932 (F2 0.4575), cuts 0.4447 / 0.4931 reproduced exactly from the paper's detector validation crops (re-generated crops: 0.0932 / 0.4451 / 0.4931) |
| unit tests | `pytest tests experiments/baseline/test_units.py`: 21 passed |

## Known differences and caveats

- Re-running `experiments/ablation/gen_yolo_crops.py` with other library versions or on
  CPU can change a few crops slightly (see above); for bit-level reproduction of the
  tables use the published prediction files.
- The detector was trained on an earlier, non-patient-wise split (see
  [CHECKPOINTS.md](CHECKPOINTS.md#sperm-detector)).
- Training seeds every random generator and puts cuDNN in deterministic mode, but other
  GPUs, drivers or library versions can still change the trained weights; expect
  differences of the order of the reported seed standard deviations, not bit-identical
  checkpoints.
- Some scripts keep historical names: `*_atto_*` runners are run with `BACKBONE=convnext_tiny` for the paper;
  in comments, `binomial-exp` refers to the `experiments/` folder (with the core
  modules now in `soda/`).
