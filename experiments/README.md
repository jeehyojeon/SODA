# experiments/

These are the scripts behind the paper's results, kept in the folder structure in which
they were run. Run them from the repository root, for example
`python experiments/verify_manuscript_tables.py`. Each script puts the core library
[`../soda/`](../soda) on `sys.path` itself.

The tables below give the main script for each result. Full commands, output paths
and metric definitions are in [docs/REPRODUCIBILITY.md](../docs/REPRODUCIBILITY.md).

## Paper (camera-ready)

| result | script |
|---|---|
| headline model (SODA, 5 seeds) | `ablation/run_ablation_tiny_hparams_stage1.py --variant lr2e-05_wd1e-04_img224` |
| Table 1: vote distribution | dataset statistics ([docs/DATASET.md](../docs/DATASET.md)) |
| Table 2: comparison with existing methods | `baseline/run_baseline_gt_train_yolo_test.sh` (published backbones), then `baseline/baseline_summary.py` |
| Table 3: component ablation | `ablation/run_ablation_atto_gt_train_yolo_test.sh`¹; w/o head alignment: `ablation/eval_tiny_noalign_test.py` |
| Table 4: disagreement modelling | `baseline/run_baseline_gt_train_yolo_test.sh`¹; table: `camera_ready/intcal_unified.py` |
| Table 5: split protocols | `lopo/run_lopo_gt_train_yolo_test.sh`¹, then `lopo/summarize_lopo.py`; instance split: Table 3 runner |
| Table 6: contested instances by tier | `tiers/ambiguity_tiers.py`, `ablation/make_tab_tier.py` |
| Table 7: supervision strategies | Table 3 runner (label axes); IntCal: `camera_ready/intcal_unified.py` |
| Table 8: cross-dataset | `outer-benchmark/prepare_crops.py`, `outer-benchmark/evaluate_outer.py`, `outer-benchmark/recalib/` |
| Figure 5: recall–workload | `workload/recall_workload.py` |
| detector recall (640/645 matched test instances) | `camera_ready/detector_recall_test.py` |
| check every cell of Tables 3, 4, 5, 7 | `verify_manuscript_tables.py` |

¹ Run with `BACKBONE=convnext_tiny WEIGHT_DECAY=1e-4`. Runners with `atto` in their name
were first written for an earlier ConvNeXt-Atto model; the name is historical.

## Further analyses

| analysis | script |
|---|---|
| hyper-parameter sweep | `ablation/run_ablation_tiny_hparams_stage{1,2}.sh`, `summarize_tiny_hparams_stage{1,2}.py` |
| backbone sweep | `ablation/run_ablation_backbones_gt_train_yolo_test.sh` |
| robustness to the crop source (expert boxes vs detector) | `ablation/eval_tiny_gt_test.py`, `baseline/rescore_gt_test_*.py` |
| significance tests | `significance_tests.py`, `ablation/intcal_significance.py` |
| calibration (ECE, reliability diagram) | `calibration_appendix.py` |
| inter-annotator agreement | `annotator_agreement.py` |
| selective prediction, interval coverage | `risk-coverage/` |
| figures | `ablation/fig_disagreement_panels.py`, `fig_nll_trend.py`, `fig_nll_tradeoff.py` |
| few-shot fine-tuning on external datasets | `outer-benchmark/finetune/` |

## Other files

- `promote_tiny_full_rerun.sh` runs the cross-dataset evaluation, ablation, LOPO and
  baselines in the order the paper's runs were made.
- `select_best_model.py` picks the deployment seed (seed 2).
- `patient-fold/`: an earlier patient-wise k-fold design. LOPO reuses its fold logic;
  its own outputs are not part of the paper.
- `baseline/repair_crowd_beta.py` and `backfill_nonunanimous.py` patched results written
  by older code (see REPRODUCIBILITY.md). New runs do not need them.

Outputs are written next to the scripts (`outputs*/`, `results/`, `tables/`,
`figures/`) and are not tracked by Git. The paper's prediction files are
`soda_predictions_v1.0.zip` on the [v1.0 release](https://github.com/jeehyojeon/SODA/releases/tag/v1.0).
Unzip that file at the repository root.
