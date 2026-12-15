# Checkpoints

The trained weights are **not stored in this Git repository**. They are attached to the
[v1.0 release](https://github.com/jeehyojeon/SODA/releases/tag/v1.0) of this repository.

After downloading, place the files as follows (or point `SODA_CHECKPOINT_ROOT` to
another folder with the same layout):

```
checkpoints/
├── classifier/
│   ├── beta_seed0.pt
│   ├── beta_seed1.pt
│   ├── beta_seed2.pt      # deployment model (inference)
│   ├── beta_seed3.pt
│   └── beta_seed4.pt
└── detector/
    └── soda_detector_yolo11n.pt
```

## Normality classifier (5 seeds)

Licence: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), the same as the
SODA dataset they were trained on.

| file | seed | bytes | MD5 |
|---|---:|---:|---|
| `classifier/beta_seed0.pt` | 0 | 111,335,941 | `e21ea47723592c3eca310516184f3289` |
| `classifier/beta_seed1.pt` | 1 | 111,335,941 | `4cefec7af4c31b713808a853d65de552` |
| `classifier/beta_seed2.pt` | 2 | 111,335,941 | `b6d98562f77f81340a1bf39b58680f1c` |
| `classifier/beta_seed3.pt` | 3 | 111,335,941 | `3b3632daa84f1f239d60e378c8475874` |
| `classifier/beta_seed4.pt` | 4 | 111,335,941 | `5e34f887b8f81ef814fb687be8344573` |

- **Format**: a plain PyTorch `state_dict` (no optimizer state, no metadata) for
  `soda/models.py: SpermClassifier("beta", backbone="convnext_tiny", use_cbam=False)`.
  Load with `soda/pipeline.py: load_classifier`.
- **Architecture**: torchvision ConvNeXt-Tiny (initialised from the ImageNet-1k
  weights `IMAGENET1K_V1`) and a Beta head that outputs `(alpha, beta)` through
  softplus + 1e-4. The predicted probability of "normal" is `p_hat = alpha / (alpha + beta)`.
- **Training** (the paper's headline run, `configs/headline_train.json`): Beta-Binomial
  negative log-likelihood of the number of "normal" votes out of 5; Adam, learning
  rate 2e-5, weight decay 1e-4, batch 32, at most 30 epochs, early stopping after 10
  epochs without improvement, gradient clipping 5.0, input 224 px, seeded horizontal
  and vertical flips. Trained on the expert-box crops of the training split, model
  selection on the expert-box crops of the validation split.
- **Checkpoint selection**: for every seed, the epoch with the lowest validation
  Beta-Binomial NLL.
- **Seeds 0-4** are the five seeds averaged in every table of the paper.
- **Seed 2** is the single model used for inference and the pilot reader study:
  it has the lowest validation Beta-Binomial NLL of the five seeds
  (0.7627). Its operating point (`configs/inference_seed2.json`) is described in
  [REPRODUCIBILITY.md](REPRODUCIBILITY.md#operating-points).

Check the files with `md5sum checkpoints/classifier/*.pt`. Running
`python scripts/predict_dump.py` with these checkpoints re-creates the paper's
headline prediction files; on CPU the scores differ from the original GPU run by at
most 1.6e-4 (see [REPRODUCIBILITY.md](REPRODUCIBILITY.md#what-was-verified)).

## Sperm detector

Licence: [AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html), because the detector was
trained with Ultralytics YOLO.

| file | bytes | MD5 |
|---|---:|---|
| `detector/soda_detector_yolo11n.pt` | 5,498,279 | `895a87f5dbd67feee8c3eba2d36e75c9` |

- **Model**: Ultralytics YOLO11n, one class (`sperm`), fine-tuned on the SODA
  images. Training arguments stored in the checkpoint: 100 epochs, image size 640,
  `lr0` 0.008, batch 24, box loss gain 12, DFL gain 2.5, mosaic 1.0, mixup 0.1,
  rotation ±10°, seed 0. The fine-tuning started from a YOLO11n model previously
  trained from random initialisation (no COCO weights) on SCIAN sperm images; that pre-training run is not part of this release.
- **Release file**: a copy of the research checkpoint from which machine-specific
  metadata (local paths, user and repository names) has been removed. The network
  weights are unchanged: on the 82 test images the copy returns the same 878 boxes
  and confidences as the original (maximum difference 0).
- **Training split**: the detector was trained earlier on a random, *non-patient-wise*
  split of the same images. It may have seen images that are in the patient-wise
  validation, test or pilot splits of the classifier. All statements about held-out
  data in the paper refer to the classification model.
- **Use in the paper**: test crops are made with confidence 0.25 and greedy one-to-one
  matching to the expert boxes at IoU >= 0.5 (640 of the 645 test instances are
  matched). The localisation analysis uses confidence 0.10 and the best IoU per expert
  box (644 of 645). See [REPRODUCIBILITY.md](REPRODUCIBILITY.md#detector-crops).

## Licences of third-party components

| component | licence | note |
|---|---|---|
| Ultralytics YOLO (library) | AGPL-3.0 (Ultralytics also offers an enterprise licence) | The detector was trained with it from random initialisation (no Ultralytics pre-trained weights); the checkpoint is released under AGPL-3.0. |
| torchvision ConvNeXt-Tiny ImageNet-1k weights | torchvision code: BSD-3-Clause | ImageNet-derived weights; check the terms of the pre-trained weights for your use. |
| timm | Apache-2.0 | used for the backbones of the backbone sweep and some baselines |
| SCIAN sperm images (detector pre-training) | see the dataset's own terms | images not redistributed here |

The repository's own code is under the [MIT licence](../LICENSE).
