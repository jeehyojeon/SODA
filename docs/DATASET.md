# Dataset

The SODA dataset is distributed separately on Google Drive:
**SODA Dataset v1.0**, [`SODA_v1.0.zip`](https://drive.google.com/drive/folders/10gdgW8VR3_GMXJQcTjZuYPTz2CnTGgkI),
licence CC BY-NC 4.0. Its own README (inside the archive) is the reference
description; this page only explains how the code uses it.

## Contents in brief

- 555 field-of-view (FOV) micrographs (2560 × 1920 px) from 16 patients, collected at
  CHA University Fertility Center Bundang (IRB approval No. 2023-05-065).
- 4,819 annotated sperm. Each was assessed as morphologically normal or abnormal by
  five embryologists independently; all five votes are kept (`votes`, e.g. `01101`).
  `n` = number of "normal" votes (0-5); the majority label is normal if `n >= 3`.
- Per sperm: an axis-aligned box, an oriented box along the head axis and the crop
  cut along that oriented box (`images/crops/`), plus the FOV image (`images/fov/`).
- `annotations/instances.csv` (one row per sperm), a COCO detection file and
  `splits/*.csv` (one row per FOV).

Agreement groups used throughout the code and the paper:

| group | `n` | meaning |
|---|---|---|
| unanimous | 0 or 5 | all five experts agree |
| one dissent | 1 or 4 | one expert disagrees; the majority label is not in doubt |
| contested | 2 or 3 | a single vote decides the majority label |
| **non-unanimous** | 1, 2, 3 or 4 | any disagreement (= one dissent ∪ contested) |

## Splits used by the paper

Splits are by FOV; train / validation / test are also patient-disjoint. The paper's
configuration is recorded per sperm in the column `paper_role`:

| `paper_role` | sperm | FOVs | used for |
|---|---:|---:|---|
| `train` | 3,205 | 347 | training the classifiers |
| `val` | 698 | 108 | checkpoint selection, decision threshold, tier cut points |
| `test` | 645 | 82 | all reported test results |
| `pilot_reader_study` | 151 | 18 | the pilot reader study |
| `unused_holdout` | 120 | — | set aside for an earlier pilot; not used by the classifiers |

The dataset's own `split` column returns the 120 held-out sperm to the split of their
FOV (every FOV complete). Use `paper_role` to reproduce the paper and `split` for new
work. The pilot FOVs share patients with train/val/test (FOV-disjoint, not
patient-disjoint). The detector was trained on an earlier, non-patient-wise split
(see [CHECKPOINTS.md](CHECKPOINTS.md#sperm-detector)).

## Preparing the data for the code

1. Download `SODA_v1.0.zip` from [Google Drive](https://drive.google.com/drive/folders/10gdgW8VR3_GMXJQcTjZuYPTz2CnTGgkI) and extract it so that this
   file exists:

   ```
   data/SODA_v1.0/annotations/instances.csv
   ```

   (or extract it elsewhere and set `SODA_DATA_ROOT` to the folder that contains
   `SODA_v1.0/`).

2. Build the folder layout the research code reads:

   ```bash
   python scripts/prepare_data.py            # paper configuration (paper_role), symlinks
   python scripts/prepare_data.py --copy     # copy instead of symlink
   ```

   This writes `data/dataset-patient/{train,val,test}/` with

   - `images/{fov}.png` — the FOV images;
   - `labels/{fov}.txt` — one line per expert box, `"{votes} cx cy w h"` (normalised);
   - `obb/{instance_id}_cat{votes}.png` — the expert-box crops (e.g. `10-10_ann100_cat00000.png`).

   The script checks the counts against the paper (3,205 / 698 / 645 sperm in
   347 / 108 / 82 FOVs) and stops with an error if they differ. The generated crops are
   the dataset's crop files (byte-identical); the label files reproduce the lines of
   the files the paper's detector crops were generated from (line order matters,
   because detector-crop ids `{fov}__g{j}` refer to these lines).

3. Build the detector crops of the test split (and of train / val, used by some
   ablations), with the released detector:

   ```bash
   python experiments/ablation/gen_yolo_crops.py
   ```

   This writes `data/dataset-patient-yolo/{split}/obb/{fov}_g{j}_cat{votes}.png`
   (instance id `{fov}__g{j}`, `j` = line of the expert box in `labels/{fov}.txt`):
   YOLO detections at confidence 0.25, matched one-to-one to the expert boxes in
   descending IoU order (IoU >= 0.5), cropped from the detection box and head-aligned.
   Expert boxes without a match are not in this set (640 of 645 test sperm are
   matched). `--no-align` writes the unaligned variant used by the head-alignment
   ablation (`--dst dataset-patient-yolo-noalign`).

## External datasets (cross-dataset evaluation)

The zero-shot evaluation in `experiments/outer-benchmark/` uses three public datasets
that are **not** redistributed here. Obtain them from their authors and arrange the
class folders under `data/external/` (or `SODA_EXTERNAL_ROOT`):

```
data/external/HuSHem/{01_Normal,02_Tapered,03_Pyriform,04_Amorphous}/
data/external/SCIAN/{0_Normal,1_Tapered,2_Pyriform,3_Small,4_Amorphous}/
data/external/SMIDS/{Normal_Sperm,Abnormal_Sperm}/      # Non-Sperm is not used
```

Normal = class 1, every abnormal sub-class = class 0. These images are single-sperm
crops, so no detection or head alignment is applied to them.

## Ethics and responsible use

The images show clinical specimens. Patients appear only as indices 1-16 (with
session tags for repeat sessions) and annotators only as E1-E5. Do not attempt to
identify any person. The data, and models trained on it, are intended for research
purposes only. See the dataset README for the full statement.
