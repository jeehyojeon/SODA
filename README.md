# SODA: Learning from Annotation Disagreement for Reliable Automated Assistance in Sperm Morphology Assessment

Official code for our paper in the AAAI 2027 AI for Social Impact Track.

| | |
|---|---|
| Paper | *to be added* |
| Extended version | *arXiv link to be added* |
| Dataset | [Google Drive](https://drive.google.com/drive/folders/10gdgW8VR3_GMXJQcTjZuYPTz2CnTGgkI) (`SODA_v1.0.zip`, CC BY-NC 4.0) |
| Checkpoints and prediction files | [GitHub Releases (v1.0)](https://github.com/jeehyojeon/SODA/releases/tag/v1.0) |

SODA is trained on the votes of five embryologists instead of a single majority label.
It works in four steps:

1. A YOLO11n detector finds the sperm heads in a field-of-view (FOV) image.
2. Each head is cropped and aligned.
3. A ConvNeXt-Tiny network with a Beta head predicts how a five-expert panel would vote.
4. From that prediction, SODA returns
   - a normal/abnormal label, and
   - a disagreement score that ranks the sperm for expert review.

> SODA is intended for research purposes only.

## Repository structure

```
soda/          core library: data, model, losses, training, evaluation,
               detection + alignment, disagreement score, end-to-end pipeline
scripts/       data preparation, FOV inference, prediction dump, operating point
configs/       headline training and inference settings
experiments/   scripts behind every table and figure (map: experiments/README.md)
tests/         unit and consistency tests
docs/          DATASET.md, CHECKPOINTS.md, REPRODUCIBILITY.md
```

## Setup

```bash
git clone https://github.com/jeehyojeon/SODA.git && cd SODA
pip install -r requirements.txt      # Python 3.10; install PyTorch for your platform first
```

1. **Data.** Extract `SODA_v1.0.zip` to `data/SODA_v1.0/`, or set `SODA_DATA_ROOT`, then
   run `python scripts/prepare_data.py`.
2. **Checkpoints.** Download them from [Releases](https://github.com/jeehyojeon/SODA/releases/tag/v1.0) and place them as follows (details in [docs/CHECKPOINTS.md](docs/CHECKPOINTS.md)):

   ```
   checkpoints/classifier/beta_seed{0..4}.pt
   checkpoints/detector/soda_detector_yolo11n.pt
   ```

## Inference

```bash
python scripts/infer_fov.py path/to/fov_image_or_folder --out outputs/example
```

For each image, this writes a CSV and a JSON file of the per-sperm predictions, plus an
overlay image. The predictions include the label, `p_hat`, the disagreement score and
the review tier. The settings are in `configs/inference_seed2.json`.

## Reproducing the paper

Reproduction runs at three levels. Commands and the script behind each table are in
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

```bash
# A. From the released prediction files (CPU, minutes)
python experiments/verify_manuscript_tables.py

# B. From the released checkpoints (no training)
python scripts/predict_dump.py

# C. From scratch (GPU): headline model, seeds 0-4
V=lr2e-05_wd1e-04_img224
python experiments/ablation/run_ablation_tiny_hparams_stage1.py --prebuild
for S in 0 1 2 3 4; do python experiments/ablation/run_ablation_tiny_hparams_stage1.py --variant $V --seed $S; done
python experiments/ablation/run_ablation_tiny_hparams_stage1.py --variant $V --merge
python experiments/ablation/run_ablation_tiny_hparams_stage1.py --variant $V --eval
```

Head alignment uses a tail-direction heuristic on the blue channel; see
[Detector crops](docs/REPRODUCIBILITY.md#detector-crops).

## Citation

```bibtex
@inproceedings{jeon2027soda,
  title     = {{SODA}: Learning from Annotation Disagreement for Reliable Automated Assistance in Sperm Morphology Assessment},
  author    = {Jeon, Jeehyo and Lee, Sangho and Kim, Yerim and Seo, Joon and
               Go, Hyeonji and Choi, Kyoung Hee and Yoo, Saeim and Park, Seong Yeon and
               Choi, Hye Jin and Ahn, Jungho and Kim, Jee Hyun and Yoon, Susik},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

| | licence |
|---|---|
| Code in this repository | [MIT](LICENSE) |
| Classifier checkpoints (`beta_seed{0..4}.pt`) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| Detector checkpoint (`soda_detector_yolo11n.pt`) | [AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html), as it was trained with Ultralytics YOLO |
| SODA dataset | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |

The detection code uses Ultralytics YOLO (AGPL-3.0), so distributing it together with
Ultralytics is subject to the AGPL-3.0.
