#!/usr/bin/env python3
"""Re-create the headline prediction dumps from released checkpoints (no training).

The paper's headline run (``experiments/ablation/run_ablation_tiny_hparams_stage1.py
--variant lr2e-05_wd1e-04_img224``) trains five seeds and writes, per seed, the
validation (GT crops) and test (detector crops) predictions to
``dump_seed{S}.csv``; ``dump.csv`` is their concatenation, and every analysis
script reads it.  This script produces the same files from the released
checkpoints, with the same row format as ``train.run_one``:

    val  : <data_root>/dataset-patient/val/obb         (GT crops)
    test : <data_root>/dataset-patient-yolo/test/obb   (detector crops, gen_yolo_crops.py)

Then run the paper's evaluator::

    python experiments/ablation/run_ablation_tiny_hparams_stage1.py \
        --variant lr2e-05_wd1e-04_img224 --eval

Usage::

    python scripts/predict_dump.py                       # seeds 0-4, checkpoints/classifier/
    python scripts/predict_dump.py --seeds 2 --device cpu
"""
from __future__ import annotations

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "soda"))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import config  # noqa: E402
from data import CachedCropDataset, scan_split  # noqa: E402
from models import SpermClassifier  # noqa: E402
from train import predict  # noqa: E402

HEADLINE_DIR = os.path.join(_ROOT, "experiments", "ablation", "outputs_convnext_tiny_hp_sweep",
                            "stage1", "lr2e-05_wd1e-04_img224")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt-dir", default=os.path.join(config.CHECKPOINT_ROOT, "classifier"),
                    help="folder with beta_seed{S}.pt (default: checkpoints/classifier)")
    ap.add_argument("--out-dir", default=HEADLINE_DIR)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--val-dir", default=os.path.join(config.REPO_ROOT, "dataset-patient", "val", "obb"))
    ap.add_argument("--test-dir", default=os.path.join(config.REPO_ROOT, "dataset-patient-yolo", "test", "obb"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cfg = config.DEFAULT
    img_size = 224
    datasets = {}
    for split, d in (("val", args.val_dir), ("test", args.test_dir)):
        insts = scan_split(d)
        if not insts:
            raise SystemExit(f"no crops found in {d} -- run scripts/prepare_data.py "
                             f"(and experiments/ablation/gen_yolo_crops.py for the test crops)")
        datasets[split] = CachedCropDataset(insts, img_size=img_size, augment=False,
                                            disk_cache=os.path.join(args.out_dir, "crop_cache",
                                                                    f"{split}_{img_size}.pt"))
        print(f"[predict_dump] {split}: {len(insts)} crops from {d}")

    parts = []
    for seed in args.seeds:
        ckpt = os.path.join(args.ckpt_dir, f"beta_seed{seed}.pt")
        model = SpermClassifier("beta", pretrained=False, backbone="convnext_tiny",
                                use_cbam=False).to(args.device)
        model.load_state_dict(torch.load(ckpt, map_location=args.device))
        rows = []
        for split in ("val", "test"):                 # same order as train.run_one
            ds = datasets[split]
            loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)
            pred = predict(model, loader, args.device)
            for i, inst in enumerate(ds.instances):
                rows.append({
                    "instance_id": inst.instance_id, "image_id": inst.image_id,
                    "patient_id": inst.patient_id, "box_id": inst.box_id, "split": split,
                    "bbox_mode": "gt",  # constant written by train.run_one (not the crop source)
                    "condition": "beta", "seed": seed, "n": inst.n, "votes": inst.votes,
                    "score": float(pred["score"][i]), "alpha": float(pred["alpha"][i]),
                    "beta": float(pred["beta"][i]),
                })
        df = pd.DataFrame(rows)
        path = os.path.join(args.out_dir, f"dump_seed{seed}.csv")
        df.to_csv(path, index=False)
        parts.append(path)
        print(f"[predict_dump] seed {seed}: {len(df)} rows -> {path}")

    # Same as the runners' merge(): re-read the per-seed CSVs and concatenate
    # (pandas then parses `votes` as an integer, as in the paper's dump.csv).
    merged = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    merged.to_csv(os.path.join(args.out_dir, "dump.csv"), index=False)
    print(f"[predict_dump] dump.csv: {len(merged)} rows -> {args.out_dir}")


if __name__ == "__main__":
    main()
