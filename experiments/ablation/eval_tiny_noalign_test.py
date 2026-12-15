"""Score the HEADLINE ConvNeXt-Tiny Beta checkpoints on YOLO-NOALIGN test crops.

Deployment-protocol counterpart of the head-align question: the shipped model
always trains on GT crops (train-on-GT / test-on-YOLO), so the fair test of
"can we drop head/tail alignment?" holds the GT-trained model fixed and swaps
ONLY the test crop source from YOLO+align to YOLO+NO-align. This is NOT the
matched-source ``yolo_noalign`` ablation (which also *trains* on noalign crops);
it is the re-inference of the exact deployed headline on unaligned detections.

It does NOT retrain -- it reloads the five headline checkpoints
(``outputs_convnext_tiny_hp_sweep/stage1/lr2e-05_wd1e-04_img224``: lr=2e-5,
wd=1e-4, img=224, convnext_tiny, no CBAM) and re-scores the TEST split on
``dataset-patient-yolo-noalign/test/obb``. The VAL split stays GT and is reused
verbatim from the headline dump so tau selection (argmax val-F2) is identical to
the aligned headline run -- otherwise the align-vs-noalign delta would be
confounded by a moved operating point. Compare the resulting test row against the
aligned headline (``ablation/outputs_atto/train_gt_test_yolo`` analogue for tiny:
the ``train_gt_test_yolo`` reference row, AUC_norm 0.913 / NLL 0.716 / F2 0.506).

    python ablation/eval_tiny_noalign_test.py
"""
from __future__ import annotations
# --- SODA release: put <repo>/soda (the core modules) on sys.path ---------
import os as _os, sys as _sys  # noqa: E402
_SODA = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../..", "soda"))
if _SODA not in _sys.path:
    _sys.path.insert(0, _SODA)
# ---------------------------------------------------------------------------

import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_THIS_DIR)
for _p in (_PARENT, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pandas as pd
import torch
from torch.utils.data import DataLoader

import config
import eval_two_layer
from data import CachedCropDataset, scan_split
from models import SpermClassifier
from train import predict

SEEDS = range(5)
IMG_SIZE = 224
HEADLINE_DIR = os.path.join(_THIS_DIR, "outputs_convnext_tiny_hp_sweep", "stage1",
                            "lr2e-05_wd1e-04_img224")
CKPT_DIR = os.path.join(HEADLINE_DIR, "checkpoints")
OUT_DIR = os.path.join(_THIS_DIR, "outputs_convnext_tiny_noalign_test")
CACHE_DIR = os.path.join(OUT_DIR, "crop_cache")
RESULTS_DIR = os.path.join(OUT_DIR, "results")
FIGURES_DIR = os.path.join(OUT_DIR, "figures")
DUMP_CSV = os.path.join(OUT_DIR, "dump.csv")

# YOLO-detected test crops WITHOUT head/tail alignment (same finetuned detector
# as the aligned headline; only the alignment post-step is removed).
NOALIGN_TEST_DIR = os.path.join(config.REPO_ROOT, "dataset-patient-yolo-noalign",
                                "test", "obb")


def main() -> None:
    for d in (CACHE_DIR, RESULTS_DIR, FIGURES_DIR):
        os.makedirs(d, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Noalign test crops, built/cached once and reused across seeds (test = no aug).
    test_instances = scan_split(NOALIGN_TEST_DIR)
    test_ds = CachedCropDataset(
        test_instances, img_size=IMG_SIZE, augment=False,
        disk_cache=os.path.join(CACHE_DIR, f"test_{IMG_SIZE}.pt"))
    loader = DataLoader(test_ds, batch_size=config.DEFAULT.batch_size,
                        shuffle=False, num_workers=0)

    all_parts = []
    for seed in SEEDS:
        # Reuse the headline GT val rows verbatim -- keeps tau selection identical
        # to the aligned headline so only the test crop source differs.
        head_dump = pd.read_csv(os.path.join(HEADLINE_DIR, f"dump_seed{seed}.csv"))
        val_rows = head_dump[head_dump["split"] == "val"].copy()

        ckpt_path = os.path.join(CKPT_DIR, f"beta_seed{seed}.pt")
        model = SpermClassifier("beta", pretrained=False,
                                backbone="convnext_tiny", use_cbam=False).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        pred = predict(model, loader, device)

        test_rows = pd.DataFrame([{
            "instance_id": inst.instance_id,
            "image_id": inst.image_id,
            "patient_id": inst.patient_id,
            "box_id": inst.box_id,
            "split": "test",
            "bbox_mode": "gt",  # convention placeholder, see train.py -- always "gt"
            "condition": "beta",
            "seed": seed,
            "n": inst.n,
            "votes": inst.votes,
            "score": float(pred["score"][i]),
            "alpha": float(pred["alpha"][i]),
            "beta": float(pred["beta"][i]),
        } for i, inst in enumerate(test_ds.instances)])

        seed_df = pd.concat([val_rows, test_rows], ignore_index=True)
        seed_path = os.path.join(OUT_DIR, f"dump_seed{seed}.csv")
        seed_df.to_csv(seed_path, index=False)
        all_parts.append(seed_df)
        print(f"[tiny_noalign_test seed {seed}] val(GT)={len(val_rows)} "
              f"test(noalign)={len(test_rows)} rows -> {seed_path}", flush=True)

    df = pd.concat(all_parts, ignore_index=True)
    df.to_csv(DUMP_CSV, index=False)
    print(f"[merge] {len(df)} rows -> {DUMP_CSV}")

    eval_two_layer.run(DUMP_CSV, RESULTS_DIR, FIGURES_DIR)


if __name__ == "__main__":
    main()
