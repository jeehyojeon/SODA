#!/usr/bin/env python3
"""Build eval-ready crops for the outer (cross-dataset) zero-shot benchmark.

Two corrections vs. the first pass of this benchmark:

1. **No YOLO detection, no tail-alignment.** HuSHem/SCIAN/SMIDS are already
   single-sperm crops (no multi-instance field of view), so YOLO detection
   never applied. Tail-alignment (`detect_tail_peak` + `orient_by_tail_
   vector254`, ported from `gen_yolo_crops.py`) was tried first but measured
   to be actively HARMFUL for SCIAN: its "brightest pixel in a border ring"
   heuristic assumes a chromatic (non-grayscale) stain with the tail brighter
   than background. SCIAN crops are exactly grayscale (R=G=B) with the sperm
   DARKER than background, so the heuristic locks onto background noise, not
   the tail -- confirmed by a 4-way rotation ablation:
       SCIAN AUC:  aligned=0.587  aligned+flip180-TTA=0.598
                   raw(no-align)=0.676  raw+8-way-rotation-TTA ceiling=0.720
   raw (no-align) beats the "aligned" pipeline outright, and even the
   rotation-invariant ceiling (0.720) sits well below HuSHem/SMIDS -- i.e.
   part of SCIAN's gap is a genuine low-native-resolution domain gap, but the
   alignment step was making it strictly worse, not better. We therefore skip
   alignment/rotation entirely and rely only on the same SquarePad+Resize+
   Normalize transform `data.py`'s `CachedCropDataset` already applies -- no
   custom preprocessing beyond copying the crop through with a parseable
   filename.

2. **Read directly from the raw per-class folders**, NOT from
   `cross-dataset/prepared/<name>/`. That intermediate (built by the older
   `cross-dataset/prepare_cross_dataset.py`, for a since-abandoned
   fine-tuning experiment) renames every file to `{original_stem}_cat*{ext}`,
   dropping the source sub-folder name. HuSHem's 3 abnormal folders
   (`02_Tapered`, `03_Pyriform`, `04_Amorphous`) each independently number
   their images `image_001, image_002, ...`, so pooling them under a bare
   stem collides: of 216 raw HuSHem images, `prepared/HuSHem` (train+val+test)
   already silently dropped 68 of them (same-split collisions), and pooling
   across splits would drop more. This script prefixes every output filename
   with its source folder, which is globally collision-free (verified: 0
   collisions for HuSHem/SCIAN/SMIDS with this scheme), recovering all 216
   HuSHem / 1132 SCIAN / 2026 SMIDS images.

Normal -> class 1 (tag `cat11111`), Abnormal -> class 0 (tag `cat00000`) --
a single ground-truth binary label duplicated 5x/0x, NOT real 5-annotator
votes; this only exists so `binomial-exp/data.py`'s filename parser accepts
the crops unchanged.

Run:
    python outer-benchmark/prepare_crops.py
"""
from __future__ import annotations
# --- SODA release: put <repo>/soda (the core modules) on sys.path ---------
import os as _os, sys as _sys  # noqa: E402
_SODA = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../..", "soda"))
if _SODA not in _sys.path:
    _sys.path.insert(0, _SODA)
# ---------------------------------------------------------------------------

import csv
import os

from PIL import Image

import config  # noqa: E402  (SODA release)
# SODA release: was an absolute research path; see docs/DATASET.md#external-datasets
CROSS_DATASET_ROOT = os.environ.get("SODA_EXTERNAL_ROOT", os.path.join(config.DATA_ROOT, "external"))
OUT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_crops")
EXTS = (".png", ".jpg", ".jpeg", ".bmp")

# dataset -> (normal folders, abnormal folders). Non-Sperm (SMIDS) excluded --
# it's a debris/other category, not a morphology grade.
DATASETS = {
    "HuSHem": (["01_Normal"], ["02_Tapered", "03_Pyriform", "04_Amorphous"]),
    "SCIAN": (["0_Normal"], ["1_Tapered", "2_Pyriform", "3_Small", "4_Amorphous"]),
    "SMIDS": (["Normal_Sperm"], ["Abnormal_Sperm"]),
}


def process_dataset(name: str, normal_folders, abnormal_folders) -> None:
    src_root = os.path.join(CROSS_DATASET_ROOT, name)
    out_dir = os.path.join(OUT_ROOT, name, "obb")
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    seen = set()
    n_collisions = 0
    for folders, cls, tag in ((normal_folders, 1, "cat11111"),
                              (abnormal_folders, 0, "cat00000")):
        for folder in folders:
            folder_path = os.path.join(src_root, folder)
            if not os.path.isdir(folder_path):
                continue
            for fn in sorted(os.listdir(folder_path)):
                stem, ext = os.path.splitext(fn)
                if ext.lower() not in EXTS:
                    continue
                # source-folder-prefixed stem: globally collision-free even
                # when sibling folders reuse bare numbering (e.g. HuSHem's
                # "image_001" existing in all 3 abnormal folders).
                # Always re-encode to .png: data.py's scan_split only accepts
                # .png/.jpg/.jpeg, and HuSHem/SMIDS ship as .BMP.
                out_name = f"{folder}__{stem}_{tag}.png"
                if out_name in seen:
                    n_collisions += 1
                    continue
                seen.add(out_name)
                Image.open(os.path.join(folder_path, fn)).convert("RGB").save(
                    os.path.join(out_dir, out_name))
                rows.append((out_name, cls))

    labels_csv = os.path.join(OUT_ROOT, name, "obb_labels.csv")
    with open(labels_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "class"])
        w.writerows(rows)
    n_pos = sum(1 for _, c in rows if c == 1)
    print(f"[{name}] n={len(rows)} (normal={n_pos}, abnormal={len(rows) - n_pos}) "
          f"collisions={n_collisions} -> {out_dir}")


if __name__ == "__main__":
    for name, (normal, abnormal) in DATASETS.items():
        process_dataset(name, normal, abnormal)
