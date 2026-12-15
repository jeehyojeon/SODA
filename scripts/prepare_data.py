#!/usr/bin/env python3
"""Build the folder layout the SODA code reads, from the public SODA dataset.

The training / evaluation code (``soda/data.py``) reads ground-truth crops named

    <data_root>/dataset-patient/{train,val,test}/obb/{instance_id}_cat{votes}.png

and the detector-crop generator (``experiments/ablation/gen_yolo_crops.py``) reads

    <data_root>/dataset-patient/{split}/images/{fov}.png
    <data_root>/dataset-patient/{split}/labels/{fov}.txt   # "{votes} cx cy w h" per line

This script creates both from ``<data_root>/SODA_v1.0`` (the extracted
SODA_v1.0.zip, https://drive.google.com/drive/folders/10gdgW8VR3_GMXJQcTjZuYPTz2CnTGgkI).

Paper split (default, ``--split-column paper_role``)
    Uses the ``paper_role`` column, i.e. exactly the 3,205 / 698 / 645 training /
    validation / test instances of the paper.  The 120 ``unused_holdout`` and the
    151 ``pilot_reader_study`` instances are left out.  Label files are written so
    that their line order (ascending COCO annotation id) and values reproduce the
    files the paper's detector crops were generated from; the detector-crop
    instance ids ``{fov}__g{j}`` index these lines.  Exactly one annotation,
    ``11N-56_ann493`` (a whole-frame box), has a crop but no label line in the
    paper's files; the other whole-frame boxes (11N-67_ann608, 7-1_ann4,
    7-3_ann27) are present as whole-image lines.  A whole-image box never reaches
    IoU 0.5 with a detection, so it never yields a detector crop, but it does
    occupy a line index; both facts are reproduced here.

Release split (``--split-column split``)
    Uses the dataset's own ``split`` column (every instance of a FOV kept).  This
    is NOT the paper's configuration; use it for new work.  All four
    ``full_frame_box`` annotations are left out of the label files.

Images are symlinked by default (``--copy`` to copy).  Nothing in SODA_v1.0 is
modified.  Re-running overwrites the generated folders.

    python scripts/prepare_data.py                         # data root = ./data
    python scripts/prepare_data.py --data-root /path/to/data --copy
"""
from __future__ import annotations

import argparse
import collections
import csv
import os
import shutil
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "soda"))

W, H = 2560, 1920
SPLITS = ("train", "val", "test")
# Counts of the paper configuration (instances / FOVs / label lines per split).
PAPER_COUNTS = {"train": (3205, 347, 3204), "val": (698, 108, 698), "test": (645, 82, 645)}
# The one annotation without a line in the paper's label files (see module docstring).
PAPER_LABEL_OMIT = {"11N-56_ann493"}


def label_line(r: dict) -> str:
    x, y, w, h = (float(r[k]) for k in ("bbox_x", "bbox_y", "bbox_w", "bbox_h"))
    return f"{r['votes']} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}\n"


def place(src: str, dst: str, copy: bool) -> None:
    if os.path.lexists(dst):
        os.remove(dst)
    if copy:
        shutil.copyfile(src, dst)
    else:
        os.symlink(os.path.abspath(src), dst)


def main() -> int:
    import config  # soda/config.py: DATA_ROOT honours SODA_DATA_ROOT

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=config.DATA_ROOT,
                    help="folder that contains SODA_v1.0/ (default: $SODA_DATA_ROOT or ./data)")
    ap.add_argument("--release-dir", default=None, help="default: <data-root>/SODA_v1.0")
    ap.add_argument("--split-column", choices=("paper_role", "split"), default="paper_role")
    ap.add_argument("--out", default=None, help="default: <data-root>/dataset-patient")
    ap.add_argument("--copy", action="store_true", help="copy files instead of symlinking")
    args = ap.parse_args()

    rel = args.release_dir or os.path.join(args.data_root, "SODA_v1.0")
    out = args.out or os.path.join(args.data_root, "dataset-patient")
    inst_csv = os.path.join(rel, "annotations", "instances.csv")
    if not os.path.exists(inst_csv):
        print(f"[prepare] not found: {inst_csv}\n"
              f"          Download SODA_v1.0.zip from https://drive.google.com/drive/folders/10gdgW8VR3_GMXJQcTjZuYPTz2CnTGgkI "
              f"and extract it so that {rel}/annotations/instances.csv exists.", file=sys.stderr)
        return 1
    with open(inst_csv, newline="") as f:
        rows = list(csv.DictReader(f))          # every column read as str (keeps "00101")

    by_split = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        s = r[args.split_column]
        if s in SPLITS:
            by_split[s][r["fov"]].append(r)

    report = {}
    for split in SPLITS:
        d_img, d_lbl, d_obb = (os.path.join(out, split, x) for x in ("images", "labels", "obb"))
        for d in (d_img, d_lbl, d_obb):
            if os.path.isdir(d):
                shutil.rmtree(d)
            os.makedirs(d)
        n_inst = n_lines = 0
        for fov, rs in sorted(by_split[split].items()):
            rs = sorted(rs, key=lambda r: int(r["coco_ann_id"]))
            place(os.path.join(rel, rs[0]["fov_file"]), os.path.join(d_img, f"{fov}.png"), args.copy)
            if args.split_column == "paper_role":
                lines = [label_line(r) for r in rs if r["instance_id"] not in PAPER_LABEL_OMIT]
            else:
                lines = [label_line(r) for r in rs if r["annotation_flag"] != "full_frame_box"]
            with open(os.path.join(d_lbl, f"{fov}.txt"), "w") as f:
                f.writelines(lines)
            for r in rs:
                place(os.path.join(rel, r["crop_file"]),
                      os.path.join(d_obb, f"{r['instance_id']}_cat{r['votes']}.png"), args.copy)
            n_inst += len(rs)
            n_lines += len(lines)
        report[split] = (n_inst, len(by_split[split]), n_lines)
        print(f"[prepare] {split:5s}: {n_inst} instances, {len(by_split[split])} FOVs, "
              f"{n_lines} label lines -> {os.path.join(out, split)}")

    if args.split_column == "paper_role":
        if report != PAPER_COUNTS:
            print(f"[prepare] WARNING: counts {report} differ from the paper configuration "
                  f"{PAPER_COUNTS}. Check the dataset version.", file=sys.stderr)
            return 2
        print("[prepare] counts match the paper configuration (3,205 / 698 / 645 instances).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
