"""One-shot cache prebuild for the GT-train / YOLO-test baseline protocol.

Builds the shared crop-tensor cache (train/val from GT `dataset-patient`, test
from the YOLO-detected + head-aligned `dataset-patient-yolo/test`) ONCE, single
process, before the 5-way-parallel per-method workers start (avoids a torch.save
race on the shared cache files). Reads the SAME ``BASELINE_TEST_SPLIT_DIR`` /
``BINEXP_CACHE_DIR`` env vars as ``run_baseline.py``.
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

import config
import common

_TEST_OVERRIDE = os.environ.get("BASELINE_TEST_SPLIT_DIR")
if _TEST_OVERRIDE:
    config.SPLIT_DIRS["test"] = _TEST_OVERRIDE

if __name__ == "__main__":
    config.ensure_dirs()
    print(f"[prebuild] SPLIT_DIRS={config.SPLIT_DIRS}")
    print(f"[prebuild] CACHE_DIR={config.CACHE_DIR}")
    instances, datasets = common.build_datasets(config.DEFAULT)
    for split, insts in instances.items():
        print(f"[prebuild] {split}: {len(insts)} instances cached")
