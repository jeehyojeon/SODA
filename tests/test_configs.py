"""The documented configurations must match what the code actually runs.

    python tests/test_configs.py        (or: python -m pytest tests)
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "soda"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "ablation"))

import config  # noqa: E402


def _load_runner():
    path = os.path.join(ROOT, "experiments", "ablation", "run_ablation_tiny_hparams_stage1.py")
    spec = importlib.util.spec_from_file_location("tiny_stage1", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_headline_train_config_matches_code():
    doc = json.load(open(os.path.join(ROOT, "configs", "headline_train.json")))
    runner = _load_runner()
    eff = dataclasses.asdict(dataclasses.replace(config.DEFAULT, **runner.VARIANTS[doc["variant"]]))
    for k, v in doc["train_config"].items():
        assert eff[k] == v, f"{k}: code={eff[k]!r} configs/headline_train.json={v!r}"
    print("ok  configs/headline_train.json == TrainConfig of variant", doc["variant"])


def test_inference_operating_point():
    inf = json.load(open(os.path.join(ROOT, "configs", "inference_seed2.json")))
    assert inf["tau"] == 0.0932
    assert (inf["tier_cut_low"], inf["tier_cut_high"]) == (0.4447, 0.4931)
    assert (inf["backbone"], inf["use_cbam"], inf["img_size"], inf["det_conf"]) == ("convnext_tiny", False, 224, 0.25)
    print("ok  inference_seed2.json holds the pilot operating point")


if __name__ == "__main__":
    test_headline_train_config_matches_code()
    test_inference_operating_point()
