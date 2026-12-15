"""Select the deployment checkpoint = the seed with the LOWEST validation
Beta-Binomial NLL, identical to the P1 model-selection rule used in
``eval_two_layer.py`` (model fixed by min val NLL, never re-picked on test).

Reads every ``outputs/runs_meta/beta_seed*.json``, picks the run whose
``selection_metric_val_value`` is smallest, and copies its checkpoint to
``outputs/checkpoints/best_model.pt``.  A sidecar ``best_model.json`` records
which seed / val NLL was chosen so the choice is auditable and reproducible.

This does NOT retrain or tune anything; it only resolves the already-trained
5-seed run down to a single reproducible deployment checkpoint.
"""
from __future__ import annotations
# --- SODA release: put <repo>/soda (the core modules) on sys.path ---------
import os as _os, sys as _sys  # noqa: E402
_SODA = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "soda"))
if _SODA not in _sys.path:
    _sys.path.insert(0, _SODA)
# ---------------------------------------------------------------------------

import glob
import json
import os
import shutil

import config

CONDITION = "beta"
SELECTION_KEY = "selection_metric_val_value"  # val Beta-Binomial NLL (lower=better)


def main() -> None:
    metas = sorted(glob.glob(
        os.path.join(config.RUNS_META_DIR, f"{CONDITION}_seed*.json")))
    if not metas:
        raise SystemExit(f"no {CONDITION} runs_meta found in {config.RUNS_META_DIR}")

    runs = []
    for path in metas:
        with open(path) as f:
            m = json.load(f)
        runs.append((m["seed"], m[SELECTION_KEY], m["checkpoint_path"],
                     m.get("selection_metric", "?")))

    runs.sort(key=lambda r: r[1])  # ascending val NLL
    print(f"[select_best] {CONDITION} runs (sorted by val NLL):")
    for seed, val, _, _ in runs:
        print(f"    seed {seed}: val_nll={val:.4f}")

    best_seed, best_val, best_ckpt, metric = runs[0]
    if not os.path.exists(best_ckpt):
        raise SystemExit(f"checkpoint missing: {best_ckpt}")

    out_ckpt = os.path.join(config.CKPT_DIR, "best_model.pt")
    shutil.copyfile(best_ckpt, out_ckpt)

    sidecar = {
        "condition": CONDITION,
        "selected_seed": best_seed,
        "selection_metric": metric,
        "selection_metric_val_value": best_val,
        "source_checkpoint": best_ckpt,
        "best_model_path": out_ckpt,
        "rule": "min validation Beta-Binomial NLL (same as eval_two_layer P1)",
    }
    with open(os.path.join(config.CKPT_DIR, "best_model.json"), "w") as f:
        json.dump(sidecar, f, indent=2)

    print(f"\n[select_best] -> seed {best_seed} (val_nll={best_val:.4f})")
    print(f"[select_best] wrote {out_ckpt}")
    print(f"[select_best] wrote {os.path.join(config.CKPT_DIR, 'best_model.json')}")


if __name__ == "__main__":
    main()
