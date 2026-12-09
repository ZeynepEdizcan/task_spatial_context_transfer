#!/usr/bin/env python3
"""Run `process_dataset`, controls, CPU baselines, and metrics natively without Docker.

Also generates `resources_test/task_spatial_context_transfer/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/`
so Viash component tests (`viash ns test`) have valid `train`, `test`, `solution`, and `prediction` Zarr stores.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

os.environ.setdefault("ANNDATA_AUTO_SHARD_ZARR_V3", "1")

import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
COMMON_ZARR = REPO / "resources_test" / "common" / "whole_brain_atlas_test" / "dataset.anndata.zarr"
QUERY_ID = "astrocyte__Thalamus__Isocortex"
TASK_TEST_DIR = REPO / "resources_test" / "task_spatial_context_transfer" / f"whole_brain_atlas_test__{QUERY_ID}"
OUT_DIR = REPO / "temp" / "poc_smoke"

CONTROLS = ("technical_duplicate", "no_change")
CPU_METHODS = ("mean_shift", "ct_mean_shift", "ridge_expression", "ridge_composition")
METRICS = ("energy_distance", "rmse", "pearson_delta")


def run_step(script: Path, args: list[str]) -> None:
    cmd = [sys.executable, str(script), *args]
    subprocess.run(cmd, check=True, cwd=REPO)


def main() -> None:
    if not COMMON_ZARR.exists():
        raise FileNotFoundError(
            f"Missing {COMMON_ZARR}; sync from LaminDB (`JXXl6AKBD6hBfyaS0000`) first."
        )
    if TASK_TEST_DIR.exists():
        shutil.rmtree(TASK_TEST_DIR)
    TASK_TEST_DIR.mkdir(parents=True, exist_ok=True)
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_p = TASK_TEST_DIR / "train.anndata.zarr"
    test_p = TASK_TEST_DIR / "test.anndata.zarr"
    sol_p = TASK_TEST_DIR / "solution.anndata.zarr"

    print("== 1. Running process_dataset ==", flush=True)
    run_step(
        REPO / "src" / "data_processors" / "process_dataset" / "script.py",
        [
            "--input", str(COMMON_ZARR),
            "--query_id", QUERY_ID,
            "--output_train", str(train_p),
            "--output_test", str(test_p),
            "--output_solution", str(sol_p),
        ],
    )

    rows = []
    all_runners = [
        *((c, REPO / "src" / "control_methods" / c / "script.py", True) for c in CONTROLS),
        *((m, REPO / "src" / "methods" / m / "script.py", False) for m in CPU_METHODS),
    ]
    for name, script, is_ctrl in all_runners:
        print(f"== 2. Running {'control' if is_ctrl else 'method'}: {name} ==", flush=True)
        pred_p = OUT_DIR / f"{name}.prediction.anndata.zarr"
        args = ["--input_train", str(train_p), "--input_test", str(test_p), "--output", str(pred_p)]
        if is_ctrl:
            args.extend(["--input_solution", str(sol_p)])
        run_step(script, args)
        if name == "ridge_expression":
            shutil.copytree(pred_p, TASK_TEST_DIR / "prediction.anndata.zarr")

        for metric in METRICS:
            score_p = OUT_DIR / f"{name}.{metric}.score.json"
            run_step(
                REPO / "src" / "metrics" / metric / "script.py",
                ["--input_solution", str(sol_p), "--input_prediction", str(pred_p), "--output", str(score_p)],
            )
            payload = json.loads(score_p.read_text())
            if name == "ridge_expression" and metric == "energy_distance":
                shutil.copy2(score_p, TASK_TEST_DIR / "score.json")
            for mid, mval in zip(payload["metric_ids"], payload["metric_values"]):
                rows.append({"method_id": name, "metric_id": mid, "value": mval})

    df = pd.DataFrame(rows).pivot(index="method_id", columns="metric_id", values="value")
    df = df.loc[[r[0] for r in all_runners], list(METRICS)]
    print("\n=== Smoke Benchmark Score Table (whole_brain_atlas_test) ===")
    print(df.to_string(float_format=lambda v: f"{v:.5f}"))

    # Sanity check: technical_duplicate beats no_change on every metric
    assert df.loc["technical_duplicate", "energy_distance"] < df.loc["no_change", "energy_distance"]
    assert df.loc["technical_duplicate", "rmse"] < df.loc["no_change", "rmse"]
    assert df.loc["technical_duplicate", "pearson_delta"] > df.loc["no_change", "pearson_delta"]
    print("\nAll control bracketing checks passed!", flush=True)


if __name__ == "__main__":
    main()
