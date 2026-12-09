#!/usr/bin/env python3
"""Run `process_dataset`, both controls, all 4 fast CPU methods, and all 3 metrics across every query of a Common Dataset Zarr."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ.setdefault("ANNDATA_AUTO_SHARD_ZARR_V3", "1")

import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CONTROLS = ("technical_duplicate", "no_change")
CPU_METHODS = ("mean_shift", "ct_mean_shift", "ridge_expression", "ridge_composition")
METRICS = ("energy_distance", "rmse", "pearson_delta")


def run_step(script: Path, args: list[str]) -> None:
    subprocess.run([sys.executable, str(script), *args], check=True, cwd=REPO)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--common-zarr", type=Path, required=True, help="Path to Common Dataset .anndata.zarr")
    parser.add_argument("--work-dir", type=Path, required=True, help="Scratch directory for per-query Zarrs and predictions")
    parser.add_argument("--summary-out", type=Path, required=True, help="Output directory for CSV/Markdown score tables")
    parser.add_argument("--queries", nargs="*", help="Optional subset of query_ids to run (defaults to all)")
    parser.add_argument("--keep-datasets", action="store_true", help="Keep generated train/test/solution Zarr triples")
    args = parser.parse_args()

    t0 = time.time()
    common = ad.read_zarr(args.common_zarr)
    study_id = str(common.uns["study_id"])
    queries = json.loads(str(common.uns["queries_json"]))
    if args.queries:
        wanted = set(args.queries)
        queries = [q for q in queries if q["query_id"] in wanted]
    if not queries:
        raise ValueError("No matching queries selected")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.summary_out.mkdir(parents=True, exist_ok=True)

    all_runners = [
        *((c, REPO / "src" / "control_methods" / c / "script.py", True) for c in CONTROLS),
        *((m, REPO / "src" / "methods" / m / "script.py", False) for m in CPU_METHODS),
    ]

    records: list[dict[str, object]] = []
    for idx, q in enumerate(queries, 1):
        qid = str(q["query_id"])
        q_start = time.time()
        print(f"\n=== [{idx}/{len(queries)}] {study_id}__{qid} ===", flush=True)
        q_dir = args.work_dir / f"{study_id}__{qid}"
        if q_dir.exists():
            shutil.rmtree(q_dir)
        q_dir.mkdir(parents=True, exist_ok=True)

        tr_p = q_dir / "train.anndata.zarr"
        te_p = q_dir / "test.anndata.zarr"
        so_p = q_dir / "solution.anndata.zarr"
        run_step(
            REPO / "src" / "data_processors" / "process_dataset" / "script.py",
            [
                "--input", str(args.common_zarr),
                "--query_id", qid,
                "--output_train", str(tr_p),
                "--output_test", str(te_p),
                "--output_solution", str(so_p),
            ],
        )

        sol_ad = ad.read_zarr(so_p)
        pop = sol_ad.obs["population"].astype(str).to_numpy()
        n_src = int((pop == "source").sum())
        n_tgt = int((pop == "target").sum())
        eval_secs = ",".join(sorted(set(sol_ad.obs["section_id"].astype(str))))

        for m_name, script, is_ctrl in all_runners:
            pred_p = q_dir / f"{m_name}.prediction.anndata.zarr"
            m_args = ["--input_train", str(tr_p), "--input_test", str(te_p), "--output", str(pred_p)]
            if is_ctrl:
                m_args.extend(["--input_solution", str(so_p)])
            run_step(script, m_args)

            m_scores: dict[str, float] = {}
            for metric in METRICS:
                sc_p = q_dir / f"{m_name}.{metric}.score.json"
                run_step(
                    REPO / "src" / "metrics" / metric / "script.py",
                    ["--input_solution", str(so_p), "--input_prediction", str(pred_p), "--output", str(sc_p)],
                )
                payload = json.loads(sc_p.read_text())
                for mid, mval in zip(payload["metric_ids"], payload["metric_values"]):
                    m_scores[mid] = float("nan") if mval is None else float(mval)

            records.append(
                {
                    "study_id": study_id,
                    "query_id": qid,
                    "cell_type": str(q["cell_type"]),
                    "source": str(q["source"]),
                    "target": str(q["target"]),
                    "enriched_niche": str(q.get("enriched_niche", "")),
                    "sections": eval_secs,
                    "n_source": n_src,
                    "n_target": n_tgt,
                    "method_id": m_name,
                    **m_scores,
                }
            )
            shutil.rmtree(pred_p, ignore_errors=True)

        if not args.keep_datasets:
            shutil.rmtree(q_dir, ignore_errors=True)
        print(f"Finished {qid} in {time.time() - q_start:.1f}s", flush=True)

    df = pd.DataFrame(records)
    csv_path = args.summary_out / f"{study_id}_fast_scores_per_query.csv"
    df.to_csv(csv_path, index=False)

    method_order = [r[0] for r in all_runners]
    agg_mean = df.groupby("method_id")[list(METRICS)].mean().reindex(method_order)
    agg_med = df.groupby("method_id")[list(METRICS)].median().reindex(method_order)
    agg_mean.to_csv(args.summary_out / f"{study_id}_fast_scores_mean.csv")
    agg_med.to_csv(args.summary_out / f"{study_id}_fast_scores_median.csv")

    print(f"\n=== {study_id} Fast Benchmark Mean Across {len(queries)} Queries ({time.time() - t0:.1f}s) ===")
    print(agg_mean.to_string(float_format=lambda v: f"{v:.4f}"))
    print(f"\n=== {study_id} Fast Benchmark Median Across {len(queries)} Queries ===")
    print(agg_med.to_string(float_format=lambda v: f"{v:.4f}"))

    for ct_name, g_ct in df.groupby("cell_type"):
        n_q_ct = g_ct["query_id"].nunique()
        piv_ct = g_ct.groupby("method_id")[list(METRICS)].median().reindex(method_order)
        print(f"\n--- {ct_name} Median ({n_q_ct} queries) ---")
        print(piv_ct.to_string(float_format=lambda v: f"{v:.4f}"))

    nan_count = int(df[list(METRICS)].isna().sum().sum())
    if nan_count > 0:
        raise RuntimeError(f"Found {nan_count} NaN metric entries in {csv_path}!")
    print(f"\nSaved per-query and aggregate tables to {args.summary_out} (0 NaNs).", flush=True)


if __name__ == "__main__":
    main()
