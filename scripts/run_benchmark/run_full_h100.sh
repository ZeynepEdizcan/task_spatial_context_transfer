#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=$(git rev-parse --show-toplevel)
cd "$REPO_ROOT"

export NXF_SYNTAX_PARSER=v1
export ANNDATA_AUTO_SHARD_ZARR_V3=1

RUN_ID="${RUN_ID:-run_h100_$(date +%Y-%m-%d_%H-%M-%S)}"
PUBLISH_DIR="resources/results/${RUN_ID}"
mkdir -p resources/common resources/datasets "$PUBLISH_DIR"

echo "=== [1/3] Fetching 4 full Common Datasets anonymously from openproblems-bio/openproblems-staging ==="
uv run python - <<'PY'
import shutil
from pathlib import Path
import anndata as ad
import lamindb as ln

db = ln.DB("openproblems-bio/openproblems-staging")
datasets = [
    ("whole_brain_atlas", "wbmorNzHvsq3yUDQ0000"),
    ("ovarian_cancer_xenium", "KRRiK6AmEOORuJVW0000"),
    ("colorectal_cancer_atlas", "4KawUGShluIXdEDl0000"),
    ("spac_seq", "OMolcBz70V1z2Yly0002"),
]
for study_id, uid in datasets:
    dest = Path("resources/common") / study_id / "dataset.anndata.zarr"
    if dest.exists():
        print(f"Already present: {dest} {ad.read_zarr(dest).shape}")
        continue
    dest.parent.mkdir(parents=True, exist_ok=True)
    cached = Path(db.Artifact.get(uid).cache())
    shutil.copytree(cached, dest)
    print(f"Fetched {study_id} ({uid}) -> {dest} {ad.read_zarr(dest).shape}")
PY

echo "=== [2/3] Running process_datasets across all 4 studies (37 real queries) ==="
cat > /tmp/h100_process_datasets_params.yaml <<'EOF'
param_list:
  - id: whole_brain_atlas
    input: resources/common/whole_brain_atlas/dataset.anndata.zarr
  - id: ovarian_cancer_xenium
    input: resources/common/ovarian_cancer_xenium/dataset.anndata.zarr
  - id: colorectal_cancer_atlas
    input: resources/common/colorectal_cancer_atlas/dataset.anndata.zarr
  - id: spac_seq
    input: resources/common/spac_seq/dataset.anndata.zarr
output_state: '$id/state.yaml'
settings: '{"output_train": "$id/train.anndata.zarr", "output_test": "$id/test.anndata.zarr", "output_solution": "$id/solution.anndata.zarr"}'
publish_dir: resources/datasets
EOF

# Note: param_list uses Viash's default entrypoint (do NOT pass -entry auto here)
nextflow run . \
  -main-script target/nextflow/workflows/process_datasets/main.nf \
  -profile docker \
  -resume \
  -c scripts/run_benchmark/docker_gpu.config \
  -params-file /tmp/h100_process_datasets_params.yaml

N_STATES=$(find resources/datasets -name "state.yaml" | wc -l | tr -d ' ')
echo "Generated ${N_STATES} query datasets under resources/datasets/ (expected: 37)."
[ "$N_STATES" -eq 37 ]

echo "=== [3/3] Running run_benchmark across all 37 queries x 12 methods x 3 metrics ==="
RUN_ID="$RUN_ID" ./scripts/run_benchmark/run_full_local.sh "$@"

echo "=== Generating summary report ==="
uv run python - "$PUBLISH_DIR" <<'PY'
import json, sys, pathlib, yaml
import pandas as pd


def df_to_markdown(piv: pd.DataFrame) -> str:
    cols = [str(c) for c in piv.columns]
    header = f"| {piv.index.name or 'method'} | " + " | ".join(cols) + " |"
    sep = "|---|" + "|".join(["---:" for _ in cols]) + "|"
    body = [
        f"| {idx} | " + " | ".join(f"{float(v):.4f}" for v in row) + " |"
        for idx, row in piv.iterrows()
    ]
    return "\n".join([header, sep, *body])


pub = pathlib.Path(sys.argv[1])
runs = yaml.safe_load((pub / "results/runs.yaml").read_text())
succ = sum(1 for r in runs if r.get("status") == "succeeded")
qc_path = pub / "report/quality_control.json"
if qc_path.exists():
    qc = json.loads(qc_path.read_text())
    nz = [x for x in qc if x.get("severity_value", 0) > 0]
    qc_line = f"- **OpenProblems QC checks**: `{len(qc) - len(nz)}/{len(qc)}` severity 0\n"
else:
    qc_line = "- **OpenProblems QC checks**: `quality_control.json` not generated\n"

scores = yaml.safe_load((pub / "results/score_uns.yaml").read_text())
rows = []
for s in scores:
    ds = str(s["dataset_id"])
    study = ds.split("__")[0]
    for mid, mval in zip(s["metric_ids"], s["metric_values"]):
        val = float("nan") if mval is None else float(mval)
        rows.append({"study": study, "dataset_id": ds, "method": s["method_id"], "metric": mid, "val": val})
df = pd.DataFrame(rows)

lines = [
    f"# Full 37-Query H100 Benchmark Summary (`{pub.name}`)\n",
    f"- **Component runs**: `{succ}/{len(runs)}` succeeded",
    qc_line,
    "## Overall Mean Across All 37 Queries\n",
]
overall = df.pivot_table(index="method", columns="metric", values="val", aggfunc="mean")[["energy_distance", "rmse", "pearson_delta"]].sort_values("pearson_delta", ascending=False)
lines.append(df_to_markdown(overall))
lines.append("\n## Per-Study Mean Scores\n")
for study, g in df.groupby("study"):
    n_q = g["dataset_id"].nunique()
    lines.append(f"### `{study}` ({n_q} queries)\n")
    piv = g.pivot_table(index="method", columns="metric", values="val", aggfunc="mean")[["energy_distance", "rmse", "pearson_delta"]].sort_values("pearson_delta", ascending=False)
    lines.append(df_to_markdown(piv))
    lines.append("")

summary_path = pub / "SUMMARY.md"
summary_path.write_text("\n".join(lines) + "\n")
print(summary_path.read_text())
PY
