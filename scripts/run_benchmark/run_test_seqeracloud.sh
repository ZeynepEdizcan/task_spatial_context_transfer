#!/bin/bash

set -e

REPO_ROOT=$(git rev-parse --show-toplevel)
cd "$REPO_ROOT"

resources_test_s3=s3://openproblems-data/resources_test/task_spatial_context_transfer
publish_dir_s3="s3://openproblems-nextflow/temp/results/$(date +%Y-%m-%d_%H-%M-%S)"
query_id="whole_brain_atlas_test__astrocyte__Thalamus__Isocortex"

cat > /tmp/params.yaml << HERE
id: $query_id
input_train: $resources_test_s3/$query_id/train.anndata.zarr
input_test: $resources_test_s3/$query_id/test.anndata.zarr
input_solution: $resources_test_s3/$query_id/solution.anndata.zarr
output_state: "state.yaml"
publish_dir: $publish_dir_s3
HERE

tw launch https://github.com/openproblems-bio/task_spatial_context_transfer.git \
  --revision build/main \
  --pull-latest \
  --main-script target/nextflow/workflows/run_benchmark/main.nf \
  --workspace 53907369739130 \
  --compute-env 6TeIFgV5OY4pJCk8I0bfOh \
  --params-file /tmp/params.yaml \
  --config common/nextflow_helpers/labels_tw.config \
  --labels task_spatial_context_transfer,test
