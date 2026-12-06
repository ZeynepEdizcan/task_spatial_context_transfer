#!/bin/bash

set -e

REPO_ROOT=$(git rev-parse --show-toplevel)
cd "$REPO_ROOT"

cat > /tmp/params.yaml << 'HERE'
input_states: s3://openproblems-data/resources/datasets/**/state.yaml
rename_keys: 'input:output_dataset'
output_state: '$id/state.yaml'
settings: '{"output_train": "$id/train.anndata.zarr", "output_test": "$id/test.anndata.zarr", "output_solution": "$id/solution.anndata.zarr"}'
publish_dir: s3://openproblems-data/resources/task_spatial_context_transfer/datasets/
HERE

tw launch https://github.com/openproblems-bio/task_spatial_context_transfer.git \
  --revision build/main \
  --pull-latest \
  --main-script target/nextflow/workflows/process_datasets/main.nf \
  --workspace 53907369739130 \
  --compute-env 6TeIFgV5OY4pJCk8I0bfOh \
  --params-file /tmp/params.yaml \
  --entry-name auto \
  --config common/nextflow_helpers/labels_tw.config \
  --labels task_spatial_context_transfer,process_datasets
