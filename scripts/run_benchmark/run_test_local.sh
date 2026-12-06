#!/bin/bash

REPO_ROOT=$(git rev-parse --show-toplevel)
cd "$REPO_ROOT"

set -e

echo "Running Spatial Context Transfer benchmark on test data"
echo "  Make sure to run 'scripts/project/build_all_docker_containers.sh' first!"

TEST_QUERY_DIR="resources_test/task_spatial_context_transfer/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex"
RUN_ID="testrun_$(date +%Y-%m-%d_%H-%M-%S)"
publish_dir="temp/results/${RUN_ID}"

nextflow run . \
  -main-script target/nextflow/workflows/run_benchmark/main.nf \
  -profile docker \
  -resume \
  -with-trace "$publish_dir/trace.txt" \
  -c common/nextflow_helpers/labels_ci.config \
  --id whole_brain_atlas_test__astrocyte__Thalamus__Isocortex \
  --input_train "${TEST_QUERY_DIR}/train.anndata.zarr" \
  --input_test "${TEST_QUERY_DIR}/test.anndata.zarr" \
  --input_solution "${TEST_QUERY_DIR}/solution.anndata.zarr" \
  --output_state state.yaml \
  --publish_dir "$publish_dir"
