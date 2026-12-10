#!/usr/bin/env bash
# Run the SCOPE split + 6 methods + 2 control methods for ONE guide on SPAC-seq lm_01.
# Run from ~/SCOPE:
#     bash run_methods.sh                      # full training
#     QUICK=1 bash run_methods.sh              # 2 epochs each, to check everything runs
#     GUIDE=sgIcam1 bash run_methods.sh        # another guide
# Every step writes a log to $OUT/logs/<step>.log; a failing method does not stop the others.
set -uo pipefail

# ---- edit these if your paths differ ----------------------------------------
INPUT=${INPUT:-data/lm_01_2khvg_rl_05-11-2026.h5ad}   # raw lm_01 slide, or the common dataset .zarr
GUIDE=${GUIDE:-sgSema4b}
OUT=${OUT:-results/scope_lm01/$GUIDE}
PY_SPERB=${PY_SPERB:-$HOME/.mamba/envs/sperb/bin/python}
PY_CELLINA=${PY_CELLINA:-$HOME/.mamba/envs/cellina/bin/python}
PY_STEAMBOAT=${PY_STEAMBOAT:-$HOME/.mamba/envs/steamboat/bin/python}
PY_SPATIALPROP=${PY_SPATIALPROP:-$HOME/.mamba/envs/spatialprop/bin/python}
QUICK=${QUICK:-0}
# ------------------------------------------------------------------------------

if [ ! -d src/methods ] || [ ! -d src/control_methods ]; then echo "Run this from ~/SCOPE"; exit 1; fi
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-/run/opengl-driver/lib}   # GPU driver libs (as in the old run scripts)
mkdir -p "$OUT/logs"
TRAIN=$OUT/train.anndata.zarr; TEST=$OUT/test.anndata.zarr; SOL=$OUT/solution.anndata.zarr

if [ "$QUICK" = 1 ]; then
  EP_CELLINA="--max_epochs 2"; EP_STEAMBOAT="--max_epoch 20"; EP_SPATIALPROP="--epochs 2"
else
  EP_CELLINA=""; EP_STEAMBOAT=""; EP_SPATIALPROP=""
fi

declare -A STATUS
step() {  # step <name> <python> <script> [args...]
  local name=$1 py=$2 script=$3; shift 3
  echo "[$(date +%H:%M:%S)] $name ..."
  if "$py" "$script" "$@" > "$OUT/logs/$name.log" 2>&1; then
    STATUS[$name]=ok; echo "    ok"
  else
    STATUS[$name]=FAILED; echo "    FAILED -> see $OUT/logs/$name.log"; tail -n 3 "$OUT/logs/$name.log" | sed 's/^/      /'
  fi
}

# 1. split the common dataset for this guide
step process_dataset "$PY_SPERB" src/data_processors/process_dataset/script.py \
  --input "$INPUT" --query_id "$GUIDE" \
  --output_train "$TRAIN" --output_test "$TEST" --output_solution "$SOL"
if [ "${STATUS[process_dataset]}" != ok ]; then echo "Split failed; stopping."; exit 1; fi

# 2. control methods (they may read the solution)
for m in no_change technical_duplicate; do
  step "$m" "$PY_SPERB" "src/control_methods/$m/script.py" \
    --input_train "$TRAIN" --input_test "$TEST" --input_solution "$SOL" --output "$OUT/pred_$m.anndata.zarr"
done

# 3. methods (each in its own environment)
step mean_shift      "$PY_SPERB"       src/methods/mean_shift/script.py        --input_train "$TRAIN" --input_test "$TEST" --output "$OUT/pred_mean_shift.anndata.zarr"
step ct_mean_shift "$PY_SPERB" src/methods/ct_mean_shift/script.py --input_train "$TRAIN" --input_test "$TEST" --output "$OUT/pred_ct_mean_shift.anndata.zarr"
step ridge_expression "$PY_SPERB" src/methods/ridge_expression/script.py --input_train "$TRAIN" --input_test "$TEST" --output "$OUT/pred_ridge_expression.anndata.zarr"
step cellina     "$PY_CELLINA"     src/methods/cellina/script.py     --input_train "$TRAIN" --input_test "$TEST" --output "$OUT/pred_cellina.anndata.zarr" $EP_CELLINA
step steamboat   "$PY_STEAMBOAT"   src/methods/steamboat/script.py   --input_train "$TRAIN" --input_test "$TEST" --output "$OUT/pred_steamboat.anndata.zarr" $EP_STEAMBOAT
step spatialprop "$PY_SPATIALPROP" src/methods/spatialprop/script.py --input_train "$TRAIN" --input_test "$TEST" --output "$OUT/pred_spatialprop.anndata.zarr" $EP_SPATIALPROP

echo; echo "Summary for $GUIDE (outputs in $OUT):"
for k in process_dataset no_change technical_duplicate mean_shift ct_mean_shift ridge_expression cellina steamboat spatialprop; do
  printf "  %-20s %s\n" "$k" "${STATUS[$k]:-skipped}"
done
