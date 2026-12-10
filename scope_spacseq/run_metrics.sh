#!/usr/bin/env bash
# Score every prediction of one guide with the 3 metrics and collect them in one table.
# Run from ~/SCOPE after run_methods.sh:
#     bash run_metrics.sh                      # GUIDE=sgSema4b
#     GUIDE=sgIcam1 bash run_metrics.sh
#     GUIDE=sgIcam1 N_TOP_DEG=50 bash run_metrics.sh      # top-50 instead of the top-100 DEGs
#     GUIDE=sgIcam1 GENE_SET=all bash run_metrics.sh      # all genes instead of the top DEGs
# Writes $OUT/scores_top<N>/ or $OUT/scores_all_genes/ (<method>__<metric>.json)
# and $OUT/scores_summary_top<N>.csv or $OUT/scores_summary_all_genes.csv
set -uo pipefail

GUIDE=${GUIDE:-sgSema4b}
OUT=${OUT:-results/scope_lm01/$GUIDE}
PY_SPERB=${PY_SPERB:-$HOME/.mamba/envs/sperb/bin/python}
GENE_SET=${GENE_SET:-top_deg}            # top_deg (top DEGs, default) or all
N_TOP_DEG=${N_TOP_DEG:-100}              # number of DEGs scored when GENE_SET=top_deg
METRICS="rmse energy_distance pearson_delta"
case "$GENE_SET" in
  top_deg) TAG="_top${N_TOP_DEG}" ;;
  all)     TAG="_all_genes" ;;
  *) echo "GENE_SET must be top_deg or all"; exit 1 ;;
esac

if [ ! -d src/metrics ]; then echo "Run this from ~/SCOPE"; exit 1; fi
SOL=$OUT/solution.anndata.zarr
if [ ! -d "$SOL" ]; then echo "No $SOL - run run_methods.sh for $GUIDE first"; exit 1; fi
mkdir -p "$OUT/scores$TAG" "$OUT/logs"

for pred in "$OUT"/pred_*.anndata.zarr; do
  m=$(basename "$pred" .anndata.zarr); m=${m#pred_}
  for metric in $METRICS; do
    log="$OUT/logs/metric${TAG}_${m}__${metric}.log"
    if "$PY_SPERB" "src/metrics/$metric/script.py" --input_solution "$SOL" --input_prediction "$pred" \
         --gene_set "$GENE_SET" --n_top_deg "$N_TOP_DEG" --output "$OUT/scores$TAG/${m}__${metric}.json" > "$log" 2>&1; then
      :
    else
      echo "FAILED: $m / $metric -> see $log"; tail -n 3 "$log" | sed 's/^/    /'
    fi
  done
done

# one table: rows = methods, columns = metrics
"$PY_SPERB" - "$OUT" "$TAG" "$GENE_SET" <<'PYEOF'
import json, sys
from pathlib import Path
out, tag, gene_set = Path(sys.argv[1]), sys.argv[2], sys.argv[3]; rows = {}; n_genes = set()
for f in sorted((out / f"scores{tag}").glob("*__*.json")):
    method, metric = f.stem.split("__", 1)
    d = json.loads(f.read_text())
    v = d["metric_values"][0]
    n_genes.add(d.get("n_genes"))
    rows.setdefault(method, {})[metric] = v
if not rows:
    sys.exit("no scores written - see the metric logs")
metrics = ["rmse", "energy_distance", "pearson_delta"]
order = ["technical_duplicate", "no_change"]
methods = [m for m in order if m in rows] + sorted(m for m in rows if m not in order)
lines = ["method," + ",".join(metrics)]
lines += [m + "," + ",".join("" if rows[m].get(k) is None else f"{rows[m][k]:.6g}" for k in metrics)
          for m in methods]
(out / f"scores_summary{tag}.csv").write_text("\n".join(lines) + "\n")
w = max(len(m) for m in methods) + 2
print(f"\ngene set: {gene_set}, genes scored: {', '.join(str(n) for n in sorted(n_genes, key=str))}")
print(f"{'method':<{w}}" + "".join(f"{k:>18}" for k in metrics))
for m in methods:
    vals = rows[m]
    print(f"{m:<{w}}" + "".join(f"{'null' if vals.get(k) is None else format(vals[k], '.4f'):>18}" for k in metrics))
print(f"\nlower is better: rmse, energy_distance | higher is better: pearson_delta")
print(f"table -> {out / f'scores_summary{tag}.csv'}")
PYEOF