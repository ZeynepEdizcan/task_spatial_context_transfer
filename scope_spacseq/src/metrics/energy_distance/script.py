from pathlib import Path
import sys

import anndata as ad

## VIASH START
par = {
    "input_solution": "resources_test/task_spatial_perturbation/spac_lm_01__sgSema4b/solution.anndata.zarr",
    "input_prediction": "resources_test/task_spatial_perturbation/spac_lm_01__sgSema4b/prediction.anndata.zarr",
    "output": "score.json",
    "target_sum": "auto",
    "gene_set": "top_deg",
    "n_top_deg": 50,
    "min_detection": 0.1,
    "max_padj": 0.05,
    "min_abs_lfc": 0.25,
    "pca": True,
    "n_comps": 20,
    "random_state": 0,
}
meta = {
    "name": "energy_distance",
    "resources_dir": str(Path(__file__).resolve().parents[2] / "shared"),
}
## VIASH END

# viash: everything sits in meta["resources_dir"]; local runs: src/shared holds the helpers.
_here = Path(__file__).resolve()
for candidate in (meta.get("resources_dir"), str(_here.parents[2] / "shared") if len(_here.parents) > 2 else None):
    if candidate and candidate not in sys.path:
        sys.path.insert(0, candidate)

from scope_metric_utils import apply_cli_overrides, evaluate_predictions, write_scores  # noqa: E402

par = apply_cli_overrides(par)

solution = ad.read_zarr(par["input_solution"])
prediction = ad.read_zarr(par["input_prediction"])
scores = evaluate_predictions(
    solution,
    prediction,
    metrics_to_compute=("energy_distance",),
    target_sum=par["target_sum"],
    gene_set=par["gene_set"],
    n_top_deg=par["n_top_deg"],
    min_detection=par["min_detection"],
    max_padj=par["max_padj"],
    min_abs_lfc=par["min_abs_lfc"],
    pca=par["pca"],
    n_comps=par["n_comps"],
    random_state=par["random_state"],
)

# score.json (strict JSON, NaN -> null) or score.anndata.zarr, chosen by the output name
write_scores(par["output"], prediction, scores, ["energy_distance"])
