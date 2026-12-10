from pathlib import Path
import sys

import anndata as ad
import numpy as np

## VIASH START
par = {
    "input_train": "resources_test/task_spatial_perturbation/spac_lm_01__sgSema4b/train.anndata.zarr",
    "input_test": "resources_test/task_spatial_perturbation/spac_lm_01__sgSema4b/test.anndata.zarr",
    "input_solution": "resources_test/task_spatial_perturbation/spac_lm_01__sgSema4b/solution.anndata.zarr",
    "output": "prediction.anndata.zarr",
    "seed": 0,
    "frac": 0.5,
}
meta = {
    "name": "technical_duplicate",
    "resources_dir": str(Path(__file__).resolve().parents[2] / "shared"),
}
## VIASH END

_here = Path(__file__).resolve()
for candidate in (meta.get("resources_dir"), str(_here.parents[2] / "shared") if len(_here.parents) > 2 else None):
    if candidate and candidate not in sys.path:
        sys.path.insert(0, candidate)

from scope_method_utils import apply_cli_overrides, layer_csr, write_prediction  # noqa: E402

par = apply_cli_overrides(par)

train = ad.read_zarr(par["input_train"])
solution = ad.read_zarr(par["input_solution"])
assert train.var_names.equals(solution.var_names), "train and solution genes differ"
assert str(train.uns["query_id"]) == str(solution.uns["query_id"]), "train and solution query_id differ"

# Split the observed g-context cells into disjoint halves: T_A is the reference the metrics
# score against, T_B is the "prediction". One real sample of the perturbed population
# predicting another = the noise ceiling no method can honestly beat.
gene_ctx = np.flatnonzero(solution.obs["group"].astype(str).to_numpy() == "gene_context")
rng = np.random.default_rng(int(par["seed"]))
perm = rng.permutation(len(gene_ctx))
k = int(np.floor(float(par["frac"]) * len(gene_ctx)))
half_a, half_b = np.sort(gene_ctx[perm[:k]]), np.sort(gene_ctx[perm[k:]])
if len(half_a) < 2 or len(half_b) < 2:
    raise ValueError(f"g-context has {len(gene_ctx)} cells: too few to split into two halves")

# One T_B profile per query cell. Cycle through permutations of T_B so each cell is used
# as evenly as possible (no repeats while there are enough T_B cells).
query = np.flatnonzero(train.obs["is_query"].to_numpy().astype(bool))
n_rep = int(np.ceil(len(query) / len(half_b)))
picks = np.concatenate([rng.permutation(half_b) for _ in range(n_rep)])[: len(query)]

observed = layer_csr(train, "counts")[query].toarray().astype(np.float64)
duplicate = layer_csr(solution, "counts")[picks].toarray().astype(np.float64)

print(f"[technical_duplicate] g-context={len(gene_ctx)} -> T_A={len(half_a)} (reference), "
      f"T_B={len(half_b)} (prediction, spread over {len(query)} query cells)", flush=True)
write_prediction(
    par["output"], train, observed, duplicate, "counts", meta["name"],
    extra_uns={
        "control_mode": "technical_duplicate",
        "techdup_reference_obs": np.asarray(solution.obs_names[half_a], dtype=str),
        "techdup_seed": int(par["seed"]),
        "techdup_frac": float(par["frac"]),
    },
)
