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
}
meta = {
    "name": "no_change",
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
test = ad.read_zarr(par["input_test"])
assert train.var_names.equals(test.var_names), "train and test genes differ"
assert str(train.uns["query_id"]) == str(test.uns["query_id"]), "train and test query_id differ"

# No change: every query cell keeps its observed counts, with or without the swap.
query = np.flatnonzero(train.obs["is_query"].to_numpy().astype(bool))
observed = layer_csr(train, "counts")[query].toarray().astype(np.float64)

write_prediction(par["output"], train, observed, observed.copy(), "counts", meta["name"],
                 extra_uns={"control_mode": "no_change"})
