from pathlib import Path
import sys

import anndata as ad
import numpy as np
import scipy.sparse as sp

## VIASH START
par = {
    "input_train": "resources_test/task_spatial_perturbation/spac_lm_01__sgSema4b/train.anndata.zarr",
    "input_test": "resources_test/task_spatial_perturbation/spac_lm_01__sgSema4b/test.anndata.zarr",
    "output": "prediction.anndata.zarr",
}
meta = {
    "name": "mean_shift",
    "resources_dir": str(Path(__file__).resolve().parents[2] / "shared"),
}
## VIASH END

_here = Path(__file__).resolve()
for candidate in (meta.get("resources_dir"), str(_here.parents[2] / "shared") if len(_here.parents) > 2 else None):
    if candidate and candidate not in sys.path:
        sys.path.insert(0, candidate)

from scope_method_utils import (  # noqa: E402
    apply_cli_overrides, delaunay_adjacency, near, train_roles, write_prediction,
)

NULL_CELL_TYPES = {"", "nan", "none", "na", "unassigned", "unknown", "unannotated", "unlabeled"}

par = apply_cli_overrides(par)

train = ad.read_zarr(par["input_train"])
test = ad.read_zarr(par["input_test"])  # not used: the shift is measured on train, applied to the query cells

r = train_roles(train)
R = float(train.uns["radius_um"])
adj = delaunay_adjacency(np.asarray(train.obsm["spatial"], dtype=np.float64), R)

# Held-out (target) context d_tgt = the g-senders and their Delaunay neighbours (edges <= R),
# rebuilt on the training cells. Its Macrophages were held out, so the cells left there are
# other cell types: they carry the context's shift without revealing the readout's response.
d_tgt = r["query_sender"] | near(adj, r["query_sender"])
annotated = ~np.isin(np.char.lower(np.char.strip(r["cell_type"].astype(str))), list(NULL_CELL_TYPES))
in_target = d_tgt & annotated & ~r["query_sender"]   # the g-senders' own expression is not a response
rest = ~d_tgt & annotated                            # all other annotated training cells
if in_target.sum() == 0 or rest.sum() == 0:
    raise ValueError(f"empty group: target context={int(in_target.sum())}, rest={int(rest.sum())} cells")

counts = train.layers["counts"]
counts = counts.tocsr() if sp.issparse(counts) else sp.csr_matrix(counts)
t_mean = np.asarray(counts[np.flatnonzero(in_target)].mean(axis=0)).ravel()
r_mean = np.asarray(counts[np.flatnonzero(rest)].mean(axis=0)).ravel()
delta = np.log2((t_mean + 1e-8) / (r_mean + 1e-8))  # per-gene log2 fold change, target context vs rest

# Each query cell keeps its own expression, shifted by that fold change.
query = np.flatnonzero(r["is_query"])
control = counts[query].toarray().astype(np.float64)                     # observed counts
perturbed = np.clip((control + 1.0) * (2.0 ** delta) - 1.0, 0.0, None)   # shifted counts

print(f"[mean_shift] target context={int(in_target.sum())} cells, rest={int(rest.sum())} cells; "
      f"|log2 FC| median={np.median(np.abs(delta)):.3f}; query={len(query)}", flush=True)
write_prediction(par["output"], train, control, perturbed, "counts", meta["name"])
