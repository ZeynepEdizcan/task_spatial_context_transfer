from pathlib import Path
import random
import sys

import anndata as ad
import cellina
from cellina._spatial_utils import compute_spatial_features, spatial_neighbors
import numpy as np
import pandas as pd
import scvi
import torch

## VIASH START
par = {
    "input_train": "resources_test/task_spatial_perturbation/spac_lm_01__sgSema4b/train.anndata.zarr",
    "input_test": "resources_test/task_spatial_perturbation/spac_lm_01__sgSema4b/test.anndata.zarr",
    "output": "prediction.anndata.zarr",
    "max_epochs": 200,
    "seed": 0,
    "graph_bandwidth_um": 200.0,
    "graph_max_neighbors": 200,
}
meta = {
    "name": "cellina",
    "resources_dir": str(Path(__file__).resolve().parents[2] / "shared"),
}
## VIASH END

_here = Path(__file__).resolve()
for candidate in (meta.get("resources_dir"), str(_here.parents[2] / "shared") if len(_here.parents) > 2 else None):
    if candidate and candidate not in sys.path:
        sys.path.insert(0, candidate)

from scope_method_utils import (  # noqa: E402
    apply_cli_overrides, donor_swap, layer_csr, train_roles, write_prediction,
)

par = apply_cli_overrides(par)
seed = int(par["seed"])
if hasattr(cellina, "seed_everything"):
    cellina.seed_everything(seed)
else:
    scvi.settings.seed = seed
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")

train = ad.read_zarr(par["input_train"])
test = ad.read_zarr(par["input_test"])
r = train_roles(train)

counts = layer_csr(train, "counts")
lognorm = layer_csr(train, "normalized")  # log1p CP10k

fit_adata = ad.AnnData(
    X=counts.astype(np.float32),
    obs=pd.DataFrame({"cell_type": pd.Categorical(r["cell_type"])}, index=train.obs_names.astype(str)),
    var=pd.DataFrame(index=train.var_names.astype(str)),
    layers={"counts": counts.astype(np.float32), "lognorm": lognorm.astype(np.float32)},
    obsm={"spatial": np.asarray(train.obsm["spatial"], dtype=np.float64)[:, :2]},
)

# Gaussian spatial graph on the training cells (held-out cells are not in train, so no masking)
spatial_neighbors(fit_adata, bandwidth=float(par["graph_bandwidth_um"]), cutoff=0.1,
                  max_neighbours=int(par["graph_max_neighbors"]), kernel="gaussian",
                  standardize=False, spatial_key="spatial", key_added="spatial")
compute_spatial_features(fit_adata, connectivity_key="spatial_connectivities",
                         obsm_key="spatial_x", layer="lognorm")

cellina.Cellina.setup_anndata(fit_adata, spatial_obsm_key="spatial_x", batch_key=None,
                              labels_key="cell_type", domains_key=None, layer="counts")
model = cellina.Cellina(
    fit_adata,
    n_latent=64,
    n_layers=2,
    classifier_lambda=1.0,
    discriminator_lambda=0.0,  # no tissue-domain column in SCOPE
    gene_likelihood="nb",
    use_observed_lib_size=True,
)

perm = np.random.default_rng(seed).permutation(train.n_obs)
n_val = max(1, int(round(0.1 * train.n_obs)))
val_idx, tr_idx = np.sort(perm[:n_val]), np.sort(perm[n_val:])
model.train(
    max_epochs=int(par["max_epochs"]),
    batch_size=min(2048, max(32, len(tr_idx))),
    check_val_every_n_epoch=1,
    early_stopping=True,
    early_stopping_patience=10,
    early_stopping_monitor="vae_loss_validation",
    accelerator="gpu" if torch.cuda.is_available() else "cpu",
    devices=1,
    enable_checkpointing=False,
    enable_progress_bar=False,
    datasplitter_kwargs={"external_indexing": [tr_idx, val_idx, np.empty(0, dtype=np.int64)]},
    plan_kwargs={"lr": 1e-3, "normalize_losses": True},
)

# Donor swap: control senders -> sampled g-sender profiles (log1p CP10k), re-aggregate context
control_idx = np.flatnonzero(r["control_sender"])
fit_adata.layers["lognorm_cf"] = donor_swap(lognorm, control_idx, layer_csr(test, "normalized"), seed).astype(np.float32)
compute_spatial_features(fit_adata, connectivity_key="spatial_connectivities",
                         obsm_key="spatial_x_cf", layer="lognorm_cf")

query = np.flatnonzero(r["is_query"])
control = model.get_normalized_expression(adata=fit_adata, indices=query, batch_size=2048,
                                          library_size=1e4)
perturbed = model.get_perturbed_expression(adata=fit_adata, indices=query, batch_size=2048,
                                           spatial_obsm_key="spatial_x_cf", library_size=1e4)

print(f"[cellina] swapped {len(control_idx)} control senders with {test.n_obs} g-sender profiles; "
      f"query={len(query)}", flush=True)
write_prediction(par["output"], train, np.asarray(control), np.asarray(perturbed), "rate", meta["name"])
