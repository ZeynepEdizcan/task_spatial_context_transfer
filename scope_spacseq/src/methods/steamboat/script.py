from pathlib import Path
import random
import sys
import tempfile

import anndata as ad
import numpy as np
import pandas as pd
import steamboat as sf
import steamboat.tools
import torch

## VIASH START
par = {
    "input_train": "resources_test/task_spatial_perturbation/spac_lm_01__sgSema4b/train.anndata.zarr",
    "input_test": "resources_test/task_spatial_perturbation/spac_lm_01__sgSema4b/test.anndata.zarr",
    "output": "prediction.anndata.zarr",
    "max_epoch": 10000,
    "seed": 0,
    "n_neighs": 500,
    "n_heads": 20,
}
meta = {
    "name": "steamboat",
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
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
device = "cuda" if torch.cuda.is_available() else "cpu"

train = ad.read_zarr(par["input_train"])
test = ad.read_zarr(par["input_test"])
r = train_roles(train)

genes = list(train.var_names.astype(str))
xy = np.asarray(train.obsm["spatial"], dtype=np.float64)[:, :2]
X_obs = layer_csr(train, "normalized").toarray().astype(np.float32)  # log1p CP10k


def slide(X: np.ndarray):
    """One-slide AnnData + its 8-NN graph + Steamboat dataset (same graph for any X)."""
    a = ad.AnnData(X=X, obs=pd.DataFrame(index=train.obs_names.astype(str)),
                   var=pd.DataFrame(index=genes), obsm={"spatial": xy})
    sf.prep_adatas([a], n_neighs=int(par["n_neighs"]), norm=False, log1p=False)
    return a, sf.make_dataset([a], sparse_graph=True, mask_var=False, regional_obs=[])


# ---- fit on the training slide ----
base_adata, base_ds = slide(X_obs)
sf.set_random_seed(seed)
model = sf.Steamboat(genes, n_heads=int(par["n_heads"]), n_scales=2).to(device)
with tempfile.TemporaryDirectory() as log_dir:
    model.fit(
        base_ds.to(device),
        entry_masking_rate=0.1,
        feature_masking_rate=0.1,
        device=device,
        opt=torch.optim.Adam,
        opt_args={"lr": 0.1},
        loss_fun=torch.nn.MSELoss(reduction="sum"),
        max_epoch=int(par["max_epoch"]),
        stop_eps=1e-4,
        stop_tol=200,
        log_dir=log_dir,
        report_per=500,
    )

# ---- reconstruct with observed vs donor-swapped senders (same graph) ----
sf.tools.calc_obs([base_adata], base_ds, model, device=device, get_recon=True)
recon_base = np.asarray(base_adata.obsm["X_recon"], dtype=np.float32)

control_idx = np.flatnonzero(r["control_sender"])
X_cf = donor_swap(X_obs, control_idx, layer_csr(test, "normalized").toarray().astype(np.float32), seed)
cf_adata, cf_ds = slide(X_cf)
sf.tools.calc_obs([cf_adata], cf_ds, model, device=device, get_recon=True)
recon_cf = np.asarray(cf_adata.obsm["X_recon"], dtype=np.float32)

# ---- shift readout: observed + (recon after swap - recon before swap) ----
query = np.flatnonzero(r["is_query"])
control = X_obs[query]
perturbed = X_obs[query] + recon_cf[query] - recon_base[query]

print(f"[steamboat] swapped {len(control_idx)} control senders with {test.n_obs} g-sender profiles; "
      f"query={len(query)}", flush=True)
write_prediction(par["output"], train, control, perturbed, "log1p", meta["name"])
