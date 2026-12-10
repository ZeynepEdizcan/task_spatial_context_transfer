from pathlib import Path
import sys

import anndata as ad
import numpy as np

## VIASH START
par = {
    "input_train": "resources_test/task_spatial_perturbation/spac_lm_01__sgSema4b/train.anndata.zarr",
    "input_test": "resources_test/task_spatial_perturbation/spac_lm_01__sgSema4b/test.anndata.zarr",
    "output": "prediction.anndata.zarr",
    "min_cells": 30,
}
meta = {
    "name": "ct_mean_shift",
    "resources_dir": str(Path(__file__).resolve().parents[2] / "shared"),
}
## VIASH END

_here = Path(__file__).resolve()
for candidate in (meta.get("resources_dir"), str(_here.parents[2] / "shared") if len(_here.parents) > 2 else None):
    if candidate and candidate not in sys.path:
        sys.path.insert(0, candidate)

from scope_method_utils import (  # noqa: E402
    apply_cli_overrides, delaunay_adjacency, layer_csr, near, train_roles, write_prediction,
)

NULL_CELL_TYPES = {"", "nan", "none", "na", "unassigned", "unknown", "unannotated", "unlabeled"}

par = apply_cli_overrides(par)
min_cells = int(par["min_cells"])

train = ad.read_zarr(par["input_train"])
test = ad.read_zarr(par["input_test"])  # not used: the shift is measured on train, applied to the query cells

r = train_roles(train)
R = float(train.uns["radius_um"])
adj = delaunay_adjacency(np.asarray(train.obsm["spatial"], dtype=np.float64), R)
phi = layer_csr(train, "normalized")  # log1p CP10k

# Contexts with the same strict rules as process_dataset, for every cell type in train:
#   source (control) context = next to a control sender, next to no targeting sender
#   target (g) context       = next to a g-sender, next to no control sender and no other guide
near_g = near(adj, r["query_sender"])
near_c = near(adj, r["control_sender"])
near_o = near(adj, r["targeting_sender"] & ~r["query_sender"])
source = near_c & ~near_g & ~near_o
target = near_g & ~near_c & ~near_o

# Cell types compared with themselves: annotated, not the readout type, not senders
# (a sender's own guide or control state is not a response to its neighbourhood).
ct = r["cell_type"].astype(str)
senders = r["control_sender"] | r["targeting_sender"]
usable = ~r["readout"] & ~senders & ~np.isin(np.char.lower(np.char.strip(ct)), list(NULL_CELL_TYPES))

shifts, report = [], []
for c in sorted(set(ct[usable])):
    m_s = usable & (ct == c) & source
    m_t = usable & (ct == c) & target
    ok = m_s.sum() >= min_cells and m_t.sum() >= min_cells
    report.append(f"{c}: control context={int(m_s.sum())}, g-context={int(m_t.sum())}"
                  f"{'' if ok else f' (skipped, < {min_cells})'}")
    if ok:
        mean_t = np.asarray(phi[np.flatnonzero(m_t)].mean(axis=0)).ravel()
        mean_s = np.asarray(phi[np.flatnonzero(m_s)].mean(axis=0)).ravel()
        shifts.append(mean_t - mean_s)

print("[ct_mean_shift] cell types:\n  " + "\n  ".join(report), flush=True)
if shifts:
    delta = np.mean(shifts, axis=0)  # equal weight per cell type
else:
    delta = np.zeros(train.n_vars)
    print(f"[ct_mean_shift] WARNING: no cell type has >= {min_cells} cells in both contexts; "
          f"the shift is 0 (same as no_change). Lower --min_cells to use smaller cell types.", flush=True)

# Each query cell keeps its own log1p expression, plus the averaged per-cell-type shift.
query = np.flatnonzero(r["is_query"])
control = phi[query].toarray().astype(np.float64)
perturbed = np.clip(control + delta, 0.0, None)

print(f"[ct_mean_shift] {len(shifts)} cell types used; |shift| median={np.median(np.abs(delta)):.4f}; "
      f"query={len(query)}", flush=True)
write_prediction(par["output"], train, control, perturbed, "log1p", meta["name"])
