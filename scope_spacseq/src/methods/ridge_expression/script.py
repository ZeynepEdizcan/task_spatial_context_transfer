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
    "seed": 0,
}
meta = {
    "name": "ridge_expression",
    "resources_dir": str(Path(__file__).resolve().parents[2] / "shared"),
}
## VIASH END

_here = Path(__file__).resolve()
for candidate in (meta.get("resources_dir"), str(_here.parents[2] / "shared") if len(_here.parents) > 2 else None):
    if candidate and candidate not in sys.path:
        sys.path.insert(0, candidate)

from scope_method_utils import (  # noqa: E402
    apply_cli_overrides, delaunay_adjacency, donor_swap, layer_csr, train_roles, write_prediction,
)

ALPHAS = np.logspace(-5, 2, 15)
CHUNK = 8192


# --------------------------------------------------------------------------- #
# ridge regression from sufficient statistics, penalty tuned on a validation split
# (from task_spatial_context_transfer/src/methods/ridge_expression)
# --------------------------------------------------------------------------- #
class Moments:
    def __init__(self, n_features: int, n_targets: int):
        self.n = 0
        self.x = np.zeros(n_features, dtype=np.float64)
        self.y = np.zeros(n_targets, dtype=np.float64)
        self.yy = np.zeros(n_targets, dtype=np.float64)
        self.xx = np.zeros((n_features, n_features), dtype=np.float64)
        self.xy = np.zeros((n_features, n_targets), dtype=np.float64)

    def add(self, x: np.ndarray, y: np.ndarray) -> None:
        self.n += len(x)
        self.x += x.sum(axis=0)
        self.y += y.sum(axis=0)
        self.yy += (y**2).sum(axis=0)
        self.xx += x.T @ x
        self.xy += x.T @ y


def fit_ridge_coefficients(tr: Moments, val: Moments) -> tuple[np.ndarray, float]:
    mean_x, mean_y = tr.x / tr.n, tr.y / tr.n
    cov = tr.xx / tr.n - np.outer(mean_x, mean_x)
    scale = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    scale[scale < 1e-8] = 1.0
    cov = cov / np.outer(scale, scale)
    cross = (tr.xy / tr.n - np.outer(mean_x, mean_y)) / scale[:, None]
    values, vectors = np.linalg.eigh(cov)
    projected = vectors.T @ cross
    n = val.n
    v_mean_x = (val.x / n - mean_x) / scale
    v_xx = (
        val.xx / n
        - np.outer(val.x / n, mean_x)
        - np.outer(mean_x, val.x / n)
        + np.outer(mean_x, mean_x)
    ) / np.outer(scale, scale)
    v_xy = (val.xy / n - np.outer(mean_x, val.y / n)) / scale[:, None] - np.outer(v_mean_x, mean_y)
    v_yy = val.yy / n - 2.0 * mean_y * (val.y / n) + mean_y**2
    rot_xx = vectors.T @ v_xx @ vectors
    rot_xy = vectors.T @ v_xy
    errors = [
        float((v_yy - 2.0 * (w * rot_xy).sum(axis=0) + (w * (rot_xx @ w)).sum(axis=0)).mean())
        for w in (projected / (np.clip(values, 0.0, None) + a)[:, None] for a in ALPHAS)
    ]
    best = int(np.argmin(errors))
    weights = vectors @ (projected / (np.clip(values, 0.0, None) + ALPHAS[best])[:, None])
    return weights / scale[:, None], float(ALPHAS[best])


def train_validation_split(candidates: np.ndarray, seed: int, val_fraction: float = 0.1):
    """Deterministic 90/10 split (same rule as the reference's spatial_context_utils)."""
    candidates = np.asarray(candidates, dtype=np.int64)
    if len(candidates) < 2:
        return candidates, candidates
    perm = np.random.default_rng(seed).permutation(len(candidates))
    n_val = min(max(1, int(round(len(candidates) * val_fraction))), len(candidates) - 1)
    return np.sort(candidates[perm[n_val:]]), np.sort(candidates[perm[:n_val]])


def row_normalize(graph: sp.csr_matrix) -> sp.csr_matrix:
    """Equal weight per neighbour; cells without neighbours keep an empty row."""
    graph = graph.tocsr().astype(np.float32, copy=True)
    sums = np.asarray(graph.sum(axis=1)).ravel()
    inv = np.divide(1.0, sums, out=np.zeros_like(sums), where=sums > 0)
    graph.data *= np.repeat(inv, np.diff(graph.indptr))
    return graph


def neighbour_mean(weights: sp.csr_matrix, rows: np.ndarray, phi: sp.csr_matrix) -> np.ndarray:
    return (weights[rows] @ phi).toarray().astype(np.float64)


# --------------------------------------------------------------------------- #
par = apply_cli_overrides(par)
seed = int(par["seed"])

train = ad.read_zarr(par["input_train"])
test = ad.read_zarr(par["input_test"])
r = train_roles(train)

phi = layer_csr(train, "normalized").astype(np.float32)        # log1p CP10k
graph = delaunay_adjacency(np.asarray(train.obsm["spatial"], dtype=np.float64), float(train.uns["radius_um"]))
weights = row_normalize(graph)
has_nb = np.diff(graph.indptr) > 0

# 1. fit f: mean neighbour expression -> own expression, on the training Macrophages
candidates = np.flatnonzero(r["readout"] & has_nb)
tr_idx, val_idx = train_validation_split(candidates, seed)
moments = []
for split_rows in (tr_idx, val_idx):
    m = Moments(train.n_vars, train.n_vars)
    for start in range(0, len(split_rows), CHUNK):
        ch = split_rows[start : start + CHUNK]
        m.add(neighbour_mean(weights, ch, phi), phi[ch].toarray().astype(np.float64))
    moments.append(m)
coef, alpha = fit_ridge_coefficients(*moments)

# 2. donor swap: control senders get g-sender profiles (log1p CP10k), same graph
control_idx = np.flatnonzero(r["control_sender"])
phi_cf = donor_swap(phi, control_idx, layer_csr(test, "normalized").astype(np.float32), seed)

# 3. shift readout: own expression + f(neighbours after swap) - f(neighbours before)
query = np.flatnonzero(r["is_query"])
y_own = phi[query].toarray().astype(np.float64)
shift = (neighbour_mean(weights, query, phi_cf) - neighbour_mean(weights, query, phi)) @ coef
shift[~has_nb[query]] = 0.0

print(f"[ridge_expression] fit on {len(tr_idx)} Macrophages (validation {len(val_idx)}), alpha={alpha:.3g}; "
      f"swapped {len(control_idx)} control senders; query={len(query)}, "
      f"mean |shift|={np.abs(shift).mean():.4f}", flush=True)
write_prediction(par["output"], train, y_own, y_own + shift, "log1p", meta["name"])
