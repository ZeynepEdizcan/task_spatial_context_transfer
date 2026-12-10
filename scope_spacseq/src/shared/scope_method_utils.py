"""
src/shared/scope_method_utils.py -- helpers shared by the SCOPE method components
(src/methods/*): CLI overrides, the Delaunay neighbour graph used by process_dataset,
and writing the prediction file defined in src/api/file_prediction.yaml.
"""
from __future__ import annotations

import argparse
import sys

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import Delaunay

VALID_SCALES = {"counts", "linear", "rate", "unit", "log1p", "log"}


def apply_cli_overrides(par: dict, argv=None) -> dict:
    """``python script.py --key value`` overrides par outside viash (no-op under viash)."""
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        return par
    ap = argparse.ArgumentParser(allow_abbrev=False)
    for key, default in par.items():
        if isinstance(default, bool):
            ap.add_argument(f"--{key}", type=lambda v: str(v).lower() in {"1", "true", "yes"},
                            nargs="?", const=True, default=default)
        elif isinstance(default, int):
            ap.add_argument(f"--{key}", type=int, default=default)
        elif isinstance(default, float):
            ap.add_argument(f"--{key}", type=float, default=default)
        else:
            ap.add_argument(f"--{key}", default=default)
    ns, unknown = ap.parse_known_args(argv)
    if unknown:
        print(f"[warn] ignoring unknown arguments: {unknown}", file=sys.stderr)
    return {**par, **vars(ns)}


def write_zarr_v2(adata: ad.AnnData, path) -> None:
    """Write AnnData as zarr *format 2*, readable by every SCOPE environment (the spatialprop
    and steamboat envs have zarr 2, which cannot read zarr-3 stores). Indices are written as
    plain strings, because older anndata refuses pandas' nullable string arrays."""
    import shutil
    import zarr
    adata.obs.index = pd.Index([str(x) for x in adata.obs_names], dtype=object)
    adata.var.index = pd.Index([str(x) for x in adata.var_names], dtype=object)
    try:
        ad.settings.allow_write_nullable_strings = True
    except Exception:
        pass
    if int(str(zarr.__version__).split(".")[0]) >= 3:
        shutil.rmtree(str(path), ignore_errors=True)
        group = zarr.open_group(str(path), mode="w", zarr_format=2)
        write_elem = getattr(getattr(ad, "io", None), "write_elem", None) or ad.experimental.write_elem
        write_elem(group, "/", adata)
    else:
        adata.write_zarr(str(path))


def to_dense(x) -> np.ndarray:
    if sp.issparse(x):
        x = x.toarray()
    return np.asarray(x, dtype=np.float64)


# --------------------------------------------------------------------------- #
# neighbourhood graph (same rule as src/data_processors/process_dataset)
# --------------------------------------------------------------------------- #
def delaunay_adjacency(xy: np.ndarray, max_len: float) -> sp.csr_matrix:
    """Symmetric adjacency of Delaunay edges no longer than ``max_len`` (microns)."""
    tri = Delaunay(np.asarray(xy, dtype=np.float64)[:, :2], qhull_options="QJ")
    s = tri.simplices
    e = np.unique(np.sort(np.vstack([s[:, [0, 1]], s[:, [1, 2]], s[:, [0, 2]]]), axis=1), axis=0)
    e = e[np.linalg.norm(xy[e[:, 0]] - xy[e[:, 1]], axis=1) <= max_len]
    a = sp.coo_matrix((np.ones(len(e), dtype=np.int8), (e[:, 0], e[:, 1])), shape=(len(xy),) * 2)
    return (a + a.T).tocsr()


def near(adj: sp.csr_matrix, mask: np.ndarray) -> np.ndarray:
    """True for cells with >= 1 graph neighbour in ``mask``."""
    return np.asarray(adj @ mask.astype(np.int32)).ravel() > 0


# --------------------------------------------------------------------------- #
# roles in train (see process_dataset)
# --------------------------------------------------------------------------- #
def train_roles(train: ad.AnnData) -> dict:
    role = train.obs["role"].astype(str).to_numpy()
    pert = train.obs["perturbation"].astype(str).to_numpy()
    ct = train.obs["cell_type"].astype(str).to_numpy()
    query_id = str(train.uns["query_id"])
    targeting = np.isin(role, ["targeting_sender", "query_sender"])
    return dict(
        role=role, perturbation=pert, cell_type=ct, query_id=query_id,
        readout=ct == str(train.uns["readout_cell_type"]),
        control_sender=role == "control_sender",
        targeting_sender=targeting,
        query_sender=targeting & (pert == query_id),
        is_query=train.obs["is_query"].to_numpy().astype(bool),
    )


# --------------------------------------------------------------------------- #
# donor swap (the counterfactual every method applies)
# --------------------------------------------------------------------------- #
def donor_picks(n_controls: int, n_donors: int, seed: int) -> np.ndarray:
    """Donor row for each control sender: uniform with replacement, fixed seed."""
    if n_donors == 0:
        raise ValueError("input_test has no g-sender profiles to swap in")
    return np.random.default_rng(seed).integers(0, n_donors, size=n_controls)


def donor_swap(matrix, control_idx: np.ndarray, donors, seed: int):
    """Copy of ``matrix`` (cells x genes) whose ``control_idx`` rows are replaced by
    randomly drawn rows of ``donors`` (g-sender profiles, same genes and scale).
    Keeps sparse input sparse."""
    picks = donor_picks(len(control_idx), donors.shape[0], seed)
    sel = np.arange(matrix.shape[0])
    sel[control_idx] = matrix.shape[0] + picks
    if sp.issparse(matrix):
        return sp.vstack([sp.csr_matrix(matrix), sp.csr_matrix(donors)]).tocsr()[sel]
    return np.vstack([np.asarray(matrix), np.asarray(donors)])[sel]


def layer_csr(adata: ad.AnnData, layer: str) -> sp.csr_matrix:
    x = adata.layers[layer]
    return x.tocsr() if sp.issparse(x) else sp.csr_matrix(x)


# --------------------------------------------------------------------------- #
# output
# --------------------------------------------------------------------------- #
def write_prediction(path: str, train: ad.AnnData, control: np.ndarray, perturbed: np.ndarray,
                     scale: str, method_id: str, extra_uns: dict | None = None) -> ad.AnnData:
    """Write the prediction for the query cells (train.obs['is_query']), in train order."""
    if scale not in VALID_SCALES:
        raise ValueError(f"prediction_scale {scale!r} not in {sorted(VALID_SCALES)}")
    q = train.obs_names[train.obs["is_query"].to_numpy().astype(bool)]
    control = np.asarray(control, dtype=np.float32)
    perturbed = np.asarray(perturbed, dtype=np.float32)
    shape = (len(q), train.n_vars)
    if control.shape != shape or perturbed.shape != shape:
        raise ValueError(f"prediction shape {control.shape}/{perturbed.shape}, expected {shape}")
    for name, m in (("control", control), ("perturbed", perturbed)):
        if not np.isfinite(m).all():
            raise ValueError(f"non-finite values in layers['{name}']")
    out = ad.AnnData(
        obs=pd.DataFrame(index=pd.Index([str(x) for x in q], dtype=object)),
        var=pd.DataFrame(index=pd.Index([str(x) for x in train.var_names], dtype=object)),
        layers={"control": control, "perturbed": perturbed},
        uns={
            "dataset_id": str(train.uns["dataset_id"]),
            "normalization_id": str(train.uns["normalization_id"]),
            "query_id": str(train.uns["query_id"]),
            "method_id": method_id,
            "prediction_scale": scale,
            **(extra_uns or {}),
        },
    )
    write_zarr_v2(out, path)
    print(f"[{method_id}] wrote {out.n_obs} query cells x {out.n_vars} genes ({scale}) -> {path}",
          flush=True)
    return out
