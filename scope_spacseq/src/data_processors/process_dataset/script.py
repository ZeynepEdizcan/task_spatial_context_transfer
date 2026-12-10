"""SCOPE process_dataset: SPAC-seq lm_01 common dataset -> train / test / solution for ONE guide.

Only the SPAC-seq slide lm_01 is used (lm_02, lm_03 and perturb-FISH are excluded).
Input is the lm_01 common dataset, either a local AnnData Zarr (``--input``) or the
artifact in your LaminDB instance (``--lamin_instance`` + ``--lamin_key``).

Roles
    c*        readout / focal cell type   = Macrophage
    sender    perturbed cell type         = Non-immune cell
    guide     per-cell guide read (obs['guide'], stored as obs['control'] in the
              Lamin common dataset); it defines BOTH the control senders
              (== control label, 'sgnon-targeting') and the targeting senders.

Neighbourhood (used everywhere)
    Delaunay triangulation of all cells; two cells are neighbours when they share a
    Delaunay edge of length <= radius_um (200 um). "near X" = has >= 1 neighbour in X.

Contexts (strict, as in scope.benchmark.observed_contexts)
    d_tgt         the g-senders and every cell near a g-sender (the target domain)
    g-context     c* near >= 1 g-sender AND near NO control / other-guide sender
    control-ctx   c* near >= 1 control sender AND near NO targeting sender

Hold-out (I_hold; I_train = I minus I_hold)
    c* cells in d_tgt and c* cells near a d_tgt cell. Everything else stays in the
    tissue: non-c* cells in d_tgt (incl. the g-senders) and unannotated cells (no
    cell-type label or no guide read), which are never senders or controls.
    Control-context c* cells near d_tgt are held out and therefore not scored.

Outputs
    train      all cells except I_hold. obs['is_query'] marks control-context c* cells.
    test       the g-sender cells (the perturbation profiles a method may swap in).
    solution   control-context (= query) + g-context c* cells with measured counts;
               obs['group'] in {'control_context', 'gene_context'}. Metrics only.
"""
import argparse
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import Delaunay

## VIASH START
par = {
    "input": None,                       # local lm_01 common dataset; None -> fetch from Lamin
    "lamin_instance": None,              # e.g. "<handle>/scope"
    "lamin_key": "scope/spatial_perturbation/spac_lm_01.anndata.zarr",
    "dataset_id": "spac_lm_01",
    "query_id": "",                      # guide to hold out; "" -> first passing guide
    "sender_cell_type": "Non-immune cell",
    "readout_cell_type": "Macrophage",
    "guide_col": "guide",                # falls back to 'control' (guide read in the common dataset)
    "control_label": "sgnon-targeting",  # used only for a raw slide h5ad (common dataset has it in uns)
    "radius_um": 200.0,                  # max Delaunay edge length = neighbour distance
    "min_sender_cells": 20,
    "min_context_cells": 10,
    "output_train": "train.anndata.zarr",
    "output_test": "test.anndata.zarr",
    "output_solution": "solution.anndata.zarr",
}
meta = {"name": "process_dataset"}
## VIASH END

# Labels meaning "no confident call": never a guide, never a control; as a cell type
# they mark an unannotated cell (kept in the tissue, never a sender or control).
NULL_LABELS = {"", "nan", "none", "na", "unassigned", "unknown", "unannotated",
               "unlabeled", "ambiguous", "multiplet", "doublet"}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def apply_cli_overrides(par: dict, argv=None) -> dict:
    """``python script.py --key value`` overrides par outside viash (no-op under viash)."""
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        return par
    ap = argparse.ArgumentParser(allow_abbrev=False)
    for key, default in par.items():
        if isinstance(default, bool):
            ap.add_argument(f"--{key}", action="store_true", default=default)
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


def read_any(path) -> ad.AnnData:
    path = str(path)
    return ad.read_h5ad(path) if path.endswith(".h5ad") else ad.read_zarr(path)


def load_input(par: dict) -> tuple[ad.AnnData, str]:
    """Local file if --input is given, otherwise the artifact from the Lamin instance."""
    if par.get("input"):
        return read_any(par["input"]), str(par["input"])
    if not par.get("lamin_instance"):
        raise ValueError("give --input <lm_01 zarr> or --lamin_instance <handle>/<instance>")
    import lamindb as ln  # only needed for the Lamin route

    ln.connect(par["lamin_instance"])
    art = ln.Artifact.get(key=par["lamin_key"])
    cached = art.cache(is_run_input=False)  # read-only: records nothing against the artifact
    print(f"[lamin] {par['lamin_instance']}:{art.key} (uid={art.uid}) -> {cached}", flush=True)
    return read_any(cached), f"lamin://{par['lamin_instance']}/artifact/{art.uid}"


def delaunay_edges(xy: np.ndarray, max_len: float) -> np.ndarray:
    """Undirected Delaunay edges (i, j) with Euclidean length <= ``max_len``."""
    tri = Delaunay(xy, qhull_options="QJ")  # joggle: duplicate coordinates still get edges
    s = tri.simplices
    e = np.vstack([s[:, [0, 1]], s[:, [1, 2]], s[:, [0, 2]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    length = np.linalg.norm(xy[e[:, 0]] - xy[e[:, 1]], axis=1)
    return e[length <= max_len]


def adjacency(edges: np.ndarray, n: int) -> sp.csr_matrix:
    """Symmetric boolean adjacency matrix of an undirected edge list."""
    ones = np.ones(len(edges), dtype=np.int8)
    a = sp.coo_matrix((ones, (edges[:, 0], edges[:, 1])), shape=(n, n))
    return (a + a.T).tocsr()


def near(adj: sp.csr_matrix, mask: np.ndarray) -> np.ndarray:
    """True for cells with >= 1 graph neighbour in ``mask``."""
    return np.asarray(adj @ mask.astype(np.int32)).ravel() > 0


def is_null(values: np.ndarray) -> np.ndarray:
    return np.array([str(v).strip().lower() in NULL_LABELS for v in values], dtype=bool)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
par = apply_cli_overrides(par)

adata, source = load_input(par)
adata.obs_names_make_unique()
u = adata.uns
if "dataset_id" not in u:
    # Raw SPAC-seq slide h5ad (e.g. data/lm_01_2khvg_rl_05-11-2026.h5ad), not the common dataset:
    # add the fields the common dataset would carry. Coordinates in microns are obsm['spatial_um']
    # ('spatial' is in pixels in these files); log1p CP10k is computed from layers['counts'].
    print(f"[input] {source} has no uns['dataset_id']: treating it as the raw {par['dataset_id']} slide",
          flush=True)
    if "spatial_um" in adata.obsm:
        adata.obsm["spatial"] = np.asarray(adata.obsm["spatial_um"], dtype=np.float64)[:, :2]
    if "normalized" not in adata.layers:
        c = sp.csr_matrix(adata.layers["counts"], dtype=np.float64)
        tot = np.asarray(c.sum(axis=1)).ravel()
        n = sp.csr_matrix(sp.diags(np.divide(1e4, tot, out=np.zeros_like(tot), where=tot > 0)) @ c)
        np.log1p(n.data, out=n.data)
        adata.layers["normalized"] = n.astype(np.float32)
    u["dataset_id"] = par["dataset_id"]
    u["control_label"] = par["control_label"]
    u["normalization_id"] = "log_cp10k"
    u.setdefault("dataset_name", f"SPAC-seq slide {par['dataset_id'].removeprefix('spac_')}")
    u.setdefault("dataset_organism", "mus_musculus")
elif str(u.get("dataset_id")) != par["dataset_id"]:
    raise ValueError(f"expected dataset {par['dataset_id']!r} (SPAC-seq lm_01 only), "
                     f"got {u.get('dataset_id')!r} from {source}")
span = np.ptp(np.asarray(adata.obsm["spatial"], dtype=np.float64)[:, :2], axis=0)
print(f"[input] spatial span {span.round(1)} um (check this is microns)", flush=True)

guide_col = par["guide_col"] if par["guide_col"] in adata.obs else "control"
if guide_col not in adata.obs:
    raise KeyError(f"no guide-read column: neither {par['guide_col']!r} nor 'control' in obs")
print(f"[input] {source}: {adata.n_obs:,} cells x {adata.n_vars:,} genes; "
      f"guide read = obs[{guide_col!r}]", flush=True)

R = float(par["radius_um"])
control_label = str(u["control_label"])

ct = adata.obs["cell_type"].astype(str).to_numpy()
guide = adata.obs[guide_col].astype(str).to_numpy()
xy = np.asarray(adata.obsm["spatial"], dtype=np.float64)[:, :2]  # microns

sender = ct == par["sender_cell_type"]
readout = ct == par["readout_cell_type"]  # c*
no_celltype = is_null(ct)
if not sender.any() or not readout.any():
    raise ValueError(f"no {par['sender_cell_type']!r} or {par['readout_cell_type']!r} cells")

# ---- senders from the guide read (control precedence) ----
is_ctl_sender = sender & (guide == control_label)
targ_candidates = sender & ~is_ctl_sender & ~is_null(guide)
sender_counts = pd.Series(guide[targ_candidates]).value_counts()
library = sorted(sender_counts.index)  # every guide seen on senders ("other" exclusion)
queries = sorted(g for g, n in sender_counts.items() if n >= par["min_sender_cells"])
if not queries:
    raise ValueError(f"no guide has >= {par['min_sender_cells']} sender cells")

g = par["query_id"] or queries[0]
if g not in queries:
    raise ValueError(f"query_id {g!r} not in passing guides: {queries}")

is_targ = targ_candidates & np.isin(guide, library)
g_send = is_targ & (guide == g)
other_send = is_targ & ~g_send

# ---- Delaunay neighbourhood graph (edges <= radius_um), used everywhere ----
edges = delaunay_edges(xy, R)
adj = adjacency(edges, adata.n_obs)

# ---- target domain d_tgt and the hold-out ----
d_tgt = g_send | near(adj, g_send)                   # every cell type, g-senders included
buffer = near(adj, d_tgt) & ~d_tgt                   # neighbours of d_tgt
zone = d_tgt | buffer
holdout = zone & readout                             # I_hold: c* only

# ---- strict readout contexts ----
near_g = near(adj, g_send)
near_c = near(adj, is_ctl_sender)
near_o = near(adj, other_send)

gene_ctx = readout & near_g & ~near_c & ~near_o
ctrl_strict = readout & near_c & ~near_g & ~near_o
ctrl_ctx = ctrl_strict & ~holdout                    # must be in train to be predicted

for name, m in (("g-senders", g_send), ("control-context", ctrl_ctx), ("g-context", gene_ctx)):
    if m.sum() < par["min_context_cells"]:
        raise ValueError(f"{g}: only {int(m.sum())} {name} cells (< {par['min_context_cells']})")
assert not (gene_ctx & ~holdout).any(), "g-context cells leaked into train"
assert not (readout & d_tgt & ~holdout).any(), "c* cells in d_tgt leaked into train"
assert not (ctrl_ctx & holdout).any(), "query cells overlap the hold-out"

# ---- assemble outputs ----
counts = sp.csr_matrix(adata.layers["counts"])
normalized = sp.csr_matrix(adata.layers["normalized"])
feature = (adata.var["feature_name"].astype(str).to_numpy()
           if "feature_name" in adata.var else adata.var_names.astype(str).to_numpy())
var = pd.DataFrame({"feature_name": feature}, index=adata.var_names.astype(str))
names = adata.obs_names.astype(str)

base_uns = {
    "dataset_id": f"{par['dataset_id']}__{g}",
    "common_dataset_id": par["dataset_id"],
    "query_id": g,
    "sender_cell_type": par["sender_cell_type"],
    "readout_cell_type": par["readout_cell_type"],
    "control_label": control_label,
    "guide_col": guide_col,
    "radius_um": R,
    "neighbour_graph": "delaunay",
    "normalization_id": str(u.get("normalization_id", "log_cp10k")),
    "dataset_name": f"{u.get('dataset_name', par['dataset_id'])} — {g}",
    "dataset_organism": str(u.get("dataset_organism", "mus_musculus")),
    "source": source,
}

role = np.full(adata.n_obs, "other", dtype=object)
role[no_celltype] = "unannotated"
role[readout] = "readout"
role[ctrl_ctx] = "control_context_readout"
role[is_ctl_sender] = "control_sender"
role[other_send] = "targeting_sender"
role[g_send] = "query_sender"

# 1. train = I \ I_hold
tr = np.flatnonzero(~holdout)
train = ad.AnnData(
    layers={"counts": counts[tr], "normalized": normalized[tr]},
    obs=pd.DataFrame({
        "cell_type": ct[tr],
        "perturbation": np.where(sender[tr], guide[tr], ""),  # guide calls only on senders
        "role": pd.Categorical(role[tr]),
        "is_query": ctrl_ctx[tr],
    }, index=names[tr]),
    var=var.copy(),
    obsm={"spatial": xy[tr]},
    uns=dict(base_uns),
)

# 2. test = the g-sender profiles (also present in train; kept for donor-swap methods)
te = np.flatnonzero(g_send)
test = ad.AnnData(
    layers={"counts": counts[te], "normalized": normalized[te]},
    obs=pd.DataFrame({"cell_type": ct[te], "perturbation": guide[te]}, index=names[te]),
    var=var.copy(),
    obsm={"spatial": xy[te]},
    uns=dict(base_uns),
)

# 3. solution = measured c* in both contexts
so = np.concatenate([np.flatnonzero(ctrl_ctx), np.flatnonzero(gene_ctx)])
solution = ad.AnnData(
    layers={"counts": counts[so], "normalized": normalized[so]},
    obs=pd.DataFrame({
        "cell_type": ct[so],
        "group": pd.Categorical(np.where(ctrl_ctx[so], "control_context", "gene_context")),
    }, index=names[so]),
    var=var.copy(),
    obsm={"spatial": xy[so]},
    uns=dict(base_uns),
)

print(f"[{g}] passing guides ({len(queries)}): {queries}", flush=True)
print(f"[{g}] Delaunay: {len(edges):,} edges <= {R:g} um; d_tgt={int(d_tgt.sum()):,} cells, "
      f"{int(buffer.sum()):,} neighbour cells", flush=True)
print(f"[{g}] hold-out={int(holdout.sum()):,} c*: {int((readout & d_tgt).sum()):,} in d_tgt + "
      f"{int((readout & buffer).sum()):,} neighbours; unannotated cells kept in train: "
      f"{int((no_celltype & ~holdout).sum()):,}", flush=True)
print(f"[{g}] train={train.n_obs:,} (query={int(ctrl_ctx.sum()):,}; "
      f"{int((ctrl_strict & holdout).sum()):,} control-context c* dropped by the hold-out)  "
      f"test={test.n_obs:,} g-senders  solution={solution.n_obs:,} "
      f"(control={int(ctrl_ctx.sum()):,}, gene={int(gene_ctx.sum()):,})", flush=True)

write_zarr_v2(train, par["output_train"])
write_zarr_v2(test, par["output_test"])
write_zarr_v2(solution, par["output_solution"])
