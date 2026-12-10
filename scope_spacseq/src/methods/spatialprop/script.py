from dataclasses import dataclass
from pathlib import Path
import random
import sys

import anndata as ad
import numpy as np
import scipy.sparse as sp
import torch

## VIASH START
par = {
    "input_train": "resources_test/task_spatial_perturbation/spac_lm_01__sgSema4b/train.anndata.zarr",
    "input_test": "resources_test/task_spatial_perturbation/spac_lm_01__sgSema4b/test.anndata.zarr",
    "output": "prediction.anndata.zarr",
    "epochs": 100,
    "seed": 0,
    "graph_max_edge_um": 200.0,
}
meta = {
    "name": "spatialprop",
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


# --------------------------------------------------------------------------- #
# two-hop subgraphs (from task_spatial_context_transfer/src/methods/spatialprop)
# --------------------------------------------------------------------------- #
def _ranges(start: np.ndarray, size: np.ndarray) -> np.ndarray:
    if not len(size):
        return np.empty(0, dtype=np.int64)
    shift = np.repeat(start - np.concatenate([[0], np.cumsum(size)[:-1]]), size)
    return np.arange(size.sum()) + shift


@dataclass
class Subgraphs:
    nodes: np.ndarray
    node_start: np.ndarray
    center: np.ndarray
    edges: np.ndarray
    edge_start: np.ndarray

    def __len__(self) -> int:
        return len(self.center)

    def sizes(self) -> np.ndarray:
        return np.diff(self.node_start)

    def batch(self, rows: np.ndarray):
        sizes = self.sizes()[rows]
        node_idx = _ranges(self.node_start[rows], sizes)
        offset = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        edge_sizes = np.diff(self.edge_start)[rows]
        edge_idx = _ranges(self.edge_start[rows], edge_sizes)
        edges = self.edges[:, edge_idx] + np.repeat(offset, edge_sizes)
        return self.nodes[node_idx], edges, np.repeat(np.arange(len(rows)), sizes), self.center[rows]


def extract_subgraphs(graph: sp.csr_matrix, centers: np.ndarray) -> Subgraphs:
    n = graph.shape[0]
    binary = sp.csr_matrix((np.ones(graph.nnz, dtype=np.int32), graph.indices, graph.indptr), shape=graph.shape)
    with_self = (binary + sp.identity(n, dtype=np.int32, format="csr")).tocsr()
    reach = (with_self[centers] @ with_self).tocsr()
    reach.sort_indices()
    owner = np.repeat(np.arange(len(centers)), np.diff(reach.indptr))
    nodes = reach.indices.astype(np.int64)
    sizes = np.bincount(owner, minlength=len(centers))
    node_start = np.concatenate([[0], np.cumsum(sizes)])
    keys = owner * n + nodes
    center = np.searchsorted(keys, np.arange(len(centers)) * n + centers) - node_start[:-1]

    degree = np.diff(with_self.indptr)[nodes]
    edge_owner = np.repeat(owner, degree)
    neighbor = with_self.indices[_ranges(with_self.indptr[nodes].astype(np.int64), degree)]
    local_u = np.repeat(np.arange(len(nodes)) - node_start[owner], degree)
    wanted = edge_owner * n + neighbor
    pos = np.minimum(np.searchsorted(keys, wanted), max(len(keys) - 1, 0))
    found = (len(keys) > 0) & (keys[pos] == wanted)
    local_v = pos[found] - node_start[edge_owner[found]]
    edges = np.stack([local_u[found], local_v]) if found.any() else np.empty((2, 0), dtype=np.int64)
    edge_start = np.concatenate([[0], np.cumsum(np.bincount(edge_owner[found], minlength=len(centers)))])
    return Subgraphs(nodes, node_start, center, edges, edge_start)


def training_centers(cell_type: np.ndarray, graph: sp.csr_matrix, center_seed: int = 444) -> np.ndarray:
    """Up to 100 cells per cell type, plus their 1- and 2-hop neighbours (graph augmentation)."""
    binary = sp.csr_matrix((np.ones(graph.nnz, dtype=np.int32), graph.indices, graph.indptr), shape=graph.shape)
    chosen = []
    for ct in sorted(set(cell_type)):
        np.random.seed(center_seed)
        pool = np.flatnonzero(cell_type == ct)
        chosen.append(np.random.choice(pool, min(100, len(pool)), replace=False))
    chosen = np.concatenate(chosen)
    one_hop = binary[chosen]
    aug = np.unique(np.concatenate([chosen, one_hop.indices, (one_hop @ binary).indices]))
    return np.concatenate([chosen, aug])


# --------------------------------------------------------------------------- #
par = apply_cli_overrides(par)
seed = int(par["seed"])
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    torch.set_float32_matmul_precision("high")

from spatial_gnn.models.gnn_model import GNN  # noqa: E402
from spatial_gnn.models.losses import WeightedL1Loss  # noqa: E402

train = ad.read_zarr(par["input_train"])
test = ad.read_zarr(par["input_test"])
r = train_roles(train)
n_genes = train.n_vars


def to_model_space(phi: sp.csr_matrix) -> sp.csr_matrix:
    """spatialprop node features: each cell's log1p CP10k profile rescaled to sum n_genes."""
    total = np.asarray(phi.sum(axis=1)).ravel().astype(np.float64)
    inv = np.divide(float(n_genes), total, out=np.zeros_like(total), where=total > 0)
    return (sp.diags(inv.astype(np.float32)) @ phi).tocsr()


def to_tensor(m: sp.csr_matrix) -> torch.Tensor:
    out = torch.empty((m.shape[0], n_genes), dtype=torch.float32, device=device)
    for s in range(0, m.shape[0], 100_000):
        out[s : s + 100_000] = torch.from_numpy(m[s : s + 100_000].toarray().astype(np.float32)).to(device)
    return out


tr_phi = layer_csr(train, "normalized")
expression = to_tensor(to_model_space(tr_phi))
graph = delaunay_adjacency(np.asarray(train.obsm["spatial"], dtype=np.float64), float(par["graph_max_edge_um"]))

centers = training_centers(r["cell_type"], graph)
sub = extract_subgraphs(graph, centers)
usable = np.flatnonzero(sub.sizes() > 4)


def make_batch(subgraphs: Subgraphs, rows: np.ndarray, expr_tensor: torch.Tensor):
    nodes, edges, membership, center = subgraphs.batch(rows)
    x = expr_tensor[torch.from_numpy(nodes).to(device)].clone()
    starts = np.concatenate([[0], np.cumsum(subgraphs.sizes()[rows])[:-1]])
    x[torch.from_numpy(starts + center).to(device)] = 0.0  # mask the center cell
    return {
        "x": x,
        "edge_index": torch.from_numpy(edges).to(device),
        "batch": torch.from_numpy(membership).to(device),
        "center_cell_idx": torch.from_numpy(center).to(device),
    }


ct_names = sorted(set(r["cell_type"]))
model = GNN(
    hidden_channels=64,
    input_dim=n_genes,
    output_dim=n_genes,
    inject_dim=0,
    method="GIN",
    pool="center",
    num_layers=2,
    celltypes_to_index={name: i for i, name in enumerate(ct_names)},
).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = WeightedL1Loss(zero_weight=1, nonzero_weight=10, residual_penalty=1e-3)
rng = np.random.default_rng(seed)

for _epoch in range(int(par["epochs"])):
    model.train()
    order = rng.permutation(usable)
    for first in range(0, len(order), 512):
        rows = order[first : first + 512]
        if len(rows) < 2:
            continue
        target = expression[torch.from_numpy(centers[rows]).to(device)]
        optimizer.zero_grad(set_to_none=True)
        out = model.forward_expression(**make_batch(sub, rows, expression), ct_logits=None)
        loss = criterion(out, target)
        loss.backward()
        optimizer.step()

# ---- predict the query cells from their 2-hop neighbourhood, before / after the swap ----
control_idx = np.flatnonzero(r["control_sender"])
expression_cf = to_tensor(to_model_space(
    donor_swap(tr_phi, control_idx, layer_csr(test, "normalized"), seed)))

query = np.flatnonzero(r["is_query"])
sub_q = extract_subgraphs(graph, query)
model.eval()
pred = {}
with torch.no_grad():
    for name, expr in (("control", expression), ("perturbed", expression_cf)):
        parts = [model.forward_expression(**make_batch(sub_q, rows, expr), ct_logits=None).cpu().numpy()
                 for rows in np.array_split(np.arange(len(sub_q)), max(1, len(sub_q) // 2048))]
        pred[name] = np.concatenate(parts, axis=0)

# back to log1p CP10k: rescale to each query cell's observed total
scale = (np.asarray(tr_phi[query].sum(axis=1)).ravel() / float(n_genes))[:, None]
print(f"[spatialprop] swapped {len(control_idx)} control senders with {test.n_obs} g-sender profiles; "
      f"query={len(query)}", flush=True)
write_prediction(par["output"], train, pred["control"] * scale, pred["perturbed"] * scale,
                 "log1p", meta["name"])
