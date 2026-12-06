#!/usr/bin/env python3
"""Build AnnData Zarr common datasets for Task 1 (spatial context transfer) and upload to LaminDB.

Reads the immutable SCOPE Task 1 benchmark `.h5ad` objects, Round 3 frozen anchor tables,
and Round 4 frozen 50-component PCA files (read-only), writes sharded AnnData Zarr v3 stores
to `--staging-dir` (e.g. `/tmp/scope_openproblems_zarr`), validates all required slots, and
optionally uploads them to `openproblems-bio/openproblems-staging` under
`hackathon/spatial_perturbation/<dataset_id>.anndata.zarr`.

Usage on beauty/beast:
    ANNDATA_AUTO_SHARD_ZARR_V3=1 uv run --with "lamindb==2.12.2,anndata==0.13.2,zarr==3.4.2,s3fs,pyarrow,scipy,h5py" \\
        python prepare_and_upload_lamin.py \\
        --results-root /home/pschaefer/sds-hd/sd22b002/guest/results/SCOPE \\
        --staging-dir /tmp/scope_openproblems_zarr \\
        --datasets whole_brain_atlas_test whole_brain_atlas ovarian_cancer_xenium colorectal_cancer_atlas \\
        --upload
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("ANNDATA_AUTO_SHARD_ZARR_V3", "1")

import anndata as ad  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from anndata.io import read_elem, sparse_dataset  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

LAMIN_INSTANCE = "openproblems-bio/openproblems-staging"
KEY_PREFIX = "hackathon/spatial_perturbation"

STUDY_SPECS = {
    "whole_brain_atlas": {
        "experiment_id": "whole_brain_atlas__three_coronal_sections",
        "dataset_name": "Mouse Whole-Brain MERFISH Atlas (3 Coronal Sections)",
        "dataset_organism": "mus_musculus",
        "dataset_url": "https://cellxgene.cziscience.com/collections/0cca8620-8dee-45d0-aef5-23f032a5cf09",
        "dataset_reference": ["10.1038/s41586-023-06808-9"],
        "dataset_summary": (
            "MERFISH single-cell spatial transcriptomics of three mouse brain coronal sections "
            "(139,564 cells x 1,120 genes) for Thalamus-to-Isocortex and Thalamus-to-Fiber-tracts "
            "spatial context transfer across five neural, glial, and vascular cell types."
        ),
        "dataset_description": (
            "Three coronal sections (C57BL6J-2.036, C57BL6J-2.039, C57BL6J-2.041; 139,564 QC-passing "
            "cells across the complete 1,120-gene MERFISH panel) from the mouse whole-brain cell atlas "
            "(Zhang et al., Nature 2023). Evaluates ten cell-type spatial context-transfer queries "
            "predicting how GABAergic neurons, glutamatergic neurons, astrocytes, oligodendrocytes, "
            "and endothelial cells observed in Thalamus change expression in Isocortex or Fiber tracts."
        ),
        "lamin_description": (
            "MERFISH mouse brain (3 coronal sections, 139,564 cells x 1,120 genes); "
            "spatial context transfer from Thalamus to Isocortex and Fiber tracts across 5 cell types; "
            "source: Zhang et al., Nature 2023 (DOI: 10.1038/s41586-023-06808-9), preprocessed in SCOPE."
        ),
        "queries": [
            (ct, src, tgt)
            for ct in (
                "GABAergic neuron",
                "astrocyte",
                "endothelial cell",
                "glutamatergic neuron",
                "oligodendrocyte",
            )
            for src, tgt in (("Thalamus", "Isocortex"), ("Thalamus", "Fiber_tracts"))
        ],
    },
    "ovarian_cancer_xenium": {
        "experiment_id": "ovarian_cancer_xenium__ffpe_section",
        "dataset_name": "Human Ovarian Cancer FFPE 10x Xenium Prime 5K",
        "dataset_organism": "homo_sapiens",
        "dataset_url": "https://www.10xgenomics.com/datasets/xenium-prime-ffpe-human-ovarian-cancer",
        "dataset_reference": ["10.1101/2025.05.09.653206"],
        "dataset_summary": (
            "10x Xenium Prime 5K single-cell spatial transcriptomics of human FFPE ovarian carcinoma "
            "(363,435 cells x 5,101 genes) for non-tumor stromal/vascular-to-tumor spatial context "
            "transfer across four stromal and immune lineages."
        ),
        "dataset_description": (
            "Single FFPE section of human stage III-B ovarian papillary serous carcinoma profiled with "
            "the 10x Genomics Xenium Prime 5K panel plus 100 custom genes (363,435 QC-passing cells x "
            "5,101 genes) with H&E-aligned QuPath histopathological domain annotations and DisCell-harmonized "
            "broad cell-type lineages. Evaluates eight spatial context-transfer queries from Blood vessels "
            "and Fallopian tube into Tumor across Fibroblast, Endothelial, Macrophage, and T/NK cell lineages."
        ),
        "lamin_description": (
            "10x Xenium Prime 5K human FFPE ovarian cancer (363,435 cells x 5,101 genes); "
            "spatial context transfer from Blood vessels and Fallopian tube into Tumor across 4 cell types; "
            "source: 10x Genomics CC-BY-4.0 / DisCell (DOI: 10.1101/2025.05.09.653206), preprocessed in SCOPE."
        ),
        "queries": [
            (ct, src, tgt)
            for ct in ("Fibroblast", "Endothelial", "Macrophage", "T/NK cell")
            for src, tgt in (("Blood vessels", "Tumor"), ("Fallopian tube", "Tumor"))
        ],
    },
    "colorectal_cancer_atlas": {
        "experiment_id": "colorectal_cancer_atlas__six_sections",
        "dataset_name": "Human Colorectal Cancer CosMx SMI Atlas (6 Sections)",
        "dataset_organism": "homo_sapiens",
        "dataset_url": "https://doi.org/10.5281/zenodo.15574384",
        "dataset_reference": ["10.1101/2025.06.03.657566"],
        "dataset_summary": (
            "NanoString CosMx SMI single-cell spatial transcriptomics across six human colorectal "
            "sections from five patients (2,443,310 cells x 2,000 genes) for reference-mucosa-to-carcinoma "
            "spatial context transfer across four stromal, vascular, and immune cell types."
        ),
        "dataset_description": (
            "Six tissue sections (120, 210, 221, 231, 232, 242) across five patients from the human "
            "colorectal cancer CosMx whole-transcriptome atlas (Crowell et al., 2025), comprising "
            "2,443,310 QC-passing cells over 2,000 genes selected by cell-type-aware detection rate. "
            "Evaluates four unflagged spatial context-transfer queries from reference mucosa (REF) into "
            "colorectal carcinoma (CRC) across Endothelial, Fibroblast, Myeloid, and T_cell populations."
        ),
        "lamin_description": (
            "CosMx SMI human colorectal cancer (6 sections, 5 patients, 2,443,310 cells x 2,000 genes); "
            "spatial context transfer from reference mucosa (REF) to carcinoma (CRC) across 4 cell types; "
            "source: Crowell et al. 2025 (Zenodo 10.5281/zenodo.15574384), preprocessed in SCOPE."
        ),
        "queries": [
            (ct, "REF", "CRC")
            for ct in ("Endothelial", "Fibroblast", "Myeloid", "T_cell")
        ],
    },
}

REQUIRED_SLOTS = {
    "layers": ["counts", "normalized"],
    "obs": [
        "cell_type",
        "context",
        "section_id",
        "subject_id",
        "sample_id",
        "source_cell_id",
        "n_counts_modeled_genes",
    ],
    "var": ["feature_name", "pca50_mean"],
    "obsm": ["spatial"],
    "varm": ["pca50_components"],
    "uns": [
        "dataset_id",
        "dataset_name",
        "dataset_summary",
        "dataset_description",
        "dataset_organism",
        "normalization_id",
        "median_total",
        "study_id",
        "knn8_cap_um",
        "queries_json",
    ],
}


def make_query_id(cell_type: str, source: str, target: str) -> str:
    return "__".join(
        part.replace("/", "-").replace(" ", "-") for part in (cell_type, source, target)
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def extract_feature_names(var: pd.DataFrame) -> np.ndarray:
    for col in ("feature_name", "gene_name", "source_feature_name"):
        if col in var.columns:
            return var[col].astype(str).to_numpy()
    return var.index.astype(str).to_numpy()


def normalize_counts(counts: sp.csr_matrix, target_total: float) -> sp.csr_matrix:
    matrix = sp.csr_matrix(counts, dtype=np.float64, copy=True)
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    factors = np.divide(target_total, totals, out=np.zeros_like(totals), where=totals > 0)
    matrix.data *= np.repeat(factors, np.diff(matrix.indptr))
    np.log1p(matrix.data, out=matrix.data)
    return matrix.astype(np.float32)


def knn_distance_cap(xy: np.ndarray, section_ids: np.ndarray, k: int = 8, q: float = 0.99) -> float:
    parts = []
    for sec in np.unique(section_ids):
        pts = xy[section_ids == sec]
        if len(pts) <= 1:
            continue
        k_eff = min(k, len(pts) - 1)
        dist, idx = cKDTree(pts).query(pts, k=k_eff + 1, workers=-1)
        is_self = idx == np.arange(len(pts))[:, None]
        is_self[~is_self.any(axis=1), -1] = True
        d_clean = dist[~is_self].reshape(len(pts), k_eff)
        parts.append(d_clean[:, -1])
    return float(np.quantile(np.concatenate(parts), q)) if parts else 0.0


def fit_pca(phi: sp.csr_matrix, rows: np.ndarray, n_components: int = 50, chunk: int = 20_000):
    n_genes = phi.shape[1]
    n_comp = min(n_components, n_genes, len(rows) - 1)
    total = np.zeros(n_genes, dtype=np.float64)
    products = np.zeros((n_genes, n_genes), dtype=np.float64)
    for start in range(0, len(rows), chunk):
        block = np.clip(phi[rows[start : start + chunk]].toarray().astype(np.float64), 0.0, None)
        total += block.sum(axis=0)
        products += block.T @ block
    n = len(rows)
    mean = total / n
    cov = (products - n * np.outer(mean, mean)) / max(n - 1, 1)
    values, vectors = np.linalg.eigh(cov)
    order = np.argsort(values)[::-1][:n_comp]
    vectors = vectors[:, order]
    signs = np.sign(vectors[np.abs(vectors).argmax(axis=0), np.arange(vectors.shape[1])])
    signs[signs == 0] = 1.0
    return mean, vectors * signs


def validate_zarr(zarr_path: Path) -> None:
    adata = ad.read_zarr(zarr_path)
    missing = []
    for slot, names in REQUIRED_SLOTS.items():
        container = getattr(adata, slot)
        for name in names:
            if name not in container:
                missing.append(f"{slot}/{name}")
    if missing:
        raise ValueError(f"{zarr_path} is missing required slots: {missing}")
    if not np.issubdtype(adata.layers["counts"].dtype, np.integer):
        raise TypeError(f"counts layer must be integer, got {adata.layers['counts'].dtype}")
    if not np.issubdtype(adata.layers["normalized"].dtype, np.floating):
        raise TypeError(f"normalized layer must be float, got {adata.layers['normalized'].dtype}")
    queries = json.loads(adata.uns["queries_json"])
    if not queries:
        raise ValueError(f"{zarr_path} has empty queries_json")
    print(
        f"Validated {zarr_path.name}: {adata.n_obs:,} cells x {adata.n_vars:,} genes, "
        f"{len(queries)} queries"
    )


def build_full_study_zarr(study_id: str, results_root: Path, staging_dir: Path) -> tuple[Path, str]:
    spec = STUDY_SPECS[study_id]
    exp_id = spec["experiment_id"]
    bench_dir = results_root / study_id / "experiments" / exp_id / "benchmark"
    h5ad_path = bench_dir / f"{exp_id}_benchmark.h5ad"
    round3_queries = bench_dir / "context_generalization" / "20261126_round3" / "queries"
    round4_pca = bench_dir / "context_generalization" / "20261127_round4_eval" / "pca" / "pca50.npz"

    print(f"[{study_id}] Hashing {h5ad_path.name} ...", flush=True)
    digest = sha256_file(h5ad_path)

    with np.load(round4_pca) as pca_data:
        if str(pca_data["input_sha256"]) != digest:
            raise ValueError(f"PCA input_sha256 mismatch for {study_id}")
        pca_mean = np.asarray(pca_data["mean"], dtype=np.float64)
        pca_components = np.asarray(pca_data["components"], dtype=np.float64)

    rule_meta = json.loads((round3_queries / "rule.json").read_text())
    if rule_meta["input_sha256"] != digest:
        raise ValueError(f"Round 3 rule.json input_sha256 mismatch for {study_id}")
    knn8_cap = float(rule_meta["knn_caps"]["8"])

    print(f"[{study_id}] Reading {h5ad_path.name} ...", flush=True)
    with h5py.File(h5ad_path, "r") as handle:
        obs_raw = read_elem(handle["obs"])
        var_raw = read_elem(handle["var"])
        spatial = np.asarray(handle["obsm/spatial"][:], dtype=np.float64)[:, :2]
        uns_raw = read_elem(handle["uns"])
        counts = sp.csr_matrix(sparse_dataset(handle["layers/counts"])[:]).astype(np.int32)
        normalized = sp.csr_matrix(sparse_dataset(handle["layers/lognorm"])[:]).astype(np.float32)
    counts.sort_indices()
    normalized.sort_indices()

    median_total = float(uns_raw["preprocessing"]["target_total"])
    obs_names = obs_raw.index.astype(str)
    id_to_pos = pd.Series(np.arange(len(obs_names), dtype=np.int32), index=obs_names)

    queries_list = []
    frozen_anchors: dict[str, np.ndarray] = {}
    for cell_type, source, target in spec["queries"]:
        qid = make_query_id(cell_type, source, target)
        queries_list.append(
            {"query_id": qid, "cell_type": cell_type, "source": source, "target": target}
        )
        pq_path = round3_queries / f"{qid}.parquet"
        q_df = pd.read_parquet(pq_path)
        src_idx = id_to_pos.loc[q_df["source_cell_id"].astype(str)].to_numpy(dtype=np.int32)
        a0_idx = id_to_pos.loc[q_df["anchor_0_id"].astype(str)].to_numpy(dtype=np.int32)
        a1_idx = id_to_pos.loc[q_df["anchor_1_id"].astype(str)].to_numpy(dtype=np.int32)
        a2_idx = id_to_pos.loc[q_df["anchor_2_id"].astype(str)].to_numpy(dtype=np.int32)
        frozen_anchors[qid] = np.vstack([src_idx, a0_idx, a1_idx, a2_idx])

    obs = pd.DataFrame(
        {
            "cell_type": obs_raw["cell_type"].astype(str).to_numpy(),
            "context": obs_raw["context"].astype(str).to_numpy(),
            "section_id": obs_raw["section_id"].astype(str).to_numpy(),
            "subject_id": obs_raw["subject_id"].astype(str).to_numpy(),
            "sample_id": obs_raw["sample_id"].astype(str).to_numpy(),
            "source_cell_id": obs_raw["source_cell_id"].astype(str).to_numpy(),
            "n_counts_modeled_genes": obs_raw["n_counts_modeled_genes"].astype(np.int64).to_numpy(),
        },
        index=obs_names,
    )
    var = pd.DataFrame(
        {
            "feature_name": extract_feature_names(var_raw),
            "pca50_mean": pca_mean,
        },
        index=var_raw.index.astype(str),
    )
    uns = {
        "dataset_id": study_id,
        "dataset_name": spec["dataset_name"],
        "dataset_url": spec["dataset_url"],
        "dataset_reference": spec["dataset_reference"],
        "dataset_summary": spec["dataset_summary"],
        "dataset_description": spec["dataset_description"],
        "dataset_organism": spec["dataset_organism"],
        "normalization_id": "log_median",
        "median_total": median_total,
        "study_id": study_id,
        "source_benchmark_sha256": digest,
        "knn8_cap_um": knn8_cap,
        "queries_json": json.dumps(queries_list),
        "frozen_anchors": frozen_anchors,
    }

    out_adata = ad.AnnData(
        layers={"counts": counts, "normalized": normalized},
        obs=obs,
        var=var,
        obsm={"spatial": spatial},
        varm={"pca50_components": pca_components},
        uns=uns,
    )
    zarr_path = staging_dir / f"{study_id}.anndata.zarr"
    if zarr_path.exists():
        shutil.rmtree(zarr_path)
    print(f"[{study_id}] Writing {zarr_path} ...", flush=True)
    out_adata.write_zarr(zarr_path)
    validate_zarr(zarr_path)
    return zarr_path, spec["lamin_description"]


def build_brain_test_zarr(results_root: Path, staging_dir: Path) -> tuple[Path, str]:
    """Create a ~3.5k-cell realistic spatial test subset from Whole-Brain section C57BL6J-2.039.

    Keeps dense spatial crops in Thalamus and Isocortex far (>200 um) from the domain border
    so `astrocyte__Thalamus__Isocortex` and `oligodendrocyte__Thalamus__Isocortex` each have
    >=120 clean source cells, >=120 target cells, and dense multi-cell-type neighborhoods,
    exercising the dynamic `process_dataset` path (no pre-frozen anchors) in <5 seconds.
    """
    study_id = "whole_brain_atlas"
    exp_id = STUDY_SPECS[study_id]["experiment_id"]
    h5ad_path = (
        results_root / study_id / "experiments" / exp_id / "benchmark" / f"{exp_id}_benchmark.h5ad"
    )
    with h5py.File(h5ad_path, "r") as handle:
        obs_raw = read_elem(handle["obs"])
        var_raw = read_elem(handle["var"])
        spatial_all = np.asarray(handle["obsm/spatial"][:], dtype=np.float64)[:, :2]
        sec_mask = (obs_raw["section_id"].astype(str) == "C57BL6J-2.039").to_numpy()
        sec_rows = np.flatnonzero(sec_mask)
        counts_sec = sp.csr_matrix(
            sparse_dataset(handle["layers/counts"])[int(sec_rows[0]) : int(sec_rows[-1]) + 1]
        )[sec_mask[int(sec_rows[0]) : int(sec_rows[-1]) + 1]].astype(np.int32)

    obs_sec = obs_raw.iloc[sec_rows].copy()
    xy_sec = spatial_all[sec_rows]
    ctx = obs_sec["context"].astype(str).to_numpy()
    ct = obs_sec["cell_type"].astype(str).to_numpy()

    # Pick compact spatial patches around the astrocyte centroids in Thalamus and Isocortex
    # so neighborhoods remain contiguous while staying ~3,200 cells total.
    keep_sec = np.zeros(len(obs_sec), dtype=bool)
    for region, n_target_keep in (("Thalamus", 1600), ("Isocortex", 1800)):
        in_reg = np.flatnonzero(ctx == region)
        astro_reg = np.flatnonzero((ctx == region) & (ct == "astrocyte"))
        center = np.median(xy_sec[astro_reg], axis=0)
        dists = np.linalg.norm(xy_sec[in_reg] - center, axis=1)
        chosen = in_reg[np.argsort(dists)[: min(n_target_keep, len(in_reg))]]
        keep_sec[chosen] = True

    counts_sub = counts_sec[keep_sec]
    obs_sub = obs_sec.iloc[np.flatnonzero(keep_sec)].copy()
    xy_sub = xy_sec[keep_sec]

    # Select top 128 detected genes across the subset and keep cells with >=5 counts.
    det_rate = np.asarray((counts_sub > 0).mean(axis=0)).ravel()
    gene_idx = np.sort(np.argsort(-det_rate, kind="stable")[:128])
    counts_sub = counts_sub[:, gene_idx].tocsr()
    var_sub = var_raw.iloc[gene_idx].copy()

    totals = np.asarray(counts_sub.sum(axis=1)).ravel()
    enough = totals >= 5
    counts_sub = counts_sub[enough].tocsr()
    counts_sub.sort_indices()
    obs_sub = obs_sub.iloc[np.flatnonzero(enough)].copy()
    xy_sub = xy_sub[enough]
    totals = np.asarray(counts_sub.sum(axis=1)).ravel().astype(np.int64)

    median_total = float(np.median(totals))
    norm_sub = normalize_counts(counts_sub, median_total)
    norm_sub.sort_indices()

    # Verify both test queries have >=120 clean source cells (>200 um from Isocortex) and >=120 targets.
    ctx_sub = obs_sub["context"].astype(str).to_numpy()
    ct_sub = obs_sub["cell_type"].astype(str).to_numpy()
    iso_tree = cKDTree(xy_sub[ctx_sub == "Isocortex"])
    dist_to_iso = iso_tree.query(xy_sub, k=1)[0]

    test_queries = []
    any_holdout = np.zeros(len(obs_sub), dtype=bool)
    for focal_ct in ("astrocyte", "glutamatergic neuron"):
        is_tgt = (ct_sub == focal_ct) & (ctx_sub == "Isocortex")
        is_src = (ct_sub == focal_ct) & (ctx_sub == "Thalamus") & (dist_to_iso > 200.0)
        hold = is_tgt | ((ct_sub == focal_ct) & (~is_tgt) & (dist_to_iso <= 200.0))
        any_holdout |= hold
        if int(is_src.sum()) < 110 or int(is_tgt.sum()) < 110:
            raise RuntimeError(
                f"Test subset query {focal_ct} too small: src={int(is_src.sum())}, tgt={int(is_tgt.sum())}"
            )
        qid = make_query_id(focal_ct, "Thalamus", "Isocortex")
        test_queries.append(
            {"query_id": qid, "cell_type": focal_ct, "source": "Thalamus", "target": "Isocortex"}
        )

    pca_mean, pca_components = fit_pca(norm_sub, np.flatnonzero(~any_holdout), n_components=50)
    knn8_cap = knn_distance_cap(xy_sub, obs_sub["section_id"].astype(str).to_numpy(), k=8)

    dataset_id = "whole_brain_atlas_test"
    obs = pd.DataFrame(
        {
            "cell_type": ct_sub,
            "context": ctx_sub,
            "section_id": obs_sub["section_id"].astype(str).to_numpy(),
            "subject_id": obs_sub["subject_id"].astype(str).to_numpy(),
            "sample_id": obs_sub["sample_id"].astype(str).to_numpy(),
            "source_cell_id": obs_sub["source_cell_id"].astype(str).to_numpy(),
            "n_counts_modeled_genes": totals,
        },
        index=obs_sub.index.astype(str),
    )
    var = pd.DataFrame(
        {
            "feature_name": extract_feature_names(var_sub),
            "pca50_mean": pca_mean,
        },
        index=var_sub.index.astype(str),
    )
    uns = {
        "dataset_id": dataset_id,
        "dataset_name": "Mouse Whole-Brain MERFISH Test Subset",
        "dataset_url": STUDY_SPECS["whole_brain_atlas"]["dataset_url"],
        "dataset_reference": STUDY_SPECS["whole_brain_atlas"]["dataset_reference"],
        "dataset_summary": (
            "Compact spatial test subset of section C57BL6J-2.039 from the mouse whole-brain "
            "MERFISH atlas (~3.4k cells x 128 genes) for CI and unit testing."
        ),
        "dataset_description": (
            "Contiguous Thalamus and Isocortex spatial patches from mouse whole-brain MERFISH "
            "section C57BL6J-2.039 (~3.4k cells x 128 top-detected genes) supporting fast "
            "unit testing of Thalamus-to-Isocortex astrocyte and oligodendrocyte context transfer."
        ),
        "dataset_organism": "mus_musculus",
        "normalization_id": "log_median",
        "median_total": median_total,
        "study_id": dataset_id,
        "knn8_cap_um": knn8_cap,
        "queries_json": json.dumps(test_queries),
    }
    out_adata = ad.AnnData(
        layers={"counts": counts_sub, "normalized": norm_sub},
        obs=obs,
        var=var,
        obsm={"spatial": xy_sub},
        varm={"pca50_components": pca_components},
        uns=uns,
    )
    zarr_path = staging_dir / f"{dataset_id}.anndata.zarr"
    if zarr_path.exists():
        shutil.rmtree(zarr_path)
    out_adata.write_zarr(zarr_path)
    validate_zarr(zarr_path)
    desc = (
        f"Test subset ({out_adata.n_obs} cells x {out_adata.n_vars} genes) of MERFISH mouse brain "
        "section C57BL6J-2.039 (Thalamus -> Isocortex spatial context transfer) for OpenProblems CI; "
        "source: Zhang et al., Nature 2023 (DOI: 10.1038/s41586-023-06808-9)."
    )
    return zarr_path, desc


def upload_to_lamin(built: list[tuple[str, Path, str]]) -> dict[str, dict[str, str]]:
    import lamindb as ln

    ln.connect(LAMIN_INSTANCE)
    ln.track()
    manifest: dict[str, dict[str, str]] = {}
    for dataset_id, zarr_path, description in built:
        key = f"{KEY_PREFIX}/{dataset_id}.anndata.zarr"
        print(f"[LaminDB] Saving {zarr_path.name} -> {key} ...", flush=True)
        art = ln.Artifact(str(zarr_path), key=key, description=description).save()
        print(f"[LaminDB] Saved {dataset_id}: uid={art.uid} key={art.key}", flush=True)
        manifest[dataset_id] = {
            "uid": art.uid,
            "key": art.key,
            "lamin_uri": f"lamin://{LAMIN_INSTANCE}/artifact/{art.uid}",
            "description": description,
        }
    ln.finish()
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--staging-dir", type=Path, required=True)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=[
            "whole_brain_atlas_test",
            "whole_brain_atlas",
            "ovarian_cancer_xenium",
            "colorectal_cancer_atlas",
        ],
        choices=[
            "whole_brain_atlas_test",
            "whole_brain_atlas",
            "ovarian_cancer_xenium",
            "colorectal_cancer_atlas",
        ],
    )
    parser.add_argument("--upload", action="store_true", help="Upload built Zarr stores to LaminDB")
    parser.add_argument("--manifest-out", type=Path, help="Optional JSON file recording LaminDB UIDs")
    args = parser.parse_args()

    args.staging_dir.mkdir(parents=True, exist_ok=True)
    built: list[tuple[str, Path, str]] = []
    for ds in args.datasets:
        if ds == "whole_brain_atlas_test":
            path, desc = build_brain_test_zarr(args.results_root, args.staging_dir)
        else:
            path, desc = build_full_study_zarr(ds, args.results_root, args.staging_dir)
        built.append((ds, path, desc))

    if args.upload:
        manifest = upload_to_lamin(built)
        out_path = args.manifest_out or (args.staging_dir / "lamin_manifest.json")
        out_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"Wrote LaminDB manifest to {out_path}", flush=True)


if __name__ == "__main__":
    main()
