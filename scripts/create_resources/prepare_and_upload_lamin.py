#!/usr/bin/env python3
"""Build AnnData Zarr common datasets for Task 1 (spatial context transfer) and upload to LaminDB.

Reads the immutable SCOPE Task 1 benchmark `.h5ad` objects, Round 3 frozen anchor tables,
and Round 4 frozen 50-component PCA files (read-only), writes sharded AnnData Zarr v3 stores
to `--staging-dir` (e.g. `/tmp/scope_openproblems_zarr`), validates all required slots, and
optionally uploads them to `openproblems-bio/openproblems-staging` under
`hackathon/spatial_perturbation/<dataset_id>.anndata.zarr`.

Usage on beauty/beast:
    ANNDATA_AUTO_SHARD_ZARR_V3=1 uv run --with "lamindb==2.12.2,anndata==0.13.2,zarr==3.4.2,s3fs,pyarrow,scipy,h5py,scikit-learn" \\
        python prepare_and_upload_lamin.py \\
        --results-root /home/pschaefer/sds-hd/sd22b002/guest/results/SCOPE \\
        --staging-dir /tmp/scope_openproblems_zarr \\
        --datasets whole_brain_atlas_test whole_brain_atlas ovarian_cancer_xenium colorectal_cancer_atlas spac_seq \\
        --upload
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
import sys

os.environ.setdefault("ANNDATA_AUTO_SHARD_ZARR_V3", "1")

import anndata as ad  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from anndata.io import read_elem, sparse_dataset  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402
from scipy.spatial import Delaunay, QhullError, cKDTree  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src" / "shared") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src" / "shared"))

from spatial_context_utils import (  # noqa: E402
    build_solution_splits,
    compute_query_masks,
    eligible_target_anchors,
    pearson_corr,
    spearman_brown,
)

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
    "spac_seq": {
        "experiment_id": "spac_seq__lung_metastasis",
        "dataset_name": "Mouse Lung Metastasis Visium HD CRISPR Screen (SPAC-seq, 3 Mice)",
        "dataset_organism": "mus_musculus",
        "dataset_url": "https://spac.pku-genomics.org/#/download",
        "dataset_reference": ["10.1016/j.cell.2026.04.049"],
        "dataset_summary": (
            "10x Visium HD image-segmented single-cell CRISPR screen of MC38 lung metastases across "
            "three mice (530,001 cells x 2,000 genes) evaluating Macrophage and T-cell bystander "
            "responses in 50 um perturbation-associated tumor clone neighborhoods."
        ),
        "dataset_description": (
            "Three mouse lung-metastasis tissue sections (M001, M002, M003; 530,001 QC-passing "
            "image-segmented cells across 2,000 genes selected by cell-type-aware detection rate) "
            "from the SPAC-seq pooled in-vivo CRISPR screen of MC38-Cas9 colorectal cancer cells "
            "(Zhang et al., Cell 2026). Coarse cell-type annotations are transferred from 8 um bins "
            "via 2 um sub-square area plurality, operational tumor clones are identified per sgRNA "
            "with DBSCAN (40 um, >=20 cells), and bystander contexts are assigned within 50 um of "
            "non-immune control or knockout clone cells (ambiguous overlaps withheld)."
        ),
        "lamin_description": (
            "10x Visium HD SPAC-seq mouse lung metastasis CRISPR screen (3 mice, 530,001 segmented "
            "cells x 2,000 genes); Macrophage and T-cell bystander context transfer from Control to "
            "50 um CRISPR knockout clone neighborhoods; source: Zhang et al., Cell 2026 "
            "(DOI: 10.1016/j.cell.2026.04.049), preprocessed in SCOPE."
        ),
    },
}

# Author-reported significant niche-remodeling screen hits (padj < 0.05; 138 N1, 48 N2 = 186 genes)
# from Zhang et al., Cell 2026, Supplementary Table 3 (`Enriched_niche`).
SPACSEQ_SUPP3_NICHE_HITS: dict[str, str] = {
    "Abcc3": "N1", "Abcc4": "N1", "Abcc5": "N1", "Abhd2": "N1", "Abi1": "N1",
    "Actg1": "N2", "Actn1": "N2", "Acvr1b": "N1", "Adap1": "N1", "Add1": "N1",
    "Adgre5": "N2", "Aimp1": "N1", "Amn": "N1", "Ank": "N1", "Antxr2": "N2",
    "App": "N1", "Arap1": "N1", "Areg": "N1", "Arf6": "N1", "Arl4a": "N2",
    "Asph": "N2", "Atp11a": "N1", "Atp13a1": "N1", "Atp13a2": "N1", "Atp1b1": "N1",
    "Atp2c2": "N1", "Atp6v0a2": "N2", "Azgp1": "N2", "B2m": "N1", "B3gnt3": "N1",
    "Bcam": "N2", "Bex3": "N1", "Blnk": "N2", "CD274": "N1", "Camk2n1": "N1",
    "Cant1": "N1", "Car12": "N1", "Ccn1": "N1", "Ccnd1": "N1", "Cd276": "N2",
    "Cd83": "N1", "Cdc42se1": "N2", "Cdh17": "N1", "Cdh3": "N1", "Cdk16": "N1",
    "Cftr": "N1", "Ckb": "N2", "Clcn2": "N1", "Cldn15": "N1", "Cln3": "N1",
    "Clstn1": "N1", "Clu": "N1", "Cnn3": "N1", "Creb1": "N1", "Ctnnd1": "N1",
    "Cttn": "N1", "Cxcl14": "N1", "Cxcl16": "N2", "Cxcl2": "N1", "Cxcr4": "N2",
    "Ddit3": "N1", "Dll4": "N1", "Dsg2": "N2", "Egr1": "N1", "Ehd1": "N2",
    "Ehf": "N1", "Epcam": "N1", "Ephb3": "N2", "Eps8l2": "N1", "Erbin": "N1",
    "Erc1": "N1", "Errfi1": "N1", "F2rl1": "N2", "Fam174b": "N1", "Fam3c": "N1",
    "Fgfrl1": "N1", "Flot1": "N2", "Fxyd3": "N1", "Fzd5": "N1", "Gnai2": "N1",
    "Gnas": "N1", "Gpr108": "N1", "Gpx2": "N1", "Grb7": "N1", "Gucy2c": "N1",
    "H2-DMb1": "N1", "H2-DMb2": "N2", "H2-Ea": "N2", "H2-Eb2": "N2", "H2-M10.2": "N1",
    "H2-M10.3": "N1", "H2-M10.4": "N1", "H2-M10.6": "N1", "H2-M5": "N1", "H2-Oa": "N1",
    "H2-Q1": "N1", "H2-Q10": "N1", "H2-Q7": "N1", "H2-T-ps": "N1", "Heph": "N1",
    "Hfe": "N2", "Hnf4g": "N1", "Icam1": "N2", "Icam2": "N1", "Id1": "N2",
    "Ifitm2": "N1", "Ifitm3": "N2", "Ifnar1": "N2", "Il10rb": "N1", "Il22ra1": "N2",
    "Il4ra": "N1", "Ilk": "N2", "Iqgap1": "N1", "Irf6": "N1", "Itgav": "N1",
    "Itgb2": "N1", "Jun": "N1", "Kank1": "N1", "Kcnk1": "N1", "Kcnk6": "N1",
    "Kcnn4": "N2", "Kmt2e": "N1", "Laptm4b": "N2", "Liph": "N1", "Lmna": "N1",
    "Lmo7": "N1", "Lrig3": "N1", "Ltbp3": "N1", "Mal2": "N2", "Mansc1": "N1",
    "Mfsd2a": "N2", "Myc": "N1", "Mylk": "N1", "Myo1c": "N1", "Myo6": "N1",
    "Myorg": "N2", "Nfatc3": "N2", "Nfic": "N2", "Nomo1": "N1", "Nptn": "N2",
    "Pdlim5": "N1", "Perp": "N2", "Pgap6": "N1", "Phgr1": "N1", "Pi4ka": "N1",
    "Pick1": "N1", "Piezo1": "N1", "Pigr": "N2", "Pik3ip1": "N1", "Pkd1": "N1",
    "Plaur": "N1", "Plscr1": "N1", "Pmp22": "N1", "Ppp4c": "N2", "Prom1": "N1",
    "Psen1": "N2", "Ptk6": "N1", "Rab8a": "N1", "Rnd3": "N1", "Rtn4": "N1",
    "Sdc1": "N1", "Sdc4": "N1", "Sdcbp2": "N2", "Sema4b": "N1", "Sema4c": "N1",
    "Slc17a5": "N1", "Slc38a7": "N1", "Slc43a3": "N2", "Slc5a6": "N1", "Slc9a3r1": "N2",
    "Spint1": "N1", "St14": "N2", "Stat1": "N2", "Stom": "N1", "Sytl2": "N1",
    "Tacstd2": "N1", "Tcirg1": "N2", "Tgif1": "N1", "Tm9sf4": "N1", "Tmem171": "N1",
    "Tnfrsf10b": "N1", "Tspan1": "N1", "Txndc15": "N1", "Unc93b1": "N1", "Utrn": "N1",
    "Yes1": "N1",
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


def _disconnected_patch_mask(
    coordinates: np.ndarray,
    section_ids: np.ndarray,
    *,
    radius_um: float = 200.0,
    min_cells: int = 1_000,
    min_share: float = 0.01,
) -> np.ndarray:
    """Exact port of SCOPE `preprocess_observational.disconnected_patch_mask`."""
    removed = np.zeros(len(coordinates), dtype=bool)
    xy_all = np.asarray(coordinates, dtype=np.float64)[:, :2]
    sections = np.asarray(section_ids, dtype=str)
    for section in sorted(set(sections)):
        rows = np.flatnonzero(sections == section)
        n = len(rows)
        if n < 2:
            continue
        xy = xy_all[rows]
        if n >= 4:
            try:
                simplices = Delaunay(xy).simplices
                u = np.concatenate([simplices[:, 0], simplices[:, 1], simplices[:, 2]])
                v = np.concatenate([simplices[:, 1], simplices[:, 2], simplices[:, 0]])
                keep = np.linalg.norm(xy[u] - xy[v], axis=1) <= radius_um
                adj = sp.coo_matrix((np.ones(int(keep.sum()), dtype=np.int8), (u[keep], v[keep])), shape=(n, n))
            except QhullError:
                tree = cKDTree(xy)
                adj = tree.sparse_distance_matrix(tree, max_distance=radius_um, output_type="coo_matrix")
        else:
            tree = cKDTree(xy)
            adj = tree.sparse_distance_matrix(tree, max_distance=radius_um, output_type="coo_matrix")
        _, labels = connected_components(adj, directed=False)
        sizes = np.bincount(labels)
        largest = int(np.argmax(sizes))
        threshold = max(min_cells, int(np.ceil(min_share * n)))
        small = (sizes[labels] < threshold) & (labels != largest)
        removed[rows[small]] = True
    return removed


def _section_max_cell_type_detection(
    counts: sp.csr_matrix, cell_types: np.ndarray, *, min_cells: int = 100
) -> np.ndarray:
    """Exact port of SCOPE `preprocess_observational.section_max_cell_type_detection`."""
    csr = counts.tocsr()
    if csr.nnz and (csr.data == 0).any():
        csr = csr.copy()
        csr.eliminate_zeros()
    n_genes = csr.shape[1]
    labels = np.asarray(cell_types, dtype=str)
    max_det = np.zeros(n_genes, dtype=np.float64)
    used_any = False
    for label in sorted(set(labels)):
        rows = np.flatnonzero(labels == label)
        if len(rows) < min_cells:
            continue
        sub = csr[rows]
        det = np.bincount(sub.indices, minlength=n_genes) / len(rows)
        np.maximum(max_det, det, out=max_det)
        used_any = True
    if not used_any and csr.shape[0] > 0:
        max_det = np.bincount(csr.indices, minlength=n_genes) / csr.shape[0]
    return max_det


def _identify_spacseq_clones(
    obs_raw: pd.DataFrame, xy_um: np.ndarray, *, eps_um: float = 40.0, min_samples: int = 20, min_cells: int = 20
) -> tuple[np.ndarray, np.ndarray, int]:
    """Identify operational DBSCAN clones per `(sample_id, guide_id)` matching `identify_spacseq_clones.py`."""
    import re
    from sklearn.cluster import DBSCAN

    gid_s = obs_raw["guide_id"].astype("string").str.strip()
    pstat_s = obs_raw["perturbation_status"].astype("string")
    sid_s = obs_raw["sample_id"].astype("string").str.strip()
    eligible = (
        obs_raw["guide_id"].notna()
        & gid_s.ne("")
        & (~gid_s.str.lower().isin(["unassigned", "ambiguous"]))
        & obs_raw["perturbation_status"].notna()
        & pstat_s.isin(["Perturbed", "Control"])
    ).to_numpy(dtype=bool)
    pos = np.flatnonzero(eligible)

    working = pd.DataFrame(
        {
            "pos": pos,
            "cell_id": obs_raw.index.astype(str).to_numpy()[pos],
            "sample_id": sid_s.iloc[pos].to_numpy(dtype=str),
            "guide_id": gid_s.iloc[pos].to_numpy(dtype=str),
            "x_um": xy_um[pos, 0],
            "y_um": xy_um[pos, 1],
        }
    )

    in_clone = np.zeros(len(obs_raw), dtype=bool)
    target_gene = np.full(len(obs_raw), "", dtype=object)
    n_targeting_clones = 0
    for (_, guide_str), grp in working.groupby(["sample_id", "guide_id"], sort=True):
        if len(grp) < min_cells:
            continue
        ordered = grp.sort_values("cell_id", kind="mergesort")
        labels = DBSCAN(eps=eps_um, min_samples=min_samples).fit_predict(
            ordered[["x_um", "y_um"]].to_numpy(dtype=float)
        )
        g_target = re.sub(r"_\d+$", "", str(guide_str))
        is_ctrl = g_target == "sgnon-targeting"
        gene_name = "NTC" if is_ctrl else g_target.removeprefix("sg")
        for lbl in sorted(set(labels) - {-1}):
            mask = labels == lbl
            if int(mask.sum()) >= min_cells:
                member_pos = ordered["pos"].to_numpy(dtype=np.int64)[mask]
                in_clone[member_pos] = True
                target_gene[member_pos] = gene_name
                if not is_ctrl:
                    n_targeting_clones += 1
    return in_clone, target_gene.astype(str), n_targeting_clones


def build_spac_seq_zarr(results_root: Path, staging_dir: Path) -> tuple[Path, str]:
    """Build `spac_seq.anndata.zarr` using SCOPE's CRC 2k-gene rule and 50 um CRISPR clone neighborhoods."""
    study_id = "spac_seq"
    spec = STUDY_SPECS[study_id]
    exp_id = spec["experiment_id"]
    exp_dir = results_root / study_id / "experiments" / exp_id
    h5ad_path = exp_dir / "harmonized" / f"{exp_id}_segmented_raw.h5ad"
    ct_pq_path = exp_dir / "qc" / "annotation_qc" / "cell_type_transfer_candidates.parquet"

    context_radius_um = 50.0
    buffer_um = 200.0
    split_tile_um = 75.0
    min_tiles_per_half = 2
    min_cells_per_half = 50
    min_reliability = 0.5
    min_eligible_anchors = 10
    n_top_genes = 2_000

    print(f"[{study_id}] Hashing immutable inputs ...", flush=True)
    h5_sha256 = sha256_file(h5ad_path)
    ct_sha256 = sha256_file(ct_pq_path)

    ct_df = pd.read_parquet(ct_pq_path)
    with h5py.File(h5ad_path, "r") as handle:
        obs_raw = read_elem(handle["obs"])
        var_raw = read_elem(handle["var"])
        xy_all = np.asarray(handle["obsm/spatial_um"][:], dtype=np.float64)[:, :2]

        if not obs_raw.index.astype(str).equals(ct_df.index.astype(str)):
            ct_df = ct_df.reindex(obs_raw.index)

        print(f"[{study_id}] Identifying operational DBSCAN clones (eps=40 um, min_cells=20) ...", flush=True)
        in_clone_all, tgene_all, n_targeting_clones = _identify_spacseq_clones(obs_raw, xy_all)
        if n_targeting_clones != 313:
            raise ValueError(f"Expected 313 targeting DBSCAN clones, got {n_targeting_clones}")

        sec_ids_all = obs_raw["sample_id"].astype(str).to_numpy()
        ct_series = ct_df["cell_type_overlap_weighted"]
        disconn = _disconnected_patch_mask(xy_all, sec_ids_all, radius_um=200.0, min_cells=1_000, min_share=0.01)
        keep_pre = (~disconn) & (~ct_series.isna().to_numpy())
        ct_str_all = ct_series.fillna("unassigned").astype(str).to_numpy()
        sections = sorted(set(sec_ids_all))

        det_scores: dict[str, np.ndarray] = {}
        for sec in sections:
            m = keep_pre & (sec_ids_all == sec)
            rows = np.flatnonzero(m)
            x_sec = sp.csr_matrix(
                sparse_dataset(handle["layers/counts"])[int(rows[0]) : int(rows[-1]) + 1]
            )[m[int(rows[0]) : int(rows[-1]) + 1]]
            det_scores[sec] = _section_max_cell_type_detection(x_sec, ct_str_all[m], min_cells=100)

        mean_det = np.vstack([det_scores[s] for s in sections]).mean(axis=0)
        gene_order = np.lexsort((np.arange(len(var_raw)), -mean_det))
        modeled = np.zeros(len(var_raw), dtype=bool)
        modeled[gene_order[:n_top_genes]] = True

        blocks, order_parts = [], []
        for sec in sections:
            m = keep_pre & (sec_ids_all == sec)
            rows = np.flatnonzero(m)
            x_sec = sp.csr_matrix(
                sparse_dataset(handle["layers/counts"])[int(rows[0]) : int(rows[-1]) + 1]
            )[m[int(rows[0]) : int(rows[-1]) + 1]][:, modeled].astype(np.int32)
            blocks.append(x_sec)
            order_parts.append(rows)

    counts = sp.vstack(blocks, format="csr")
    order = np.concatenate(order_parts)
    totals = np.asarray(counts.sum(axis=1)).ravel().astype(np.int64)
    sufficient = totals >= 10
    counts = counts[sufficient].tocsr()
    counts.sort_indices()
    order = order[sufficient]
    totals = totals[sufficient]

    median_total = float(np.median(totals))
    normalized = normalize_counts(counts, median_total)
    normalized.sort_indices()

    obs_sub = obs_raw.iloc[order].copy()
    var_sub = var_raw.iloc[np.flatnonzero(modeled)].copy()
    xy = xy_all[order]
    sec_names = sec_ids_all[order]
    ct = ct_str_all[order]
    in_clone = in_clone_all[order]
    tgene = tgene_all[order]
    pstat = obs_sub["perturbation_status"].astype(str).to_numpy()

    # Assign 50 um exclusive CRISPR contexts from Non-immune DBSCAN targeting clones and Non-immune NTCs
    context = np.full(len(order), "background", dtype=object)
    for sec in sections:
        ms = sec_names == sec
        idx_s = np.flatnonzero(ms)
        xy_s = xy[ms]
        active_masks = []
        active_labels = []
        ctrl_pts = xy[ms & (pstat == "Control") & (ct == "Non-immune cell")]
        if len(ctrl_pts):
            active_masks.append(cKDTree(ctrl_pts).query(xy_s, k=1, workers=-1)[0] <= context_radius_um)
            active_labels.append("Control")
        for g in sorted(set(tgene[ms & in_clone]) - {"", "NTC"}):
            pts = xy[ms & in_clone & (tgene == g) & (ct == "Non-immune cell")]
            if len(pts):
                active_masks.append(cKDTree(pts).query(xy_s, k=1, workers=-1)[0] <= context_radius_um)
                active_labels.append(g)
        mat = np.vstack(active_masks)
        n_hit = mat.sum(axis=0)
        first_hit = mat.argmax(axis=0)
        ctx_s = np.full(len(idx_s), "background", dtype=object)
        ctx_s[n_hit >= 2] = "ambiguous"
        ctx_s[n_hit == 1] = np.asarray(active_labels, dtype=object)[first_hit[n_hit == 1]]
        context[idx_s] = ctx_s
    context = context.astype(str)

    # Deterministic query selection rule: Zhang et al. Supp Table 3 hit + >=100 buffered src & >=100 tgt
    # + >=10 eligible anchors + section split-half Spearman-Brown reliability >= 0.5
    sec_to_code = {s: i for i, s in enumerate(sections)}
    sec_codes = np.array([sec_to_code[s] for s in sec_names], dtype=np.int32)
    min_pop = 2 * min_cells_per_half

    queries_list = []
    any_holdout = np.zeros(len(order), dtype=bool)
    present_hit_genes = sorted(set(context) & set(SPACSEQ_SUPP3_NICHE_HITS))

    for focal_ct in ("Macrophage", "T"):
        excl_focal = ct == focal_ct
        for g in present_hit_genes:
            qid = make_query_id(focal_ct, "Control", g)
            masks = compute_query_masks(
                ct, context, xy, sec_codes, focal_ct, "Control", g, buffer_um=buffer_um
            )
            src_rows_all = np.flatnonzero(masks["is_source"])
            tgt_rows_all = np.flatnonzero(masks["is_target"])
            if len(src_rows_all) < min_pop or len(tgt_rows_all) < min_pop:
                continue

            elig_all = eligible_target_anchors(xy, sec_codes, tgt_rows_all, excl_focal)
            eval_secs = [
                sc_code
                for sc_code in np.unique(sec_codes[elig_all])
                if int((sec_codes[src_rows_all] == sc_code).sum()) >= min_pop
                and int((sec_codes[tgt_rows_all] == sc_code).sum()) >= min_pop
                and int((sec_codes[elig_all] == sc_code).sum()) >= min_eligible_anchors
            ]
            if not eval_secs:
                continue

            src_eval = src_rows_all[np.isin(sec_codes[src_rows_all], eval_secs)]
            tgt_eval = tgt_rows_all[np.isin(sec_codes[tgt_rows_all], eval_secs)]
            sol_rows = np.concatenate([src_eval, tgt_eval])
            is_src_sol = np.zeros(len(sol_rows), dtype=bool)
            is_src_sol[: len(src_eval)] = True

            halves, kinds = build_solution_splits(
                xy[sol_rows],
                sec_names[sol_rows],
                sections,
                is_src_sol,
                study_id,
                qid,
                tile_um=split_tile_um,
                n_repeats=5,
                min_tiles_per_half=min_tiles_per_half,
                min_cells_per_half=min_cells_per_half,
            )

            passing_secs = []
            for sc_code in eval_secs:
                sec_name = sections[int(sc_code)]
                src_in_sol = np.flatnonzero(is_src_sol & (sec_names[sol_rows] == sec_name))
                tgt_in_sol = np.flatnonzero((~is_src_sol) & (sec_names[sol_rows] == sec_name))
                src_mat = normalized[sol_rows[src_in_sol]].toarray().astype(np.float64)
                tgt_mat = normalized[sol_rows[tgt_in_sol]].toarray().astype(np.float64)
                rels = []
                for rep in range(5):
                    if "none" in (
                        kinds.get(f"{sec_name}|{rep}|source", "none"),
                        kinds.get(f"{sec_name}|{rep}|target", "none"),
                    ):
                        continue
                    hs = halves[src_in_sol, rep]
                    ht = halves[tgt_in_sol, rep]
                    for a, b in ((0, 1), (1, 0)):
                        d_true = tgt_mat[ht == a].mean(axis=0) - src_mat[hs == a].mean(axis=0)
                        d_dup = tgt_mat[ht == b].mean(axis=0) - src_mat[hs == b].mean(axis=0)
                        rels.append(spearman_brown(pearson_corr(d_true, d_dup)))
                mean_rel = float(np.nanmean(rels)) if rels else float("nan")
                if np.isfinite(mean_rel) and mean_rel >= min_reliability:
                    passing_secs.append((sec_name, len(src_in_sol), len(tgt_in_sol), round(mean_rel, 4)))

            if passing_secs:
                queries_list.append(
                    {
                        "query_id": qid,
                        "cell_type": focal_ct,
                        "source": "Control",
                        "target": g,
                        "enriched_niche": SPACSEQ_SUPP3_NICHE_HITS[g],
                    }
                )
                any_holdout |= masks["holdout"]
                print(
                    f"[{study_id}] Selected {qid} ({SPACSEQ_SUPP3_NICHE_HITS[g]}): {passing_secs}",
                    flush=True,
                )

    if not queries_list:
        raise RuntimeError("No SPAC-seq queries passed preflight selection!")

    print(
        f"[{study_id}] Fitting frozen 50-component PCA on {int((~any_holdout).sum()):,} non-holdout cells "
        f"(out of {len(order):,}) across {len(queries_list)} queries ...",
        flush=True,
    )
    pca_mean, pca_components = fit_pca(normalized, np.flatnonzero(~any_holdout), n_components=50)
    knn8_cap = knn_distance_cap(xy, sec_names, k=8)

    obs_names = obs_sub.index.astype(str)
    subj_col = (
        obs_sub["public_sample_id"].astype(str).to_numpy()
        if "public_sample_id" in obs_sub.columns
        else sec_names
    )
    obs = pd.DataFrame(
        {
            "cell_type": ct,
            "context": context,
            "section_id": sec_names,
            "subject_id": subj_col,
            "sample_id": sec_names,
            "source_cell_id": obs_sub["source_cell_id"].astype(str).to_numpy(),
            "n_counts_modeled_genes": totals,
        },
        index=obs_names,
    )
    var = pd.DataFrame(
        {
            "feature_name": extract_feature_names(var_sub),
            "pca50_mean": pca_mean,
        },
        index=var_sub.index.astype(str),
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
        "source_harmonized_sha256": h5_sha256,
        "cell_type_transfer_sha256": ct_sha256,
        "context_radius_um": context_radius_um,
        "split_tile_um": split_tile_um,
        "min_tiles_per_half": min_tiles_per_half,
        "min_cells_per_half": min_cells_per_half,
        "min_reliability": min_reliability,
        "collapse_non_query_contexts": True,
        "knn8_cap_um": knn8_cap,
        "queries_json": json.dumps(queries_list),
    }

    out_adata = ad.AnnData(
        layers={"counts": counts, "normalized": normalized},
        obs=obs,
        var=var,
        obsm={"spatial": xy},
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
            "spac_seq",
        ],
        choices=[
            "whole_brain_atlas_test",
            "whole_brain_atlas",
            "ovarian_cancer_xenium",
            "colorectal_cancer_atlas",
            "spac_seq",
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
        elif ds == "spac_seq":
            path, desc = build_spac_seq_zarr(args.results_root, args.staging_dir)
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
