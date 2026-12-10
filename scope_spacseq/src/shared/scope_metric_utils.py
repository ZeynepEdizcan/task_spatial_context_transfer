"""
src/shared/scope_metric_utils.py -- shared evaluation logic for the SCOPE metric components
src/metrics/{rmse,energy_distance,pearson_delta} (OpenProblems / viash layout).

Each component is a thin script: read solution + prediction, call ``evaluate_predictions``
for its metric, write the score with ``write_scores``. Scaling and the energy distance come
from src/shared/metrics.py (imported as ``M``).

What is compared (all on ln(1 + CP_T), T = median library size of the observed context cells)
    A  real perturbed   solution group 'gene_context'     (technical_duplicate: half T_A only)
    B  real control     solution group 'control_context'  = the query cells, observed counts
    C  predicted        prediction layers['perturbed']    = the query cells after the swap

Genes scored (same list for every method of a guide)
    gene_set='top_deg' (default): the top-n_top_deg DEGs of A vs B (scanpy t-test on all
        g-context cells), after a detection filter (detected in >= min_detection of the cells
        of A or of B) and DEG filters (adjusted p <= max_padj, |log2 FC| >= min_abs_lfc),
        ranked by |t-test score|.
    gene_set='all': every gene.

Metrics
    rmse             RMSE across the scored genes between the mean profiles of C and A.
    energy_distance  unbiased energy distance between the cells of C and A, in a PCA space
                     (n_comps=20 by default) fit on the observed cells (A + B) of the scored genes.
    pearson_delta    Pearson across the scored genes between the observed log2 FC (A vs B) and
                     the predicted log2 FC (C vs B), both scanpy t-test log fold changes.
                     NaN when a fold change is constant (no_change predicts no change).

Input contract
    solution   : obs['group'] in {'control_context', 'gene_context'}, layers['counts'],
                 uns: dataset_id, normalization_id, query_id [, target_sum]
    prediction : one row per control-context cell (same obs_names), layers['control'],
                 layers['perturbed'], uns: dataset_id, normalization_id, method_id, query_id,
                 prediction_scale [, control_mode='technical_duplicate', techdup_reference_obs]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import metrics as M  # src/shared/metrics.py (shipped as a viash resource)


VALID_SCALES = {"counts", "linear", "rate", "unit", "log1p", "log"}
FAMILIES = ("rmse", "energy_distance", "pearson_delta")
GENE_SETS = ("top_deg", "all")
GENE_DEFAULTS = dict(gene_set="top_deg", n_top_deg=50, min_detection=0.1, max_padj=0.05,
                     min_abs_lfc=0.25)


# --------------------------------------------------------------------------- #
# CLI overrides (lets `python script.py --input_solution ...` work outside viash)
# --------------------------------------------------------------------------- #
def _str2bool(v) -> bool:
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in {"1", "true", "t", "yes", "y"}:
        return True
    if s in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"not a boolean: {v!r}")


def apply_cli_overrides(par: dict, argv: list[str] | None = None) -> dict:
    """Override ``par`` entries from ``--key value`` flags on the command line.

    Viash fills ``par`` itself, so this is a no-op there; it only matters when the
    script is run directly with python during development. Types follow the
    defaults in ``par`` (bool flags accept a bare ``--pca``).
    """
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        return par
    ap = argparse.ArgumentParser(allow_abbrev=False)
    for key, default in par.items():
        flag = f"--{key}"
        if isinstance(default, bool):
            ap.add_argument(flag, type=_str2bool, nargs="?", const=True, default=default)
        elif isinstance(default, int):
            ap.add_argument(flag, type=int, default=default)
        elif isinstance(default, float):
            ap.add_argument(flag, type=float, default=default)
        else:
            ap.add_argument(flag, default=default)
    ns, unknown = ap.parse_known_args(argv)
    if unknown:
        print(f"[warn] ignoring unknown arguments: {unknown}", file=sys.stderr)
    out = dict(par)
    out.update(vars(ns))
    return out


# --------------------------------------------------------------------------- #
# validation + extraction
# --------------------------------------------------------------------------- #
def _check_finite(name: str, mat: np.ndarray) -> None:
    if not np.isfinite(mat).all():
        raise ValueError(f"Non-finite expression values in {name}")


def prepare_inputs(solution, prediction, target_sum="auto") -> dict:
    """Validate solution/prediction and return dense matrices + the CP_T target."""
    assert prediction.var_names.equals(solution.var_names), "var_names differ"
    assert prediction.var_names.is_unique, "prediction var_names not unique"
    assert prediction.obs_names.is_unique, "prediction obs_names not unique"
    assert solution.obs_names.is_unique, "solution obs_names not unique"
    for key in ("dataset_id", "normalization_id", "query_id"):
        assert prediction.uns[key] == solution.uns[key], f"uns['{key}'] differs"

    group = solution.obs["group"].astype(str)
    control_solution = solution[(group == "control_context").to_numpy()]
    perturbed_solution = solution[(group == "gene_context").to_numpy()]

    if set(prediction.obs_names) != set(control_solution.obs_names):
        raise ValueError("prediction obs_names must equal the solution's control_context cells")
    control_solution = control_solution[prediction.obs_names]

    obs_control = M.to_dense(control_solution.layers["counts"])
    obs_perturbed = M.to_dense(perturbed_solution.layers["counts"])
    pred_control = M.to_dense(prediction.layers["control"])
    pred_perturbed = M.to_dense(prediction.layers["perturbed"])

    native = str(prediction.uns["prediction_scale"])
    if native not in VALID_SCALES:
        raise ValueError(f"Unknown prediction scale: {native}")

    for name, mat in (("solution control_context", obs_control),
                      ("solution gene_context", obs_perturbed),
                      ("prediction 'control'", pred_control),
                      ("prediction 'perturbed'", pred_perturbed)):
        _check_finite(name, mat)

    if min(len(obs_control), len(obs_perturbed)) < 2:
        raise ValueError("Insufficient context cells (need >= 2 per context)")

    if target_sum in (None, "", "auto"):
        ts = solution.uns.get("target_sum", None)
        if ts is None:
            ts = M.median_library(np.vstack([obs_control, obs_perturbed]))
        target_sum = float(ts)
    else:
        target_sum = float(target_sum)
    if not np.isfinite(target_sum) or target_sum <= 0:
        raise ValueError("Invalid normalization target")

    # Positive control (control_methods/technical_duplicate): its 'perturbed' rows are drawn
    # from half T_B of the g-context cells, so it is scored against the other half T_A only.
    if str(prediction.uns.get("control_mode", "")) == "technical_duplicate":
        ref = {str(x) for x in list(prediction.uns["techdup_reference_obs"])}
        keep = perturbed_solution.obs_names.isin(list(ref))
        if keep.sum() < 2:
            raise ValueError("technical_duplicate: fewer than 2 reference (T_A) cells in the solution")
        obs_perturbed = obs_perturbed[keep]

    return dict(obs_control=obs_control, obs_perturbed=obs_perturbed,
                obs_perturbed_all=M.to_dense(perturbed_solution.layers["counts"]),
                pred_control=pred_control, pred_perturbed=pred_perturbed,
                native=native, target_sum=target_sum,
                var_names=np.asarray(solution.var_names.astype(str)))


# --------------------------------------------------------------------------- #
# common scale + scanpy t-test
# --------------------------------------------------------------------------- #
def common_scale(x: dict) -> dict:
    """ln(1 + CP_T) for A (scored half), A_all (every g-context cell), B and C."""
    ts = x["target_sum"]
    return dict(
        A=M.to_common_scale(x["obs_perturbed"], "counts", ts),
        A_all=M.to_common_scale(x["obs_perturbed_all"], "counts", ts),
        B=M.to_common_scale(x["obs_control"], "counts", ts),
        C=M.to_common_scale(x["pred_perturbed"], x["native"], ts),
    )


def ttest(group: np.ndarray, ref: np.ndarray, var_names) -> pd.DataFrame:
    """scanpy rank_genes_groups (method='t-test') of ``group`` vs ``ref`` on log1p data.
    Returns scores, logfoldchanges (log2), pvals_adj per gene, in ``var_names`` order."""
    import anndata as ad
    import scanpy as sc

    a = ad.AnnData(
        X=np.vstack([group, ref]).astype(np.float32),
        obs=pd.DataFrame({"grp": pd.Categorical(["group"] * len(group) + ["ref"] * len(ref),
                                                categories=["group", "ref"])},
                         index=[f"c{i}" for i in range(len(group) + len(ref))]),
        var=pd.DataFrame(index=pd.Index(list(var_names), dtype=object)),
    )
    a.uns["log1p"] = {"base": None}  # natural-log data, as scanpy expects
    sc.tl.rank_genes_groups(a, "grp", groups=["group"], reference="ref", method="t-test",
                            n_genes=a.n_vars)
    df = sc.get.rank_genes_groups_df(a, group="group").set_index("names")
    return df.reindex(list(var_names))[["scores", "logfoldchanges", "pvals_adj"]]


def select_genes(x: dict, s: dict, gene_set="top_deg", n_top_deg=50, min_detection=0.1,
                 max_padj=0.05, min_abs_lfc=0.25) -> np.ndarray:
    """Indices of the genes to score. The DEG list uses ALL g-context cells vs the control
    context, so it is the same for every method of a guide (technical_duplicate included)."""
    n = len(x["var_names"])
    if gene_set == "all":
        return np.arange(n)
    if gene_set != "top_deg":
        raise ValueError(f"gene_set must be one of {GENE_SETS}, got {gene_set!r}")
    df = ttest(s["A_all"], s["B"], x["var_names"])
    detected = np.maximum((s["A_all"] > 0).mean(axis=0), (s["B"] > 0).mean(axis=0)) >= float(min_detection)
    score = df["scores"].to_numpy(dtype=float)
    lfc = df["logfoldchanges"].to_numpy(dtype=float)
    padj = df["pvals_adj"].to_numpy(dtype=float)
    ok = (detected & np.isfinite(score) & np.isfinite(lfc) & (padj <= float(max_padj))
          & (np.abs(lfc) >= float(min_abs_lfc)))
    cand = np.flatnonzero(ok)
    idx = cand[np.argsort(-np.abs(score[cand]), kind="stable")][: int(n_top_deg)]
    print(f"[genes] top_deg: {int(detected.sum())}/{n} genes pass detection >= {min_detection}, "
          f"{len(cand)} pass padj <= {max_padj} and |log2FC| >= {min_abs_lfc}; scoring {len(idx)}",
          flush=True)
    if len(idx) == 0:
        raise ValueError("no gene passes the detection and DEG filters: relax --min_detection, "
                         "--max_padj or --min_abs_lfc, or use --gene_set all")
    return np.sort(idx)


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def rmse_scores(s: dict, idx: np.ndarray) -> dict:
    d = M.pseudobulk(s["C"][:, idx]) - M.pseudobulk(s["A"][:, idx])
    return {"rmse": float(np.sqrt(np.mean(d ** 2)))}


def energy_distance_scores(s: dict, idx: np.ndarray, pca=True, n_comps=20, random_state=0) -> dict:
    ed = M.edistance_report(s["A"][:, idx], s["C"][:, idx], base=s["B"][:, idx], use_pca=bool(pca),
                            n_comps=int(n_comps), random_state=int(random_state))
    return {"energy_distance": float(ed["ed_edist"]), "_ed_space": ed["ed_space"]}


def pearson_delta_scores(x: dict, s: dict, idx: np.ndarray) -> dict:
    obs = ttest(s["A"], s["B"], x["var_names"])["logfoldchanges"].to_numpy(dtype=float)[idx]
    pred = ttest(s["C"], s["B"], x["var_names"])["logfoldchanges"].to_numpy(dtype=float)[idx]
    ok = np.isfinite(obs) & np.isfinite(pred)
    if ok.sum() < 3 or obs[ok].std() == 0 or pred[ok].std() == 0:
        return {"pearson_delta": np.nan}
    return {"pearson_delta": float(np.corrcoef(obs[ok], pred[ok])[0, 1])}


def evaluate_predictions(solution, prediction, metrics_to_compute=FAMILIES, target_sum="auto",
                         gene_set="top_deg", n_top_deg=50, min_detection=0.1, max_padj=0.05,
                         min_abs_lfc=0.25, pca=True, n_comps=20, random_state=0) -> dict:
    """Compute the requested metrics -> {metric_id: value} (+ '_'-prefixed run info)."""
    unknown = [m for m in metrics_to_compute if m not in FAMILIES]
    if unknown:
        raise ValueError(f"unknown metrics {unknown}; known: {FAMILIES}")
    x = prepare_inputs(solution, prediction, target_sum=target_sum)
    s = common_scale(x)
    idx = select_genes(x, s, gene_set=gene_set, n_top_deg=n_top_deg, min_detection=min_detection,
                       max_padj=max_padj, min_abs_lfc=min_abs_lfc)
    scores: dict = {}
    if "rmse" in metrics_to_compute:
        scores.update(rmse_scores(s, idx))
    if "energy_distance" in metrics_to_compute:
        scores.update(energy_distance_scores(s, idx, pca=pca, n_comps=n_comps, random_state=random_state))
    if "pearson_delta" in metrics_to_compute:
        scores.update(pearson_delta_scores(x, s, idx))
    scores.update(_target_sum=x["target_sum"], _gene_set=gene_set,
                  _genes=[str(g) for g in x["var_names"][idx]])
    return scores


# --------------------------------------------------------------------------- #
# output
# --------------------------------------------------------------------------- #
def write_scores(path: str, prediction, scores: dict, metric_ids) -> None:
    """Write the score file: ``*.json`` = strict JSON (NaN -> null, so Nextflow's JsonSlurper
    parses it); ``*.zarr`` / ``*.h5ad`` = AnnData with uns metric_ids / metric_values.
    Both record the gene set and the scored genes."""
    metric_ids = list(metric_ids)
    values = [float(scores.get(m, np.nan)) for m in metric_ids]
    meta = {k: str(prediction.uns[k])
            for k in ("dataset_id", "normalization_id", "method_id", "query_id")
            if k in prediction.uns}
    genes = list(scores.get("_genes", []))
    run = {"gene_set": str(scores.get("_gene_set", "")), "n_genes": len(genes)}
    if "_ed_space" in scores:
        run["ed_space"] = str(scores["_ed_space"])

    p = str(path)
    if p.endswith(".json"):
        out = {**meta, "metric_ids": metric_ids,
               "metric_values": [v if math.isfinite(v) else None for v in values],
               **run, "scored_genes": genes}
        Path(p).write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    else:
        import anndata as ad
        out = ad.AnnData(uns={**meta, "metric_ids": metric_ids,
                              "metric_values": np.asarray(values, dtype=np.float64),
                              "target_sum": float(scores.get("_target_sum", np.nan)),
                              **run, "scored_genes": np.asarray(genes, dtype=object)})
        if p.endswith(".h5ad"):
            out.write_h5ad(p)
        else:
            out.write_zarr(p)

    for m, v in zip(metric_ids, values):
        print(f"{m:30s}: {v:.6f}")
    print(f"[{run['gene_set']}] {run['n_genes']} genes scored. Saved to: {p}")
