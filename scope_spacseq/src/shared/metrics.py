"""
src/shared/metrics.py -- error / accuracy metrics for SCOPE predictions.

Two metric families, ported and unified from the SPERB task2 scripts
(``run_absmetrics.py`` -> ``abs_accuracy_metrics_neighbor`` + ``edistance_report``,
and ``run_sweep.py`` -> delta-correlation):

1. ABSOLUTE PSEUDOBULK ACCURACY  (per gene, per method)
   Compare the predicted *perturbed-neighbour* profile against the OBSERVED
   neighbour profile of REAL perturbed senders.
   * predicted  = the method's counterfactual layer on control-context readout cells
   * ground truth = measured counts on gene-context readout cells (real-KO neighbours)
   Both are pooled to a pseudobulk (mean over cells) and compared with
   mse / rmse / mae / l2 / r2 / pearson / spearman / cosine.

2. E-DISTANCE  (distributional, keeps every cell)
   Unbiased energy distance between the two full (cells x genes) populations,
   plus the do-nothing baseline ratio  E(GT,pred) / E(GT, control-adjacent).

3. LFC CORRELATION  (SCOPE-native, optional)
   Predicted log2FC (counterfactual vs baseline on control-context cells) vs
   observed log2FC (gene-context vs control-context measured counts), scored by
   spearman / pearson / cosine across genes.

SCALING (the part that makes cross-method MSE meaningful)
---------------------------------------------------------
Every matrix is mapped to ONE common scale before any metric:

    phi(x)  ->  normalize_total(target_sum)  ->  log1p          ==  ln(1 + CP_T)

``phi`` is the per-method inverse link to non-negative linear expression:
  * count-like / rate / unit-norm layers:  phi(x) = max(x, 0)
  * log1p-space layers (expm1 needed)   :  phi(x) = max(expm1(x), 0)
``target_sum`` defaults to the observed median non-zero library size ("auto").
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr, pearsonr


# --------------------------------------------------------------------------- #
# dense / scaling
# --------------------------------------------------------------------------- #
def to_dense(x) -> np.ndarray:
    if sp.issparse(x):
        x = x.toarray()
    return np.asarray(x, dtype=np.float64)


def median_library(counts: np.ndarray) -> float:
    """Median non-zero library size (scanpy convention) -> normalization target."""
    s = np.asarray(counts, dtype=np.float64).sum(axis=1)
    s = s[s > 0]
    return float(np.median(s)) if s.size else 1.0


def to_linear(mat: np.ndarray, native: str) -> np.ndarray:
    """Invert a method's native link to non-negative linear expression.

    native in {"linear", "counts", "rate", "unit"}  -> clip>=0
    native in {"log1p", "log"}                        -> expm1 then clip>=0
    """
    m = to_dense(mat)
    if native in ("log1p", "log"):
        m = np.expm1(m)
    return np.clip(m, 0.0, None)


def cp_normalize(linear: np.ndarray, target_sum: float, eps: float = 1e-12) -> np.ndarray:
    """Row-normalise each cell to a fixed library size ``target_sum`` (CP_T)."""
    lib = linear.sum(axis=1, keepdims=True)
    return linear / (lib + eps) * target_sum


def to_common_scale(mat: np.ndarray, native: str, target_sum: float,
                    normalize: bool = True, log1p: bool = True) -> np.ndarray:
    """phi -> normalize_total(target_sum) -> log1p  == ln(1 + CP_T)."""
    lin = to_linear(mat, native)
    out = cp_normalize(lin, target_sum) if normalize else lin
    return np.log1p(out) if log1p else out


# --------------------------------------------------------------------------- #
# pseudobulk absolute accuracy
# --------------------------------------------------------------------------- #
def split_halves(n: int, seed: int = 0, frac: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Disjoint A/B split of ``n`` row positions, deterministic given ``seed``.

    Used by the ``technical_duplicate`` positive control: ``frac`` of the cells go
    to half A (the reference), the rest to half B (the "prediction"). Both halves
    are drawn from the SAME observed population, so scoring B against A measures the
    empirical noise ceiling (finite cells + spatial variation), not a model.
    Returns two sorted index arrays whose union is ``range(n)`` and which are
    disjoint. The run script and the metric share this function so their splits
    agree exactly.
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    k = int(np.floor(frac * n))
    return np.sort(perm[:k]), np.sort(perm[k:])


def pseudobulk(expr: np.ndarray, agg: str = "mean") -> np.ndarray:
    expr = np.asarray(expr, dtype=np.float64)
    return expr.sum(axis=0) if agg == "sum" else expr.mean(axis=0)


def abs_metrics(gt_vec: np.ndarray, pred_vec: np.ndarray) -> dict:
    """mse / rmse / mae / l2 / r2 / pearson / spearman / cosine between two
    aligned 1-D pseudobulk vectors (same, common, log1p(CP_T) scale)."""
    g = np.asarray(gt_vec, dtype=np.float64)
    p = np.asarray(pred_vec, dtype=np.float64)
    d = p - g
    ss_res = float(np.sum(d ** 2))
    ss_tot = float(np.sum((g - g.mean()) ** 2))
    denom = float(np.linalg.norm(g) * np.linalg.norm(p))
    return {
        "mse": float(np.mean(d ** 2)),
        "rmse": float(np.sqrt(np.mean(d ** 2))),
        "mae": float(np.mean(np.abs(d))),
        "l2": float(np.linalg.norm(d)),
        "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
        "pearson": float(np.corrcoef(g, p)[0, 1]) if g.std() > 0 and p.std() > 0 else np.nan,
        "spearman": float(spearmanr(g, p).correlation),
        "cosine": float(g @ p / denom) if denom > 0 else np.nan,
    }


# --------------------------------------------------------------------------- #
# E-distance (unbiased energy distance), ported from SPERB edistance_sc.py
# --------------------------------------------------------------------------- #
def _mean_offdiag(D: np.ndarray) -> float:
    n = D.shape[0]
    if n < 2:
        return np.nan
    return float((D.sum() - np.trace(D)) / (n * (n - 1)))


def edistance(X: np.ndarray, Y: np.ndarray, metric: str = "euclidean",
              unbiased: bool = True, return_terms: bool = False):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    delta = float(cdist(X, Y, metric=metric).mean())
    Dxx, Dyy = cdist(X, X, metric=metric), cdist(Y, Y, metric=metric)
    if unbiased:
        sx, sy = _mean_offdiag(Dxx), _mean_offdiag(Dyy)
    else:
        sx, sy = float(Dxx.mean()), float(Dyy.mean())
    val = 2.0 * delta - sx - sy
    if return_terms:
        return val, {"delta_xy": delta, "sigma_xx": sx, "sigma_yy": sy}
    return val


def _observed_pca(X_obs: np.ndarray, n_comps: int, random_state: int):
    from sklearn.decomposition import PCA
    X_obs = np.asarray(X_obs, dtype=np.float64)
    n = int(min(n_comps, X_obs.shape[0] - 1, X_obs.shape[1]))
    return PCA(n_components=n, random_state=random_state).fit(X_obs)


def edistance_report(gt: np.ndarray, pred: np.ndarray, base: np.ndarray | None = None,
                     use_pca: bool = False, n_comps: int = 50, random_state: int = 0) -> dict:
    """Energy distance GT vs pred (+ the do-nothing baseline ratio). PCA is fit on
    observed cells only (GT [+ base]); predictions are only projected."""
    gt = np.asarray(gt, dtype=np.float64)
    pr = np.asarray(pred, dtype=np.float64)
    ba = None if base is None else np.asarray(base, dtype=np.float64)
    if use_pca:
        fit_on = gt if ba is None else np.vstack([gt, ba])
        f = _observed_pca(fit_on, n_comps, random_state)
        gt, pr = f.transform(gt), f.transform(pr)
        ba = None if ba is None else f.transform(ba)
    out = {"ed_space": f"pca{gt.shape[1]}" if use_pca else "gene"}
    e, t = edistance(gt, pr, "euclidean", True, return_terms=True)
    out["ed_edist"] = float(e)
    out["ed_spread_gt"] = t["sigma_xx"]
    out["ed_spread_pred"] = t["sigma_yy"]
    out["ed_cross"] = t["delta_xy"]
    out["ed_spread_ratio"] = (t["sigma_yy"] / t["sigma_xx"]) if t["sigma_xx"] > 0 else np.nan
    if ba is not None and ba.shape[0] >= 2:
        eb = edistance(gt, ba, "euclidean", True)
        out["ed_edist_baseline"] = float(eb)
        out["ed_ratio_vs_baseline"] = float(e / eb) if eb > 0 else np.nan
    return out


# --------------------------------------------------------------------------- #
# LFC (log2 fold-change) + correlation
# --------------------------------------------------------------------------- #
def lfc(num_cells: np.ndarray, den_cells: np.ndarray, target_sum: float,
        native_num: str = "linear", native_den: str = "linear", eps: float = 1e-6) -> np.ndarray:
    """log2 FC of two cell populations' mean CP_T expression (linear scale)."""
    a = cp_normalize(to_linear(num_cells, native_num), target_sum).mean(axis=0)
    b = cp_normalize(to_linear(den_cells, native_den), target_sum).mean(axis=0)
    return np.log2((a + eps) / (b + eps))


def corr_metrics(x: np.ndarray, y: np.ndarray, prefix: str = "lfc_") -> dict:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return {f"{prefix}spearman": np.nan, f"{prefix}pearson": np.nan,
                f"{prefix}cosine": np.nan, f"{prefix}n": int(m.sum())}
    xv, yv = x[m], y[m]
    denom = float(np.linalg.norm(xv) * np.linalg.norm(yv))
    return {
        f"{prefix}spearman": float(spearmanr(xv, yv).correlation),
        f"{prefix}pearson": float(pearsonr(xv, yv)[0]),
        f"{prefix}cosine": float(xv @ yv / denom) if denom > 0 else np.nan,
        f"{prefix}n": int(m.sum()),
    }


def top_deg_index(observed_lfc: np.ndarray, n_top: int) -> np.ndarray:
    """Indices of the top-|observed LFC| genes (the DE genes to score on)."""
    finite = np.isfinite(observed_lfc)
    order = np.argsort(-np.abs(np.where(finite, observed_lfc, 0.0)))
    return order[:n_top]
