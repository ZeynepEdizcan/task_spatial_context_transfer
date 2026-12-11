"""OpenProblems-style leaderboard (funky heatmap) for the SCOPE lm_01 results.
Run from ~/SCOPE:  ~/.mamba/envs/sperb/bin/python make_leaderboard.py
Reads  results/scope_lm01/all_guides_{all_genes,top100}.csv  (one row per guide x method)
Writes results/scope_lm01/leaderboard/
         scaled_scores_<tag>.csv   long table: raw, scaled, clipped score per guide x method x metric
         leaderboard_<tag>.csv     one row per method: mean score, per-guide and per-metric scores
         leaderboard_<tag>.png/svg funky heatmap

Scoring follows the OpenProblems results pipeline:
  * every guide is a dataset; per dataset and metric the raw value is scaled between the two
    controls: no_change (negative) and technical_duplicate (positive). The worse of the two maps
    to 0 and the better to 1 (min/max over the controls, so an inverted control pair is not
    turned upside down). pearson_delta is undefined for no_change (constant fold change); its
    negative-control value is taken as 0 (no correlation).
  * missing values (failed metric) score 0; scaled scores are clipped to [0, 1] before averaging.
  * dataset score = mean over metrics, metric score = mean over datasets,
    overall score = mean over all dataset x metric scores; methods are ranked by it.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colormaps as cm
from matplotlib.patches import Circle, Rectangle

ROOT = Path("results/scope_lm01")
OUT = ROOT / "leaderboard"
METRICS = {"rmse": ("RMSE", False), "energy_distance": ("Energy distance", False),
           "pearson_delta": ("Pearson delta", True)}          # name -> (label, maximize)
NEG, POS = "no_change", "technical_duplicate"
LABELS = {"technical_duplicate": "Technical Duplicate", "no_change": "No Change",
          "cellina": "Cellina", "ct_mean_shift": "Cell-Type Mean Shift",
          "mean_shift": "Context Mean Shift", "ridge_expression": "Ridge Expression",
          "spatialprop": "SpatialProp", "steamboat": "Steamboat"}
CONTROLS = {NEG: "negative control", POS: "positive control"}
GENE_SETS = {"all_genes": "all genes", "top100": "top-100 DEGs"}


def scale(long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (guide, metric), g in long.groupby(["guide", "metric"]):
        maximize = METRICS[metric][1]
        v = g.set_index("method")["value"]
        neg = v.get(NEG, np.nan)
        if metric == "pearson_delta" and np.isnan(neg):
            neg = 0.0
        pos = v.get(POS, np.nan)
        lo, hi = (min(neg, pos), max(neg, pos))
        worst, best = (lo, hi) if maximize else (hi, lo)
        for m, x in v.items():
            if m == NEG and metric == "pearson_delta" and np.isnan(x):
                x = 0.0
            s = np.nan if np.isnan(x) or best == worst else (x - worst) / (best - worst)
            rows.append(dict(guide=guide, method=m, metric=metric, value=v[m], scaled=s,
                             controls_inverted=bool((pos < neg) if maximize else (pos > neg))))
    out = pd.DataFrame(rows)
    out["score"] = out["scaled"].fillna(0).clip(0, 1)
    return out


def summarise(sc: pd.DataFrame) -> pd.DataFrame:
    overall = sc.groupby("method")["score"].mean().rename("mean_score")
    per_ds = sc.groupby(["method", "guide"])["score"].mean().unstack()
    per_ds.columns = [f"dataset:{c}" for c in per_ds.columns]
    per_m = sc.groupby(["method", "metric"])["score"].mean().unstack()[list(METRICS)]
    per_m.columns = [f"metric:{c}" for c in per_m.columns]
    tab = pd.concat([overall, per_m, per_ds], axis=1).sort_values("mean_score", ascending=False)
    tab.insert(0, "label", [LABELS.get(m, m) for m in tab.index])
    tab.insert(1, "type", [CONTROLS.get(m, "method") for m in tab.index])
    tab.insert(2, "rank", range(1, len(tab) + 1))
    return tab


def funky_heatmap(tab: pd.DataFrame, title: str, subtitle: str, path: Path):
    ds_cols = [c for c in tab.columns if c.startswith("dataset:")]
    m_cols = [f"metric:{m}" for m in METRICS]
    n_rows = len(tab)
    name_w, bar_w, gap, cw = 5.8, 3.0, 0.5, 1.0     # widths in cell units
    x_bar = name_w
    x_met = x_bar + bar_w + gap
    x_ds = x_met + len(m_cols) * cw + gap
    width = max(x_ds + len(ds_cols) * cw + 0.3, 34.0)
    head = 6.2                                        # header height in cell units
    height = head + n_rows + 2.2

    unit = 0.30
    fig = plt.figure(figsize=(width * unit, height * unit))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width); ax.set_ylim(height, 0); ax.axis("off")

    ax.text(0.15, 0.9, title, fontsize=12, weight="bold", va="center")
    ax.text(0.15, 1.9, subtitle, fontsize=7.5, color="#555", va="center")

    blues, reds, greys = cm["Blues"], cm["Reds"], cm["Greys"]
    # group headers
    for x0, x1, lab, col in ((x_bar, x_bar + bar_w, "Overall", "#555"),
                             (x_met, x_met + len(m_cols) * cw, "Metrics", reds(0.75)),
                             (x_ds, x_ds + len(ds_cols) * cw, "Datasets (guides)" if len(ds_cols) > 3 else "Guides", blues(0.75))):
        ax.add_patch(Rectangle((x0 + 0.05, 2.6), x1 - x0 - 0.1, 0.8, color=col, lw=0))
        ax.text((x0 + x1) / 2, 3.0, lab, color="white", fontsize=7.5, weight="bold", ha="center", va="center")
    # column headers (rotated)
    ax.text(x_bar + 0.1, head - 0.15, "Mean score", fontsize=6.5, rotation=0, va="bottom")
    for i, c in enumerate(m_cols):
        ax.text(x_met + (i + 0.5) * cw, head - 0.15, METRICS[c.split(":")[1]][0], fontsize=6.5,
                rotation=60, ha="left", va="bottom", rotation_mode="anchor")
    for i, c in enumerate(ds_cols):
        ax.text(x_ds + (i + 0.5) * cw, head - 0.15, c.split(":")[1], fontsize=6.5,
                rotation=60, ha="left", va="bottom", rotation_mode="anchor")

    for r, (method, row) in enumerate(tab.iterrows()):
        y = head + r
        if r % 2 == 0:
            ax.add_patch(Rectangle((0, y), width, 1, color="#f2f2f2", lw=0, zorder=0))
        ctrl = row["type"] != "method"
        ax.text(0.15, y + 0.5, f"{row['rank']}", fontsize=7, va="center", color="#777")
        ax.text(0.75, y + 0.5, row["label"], fontsize=7.5, va="center",
                style="italic" if ctrl else "normal", color="#666" if ctrl else "black",
                weight="normal" if ctrl else "bold")
        # overall bar
        s = row["mean_score"]
        ax.add_patch(Rectangle((x_bar + 0.05, y + 0.18), (bar_w - 1.1) * s, 0.64,
                               color=greys(0.35 + 0.55 * s), lw=0))
        ax.text(x_bar + 0.15 + (bar_w - 1.1) * s, y + 0.5, f"{s:.2f}", fontsize=6.5, va="center")
        for cols, x0, cmap in ((m_cols, x_met, reds), (ds_cols, x_ds, blues)):
            for i, c in enumerate(cols):
                v = row[c]
                cx = x0 + (i + 0.5) * cw
                if np.isnan(v):
                    continue
                rad = 0.08 + 0.38 * v
                ax.add_patch(Circle((cx, y + 0.5), rad, color=cmap(0.15 + 0.8 * v), lw=0))
    # legend
    ly = head + n_rows + 0.9
    ax.text(0.15, ly, "Score (0 = worse control, 1 = better control; clipped to [0, 1]):",
            fontsize=6.5, va="center", color="#444")
    for i, v in enumerate([0, 0.25, 0.5, 0.75, 1.0]):
        cx = 18.5 + i * 1.3
        ax.add_patch(Circle((cx, ly), 0.08 + 0.38 * v, color=greys(0.15 + 0.8 * v), lw=0))
        ax.text(cx, ly + 0.75, f"{v:g}", fontsize=6, ha="center", va="center", color="#444")
    fig.savefig(path.with_suffix(".png"), dpi=200)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for tag, label in GENE_SETS.items():
        wide = pd.read_csv(ROOT / f"all_guides_{tag}.csv")
        long = wide.melt(id_vars=["guide", "method"], value_vars=list(METRICS),
                         var_name="metric", value_name="value")
        sc = scale(long)
        sc.to_csv(OUT / f"scaled_scores_{tag}.csv", index=False)
        tab = summarise(sc)
        tab.to_csv(OUT / f"leaderboard_{tag}.csv", index_label="method", float_format="%.4f")
        n_ds = sc.guide.nunique()
        inv = sc[sc.method == POS].groupby("metric")["controls_inverted"].sum()
        inv_txt = ", ".join(f"{METRICS[m][0]} {int(inv[m])}/{n_ds}" for m in METRICS if inv[m])
        subtitle = (f"SCOPE lm_01 · {label} · {n_ds} guide{'s' if n_ds > 1 else ''} · "
                    f"controls: No Change (−), Technical Duplicate (+)"
                    + (f" · controls inverted in {inv_txt}" if inv_txt else ""))
        funky_heatmap(tab, f"Spatial perturbation prediction — {label}", subtitle, OUT / f"leaderboard_{tag}")
        print(f"\n=== {label} ({n_ds} guides)")
        print(tab[["label", "type", "mean_score"] + [f"metric:{m}" for m in METRICS]]
              .to_string(float_format=lambda x: f"{x:.3f}"))
        if inv_txt:
            print(f"controls inverted (No Change better than Technical Duplicate): {inv_txt}")
    print(f"\n-> {OUT}/")


if __name__ == "__main__":
    main()
