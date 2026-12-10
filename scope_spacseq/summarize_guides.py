"""Mean of each metric per method across guides.
Run from ~/SCOPE:  ~/.mamba/envs/sperb/bin/python summarize_guides.py [guides_done.txt]
Reads results/scope_lm01/<guide>/scores_summary_top100.csv and ..._all_genes.csv and writes
results/scope_lm01/all_guides<tag>.csv (every guide) and mean_over_guides<tag>.csv (the means)."""
import sys
from pathlib import Path

import pandas as pd

GUIDES = Path(sys.argv[1] if len(sys.argv) > 1 else "guides_done.txt").read_text().split()
ROOT = Path("results/scope_lm01")
METRICS = ["rmse", "energy_distance", "pearson_delta"]
FIRST = ["technical_duplicate", "no_change"]

for tag, label in (("_top100", "top-100 DEGs"), ("_all_genes", "all genes")):
    frames, missing = [], []
    for g in GUIDES:
        f = ROOT / g / f"scores_summary{tag}.csv"
        if f.exists():
            frames.append(pd.read_csv(f).assign(guide=g))
        else:
            missing.append(g)
    if not frames:
        print(f"[{label}] no scores found - run run_metrics.sh first"); continue
    long = pd.concat(frames)[["guide", "method"] + METRICS]
    long.to_csv(ROOT / f"all_guides{tag}.csv", index=False)

    agg = long.groupby("method")[METRICS].agg(["mean", "std", "count"])   # NaN (null) skipped
    order = [m for m in FIRST if m in agg.index] + sorted(m for m in agg.index if m not in FIRST)
    agg = agg.loc[order]
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg.to_csv(ROOT / f"mean_over_guides{tag}.csv")

    print(f"\n=== {label}: mean (sd) over {long.guide.nunique()} guides"
          + (f", missing {len(missing)}: {' '.join(missing)}" if missing else ""))
    w = max(len(m) for m in order) + 2
    print(f"{'method':<{w}}" + "".join(f"{k:>24}" for k in METRICS))
    for m in order:
        cells = []
        for k in METRICS:
            n = int(agg.loc[m, f"{k}_count"])
            cells.append("null" if n == 0 else f"{agg.loc[m, f'{k}_mean']:.4f} ({agg.loc[m, f'{k}_std']:.4f}) n={n}")
        print(f"{m:<{w}}" + "".join(f"{c:>24}" for c in cells))
    print(f"-> {ROOT / f'mean_over_guides{tag}.csv'}, {ROOT / f'all_guides{tag}.csv'}")
print("\nlower is better: rmse, energy_distance | higher is better: pearson_delta")
