# SCOPE — Spatial COunterfactual PERturbation benchmark

SCOPE benchmarks **in-silico spatial perturbation** across six spatial-omics
models. Each model is asked the same question:

> If we perturb a guide gene in the **sender** cell type (`tumor`), how does the
> expression of neighbouring **readout** cells (`T cell`) change — and does the
> model's *predicted* effect match the *observed* spatial effect in held-out
> tissue?

Every model is evaluated with the **same leave-one-gene-out (LOGO) design**, the
same fixed-radius spatial contexts, the same donor-swap counterfactual, and the
same observed-vs-predicted log-fold-change (Spearman) metric, so the numbers are
directly comparable across architectures. This is the second-generation benchmark
built on the perturb-FISH dataset (the first lived scattered across `SPERB/`).

## Repository structure (OpenProblems task layout)

SCOPE follows the [OpenProblems](https://openproblems.bio) *task* layout — the
proof-of-concept stage, "one plain Python script per step" — **without** adopting
the OpenProblems tooling (no LaminDB, uv, Viash, Docker or Nextflow). Components
live under `scripts/` in subdirectories that mirror the OpenProblems `src/`
taxonomy:

| Directory | OpenProblems role | Contents |
|---|---|---|
| [`scripts/data_processors/`](scripts/data_processors/) | dataset loader + `process_dataset` | `benchmark.py` (strict-context split, LOGO hold-out, donor-swap counterfactual, LFC), `niche.py`, `presets.py` (dataset **and** component registry) |
| [`scripts/methods/`](scripts/methods/) | methods | the 6 spatial models + 3 simple baselines (`mean`, `linear`, `mlp`) |
| [`scripts/control_methods/`](scripts/control_methods/) | control methods | `run_no_change.py` — **negative control** (do-nothing floor); `run_technical_duplicate.py` — **positive control** (empirical noise ceiling) |
| [`scripts/metrics/`](scripts/metrics/) | metrics | `metrics.py`, `compute_metrics.py` → scores table with a `role` column |
| [`scripts/run_benchmark.py`](scripts/run_benchmark.py) | `run_benchmark.py` | single entrypoint: `--list` the roster, `--run {smoke,full} --dataset …` the pipeline |

As in OpenProblems, the two control methods **bracket** the metric scale: every
method's score should land between the negative control (what you score without
learning anything) and the positive control (the best the data allows). A score
outside that bracket points at a problem with the method or the metric. List the
roster and roles with:

```bash
python scripts/run_benchmark.py --list
```

### Datasets via LaminDB

Datasets can be stored as artifacts in a LaminDB instance **you own** (not
`openproblems-bio/openproblems-staging` — SCOPE borrows the task layout, it does not
integrate). LaminDB replaces the machine-specific absolute paths in
[`presets.py`](scripts/data_processors/presets.py) with a stable `uid`/`key`: register a
dataset once, then fetch it by id on any machine you can log in to. It is **optional** —
worth it when you run SCOPE on more than one machine, want versioning, or share data (e.g.
the SPAC slides currently live under another user's directory, so those paths are not
portable). Everything goes through `uv run --with "lamindb==…"`, so Lamin never touches the
mamba envs. Full setup (account, your own instance, upload, fetch) is in
[`docs/lamindb.md`](docs/lamindb.md).

There are **two kinds of dataset**, handled differently:

| Dataset | What it is | How it enters LaminDB |
|---|---|---|
| **perturb-FISH, SPAC-seq** (the benchmark's current datasets) | finished single `.h5ad` files | **register** as-is — one `lamin save <file> --key scope/<name>.h5ad` per file. No build step; `upload_dataset.py` is *not* for these. |
| **Spatial context-transfer studies** (`whole_brain_atlas`, `ovarian_cancer_xenium`, `colorectal_cancer_atlas`) | built from frozen SCOPE Task 1 results (anchors, PCA) into AnnData Zarr | **build + upload** with [`scripts/data_processors/upload_dataset.py`](scripts/data_processors/upload_dataset.py) (runs on the cluster where the results live). |

Either way, [`scripts/data_processors/fetch_dataset.py`](scripts/data_processors/fetch_dataset.py)
pulls any registered artifact (by `--manifest` / `--uid` / `--key`) back to a local
`.anndata.zarr` or `.h5ad` that the rest of the benchmark reads as a plain path.

## The benchmark design, in one paragraph

For each guide gene `g`:

1. **Spatial contexts (observed effect)** — on a fixed `RADIUS_UM` (150 µm)
   Euclidean neighbourhood (KD-tree on `obsm['spatial']`, microns), independent
   of the model's own graph. A readout cell is *control-context* if within `R` of
   ≥1 control sender and **no** targeting sender; *g-context* if within `R` of ≥1
   g-sender and no control / other-targeting sender.
2. **LOGO hold-out** — remove, **from training only**, the g-perturbed senders and
   the readout cells within `R` of any g-sender, so the model never sees `g`'s
   real neighbourhood effect.
3. **Counterfactual (donor-swap)** — on the full slice, overwrite each control
   sender's whole expression profile with a randomly sampled g-sender's profile
   (fixed seed), geometry unchanged, then decode.
4. **Score** — Spearman across genes between the **observed** LFC (measured
   counts, g-context vs control-context cells) and the **predicted** LFC
   (reconstructed expression on the same control-context cells, counterfactual vs
   baseline).

SpiderNet uses the equivalent *leave-one-perturbation-out* (LOPO) framing of the
same idea.

## The six models

| Model | Script | Architecture | Env interpreter |
|---|---|---|---|
| **SpiderNet** | [`scripts/methods/run_spidernet.py`](scripts/methods/run_spidernet.py) | Multilayer perceptron | `~/.mamba/envs/spidernet/bin/python` |
| **Steamboat** | [`scripts/methods/run_steamboat.py`](scripts/methods/run_steamboat.py) | Self-supervised multi-head attention | `~/.mamba/envs/steamboat/bin/python` |
| **Cellina (basal)** | [`scripts/methods/run_cellina_basal.py`](scripts/methods/run_cellina_basal.py) | Variational autoencoder | `~/.local/share/mamba/envs/cellina/bin/python` |
| **Cellina-GAT** | [`scripts/methods/run_cellina_gat.py`](scripts/methods/run_cellina_gat.py) | Variational autoencoder with Graph Attention Network| `~/.local/share/mamba/envs/cellina/bin/python` |
| **SpatialProp** | [`scripts/methods/run_spatialprop.py`](scripts/methods/run_spatialprop.py) | Graph neural network | `~/.mamba/envs/spatialprop/bin/python` |
| **Celcomen** | [`scripts/methods/run_celcomen.py`](scripts/methods/run_celcomen.py) | Graph neural network  | `~/.mamba/envs/sperb/bin/python` |

The **Cellina** and **spatialprop** drivers share the common benchmark core in
[`scripts/data_processors/benchmark.py`](scripts/data_processors/benchmark.py) (data loading, hold-out, contexts,
donor-swap, LFC, plots) so their results are produced by identical code. SpiderNet,
Steamboat and Celcomen implement the same design self-contained in their own driver
(each model's native API differs too much to share the counterfactual step).

## Baselines and controls

Four non-deep-learning reference baselines live alongside the models in
[`scripts/`](scripts/) (all run in the `sperb` env; `--output-dir` required). A
model that cannot beat these has not learned anything spatial or gene-specific.

| Baseline | Script | What it predicts |
|---|---|---|
| **no_change** | [`scripts/control_methods/run_no_change.py`](scripts/control_methods/run_no_change.py) | nothing changes — dataset used as-is (the null floor) |
| **mean** | [`scripts/methods/run_mean.py`](scripts/methods/run_mean.py) | mean profile of the *other* perturbations' neighbours |
| **mlp** | [`scripts/methods/run_mlp.py`](scripts/methods/run_mlp.py) | GenePT(gene) → MLP → neighbour delta (needs the GenePT embedding pickle) |
| **linear** | [`scripts/methods/run_linear.py`](scripts/methods/run_linear.py) | PCA + ridge source→neighbour map with in-silico knockout |

**Controls that bracket the metric scale.** `compute_metrics` tags each row with a
`role` so results read as *floor → methods → ceiling*:

* **no_change** (`role = negative_control`): do-nothing floor — the predicted
  perturbed profile is the unchanged control-context readout cells.
* **technical_duplicate** (`role = positive_control`,
  [`scripts/control_methods/run_technical_duplicate.py`](scripts/control_methods/run_technical_duplicate.py)): the
  empirical **noise ceiling**. It splits the *observed* perturbed-neighbour cells
  (the strict g-context) into two disjoint halves `T_A` / `T_B` and scores `T_B`
  against `T_A` — the best any method could do given finite cells and spatial
  variation. `compute_metrics` computes it on the fly (the run script only
  materialises the artifact: `layers['prediction']`, `obs['techdup_half']`,
  `uns['control_mode']='technical_duplicate'`); the split is shared via
  `metrics.split_halves(n, seed, frac)` so artifact and metric agree
  (`--td-seed` / `--td-frac`).

The mean and linear baselines tag spatial niches with `niche_all_cells` from
[`scripts/data_processors/niche.py`](scripts/data_processors/niche.py). Their **defaults match the models**: the same
`perturbfish_qc_celltypeannotation_27112026.h5ad` file, `tumor -> T cell`,
`obsm['spatial']` and a **150 µm** radius (every key/label is still overridable for
other datasets). See [`scripts/README_baselines.md`](scripts/README_baselines.md) for
the full per-baseline invocations, and run `bash scripts/run_baselines_smoke.sh` for
a RELA smoke test.

## Repository layout

All Python lives flat in `scripts/` (every `run_<tool>.py` auto-imports its
sibling modules `benchmark.py` / `niche.py` / `metrics.py`, so no `PYTHONPATH` is
needed — just call the right env's interpreter on the script).

```
SCOPE/
├── README.md
├── LICENSE
├── .gitignore
├── scripts/                      # ALL python + the shell runners
│   ├── benchmark.py              # data, LOGO hold-out, contexts, donor-swap, LFC, plots
│   ├── niche.py                  # niche_all_cells / NULL_PERTURBATION_LABELS (baselines)
│   ├── metrics.py                # error/accuracy metrics (abs pseudobulk, E-distance, LFC corr)
│   ├── run_spidernet.py  run_steamboat.py  run_cellina_basal.py  run_cellina_gat.py
│   ├── run_spatialprop.py  run_celcomen.py                        # the 6 models
│   ├── run_no_change.py  run_mean.py  run_mlp.py  run_linear.py   # the 4 baselines
│   ├── compute_metrics.py        # unified metrics over all methods -> results/metrics_summary.csv
│   ├── run_all_smoke.sh          # RELA-only smoke test across all models
│   ├── run_baselines_smoke.sh    # RELA-only smoke test across the 4 baselines
│   └── README_<tool>.md          # per-tool flag docs (spidernet, cellina, …, baselines)
├── environments/                 # conda/micromamba env exports (per model)
├── results/                      # outputs land here (git-ignored)
└── docs/
    ├── design.md                 # the benchmark design + Cellina→other-model config mapping
    └── running.md                # what runs on what data, how, and what comes out
```

## Data

All scripts default to the perturb-FISH QC/annotated dataset:

```
/home/edizcan/data/perturbfish_qc_celltypeannotation_27112026.h5ad   (154025 × 160)
```

* `obs['cell_type']` — sender `tumor` (94k), readout `T cell` (33k), plus `other`.
* `obs['perturbation']` — `Control` (4264), `unassigned` (144854, **not** a
  control), and 35 targeting guides. `Control`/guide labels also appear on some
  non-tumor cells, so every driver sets `sender_restrict=True` to count those
  roles only on tumor/sender cells.
* `X` — log1p-normalized; `layers['counts']` — raw integer counts;
  `obsm['spatial']` — already in microns (`um_per_px = 0.108`).

### Second dataset: SPAC-seq (per-slide)

SPAC-seq is supported as a second benchmark dataset, **evaluated one slide at a
time** (`lm_01` / `lm_02` / `lm_03` under
`/data/zeynep_thesis/spac_seq/processed/`). The slides share only ~1072 genes and
have slide-specific guide libraries, so they are **not** concatenated — each slide
keeps its full ~2k-HVG panel.

Roles and columns differ from perturb-FISH and are captured as a dataset preset in
[`scripts/data_processors/presets.py`](scripts/data_processors/presets.py) (`--dataset spac --slide lm_01`):

* sender `Non-immune cell` → readout `Macrophage`; species `mouse`.
* perturbation column `clone` (= `uns['perturbation_key']`, the clonal-lineage
  call, which covers more cells than the per-cell `guide` read) — defines the
  guide library and gene-contexts.
* **control** senders are read from a *separate* column, `guide` (`control_col`),
  where non-targeting `sgnon-targeting` is dense enough (395/40/463 per slide) for
  a viable strict control-context; in `clone` the non-targeting pool is too sparse
  (52 on lm_01 → strict control-context of 6). Control-precedence ensures a cell
  counted as control is never also a targeting sender.
* coordinates in microns live in `obsm['spatial_um']` (`obsm['spatial']` is pixels
  here); radius 150 µm; `layers['counts']` raw counts, `layers['lognorm']` log1p.

Run SPAC-seq:

```bash
# smoke: one slide, one guide, capped epochs
bash scripts/run_all_smoke_spac.sh lm_01            # 6 models
bash scripts/run_baselines_smoke_spac.sh lm_01      # 4 baselines

# full per-slide benchmark (heavy — launch under nohup)
bash scripts/run_spac_full.sh                       # all 3 slides, default guide set

# metrics for a slide
~/.mamba/envs/sperb/bin/python scripts/metrics/compute_metrics.py \
  --dataset spac --slide lm_01 --genes sgSema4b
```

The `--dataset`/`--slide` flags apply the preset to steamboat, cellina_basal,
cellina_gat, spatialprop and compute_metrics; the other drivers take the roles as
explicit CLI flags (the SPAC runner scripts pass them). Passing no `--dataset`
leaves every script on its perturb-FISH defaults.

## Running

Every model trains **one model per guide** (LOGO), so a full sweep is ~17–30
trainings. For a quick end-to-end check, run RELA only. On this NixOS box CUDA
needs the driver libs on the loader path:

```bash
export LD_LIBRARY_PATH=/run/opengl-driver/lib
```

Smoke test (RELA / small crop) across all models:

```bash
bash scripts/run_all_smoke.sh
```

Per model — see each model's README and the `CONFIG`/CLI at the top of its
script. Examples:

```bash
# SpiderNet (CLI; one LOPO model per --perturbation-gene)
LD_LIBRARY_PATH=/run/opengl-driver/lib ~/.mamba/envs/spidernet/bin/python \
  scripts/methods/run_spidernet.py \
  --perturbation-gene RELA --perturbed-cell-type tumor --neighbor-cell-type "T cell" \
  --output-dir results/spidernet
```

```bash
# Cellina basal (CONFIG dict at top of the script; genes_subset=["RELA"] by default)
LD_LIBRARY_PATH=/run/opengl-driver/lib ~/.local/share/mamba/envs/cellina/bin/python \
  scripts/methods/run_cellina_basal.py
```

```bash
# Celcomen (CLI; full slice. Do NOT pass --smoke for a real gene — it crops to an
# 1800 µm window and can leave the gene-context empty.)
LD_LIBRARY_PATH=/run/opengl-driver/lib ~/.mamba/envs/sperb/bin/python \
  scripts/methods/run_celcomen.py --genes RELA --out results/celcomen
```

## Environments

Per-model conda/micromamba env exports live in [`environments/`](environments/).
Build with micromamba (NixOS: enter the Nix `conda-shell` first; `micromamba run`
is broken here — call the env's interpreter directly). Example:

```bash
micromamba create -n steamboat -f environments/steamboat.yml
```

The model packages themselves (SpiderNet, Steamboat, Cellina, spatialprop's
`spatial_gnn`, Celcomen) are large upstream codebases installed into these envs or
checked out under `SPERB/tools/`. The spatialprop and celcomen drivers reference
those source trees via a `SPATIALPROP_SRC` / `CELCOMEN_SRC` constant at the top of
the script — point them at your checkout if it lives elsewhere.

> **GPU note (NixOS/Blackwell):** GPUs are RTX PRO 6000 Blackwell (sm_120); the
> envs use PyTorch cu128 (torch ≥ 2.7). A working `nvidia-smi` is not enough —
> `LD_LIBRARY_PATH=/run/opengl-driver/lib` must be set so `libcuda.so.1` resolves.

## Outputs

Each run writes, under `results/<model>/`:

* `predicted*.h5ad` — the input AnnData with per-guide counterfactual / baseline
  expression layers (these are large; git-ignored).
* a per-guide metrics table (Spearman/Pearson, context sizes, hold-out size).
* per-guide LFC scatter plots and a headline Spearman-per-guide bar chart.
* overfitting diagnostics (train vs held-out loss / reconstruction error).

Once a run has finished, score every method at once with
[`scripts/metrics/compute_metrics.py`](scripts/metrics/compute_metrics.py) (in the `sperb` env),
which writes `results/metrics_summary.csv` — absolute pseudobulk accuracy,
E-distance, and predicted-vs-observed LFC correlation on one common scale:

```bash
~/.mamba/envs/sperb/bin/python scripts/metrics/compute_metrics.py --genes RELA
```

See [`docs/design.md`](docs/design.md) for the full design and the
cross-model configuration mapping, and [`docs/running.md`](docs/running.md) for a
pre-flight of what runs on what data.
