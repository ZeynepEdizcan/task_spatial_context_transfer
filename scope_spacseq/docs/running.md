# Running SCOPE: what runs, on what data, how perturbations are applied, and what comes out

A pre-flight summary of the RELA (and full) benchmark across the 6 models and 4
baselines. For the scientific rationale see [design.md](design.md); for per-tool
flags see each `scripts/README_<tool>.md`.

---

## 1. Which data

All ten scripts default to one file:

```
/home/edizcan/data/perturbfish_qc_celltypeannotation_27112026.h5ad   (154025 cells × 160 genes)
```

Verified contents:

| Slot | Value |
|---|---|
| `obs['cell_type']` | `tumor` (sender, ~94k), `T cell` (readout, ~33k), `other` |
| `obs['perturbation']` | `Control` (4264), `unassigned` (144854 — **not** a control), + 35 targeting guides incl. `RELA` |
| `X` | log1p-normalized expression |
| `layers['counts']` | raw integer counts |
| `obsm['spatial']` | 2-D coordinates in **microns** (`um_per_px = 0.108`) |
| `obs['total_counts']` | library size (used by the linear baseline's size factors) |

Roles (shared by every script):

* **sender** = `tumor` cells — they carry the guides.
* **readout** = `T cell` cells — their response is predicted and scored.
* **control** = `Control`, counted **only on sender (tumor) cells** (`sender_restrict`),
  because `Control`/guide labels also appear on some T/other cells.
* **targeting library** = every `perturbation` value except `Control` and `unassigned`.

For RELA on this file: 101 sender cells; ~1157 control-context and ~94 RELA-context
readout cells (150 µm).

---

## 2. How the perturbation is applied

Every method asks the same counterfactual question — *"if RELA were knocked out in
the tumor senders, how would the neighbouring T cells' expression change?"* — but
realises it differently.

### The 6 models — leave-one-out hold-out + donor-swap counterfactual

For a guide `g` (e.g. RELA):

1. **Contexts (150 µm, observed effect).** On a fixed-radius Euclidean neighbourhood
   (KD-tree on `obsm['spatial']`, independent of the model's own graph): a readout
   cell is *control-context* if near a control sender and no targeting sender;
   *g-context* if near a g-sender and no control / other-targeting sender.
2. **Hold-out.** Remove — **from training only** — the g-senders and the readout
   cells within 150 µm of any g-sender, so the model never sees g's real effect.
3. **Train** one model on the remaining cells.
4. **Counterfactual (donor-swap).** On the full slice, with all coordinates and
   neighbours unchanged, replace **each control tumor cell's entire expression
   profile** with that of a randomly sampled g-perturbed tumor cell (fixed seed),
   then re-run the trained model and read its reconstruction of the readout cells.
   - SpiderNet frames this as leave-one-*perturbation*-out (LOPO) and reconstructs
     with its full meta-interaction decoder.
   - Celcomen swaps the profiles into a Simcomen energy field and relaxes it with
     the senders clamped.
5. **Score.** Spearman across the 160 genes between the **predicted LFC**
   (counterfactual vs baseline reconstruction on the *same* control-context readout
   cells) and the **observed LFC** (measured counts, g-context vs control-context
   readout cells).

### The 4 baselines — same hold-out, simpler "prediction"

The baselines tag niches with `scripts/data_processors/niche.py` using the **same strict
mutual-exclusivity contexts as the models** (`strict=True`, the default):
control-context = near a control source and near NO targeting sender; g-context =
near a g-source and near NO control and NO other guide. They hold out g's source
cells and their neighbours, then differ in what they write into the
control-context readout cells:

| Baseline | "Perturbation" mechanism | Predicted neighbour profile |
|---|---|---|
| **no_change** | none — dataset used as-is | the cell's own observed (unperturbed) profile → predicts **no effect** (the floor) |
| **mean** | none — empirical | the **mean profile of the neighbours of the *other* guides** (a typical perturbed neighbourhood) |
| **mlp** | the guide's **GenePT embedding** | `GenePT(g) → MLP → signed delta`, trained on the other guides' observed deltas |
| **linear** | **in-silico knockout** | zero the guide gene in the source profile, propagate via a PCA + ridge source→neighbour map |

> **Comparability.** Data (same file), radius (150 µm), and **context-exclusivity
> rules now match** between models and baselines. Both apply strict mutual
> exclusivity: the model pipeline (`scripts/data_processors/benchmark.py:observed_contexts`) and the
> baseline tagger (`scripts/data_processors/niche.py`, `strict=True` default) define control-context
> as near a control sender and near *no* targeting sender, and g-context as near a
> g-sender and near *no* control or other guide. So models and baselines are scored
> on the same target cell sets. Pass `--non-strict-context` to a baseline to fall
> back to the looser `near_ko` / `near_control`-minus-`near_ko` rule if needed.

---

## 3. How to run

GPU on this NixOS box needs `export LD_LIBRARY_PATH=/run/opengl-driver/lib` (the
runners set it). Each tool uses its own env interpreter.

### Models (one model trained per guide)

```bash
bash scripts/run_all_smoke.sh          # RELA across all 6 models
```

Envs: spidernet / steamboat / spatialprop → `~/.mamba/envs/<name>`; cellina →
`~/.local/share/mamba/envs/cellina`; celcomen → `~/.mamba/envs/sperb`.
**The smoke runner truncates training for speed** (SpiderNet 200 epochs, Steamboat
500). For a proper run, call each script directly with default epochs — SpiderNet
and Celcomen take a CLI (`--perturbation-gene RELA` / `--genes RELA`); Cellina and
spatialprop read `genes_subset=["RELA"]` from the `CONFIG` dict at the top of the
script (edit to sweep more guides).

### Baselines (no GPU needed; all in the `sperb` env)

```bash
bash scripts/run_baselines_smoke.sh    # RELA across no_change, mean, linear, mlp
GENEPT=/path/to/GenePT_gene_embedding_ada_text.pickle bash scripts/run_baselines_smoke.sh   # incl. mlp
```

`no_change`, `mean`, `linear` need only the data; `mlp` additionally needs the
GenePT embedding pickle (skipped if `GENEPT` is unset/missing). Layer handling for
this file: mean/no_change read `counts`, linear builds log space from `counts`
(`--normalize median_log1p`), mlp reads `X`.

---

## 4. What comes out

Everything lands under `results/<name>/` (git-ignored; predicted `.h5ad` are large
— up to ~0.5 GB/gene for some models). The headline metric is always **Spearman
across the 160 genes between predicted and observed LFC**, reported per guide.

### Models

| Model | Key outputs under `results/<model>/` |
|---|---|
| spidernet | `predicted.h5ad` (`spidernet_base_<g>` / `spidernet_pred_<g>` layers), `summary.csv`, per-gene `context_assignment.csv` / `observed_lfc.csv` / `predicted_vs_observed.csv` / `per_mi_activity.csv`, `run_config.json` |
| steamboat | `predicted_steamboat.h5ad` (`steamboat_base_<g>` / `steamboat_pred_<g>`), `summary.csv`, `scatter_<g>.png`, `spearman_per_gene.png`, `overfitting_check.png` |
| cellina (basal/gat) | `outputs/predicted_<model>.h5ad` (`<model>_cf_<g>`), `outputs/metrics_<model>.csv`, `plots/<model>/` (`lfc_<g>.png`, `spearman_per_guide.png`, `loss_<g>.png`, `overfitting_summary.png`, UMAPs) |
| spatialprop | `outputs/predicted_spatialprop.h5ad` (`spatialprop_cf_<g>`), `outputs/metrics_spatialprop.csv`, `plots/`, `train_data/<g>*.h5ad` |
| celcomen | `predicted.h5ad` (`base_<g>` / `cf_<g>`), `lfc_per_gene.csv`, `spearman_summary.csv`, `scatter_pred_vs_obs.png`, `overfitting.png`, `config_used.json` |

### Baselines

| Baseline | Key outputs under `results/<name>/` |
|---|---|
| no_change | `<g>_nochange.h5ad` (predicted layer = source copied unchanged) + `nochange_summary.json` |
| mean | `<g>_meanneighbor.h5ad` + `meanneighbor_summary.json` |
| mlp | `<g>_genept_mlp_neighbor.h5ad`, `<g>_genept_mlp_training_history.csv`, `<g>_genept_mlp_loss.png`, `genept_embedding_coverage.tsv` |
| linear | `<g>_pca_ridge_neighbor.h5ad` (+ a full-object copy with `--save-full-adata`) |

Each baseline h5ad carries its prediction as a new layer on the control-context
readout cells, with an `obs` role column and a stats block in `uns`, so the same
scoring step reads models and baselines the same way.
