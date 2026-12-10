# SCOPE benchmark design

All six models answer the same question under one design, so their Spearman
scores are comparable. This document records the shared design and how each
model's knobs map onto it.

## Roles (perturb-FISH)

* **Sender** = `cell_type == "tumor"` — cells that carry the guides.
* **Readout / focal** = `cell_type == "T cell"` — cells whose response is scored.
* **Control** = `perturbation == "Control"` **on sender cells only**
  (`sender_restrict=True`); `Control`/guide labels also appear on T/`other` cells
  and would otherwise pollute the contexts.
* **Targeting library** = every `perturbation` value except `Control` and
  `unassigned`. `unassigned` cells stay in the tissue but are never controls and
  are not in the library.

## The four steps

1. **Spatial contexts (observed effect)** — fixed `RADIUS_UM = 150 µm` KD-tree
   neighbourhood on `obsm['spatial']` (microns), independent of any model graph.
   * control-context readout cell: within `R` of ≥1 control sender **and** no
     targeting sender.
   * g-context readout cell: within `R` of ≥1 g-sender **and** no control sender
     **and** no other targeting sender.
2. **Hold-out** — LOGO (LOPO for SpiderNet): remove g-senders and the readout
   cells within `R` of any g-sender **from training only**.
3. **Counterfactual (donor-swap)** — on the full slice, overwrite every control
   sender's whole expression profile with a randomly sampled g-sender profile
   (fixed seed); geometry/neighbours unchanged; decode baseline vs counterfactual.
4. **Score** — Spearman across genes of observed LFC (measured counts, g-context
   vs control-context cells) vs predicted LFC (reconstructed expression on the
   same control-context cells, counterfactual vs baseline). Pearson and a
   top-|observed-LFC| variant are also reported.

Shared defaults: `radius_um=150`, `min_sender_cells=20`, `min_context_cells=15`,
`n_top_deg=50`, `seed=42`. With `sender_restrict=True` these reproduce identical
context counts across models (e.g. RELA: control-context=1157, gene-context=94,
101 senders) and ~17 guides qualify.

## Cross-model configuration mapping

The design maps cleanly onto each model's native API. Highlights:

| Benchmark concept | Cellina | Steamboat | spatialprop | Celcomen |
|---|---|---|---|---|
| model spatial graph | `graph_bandwidth_um` / `graph_max_neighbors` | `n_neighs` (k-NN) or `graph_radius_um` | `k_hop` / `augment_hop` | `--n_neighbors` (k-NN) |
| latent capacity | `n_latent` | `n_heads` | GNN width | gene×gene interaction matrices |
| decoder likelihood | `gene_likelihood` (nb/zinb) | MSE (none) | weighted L1 | energy (MFT) |
| training length | `max_epochs` + early stopping | `max_epoch` + `stop_eps/stop_tol` | `epochs` | `--ccc_epochs` / `--scc_epochs` |
| counterfactual | donor-swap (log1p or counts) | donor-swap (log1p `X`) | `perturbed_input` donor-swap | donor-swap into SCC field (senders clamped) |

Models without an equivalent for a Cellina knob (Steamboat has no NB decoder,
classifier, domain adversary, GAT or library-size model; Celcomen is an energy
model) simply omit it. The per-script docstrings carry the full mapping.

## Why the same code where possible

Cellina (basal + GAT) and spatialprop share `scripts/data_processors/benchmark.py` end to end — the
only model-specific code is how the spatial context is built and how the
counterfactual is decoded. SpiderNet, Steamboat and Celcomen reimplement the same
four steps in their own driver because their native training/inference APIs differ
too much to factor out, but the context/hold-out/LFC definitions are identical.
