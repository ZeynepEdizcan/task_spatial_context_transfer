# Unreleased

## NEW FUNCTIONALITY

* Added `scope_spacseq/`: a second SPAC-seq benchmark (lm_01 only). Non-immune senders, Macrophage readout and per-cell `guide` labels, with a Delaunay ≤ 200 µm hold-out. It includes its own `process_dataset`, methods (`cellina`, `steamboat`, `spatialprop`, `mean_shift`, `ct_mean_shift`, `ridge_expression`), controls (`no_change`, `technical_duplicate`), metrics (`rmse`, `energy_distance`, `pearson_delta`), run/scoring scripts and all-genes results averaged over 30 guides.
* Added `scope_spacseq/make_leaderboard.py` and OpenProblems-style leaderboards (funky heatmaps + tables) in `scope_spacseq/results/scope_lm01/leaderboard/` for all genes (30 guides) and top-100 DEGs (2 guides). Scores are scaled per guide and metric between `no_change` (0) and `technical_duplicate` (1), clipped to [0, 1] and averaged.


# task_spatial_perturbation 0.1.0

## INITIAL IMPLEMENTATION

* Defined `task_spatial_perturbation` (Cell-Type-Context Generalization; SCOPE Task 1) on OpenProblems v2.
* Added API specifications (`file_common_dataset`, `file_train`, `file_test`, `file_solution`, `file_prediction`, `file_score`, `comp_data_processor`, `comp_control_method`, `comp_method`, `comp_metric`).
* Added `data_processors/process_dataset` and `workflows/process_datasets` fanning out study-level spatial atlases across 37 real queries (`whole_brain_atlas`, `ovarian_cancer_xenium`, `colorectal_cancer_atlas`, and `spac_seq` `v2b_dens_p25` CRISPR bystander PoC at `0.6` reliability) under the `refill` holdout rule (`N_DRAWS = 3`).
* Added `control_methods/{technical_duplicate,no_change}` (with explicit `TODO(lower-bound-control)` on `no_change`).
* Added CPU baselines `methods/{mean_shift,ct_mean_shift,ridge_expression,ridge_composition}`, GPU tabular foundation baselines `methods/{tabicl_expression,tabicl_composition}`, and GPU spatial models `methods/{cellina,steamboat,spatialprop,discell}`.
* Added `metrics/{energy_distance,rmse,pearson_delta}` and `workflows/run_benchmark`.
* Added LaminDB conversion/upload script (`scripts/create_resources/prepare_and_upload_lamin.py`), de.NBI + LaminDB workflow launchers (`scripts/create_resources/{process_datasets,collect_datasets}.py`, `scripts/run_benchmark/run_full_denbi.py`), and local end-to-end verification runner (`scripts/run_poc_local.py`).
