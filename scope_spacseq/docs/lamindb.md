# Datasets via LaminDB

SCOPE stores its spatial-context-transfer datasets as **AnnData Zarr** artifacts in a
LaminDB instance **you own** (not `openproblems-bio/openproblems-staging` — SCOPE is not
integrating into OpenProblems, it only borrows the task layout). LaminDB gives every
artifact a stable `uid`, so the benchmark fetches a dataset by id and gets exactly the
bytes that were uploaded — reproducible across machines.

Two scripts implement this, mirroring the OpenProblems `scripts/upload_dataset.py` /
`scripts/fetch_dataset.py` pair:

| Script | Reads | Writes | Runs where |
|---|---|---|---|
| [`scripts/data_processors/upload_dataset.py`](../scripts/data_processors/upload_dataset.py) | frozen SCOPE Task 1 results (`.h5ad` + anchors + PCA) | your LaminDB instance | **the cluster** (where the results live) |
| [`scripts/data_processors/fetch_dataset.py`](../scripts/data_processors/fetch_dataset.py) | your LaminDB instance | local `.anndata.zarr` dirs | **anywhere** you can log in |

`uv` is already installed on this machine, so Lamin is pinned per-invocation with
`uv run --with "lamindb==…"` — **you do not add lamindb to the mamba envs**.

---

## The one decision that matters first: where the artifacts physically live

You **build on the cluster** and want to **fetch elsewhere** (e.g. this box). So the
instance's *storage* must be reachable from both machines. That rules out a purely local
SQLite instance sitting on the cluster filesystem.

| Storage backend | Shareable across machines? | When to use |
|---|---|---|
| **S3 bucket** (recommended) | ✅ yes | cluster uploads, laptop/other boxes fetch — your case |
| Local directory on a shared network FS both machines mount | ✅ only if the mount is identical on both | if you already have shared storage |
| Local directory on the cluster only | ❌ no | single-machine experiments only |

Pick an S3 bucket you control (or a lamin.ai-hosted instance with S3 storage). The rest of
this guide assumes `yourhandle/scope` with S3 storage; substitute your real handle and
bucket.

---

## One-time setup

1. **Account + API key.** Create an account at <https://lamin.ai>, copy your API key from
   <https://lamin.ai/settings>.

2. **Log in** (stores the key under `~/.lamin`; do this on every machine you'll use):

   ```bash
   uv run --with "lamindb==2.12.2" lamin login
   ```

3. **Create your instance** — once, on the cluster. Exact flags: see
   <https://docs.lamin.ai/cli>; the canonical shape is:

   ```bash
   uv run --with "lamindb==2.12.2,s3fs" lamin init --storage s3://your-bucket/scope --name scope
   ```

   This registers `yourhandle/scope` on the Lamin hub with S3 storage.

4. **Connect from any other machine** (laptop, this box) after `lamin login` there:

   ```bash
   uv run --with "lamindb==2.12.2,s3fs" lamin connect yourhandle/scope
   ```

---

## Registering plain datasets (perturb-FISH / SPAC)

perturb-FISH and SPAC-seq are already finished single `.h5ad` files, so there is **nothing to
build** — you just register each one as an artifact (`upload_dataset.py` is *not* for these):

```bash
uv run --with "lamindb==2.12.2,s3fs" lamin save \
  /home/edizcan/data/perturbfish_qc_celltypeannotation_27112026.h5ad \
  --key scope/perturbfish/perturbfish_qc.h5ad
```

```bash
# one per SPAC slide (lm_01, lm_02, lm_03)
uv run --with "lamindb==2.12.2,s3fs" lamin save \
  /data/zeynep_thesis/spac_seq/processed/lm_01_2khvg_rl_05-11-2026.h5ad \
  --key scope/spac/lm_01.h5ad
```

Each `lamin save` prints a `uid`. From then on, fetch by key (or uid) on any machine:

```bash
uv run --with "lamindb==2.12.2,s3fs" \
  python scripts/data_processors/fetch_dataset.py \
  --lamin-instance yourhandle/scope \
  --key scope/perturbfish/perturbfish_qc.h5ad \
  --dest data/scope_lamin
```

Today `presets.py` resolves these two datasets by absolute local path; adopting Lamin would
mean storing the Lamin **key** there instead (ideally falling back to the local path when
offline) — not wired yet.

---

## Build + upload (on the cluster)

`upload_dataset.py` reads the frozen SCOPE results under `--results-root`, writes validated
AnnData Zarr stores to `--staging-dir`, and (with `--upload`) saves them to your instance
under `--key-prefix/<dataset_id>.anndata.zarr`, recording every `uid` in a manifest.

```bash
ANNDATA_AUTO_SHARD_ZARR_V3=1 uv run \
  --with "lamindb==2.12.2,anndata==0.13.2,zarr==3.4.2,s3fs,pyarrow,scipy,h5py" \
  python scripts/data_processors/upload_dataset.py \
  --results-root /home/pschaefer/sds-hd/sd22b002/guest/results/SCOPE \
  --staging-dir /tmp/scope_lamin_zarr \
  --datasets whole_brain_atlas_test whole_brain_atlas ovarian_cancer_xenium colorectal_cancer_atlas \
  --lamin-instance yourhandle/scope \
  --key-prefix scope/spatial_perturbation \
  --upload --manifest-out results/lamin_manifest.json
```

Notes:
- `ANNDATA_AUTO_SHARD_ZARR_V3=1` writes sharded Zarr v3 (large arrays as chunked shards).
- Drop `--upload` to only build + validate locally (no account needed) while iterating.
- Start with just `whole_brain_atlas_test` (the ~3.4k-cell subset) to smoke the whole path
  cheaply before uploading the full multi-million-cell studies.
- The manifest (`results/lamin_manifest.json`) maps each `dataset_id` → `{uid, key, lamin_uri}`.
  **Commit it** (it's small) so the benchmark can fetch by id without anyone re-deriving UIDs.

---

## Fetch (anywhere)

`fetch_dataset.py` is read-only (`is_run_input=False` records nothing) and materializes the
Zarr store(s) to a local directory the rest of SCOPE reads as plain paths.

```bash
# everything in the manifest -> data/scope_lamin/<dataset_id>.anndata.zarr
uv run --with "lamindb==2.12.2,anndata==0.13.2,zarr==3.4.2,s3fs" \
  python scripts/data_processors/fetch_dataset.py \
  --lamin-instance yourhandle/scope \
  --manifest results/lamin_manifest.json \
  --dest data/scope_lamin
```

```bash
# or a single artifact, by uid or by key
uv run --with "lamindb==2.12.2,s3fs" \
  python scripts/data_processors/fetch_dataset.py \
  --lamin-instance yourhandle/scope \
  --key scope/spatial_perturbation/whole_brain_atlas.anndata.zarr \
  --dest data/scope_lamin
```

---

## How it plugs into the benchmark

The fetched directories are ordinary AnnData Zarr stores; point the pipeline at them the
way `presets.py` already points at the perturb-FISH / SPAC `.h5ad` files. These spatial
context-transfer datasets use a **different schema** from the current perturb-FISH / SPAC
presets (`obs['context']`/`source`→`target` queries in `uns['queries_json']`, `varm`/`uns`
PCA, `obsm['spatial']` in µm), so wiring them in is its own step — a new dataset preset (or a
`process_dataset.py` that turns a fetched store into the strict-context split SCOPE scores).
That's the natural follow-up once the artifacts are uploaded and a fetch round-trips.

## Gotchas

- **Pin versions.** Use the same `lamindb==2.12.2,anndata==0.13.2,zarr==3.4.2` on upload and
  fetch; a Zarr-format mismatch is the usual first failure.
- **`s3fs`** must be in the `--with` list for any S3-backed instance (upload *and* fetch).
- **Integrity.** `upload_dataset.py` records `uns['source_benchmark_sha256']` and checks the
  Round 3 / Round 4 frozen files hash to the same `.h5ad`; a mismatch aborts the build.
