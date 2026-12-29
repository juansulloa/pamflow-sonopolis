# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`pamflow` is a Kedro data pipeline for processing passive acoustic monitoring (PAM) recordings, built for the Sonópolis biodiversity monitoring project in Bogotá. It ingests raw WAV files plus a field-deployments spreadsheet and runs them through data preparation, quality control, species detection (BirdNET), acoustic indices, graphical soundscapes, and GBIF export pipelines.

## Setup

```bash
conda create -n pamenv python=3.11
conda activate pamenv
pip install -r requirements-mac.txt   # or requirements-win.txt on Windows
```

Configuration is split into one Kedro environment per sampling period and taxonomic group. Every run must pass `--env`:
- `sonopolis_pa` (period A, outputs in `data/output_pa`)
- `sonopolis_pb` (period B, birds, `data/output_pb`)
- `sonopolis_pb_anura` (period B, anurans with a custom classifier, `data/output_pb_anura`)

Each `conf/<env>/` holds `parameters.yml` (`audio_root_directory`, the folder with one audio subdirectory per `deploymentID`), `catalog.yml` (field deployments sheet) and `globals.yml` (`output_dir`). Audio paths and the classifier paths are machine specific.

## Common commands

```bash
kedro run --env=<env>                                   # run the default pipeline (see below)
kedro run --env=<env> --pipeline=<name>                 # run a single named pipeline
kedro run --env=<env> --pipeline=<name> --nodes=<node>  # run a single node
kedro viz                                  # visualize the pipeline DAG (needs kedro-viz)

pytest                                     # run tests (config in pyproject.toml, coverage over src/pamflow)
pytest src/tests/pipelines/data_preparation/test_node_get_media_file.py  # single test file
pytest -k test_get_media_file_basic        # single test by name

ruff check src/                            # lint (rules: F, E, W, UP, I, PL — see pyproject.toml)
```

Recommended first-run order (each is a registered pipeline name):
`data_preparation` → `quality_control` → `species_detection` → `acoustic_indices` → `graphical_soundscape` → `export`

## Code conventions

- All code must be written in English: identifiers, comments, docstrings, log messages, error messages, and CLI help text.

## Architecture

### Kedro project layout
- `src/pamflow/pipelines/<pipeline_name>/{nodes.py, pipeline.py, utils.py}` — one folder per pipeline. `nodes.py` holds the actual transform functions (pure-ish, testable in isolation); `pipeline.py` wires them into a `kedro.pipeline.Pipeline` by declaring `inputs`/`outputs` as catalog dataset names; `utils.py` (where present) holds helpers used only within that pipeline.
- `src/pamflow/pipeline_registry.py` — assembles pipelines into named combos (`__default__`, `pamflow`, and one entry per individual pipeline name used with `--pipeline=`). `__default__` excludes `data_science`, `detection_validation` and `export`; `pamflow` is `__default__` plus `data_science`.
- `conf/base/catalog/<pipeline_name>.yml` — Kedro Data Catalog entries, split by pipeline. Dataset names follow `<entity>@<type>` convention (e.g. `media@pamDP`, `deployments_gbif@pandas`, `graph_plot@PartitionedImage`) — the suffix after `@` indicates the dataset type/format, not a Kedro namespace.
- `conf/base/parameters/<pipeline_name>.yml` — parameters injected as `params:<key>` node inputs.
- `conf/sonopolis_*/` — versioned per-period environments, merged on top of `conf/base/` at runtime. A top-level key defined in an environment (e.g. `species_detection_parameters`) replaces the whole `base` block, so it must repeat all its keys.
- `conf/local/` — gitignored, for credentials and personal files.
- `data/input/` and `data/output/` — gitignored except for `.gitkeep`/small samples; pipeline outputs land here by default, organized by pipeline name.

### Pipeline dependency chain
Pipelines pass data through the catalog rather than calling each other directly. The rough data flow:
1. `data_preparation`: scans `audio_root_directory` + the field deployments Excel sheet → produces `media@pamDP` and `deployments@pamDP` (the two datasets nearly every downstream pipeline consumes).
2. `quality_control`, `graphical_soundscape`, `acoustic_indices`, `species_detection` all consume `media@pamDP`/`deployments@pamDP` independently and can run in any order relative to each other.
3. `species_detection` produces `observations@pamDP` and segment audio/spectrograms used for manual annotation.
4. `data_science` consumes manually-annotated data (`manual_annotations@PartitionedDataset`) to find detection thresholds and build train/test spectrogram datasets — this is why it's excluded from the default pipeline (it depends on a human-in-the-loop annotation step).
5. `export` reformats `media@pamDP`, `deployments@pamDP`, and thresholded observations into GBIF/Darwin Core-style CSVs, and writes the CSA events workbook (needs the blank template in `data/input/CSA_template/`). It runs after `detection_validation`.
6. `detection_validation` (standalone, excluded from the default pipeline like `data_science`) turns manual validations of detected segments (a folder of annotation CSVs under `<output_dir>/validation/validation_results`) into a segment validation table, per-species confidence thresholds, and a validated `observations_thresholded` table. Run it after the manual validation step.

### Custom Kedro datasets (`src/pamflow/datasets/`)
- `audio_dataset.py` (`SoundDataset`) — loads/saves a single WAV as a numpy array via `scikit-maad`.
- `audio_folder_dataset.py` / `image_folder_dataset.py` — load/save a folder-of-subfolders-of-files as a nested dict, used for per-deployment segment audio and spectrogram image collections.
- `datasets/pamDP/` — implements the "pamDP" (PAM Data Package) tabular format, modeled after Darwin Core. `CSVPamDP.py` is the shared base class (`Media`, `Deployments`, `Observations`, `TargetSpecies`, `FieldDeployments` subclass it) and enforces, on every load/save: exact expected column set, dtype coercion via a schema dict, required-column null checks, uniqueness constraints, optional categorical/enum constraints, and ISO 8601 date normalization. When adding a new pamDP-typed catalog entry, define its column/schema/required/unique dictionaries alongside the class the same way `deployments.py` does, then register it in the catalog as `type: pamflow.datasets.pamDP.<module>.<Class>`.

### Notebooks
`notebooks/` contains exploratory/one-off analysis scripts (not part of the Kedro pipeline) — soundscape comparisons, PANNs tagging analysis, manual-validation workflows, EDA. These are run standalone, not via `kedro run`.

### Docs
`docs/source/` builds Sphinx/MyST docs (see `.readthedocs.yaml`); published docs are at pamflow.readthedocs.io. This repo's README (in Spanish) defers general pamflow documentation there and describes only what is specific to Sonópolis.
