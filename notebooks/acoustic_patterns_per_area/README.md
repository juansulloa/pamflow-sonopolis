# Acoustic patterns per area

Daily activity heatmaps (label x hour of day) per deployment, combining the outputs of one or more
pipeline environments.

## Environment

Python 3.11 with `pandas`, `matplotlib`, `seaborn` and `openpyxl`. On the project machine, use
`py311` (`pamflow_env` lacks `seaborn`):

```bash
conda activate py311
```

## Usage

Run from the repository root.

```bash
DIR=notebooks/acoustic_patterns_per_area

# Species heatmaps (birds + anurans, sampling period B)
python $DIR/species_detection_patterns_per_area.py \
    --env-dirs data/output_pb data/output_pb_anura --output-dir $DIR/PB/figures

# PANNs heatmaps (biophony, anthropophony, geophony, silence)
python $DIR/panns_detections_patterns_per_deploymentID.py \
    --env-dirs data/output_pb --output-dir $DIR/PB/figures

# Optional: save the combined pamDP tables
python $DIR/combine_environments.py \
    --env-dirs data/output_pb data/output_pb_anura --output-dir $DIR/PB/pamDP
```

- `--env-dirs`: pipeline output folders to combine. Add `data/output_pa` for the whole project.
- `--output-dir`: results folder. Plots go to its `species/` and `panns/` subfolders.

The plots combine the data in memory, so saving the pamDP tables is not needed to run them.

## Inputs read from each environment

| File | Used by |
|---|---|
| `data_preparation/media.csv`, `deployments.csv` | all scripts |
| `validation/observations_thresholded.csv` | species, pamDP |
| `panns/soundscape_comparison_table.csv` | PANNs |
| `panns/soundscape_composition_per_area/<deploymentID>_observations.csv` | PANNs |

Environments without PANNs results are skipped by the PANNs script.

## Combination rules

- Identical rows are removed.
- A `mediaID` or `deploymentID` with different content across environments stops the script.
- `Troglodytes aedon` is renamed to `Troglodytes musculus`, and duplicates produced by manual
  reassignments are removed (rules from `../integrate_data_from_periods/integrate_periods.py`).
- `observationID` values are not renumbered, so they may repeat across environments.
