"""Combine the outputs of several pipeline environments (e.g. data/output_pb).

The plotting scripts of this folder import these functions and work in memory.
Run this file only to save the combined pamDP tables to disk:

    python combine_environments.py --env-dirs ENV [ENV ...] --output-dir DIR/pamDP

Each ENV is a pipeline output folder. The following files are read:
    data_preparation/media.csv
    data_preparation/deployments.csv
    validation/observations_thresholded.csv
    panns/soundscape_comparison_table.csv                 (optional)
    panns/soundscape_composition_per_area/<deploymentID>_observations.csv
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "integrate_data_from_periods"))
from integrate_periods import SPECIES_RENAMES, drop_reassignment_duplicates  # noqa: E402


def read_table(env_dirs, relative_path):
    """Concatenate one CSV across environments, as text, without identical rows."""
    frames = [
        pd.read_csv(Path(env_dir) / relative_path, dtype=str, keep_default_na=False)
        for env_dir in env_dirs
    ]
    combined = pd.concat(frames, ignore_index=True).fillna("")
    unique = combined.drop_duplicates(ignore_index=True)
    print(f"{Path(relative_path).name}: {len(combined)} rows read, {len(combined) - len(unique)} identical removed")

    return unique


def check_unique(df, key):
    """Stop if the same ID has different content across environments."""
    conflicts = df.loc[df[key].duplicated(), key]
    if not conflicts.empty:
        raise ValueError(f"{conflicts.nunique()} {key} with conflicting content, e.g. {conflicts.iloc[0]}")

    return df


def load_media(env_dirs):
    return check_unique(read_table(env_dirs, "data_preparation/media.csv"), "mediaID")


def load_deployments(env_dirs):
    return check_unique(read_table(env_dirs, "data_preparation/deployments.csv"), "deploymentID")


def load_observations(env_dirs):
    """Concatenate observations, apply taxonomic renames and drop reassignment duplicates.

    observationID values are kept as they are, so they may repeat across environments.
    """
    observations = read_table(env_dirs, "validation/observations_thresholded.csv")
    observations["scientificName"] = observations["scientificName"].replace(SPECIES_RENAMES)

    return drop_reassignment_duplicates(observations).reset_index(drop=True)


def load_pamdp(env_dirs):
    """Return the combined media, deployments and observations tables."""
    return load_media(env_dirs), load_deployments(env_dirs), load_observations(env_dirs)


def load_panns(env_dirs):
    """Combine the PANNs comparison tables and locate the observations of each deployment.

    Environments without PANNs results are skipped. Returns the comparison table
    and a dict deploymentID -> path of its observations CSV.
    """
    tables = []
    observation_paths = {}
    # Resolving the paths ignores an environment that is given twice
    for env_dir in dict.fromkeys(Path(env_dir).resolve() for env_dir in env_dirs):
        table_path = env_dir / "panns" / "soundscape_comparison_table.csv"
        if not table_path.exists():
            print(f"Skipped: {env_dir} has no PANNs results")
            continue

        table = pd.read_csv(table_path)
        for deployment_id in table["deploymentID"]:
            if deployment_id in observation_paths:
                raise ValueError(f"{deployment_id} appears in more than one PANNs comparison table")
            observation_paths[deployment_id] = (
                env_dir / "panns" / "soundscape_composition_per_area" / f"{deployment_id}_observations.csv"
            )
        tables.append(table)

    if not tables:
        raise FileNotFoundError("None of the environments has PANNs results")

    return pd.concat(tables, ignore_index=True), observation_paths


def parse_args(description):
    """Command line arguments shared by the scripts of this folder."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--env-dirs", nargs="+", required=True, help="pipeline output folders to combine")
    parser.add_argument("--output-dir", required=True, type=Path, help="folder for the results")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args("Save the combined pamDP tables of several environments.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    names = ["media", "deployments", "observations_thresholded"]
    for name, table in zip(names, load_pamdp(args.env_dirs)):
        output_path = args.output_dir / f"{name}.csv"
        table.to_csv(output_path, index=False)
        print(f"Saved: {output_path} ({len(table)} rows)")
