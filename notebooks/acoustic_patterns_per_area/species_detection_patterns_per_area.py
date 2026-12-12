"""
Daily acoustic activity heatmaps per sampling point (deploymentID).

For each deployment, plots a species x hour of day (0-23) heatmap where color is
the number of detection records of the species in that hour. Species are sorted
by total detections, shown on a secondary Y axis. A final heatmap aggregates all
deployments.

Usage:
    python species_detection_patterns_per_area.py \
        --env-dirs data/output_pb data/output_pb_anura --output-dir DIR

Input: the media, deployments and thresholded observations of each environment,
combined in memory (see combine_environments.py). The hour comes from the media
`timestamp` (local time), not from `eventStart`/`eventEnd`, which are offsets in
seconds within the audio file.

Output:
    DIR/species/acoustic_patterns_<deploymentID>.png
    DIR/species/acoustic_patterns_todos_los_sitios.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from combine_environments import load_pamdp, parse_args
from matplotlib.colors import PowerNorm
from plot_layout import BOTTOM_MARGIN, FIG_WIDTH, LEFT_MARGIN, RIGHT_MARGIN, TOP_MARGIN

HOURS = list(range(24))
COLOR_GAMMA = 0.3  # <1 compresses high values and enhances low counts


def load_data(env_dirs):
    """Load the combined observations with their hour of day, and the deployments."""
    media, deployments, obs = load_pamdp(env_dirs)
    obs = obs[obs["scientificName"] != ""]
    obs = obs.merge(media[["mediaID", "timestamp"]], on="mediaID", how="left")
    obs["hour"] = pd.to_datetime(obs["timestamp"]).dt.hour

    deployments = deployments[["deploymentID", "locationName"]].replace("", pd.NA)

    return obs, deployments


def build_pivot(df_deployment):
    """Build the species x hour table (record counts) and the totals per species.

    Species are sorted by total detections, from highest to lowest.
    """
    pivot = df_deployment.pivot_table(
        index="scientificName", columns="hour", values="observationID", aggfunc="count", fill_value=0
    )
    pivot = pivot.reindex(columns=HOURS, fill_value=0)

    totals = pivot.sum(axis=1).sort_values(ascending=False)
    pivot = pivot.loc[totals.index]

    return pivot, totals


def plot_heatmap(pivot, totals, title, output_path):
    """Plot the species x hour heatmap, with the total records per species on the right Y axis."""
    n_species = len(pivot)
    fig_height = max(4, 0.3 * n_species)

    fig, ax_heatmap = plt.subplots(figsize=(FIG_WIDTH, fig_height))

    # PowerNorm (gamma<1) compresses the high counts of the dominant species and
    # enhances low counts without excluding zero cells (unlike LogNorm).
    sns.heatmap(
        pivot,
        ax=ax_heatmap,
        cmap="viridis",
        norm=PowerNorm(gamma=COLOR_GAMMA),
        cbar=False,
        linewidths=0.3,
        linecolor="white",
    )
    ax_heatmap.set_xlabel("Hora del día")
    ax_heatmap.set_ylabel("")
    ax_heatmap.set_yticklabels(ax_heatmap.get_yticklabels(), fontstyle="italic")

    # Right Y axis with the total records per species, aligned row by row.
    ax_totals = ax_heatmap.twinx()
    ax_totals.set_ylim(ax_heatmap.get_ylim())
    ax_totals.set_yticks(ax_heatmap.get_yticks())
    ax_totals.set_yticklabels(totals.values)
    ax_totals.set_ylabel("Num. detecciones", rotation=270, labelpad=14)
    ax_heatmap.set_title(title)
    sns.despine(ax=ax_totals, left=True, right=True, bottom=True, top=True)
    fig.subplots_adjust(
        left=LEFT_MARGIN / FIG_WIDTH,
        right=1 - RIGHT_MARGIN / FIG_WIDTH,
        bottom=BOTTOM_MARGIN / fig_height,
        top=1 - TOP_MARGIN / fig_height,
    )

    fig.savefig(output_path)
    plt.close(fig)

    return output_path


if __name__ == "__main__":
    args = parse_args("Plot species x hour heatmaps from several environments.")
    output_dir = args.output_dir / "species"
    output_dir.mkdir(parents=True, exist_ok=True)

    obs, deployments = load_data(args.env_dirs)

    for deployment_id in sorted(obs["deploymentID"].unique()):
        df_deployment = obs[obs["deploymentID"] == deployment_id]
        match = deployments.loc[deployments["deploymentID"] == deployment_id, "locationName"]
        location_name = match.iloc[0] if len(match) else None
        title = f"{deployment_id}" if pd.isna(location_name) else f"{deployment_id} — {location_name}"

        pivot, totals = build_pivot(df_deployment)
        output_path = output_dir / f"acoustic_patterns_{deployment_id}.png"
        plot_heatmap(pivot, totals, title, output_path)
        print(f"Saved: {output_path} ({len(pivot)} species, {int(totals.sum())} records)")

    # Aggregated plot: every species detected across all sampling points.
    pivot_all, totals_all = build_pivot(obs)
    output_path_all = output_dir / "acoustic_patterns_todos_los_sitios.png"
    plot_heatmap(pivot_all, totals_all, "Todos los puntos de muestreo", output_path_all)
    print(f"Saved: {output_path_all} ({len(pivot_all)} species, {int(totals_all.sum())} records)")
