"""
Daily acoustic activity heatmaps per sampling point (deploymentID) for the
dominant PANNs labels of biophony, anthropophony, geophony and silence.

For each deployment, plots 4 stacked label x hour of day (0-23) heatmaps, where
color is the sum of classificationProbability of the label in that hour (PANNs
gives top-k predictions with a continuous probability per 10 s window, not
discrete events). The labels of each panel are the top_<category>_labels of the
comparison table, sorted by total intensity, which is shown on a secondary Y
axis. Panel titles show the category percentage (pct_<category>).

Usage:
    python panns_detections_patterns_per_deploymentID.py \
        --env-dirs data/output_pa data/output_pb --output-dir DIR

Input: media, deployments and PANNs results of each environment, combined in
memory (see combine_environments.py). The hour comes from the media `timestamp`
(local time).

Output:
    DIR/panns/acoustic_patterns_panns_<locationID>-<deploymentID>.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from combine_environments import load_deployments, load_media, load_panns, parse_args
from plot_layout import BOTTOM_MARGIN, FIG_WIDTH, LEFT_MARGIN, PLOT_WIDTH, wrap_label

HOURS = list(range(24))
ROW_HEIGHT = 0.6  # same row thickness in every panel
PANEL_TOP_MARGIN = 0.75  # figure title and first panel title
PANEL_GAP = 0.65  # x tick labels and next panel title
CATEGORY_ORDER = ["biophony", "anthropophony", "geophony", "silence"]
CATEGORY_LABELS = {"biophony": "Biophony", "anthropophony": "Anthropophony", "geophony": "Geophony", "silence": "Silence"}


def load_observations(observations_path):
    """Load the raw (unfiltered) observations of a deployment, or None if missing."""
    if not observations_path.exists():
        return None

    return pd.read_csv(observations_path, usecols=["mediaID", "label", "classificationProbability"])


def parse_label_list(labels_str, known_labels):
    """Split a string of labels joined by ', ' using the vocabulary of known labels.

    Some AudioSet labels contain commas (e.g. "Bird vocalization, bird call,
    bird song" or "Chirp, tweet"), so str.split(",") is not safe. Labels present
    in the deployment observations are matched greedily instead, longest first.
    """
    if pd.isna(labels_str) or not str(labels_str).strip():
        return []

    remaining = str(labels_str).strip()
    known_sorted = sorted(known_labels, key=len, reverse=True)
    matched = []
    while remaining:
        for label in known_sorted:
            if remaining == label:
                matched.append(label)
                remaining = ""
                break
            if remaining.startswith(label + ", "):
                matched.append(label)
                remaining = remaining[len(label) + 2 :]
                break
        else:
            # No known label matches the start: split at the first comma (best effort).
            head, _, remaining = remaining.partition(", ")
            matched.append(head)

    return matched


def get_deployment_labels(comparison_row, known_labels):
    """Get the label->category mapping and the percentages from a comparison table row."""
    label_to_category = {}
    for category in CATEGORY_ORDER:
        labels_str = comparison_row.get(f"top_{category}_labels", "")
        for label in parse_label_list(labels_str, known_labels):
            label_to_category[label] = category

    pct = {category: comparison_row.get(f"pct_{category}", float("nan")) for category in CATEGORY_ORDER}

    return label_to_category, pct


def filter_and_localize(obs, label_to_category, media):
    """Keep the observations of the dominant labels and add category and hour of day."""
    obs = obs[obs["label"].isin(label_to_category)].copy()
    if obs.empty:
        return obs.assign(category=[], hour=[])

    obs["category"] = obs["label"].map(label_to_category)
    obs = obs.merge(media, on="mediaID", how="left")
    obs["hour"] = pd.to_datetime(obs["timestamp"]).dt.hour

    return obs


def build_pivots(df_deployment, label_to_category):
    """Build, per category, the label x hour table (sum of classificationProbability).

    Labels are sorted by total intensity within each category. Returns a dict
    category -> (pivot, totals), empty for categories without data.
    """
    pivots = {}
    for category in CATEGORY_ORDER:
        category_labels = [label for label, cat in label_to_category.items() if cat == category]
        df_category = df_deployment[df_deployment["category"] == category]

        if not category_labels or df_category.empty:
            pivots[category] = (pd.DataFrame(columns=HOURS), pd.Series(dtype=float))
            continue

        pivot = df_category.pivot_table(
            index="label", columns="hour", values="classificationProbability", aggfunc="sum", fill_value=0
        )
        pivot = pivot.reindex(columns=HOURS, fill_value=0)
        pivot = pivot.reindex(index=category_labels, fill_value=0)

        totals = pivot.sum(axis=1).sort_values(ascending=False)
        pivot = pivot.loc[totals.index]

        pivots[category] = (pivot, totals)

    return pivots


def plot_heatmap_grid(pivots, pct, title, output_path):
    """Plot the stacked heatmaps, each with its total intensity on the right Y axis."""
    row_counts = [max(len(pivots[category][0]), 1) for category in CATEGORY_ORDER]
    panel_heights = [ROW_HEIGHT * count for count in row_counts]
    fig_height = PANEL_TOP_MARGIN + sum(panel_heights) + PANEL_GAP * (len(panel_heights) - 1) + BOTTOM_MARGIN

    # Axes are placed by hand: their position does not depend on the label lengths.
    fig = plt.figure(figsize=(FIG_WIDTH, fig_height))
    axes = []
    top = fig_height - PANEL_TOP_MARGIN
    for height in panel_heights:
        axes.append(
            fig.add_axes(
                [LEFT_MARGIN / FIG_WIDTH, (top - height) / fig_height, PLOT_WIDTH / FIG_WIDTH, height / fig_height]
            )
        )
        top -= height + PANEL_GAP

    for ax, category in zip(axes, CATEGORY_ORDER):
        pivot, totals = pivots[category]
        subplot_title = f"{CATEGORY_LABELS[category]} — {pct[category]:.2f}%"

        if pivot.empty:
            ax.set_title(subplot_title)
            ax.set_yticks([])
            ax.set_xticks([])
            ax.text(0.5, 0.5, "Sin datos", ha="center", va="center", transform=ax.transAxes)
            continue

        sns.heatmap(
            pivot,
            ax=ax,
            cmap="viridis",
            cbar=False,
            linewidths=0.3,
            linecolor="white",
        )
        ax.set_ylabel("")
        ax.set_xlabel("")
        ax.set_title(subplot_title)
        ax.set_yticklabels([wrap_label(label) for label in pivot.index], rotation=0)

        ax_totals = ax.twinx()
        ax_totals.set_ylim(ax.get_ylim())
        ax_totals.set_yticks(ax.get_yticks())
        ax_totals.set_yticklabels([f"{v:.1f}" for v in totals.values])
        ax_totals.set_ylabel("Σ prob.", rotation=270, labelpad=12)
        sns.despine(ax=ax_totals, left=True, right=True, bottom=True, top=True)

    axes[-1].set_xlabel("Hora del día")
    fig.suptitle(title, x=(LEFT_MARGIN + PLOT_WIDTH / 2) / FIG_WIDTH, y=1 - 0.1 / fig_height)

    fig.savefig(output_path)
    plt.close(fig)

    return output_path


if __name__ == "__main__":
    args = parse_args("Plot PANNs label x hour heatmaps from several environments.")
    output_dir = args.output_dir / "panns"
    output_dir.mkdir(parents=True, exist_ok=True)

    media = load_media(args.env_dirs)[["mediaID", "timestamp"]]
    deployments = load_deployments(args.env_dirs)[["deploymentID", "locationID"]].replace("", pd.NA)
    comparison_table, observation_paths = load_panns(args.env_dirs)

    for _, comparison_row in comparison_table.iterrows():
        deployment_id = comparison_row["deploymentID"]

        raw_obs = load_observations(observation_paths[deployment_id])
        if raw_obs is None or raw_obs.empty:
            print(f"Skipped: {deployment_id} (no observations)")
            continue

        known_labels = set(raw_obs["label"].unique())
        label_to_category, pct = get_deployment_labels(comparison_row, known_labels)
        if not label_to_category:
            print(f"Skipped: {deployment_id} (no dominant labels)")
            continue

        df_deployment = filter_and_localize(raw_obs, label_to_category, media)
        if df_deployment.empty:
            print(f"Skipped: {deployment_id} (no observations after filtering)")
            continue

        match = deployments.loc[deployments["deploymentID"] == deployment_id, "locationID"]
        location_id = match.iloc[0] if len(match) else None
        has_location_id = not pd.isna(location_id)
        title = f"{deployment_id}" if not has_location_id else f"{deployment_id} — {location_id}"
        file_stem = deployment_id if not has_location_id else f"{location_id}-{deployment_id}"

        pivots = build_pivots(df_deployment, label_to_category)
        output_path = output_dir / f"acoustic_patterns_panns_{file_stem}.png"
        plot_heatmap_grid(pivots, pct, title, output_path)

        n_labels = sum(len(pivot) for pivot, _ in pivots.values())
        total_intensity = sum(totals.sum() for _, totals in pivots.values())
        print(f"Saved: {output_path} ({n_labels} labels, total intensity {total_intensity:.1f})")
