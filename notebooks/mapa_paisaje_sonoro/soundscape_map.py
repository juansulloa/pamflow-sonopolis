"""Draft figures: district soundscape map (one pie per area).

Run from the pamflow repository root:
    python ~/Downloads/mapa_paisaje_sonoro/soundscape_map_series.py
"""

import io
import math
import sys
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
from matplotlib.patches import Circle, Patch, Rectangle, Wedge
from PIL import Image

REPO = Path.cwd()
OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "notebooks" / "panns"))
from label_category_crosswalk import LABEL_CATEGORY  # noqa: E402

CATEGORIES = ["biophony", "anthropophony", "geophony", "silence"]
NAMES = {"biophony": "Biofonía", "anthropophony": "Antropofonía", "geophony": "Geofonía", "silence": "Silencio"}
COLORS = {"biophony": "#2ca25f", "anthropophony": "#e34a33", "geophony": "#3182bd", "silence": "#bdbdbd"}
PERIODS = {"A": "data/output_pa", "B": "data/output_pb"}


def load_data():
    """Return one row per deployment with its period, area, location and category percentages."""
    workbook = openpyxl.load_workbook(
        REPO / "data/input/field_deployments/field_deployments_sheet_sonopolis_PB.xlsx", read_only=True
    )
    fixes = {"PEDM EL Zuque": "PEDM El Zuque", "PEDM SierrasChico": "PEDM Sierra Chico"}
    names = {
        area_id: fixes.get(name, name)
        for name, area_id, *_ in workbook["ID áreas"].iter_rows(min_row=2, values_only=True)
    }

    deployments = []
    for period, folder in PERIODS.items():
        folder = REPO / folder
        table = pd.read_csv(folder / "panns/soundscape_comparison_table.csv").set_index("deploymentID")
        info = pd.read_csv(folder / "data_preparation/deployments.csv").set_index("deploymentID")

        for deployment_id, row in table.iterrows():
            obs = pd.read_csv(
                folder / "panns/soundscape_composition_per_area" / f"{deployment_id}_observations.csv",
                usecols=["label", "classificationProbability"],
            )
            # Same rule as the pipeline: probability >= 0.1, weight = sum of probabilities
            obs = obs[obs["classificationProbability"] >= 0.1]
            obs = obs.assign(category=obs["label"].map(LABEL_CATEGORY).fillna("unclassified"))

            total = obs.groupby("category")["classificationProbability"].sum().reindex(CATEGORIES, fill_value=0)
            expected = row[[f"pct_{c}" for c in CATEGORIES]].to_numpy(dtype=float)
            if not np.allclose(100 * total / total.sum(), expected, atol=0.05):
                raise ValueError(f"{deployment_id}: percentages differ from the comparison table")

            area_id = info.at[deployment_id, "locationID"].split("-")[0]
            deployments.append(
                {
                    "period": period,
                    "areaID": area_id,
                    "area": names[area_id],
                    "deploymentID": deployment_id,
                    "latitude": info.at[deployment_id, "latitude"],
                    "longitude": info.at[deployment_id, "longitude"],
                    **{c: row[f"pct_{c}"] for c in CATEGORIES},
                }
            )

    return pd.DataFrame(deployments)


# Web Mercator tiles (Esri light gray canvas, zoom 12) -----------------------------------------------------
ZOOM = 12


def to_pixels(longitude, latitude):
    scale = 256 * 2**ZOOM
    x = (np.asarray(longitude) + 180) / 360 * scale
    lat = np.radians(np.asarray(latitude))
    y = (1 - np.log(np.tan(lat) + 1 / np.cos(lat)) / math.pi) / 2 * scale
    return x, y


def basemap(x0, x1, y0, y1):
    """Mosaic of CARTO light tiles covering the pixel window."""
    left, right = int(x0 // 256), int(x1 // 256)
    top, bottom = int(y0 // 256), int(y1 // 256)
    mosaic = Image.new("RGB", ((right - left + 1) * 256, (bottom - top + 1) * 256), "white")
    base = "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_"
    for tx in range(left, right + 1):
        for ty in range(top, bottom + 1):
            position = ((tx - left) * 256, (ty - top) * 256)
            for layer in ["Base", "Reference"]:  # land and then place names
                url = f"{base}{layer}/MapServer/tile/{ZOOM}/{ty}/{tx}"
                request = urllib.request.Request(url, headers={"User-Agent": "map-draft"})
                with urllib.request.urlopen(request, timeout=30) as response:
                    tile = Image.open(io.BytesIO(response.read())).convert("RGBA")
                mosaic.paste(tile, position, tile)
    extent = (left * 256, (right + 1) * 256, (bottom + 1) * 256, top * 256)
    return mosaic, extent


def spread(points, radius, bounds, iterations=2000):
    """Push overlapping pies apart, keeping each one close to its true location."""
    x0, x1, y0, y1 = bounds
    position = points + np.random.default_rng(1).normal(0, 1, points.shape)
    for _ in range(iterations):
        for i in range(len(position)):
            delta = position[i] - position
            distance = np.hypot(*delta.T)
            distance[i] = np.inf
            close = distance < 2.25 * radius
            if close.any():
                push = delta[close] / distance[close, None] * (2.25 * radius - distance[close, None])
                position[i] += 0.3 * push.sum(axis=0)
            # Do not cover the true location of any area
            delta = position[i] - points
            distance = np.hypot(*delta.T)
            close = distance < 1.15 * radius
            if close.any():
                push = delta[close] / np.maximum(distance[close, None], 1e-6) * (1.15 * radius - distance[close, None])
                position[i] += 0.2 * push.sum(axis=0)
        position += 0.005 * (points - position)
        position[:, 0] = position[:, 0].clip(x0 + radius, x1 - radius)
        position[:, 1] = position[:, 1].clip(y0 + radius, y1 - radius)
    return position


def period_notes():
    """One line per sampling period with its first and last day of deployment."""
    months = "ene feb mar abr may jun jul ago sep oct nov dic".split()
    lines = []
    for period, folder in PERIODS.items():
        info = pd.read_csv(REPO / folder / "data_preparation/deployments.csv")
        first = pd.Timestamp(info["deploymentStart"].min()[:10])
        last = pd.Timestamp(info["deploymentEnd"].max()[:10])
        lines.append(
            f"P{period}: periodo de muestreo {period}, {first.day} {months[first.month - 1]} a "
            f"{last.day} {months[last.month - 1]} {last.year}."
        )
    return "\n".join(lines)


def degree_ticks(low, high, step=0.05):
    """Round coordinate values inside the interval."""
    return np.arange(math.ceil(low / step), math.floor(high / step) + 1) * step


def to_degrees(x, y):
    scale = 256 * 2**ZOOM
    longitude = x / scale * 360 - 180
    latitude = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / scale))))
    return longitude, latitude


def format_degrees(value, positive, negative):
    return f"{abs(value):.2f}° {positive if value >= 0 else negative}".replace(".", ",")


def add_graticule(ax, bounds):
    """Grid and tick labels in geographic coordinates (WGS 84)."""
    x0, x1, y0, y1 = bounds
    west, north = to_degrees(x0, y0)
    east, south = to_degrees(x1, y1)
    longitudes = degree_ticks(west, east)
    latitudes = degree_ticks(south, north)
    ax.set_xticks(to_pixels(longitudes, np.zeros_like(longitudes))[0])
    ax.set_xticklabels([format_degrees(v, "E", "O") for v in longitudes])
    ax.set_yticks(to_pixels(np.zeros_like(latitudes), latitudes)[1])
    ax.set_yticklabels([format_degrees(v, "N", "S") for v in latitudes], rotation=90, va="center")
    ax.tick_params(labelsize=7, direction="out", top=True, right=True, labeltop=False, labelright=False)
    ax.grid(color="#777777", linewidth=0.4, linestyle=(0, (4, 4)), alpha=0.6, zorder=1)


def add_north_arrow(ax):
    ax.annotate(
        "N",
        xy=(0.07, 0.965),
        xytext=(0.07, 0.895),
        xycoords="axes fraction",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        arrowprops={"facecolor": "#222222", "edgecolor": "#222222", "width": 3, "headwidth": 11, "headlength": 11},
        zorder=6,
    )


def add_scale_bar(ax, bounds, latitude, km=5):
    """Two-segment scale bar, valid at the central latitude of the map."""
    x0, x1, y0, y1 = bounds
    meters_per_pixel = 156543.03392 * math.cos(math.radians(latitude)) / 2**ZOOM
    length = km * 1000 / meters_per_pixel
    thickness = 0.007 * (y1 - y0)
    left = x1 - 0.06 * (x1 - x0) - length
    bottom = y1 - 0.055 * (y1 - y0)
    for i, color in enumerate(["#222222", "white"]):
        ax.add_patch(
            Rectangle(
                (left + i * length / 2, bottom - thickness),
                length / 2,
                thickness,
                facecolor=color,
                edgecolor="#222222",
                linewidth=0.8,
                zorder=6,
            )
        )
    for fraction, label in [(0, "0"), (0.5, f"{km / 2:g}".replace(".", ",")), (1, f"{km} km")]:
        ax.text(left + fraction * length, bottom - 1.6 * thickness, label, fontsize=7, ha="center", va="bottom", zorder=6)


def plot_map(deployments):
    areas = deployments.groupby(["period", "area"])[["latitude", "longitude", *CATEGORIES]].mean().reset_index()
    areas = areas.sort_values("latitude", ascending=False).reset_index(drop=True)
    areas["number"] = areas.index + 1
    x, y = to_pixels(areas["longitude"], areas["latitude"])
    points = np.column_stack([x, y])

    height = y.max() - y.min()
    width = x.max() - x.min()
    bounds = (x.min() - 0.35 * width, x.max() + 0.35 * width, y.min() - 0.16 * height, y.max() + 0.16 * height)
    radius = 0.028 * height
    positions = spread(points, radius, bounds)

    x0, x1, y0, y1 = bounds
    map_width, panel_width = 7.2, 4.6
    map_height = map_width * (y1 - y0) / (x1 - x0)
    margin_left, margin_bottom, margin_top, gap = 0.4, 0.35, 0.6, 0.15
    fig_width = margin_left + map_width + gap + panel_width
    fig_height = margin_bottom + map_height + margin_top
    fig = plt.figure(figsize=(fig_width, fig_height))
    ax = fig.add_axes(
        [margin_left / fig_width, margin_bottom / fig_height, map_width / fig_width, map_height / fig_height]
    )
    mosaic, extent = basemap(x0, x1, y0, y1)
    ax.imshow(mosaic, extent=extent, interpolation="lanczos")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    add_graticule(ax, bounds)
    add_north_arrow(ax)
    add_scale_bar(ax, bounds, areas["latitude"].mean())

    for (_, area), true, position in zip(areas.iterrows(), points, positions):
        ax.plot(*zip(true, position), color="#444444", linewidth=0.7, zorder=2)
        ax.plot(*true, "o", color="#222222", markersize=3, zorder=3)
        angle = -90  # y axis is inverted: start at the top and go clockwise
        for category in CATEGORIES:
            sweep = 3.6 * area[category]
            ax.add_patch(
                Wedge(position, radius, angle, angle + sweep, facecolor=COLORS[category], edgecolor="white", linewidth=0.8, zorder=4)
            )
            angle += sweep
        ax.add_patch(Circle(position, radius, fill=False, edgecolor="#222222", linewidth=1, zorder=5))
        ax.annotate(
            str(area["number"]),
            (position[0] + 0.95 * radius, position[1] - 0.95 * radius),
            fontsize=7.5,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=6,
            bbox={"boxstyle": "circle,pad=0.18", "facecolor": "white", "edgecolor": "#222222", "linewidth": 0.6},
        )
    ax.text(x1, y1, "Mapa base: © Esri", fontsize=6, ha="right", va="bottom", color="#555555")

    fig.text(
        0.5,
        1 - 0.3 / fig_height,
        "Mapa distrital del paisaje sonoro - Periodos A y B",
        fontsize=15,
        fontweight="bold",
        ha="center",
        va="center",
    )

    left = (margin_left + map_width + gap) / fig_width

    def height(fraction):
        """Figure coordinate of a height given as a fraction of the map."""
        return (margin_bottom + fraction * map_height) / fig_height

    handles = [Patch(color=COLORS[c], label=NAMES[c]) for c in CATEGORIES]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(left, height(1)),
        ncol=2,
        frameon=False,
        fontsize=9,
        title="Composición del paisaje sonoro (%)",
        title_fontproperties={"weight": "bold", "size": 9},
        alignment="left",
    )

    row = 0.89
    fig.text(left, height(row), "Área (periodo)", fontsize=8, fontweight="bold")
    for _, area in areas.iterrows():
        row -= 0.03
        fig.text(left, height(row), f"{area['number']:>2}. {area['area']} (P{area['period']})", fontsize=8)
    note = {"fontsize": 7.2, "color": "#444444", "va": "top", "linespacing": 1.35}
    fig.text(
        left,
        height(row - 0.025),
        "Cada torta es el promedio de los puntos de muestreo del área.\n" + period_notes(),
        **note,
    )
    fig.text(left, height(0.155), "Sistema de referencia de coordenadas", fontsize=8, fontweight="bold", va="top")
    fig.text(
        left,
        height(0.133),
        "Proyección: WGS 84 / Pseudo-Mercator (EPSG:3857).\n"
        "Grilla: coordenadas geográficas WGS 84 (EPSG:4326).",
        **note,
    )
    fig.text(left, height(0.083), "Fuentes de datos", fontsize=8, fontweight="bold", va="top")
    fig.text(
        left,
        height(0.061),
        "Grabaciones y puntos de muestreo: proyecto Sonópolis, 2026.\n"
        "Clasificación del sonido: modelo PANNs.\n"
        "Mapa base: Esri World Light Gray Canvas (© Esri, HERE,\n"
        "Garmin, colaboradores de OpenStreetMap y comunidad SIG).",
        **note,
    )

    fig.savefig(OUTPUT / "mapa_paisaje_sonoro.png", dpi=200)
    fig.savefig(OUTPUT / "mapa_paisaje_sonoro.pdf", dpi=300)
    plt.close(fig)
    areas.drop(columns=["latitude", "longitude"]).round(1).to_csv(OUTPUT / "paisaje_sonoro_por_area.csv", index=False)


if __name__ == "__main__":
    plot_map(load_data())
    print(f"Saved results in {OUTPUT}")
