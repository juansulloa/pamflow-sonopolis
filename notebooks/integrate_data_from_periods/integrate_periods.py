"""Append new sampling-period exports to the previously integrated workbook.

The sources to add are listed in 02_new_data/sources.csv (paths relative to the
repository root). The previous workbook is not modified.

Inputs:
    01_previous_data/I2D-BIO_2026_049.xlsx  Sampling period A (PA), already
                                            integrated.
    02_new_data/sources.csv                 Exports to append.

Outputs (in output/):
    I2D-BIO_2026_049_integrated.xlsx  Sheets deployments, media, observations.
    observation_id_map.csv            New observationID, source file and
                                      original observationID (PA and PB).

Integration of sampling period B (PB):
    Sources
        - Two exports: birds (data/output_pb) and anurans (data/output_pb_anura).
        - Deployments and media are identical in both, so they are taken only
          from the birds export. The script stops if they ever differ.
        - Observations are taken from both exports and concatenated.

    Format changes to match the previous workbook
        - Only the columns of the previous workbook are kept.
        - Dates: the '-05:00' offset is replaced by 'Z'. NOTE: values are still
          Bogota local time (UTC-5), not UTC.
        - filePath: rewritten as mnt/nas/25-203_SONOPOLIS/<deployment>/<file>.
        - filePublic: lowercase.
        - scientificName: 'Troglodytes aedon' renamed to 'Troglodytes musculus'.
        - deploymentTags: typo 'failureCaude' fixed to 'failureCause'.
        - deploymentComments: carriage returns ('_x000D_') removed, also in the
          PA rows.

    Duplicated observations (same media, start time and species), produced when
    a manual reassignment repeats an existing detection. One row is kept:
        - machine + human reassigned: the human reassigned row is kept. Its
          classificationProbability is the score of the originally predicted
          (wrong) species.
        - human validated + human reassigned: the directly validated row is kept.

    observationID
        - Replaced in all rows, PA included, by OBS-<period>-<5 digits>
          (e.g. OBS-PA-00001, OBS-PB-00001). The count restarts for each period.

Checks: unique primary keys in every sheet, and every deploymentID and mediaID
referenced by media and observations must exist.

Usage (from any directory):
    python notebooks/integrate_data_from_periods/integrate_periods.py
"""

import re
from pathlib import Path

import openpyxl
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parents[1]
PREVIOUS_FILE = BASE_DIR / "01_previous_data" / "I2D-BIO_2026_049.xlsx"
SOURCES_FILE = BASE_DIR / "02_new_data" / "sources.csv"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_FILE = OUTPUT_DIR / "I2D-BIO_2026_049_integrated.xlsx"
ID_MAP_FILE = OUTPUT_DIR / "observation_id_map.csv"

PRIMARY_KEYS = {
    "deployments": "deploymentID",
    "media": "mediaID",
    "observations": "observationID",
}
DATE_COLUMNS = [
    "deploymentStart",
    "deploymentEnd",
    "timestamp",
    "eventStart",
    "eventEnd",
    "classificationTimestamp",
]
# Taxonomic update already applied in the previous integration
SPECIES_RENAMES = {"Troglodytes aedon": "Troglodytes musculus"}
# Replaces everything before the deployment folder, as in the previous workbook
MEDIA_ROOT = "mnt/nas/25-203_SONOPOLIS"


def format_like_previous(df):
    """Apply the formatting conventions of the previous workbook."""
    df = df.copy()
    for column in df.columns.intersection(DATE_COLUMNS):
        # Local time (UTC-5) is written with a 'Z' suffix in the previous data
        local = df[column].str.replace(r"(-05:?00|Z)$", "", regex=True)
        df[column] = (local + "Z").where(local != "", "")
    if "filePath" in df:
        df["filePath"] = [
            f"{MEDIA_ROOT}/{'/'.join(Path(path).parts[-2:])}" for path in df["filePath"]
        ]
    if "filePublic" in df:
        df["filePublic"] = df["filePublic"].str.lower()
    if "scientificName" in df:
        df["scientificName"] = df["scientificName"].replace(SPECIES_RENAMES)
    if "deploymentTags" in df:
        df["deploymentTags"] = df["deploymentTags"].str.replace(
            "failureCaude", "failureCause"
        )
    return df


def clean_line_breaks(value):
    """Remove carriage returns, including Excel's escaped form."""
    return re.sub(r"_x000D_|\r", "", value).strip()


def read_csv(path):
    return pd.read_csv(REPO_ROOT / path, dtype=str, keep_default_na=False)


def drop_reassignment_duplicates(df):
    """Keep one row when a manual reassignment repeats an existing detection.

    Rows sharing media, start time and species, where one of them was reassigned
    from another species, are reduced to a single row. A directly validated
    human row is preferred over the reassigned one, and the reassigned (human)
    row is preferred over the machine one.
    """
    event = ["mediaID", "eventStart", "scientificName"]
    reassigned = df["observationComments"].str.contains("reassigned manually")
    affected = reassigned.groupby([df[c] for c in event]).transform("any")
    priority = pd.Series(0, index=df.index)  # machine
    priority[df["classificationMethod"] == "human"] = 2
    priority[reassigned] = 1
    ranked = df.loc[priority.sort_values(ascending=False, kind="stable").index]
    repeated = ranked[ranked.duplicated(event)].index
    to_drop = repeated[affected[repeated]]
    print(f"observations: {len(to_drop)} reassignment duplicates removed")
    return df.drop(to_drop)


def number_by_period(periods):
    """Build IDs such as OBS-PA-00001, restarting the count for each period."""
    count = (periods.groupby(periods).cumcount() + 1).astype(str).str.zfill(5)
    return "OBS-" + periods + "-" + count


def load_new_data(sources, sheet):
    """Concatenate the included sources of a sheet and check skipped duplicates."""
    rows = sources[sources["sheet"] == sheet]
    included = rows[rows["include"] == "yes"]
    frames = [
        read_csv(row.filepath).assign(_source=row.filepath, _period=row.period)
        for row in included.itertuples()
    ]
    new = pd.concat(frames, ignore_index=True)

    # A skipped deployments/media table must be identical to the included one
    key = PRIMARY_KEYS[sheet]
    for row in rows[rows["include"] == "no"].itertuples():
        skipped = read_csv(row.filepath).sort_values(key, ignore_index=True)
        reference = included[included["period"] == row.period].iloc[0]
        kept = read_csv(reference.filepath).sort_values(key, ignore_index=True)
        if not skipped.equals(kept):
            raise ValueError(f"{row.filepath} differs from {reference.filepath}")
    return new


def sheet_to_frame(worksheet):
    values = worksheet.iter_rows(values_only=True)
    header = list(next(values))
    return pd.DataFrame(values, columns=header).fillna("")


def main():
    sources = pd.read_csv(SOURCES_FILE)
    workbook = openpyxl.load_workbook(PREVIOUS_FILE)
    OUTPUT_DIR.mkdir(exist_ok=True)
    integrated = {}

    for sheet, key in PRIMARY_KEYS.items():
        worksheet = workbook[sheet]
        previous = sheet_to_frame(worksheet)
        new = format_like_previous(load_new_data(sources, sheet))

        missing = [column for column in previous.columns if column not in new]
        if missing:
            raise ValueError(f"{sheet}: new data lacks columns {missing}")

        if sheet == "observations":
            new = drop_reassignment_duplicates(new).reset_index(drop=True)
            # Deployment IDs start with the period code (PA, PB, ...)
            periods = pd.concat(
                [previous["deploymentID"].str[:2], new["_period"]], ignore_index=True
            )
            ids = number_by_period(periods)
            pd.DataFrame(
                {
                    "observationID": ids,
                    "sourceFile": [PREVIOUS_FILE.name] * len(previous)
                    + list(new["_source"]),
                    "sourceObservationID": list(previous[key]) + list(new[key]),
                }
            ).to_csv(ID_MAP_FILE, index=False)
            previous[key] = ids[: len(previous)].to_list()
            new[key] = ids[len(previous) :].to_list()
            column = list(previous.columns).index(key) + 1
            for row, value in enumerate(previous[key], start=2):
                worksheet.cell(row=row, column=column, value=value)

        new = new[list(previous.columns)]
        if "deploymentComments" in new:
            column = list(previous.columns).index("deploymentComments") + 1
            for (cell,) in worksheet.iter_rows(
                min_row=2, min_col=column, max_col=column
            ):
                if cell.value:
                    cell.value = clean_line_breaks(cell.value)
            new = new.assign(
                deploymentComments=new["deploymentComments"].map(clean_line_breaks)
            )

        total = pd.concat([previous, new], ignore_index=True)
        duplicated = total[key][total[key].duplicated()]
        if not duplicated.empty:
            raise ValueError(
                f"{sheet}: {len(duplicated)} duplicated {key}, e.g. {duplicated.iloc[0]}. "
                "Was this period already integrated?"
            )
        integrated[sheet] = total

        for row in new.itertuples(index=False):
            worksheet.append([value if value != "" else None for value in row])
        print(f"{sheet}: {len(previous)} previous + {len(new)} new = {len(total)}")

    # Referential integrity between sheets
    deployment_ids = set(integrated["deployments"]["deploymentID"])
    media_ids = set(integrated["media"]["mediaID"])
    for sheet in ("media", "observations"):
        if not set(integrated[sheet]["deploymentID"]) <= deployment_ids:
            raise ValueError(f"{sheet}: unknown deploymentID")
    if not set(integrated["observations"]["mediaID"]) <= media_ids:
        raise ValueError("observations: unknown mediaID")

    workbook.save(OUTPUT_FILE)
    print(f"Saved {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
