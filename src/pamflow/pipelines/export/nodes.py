#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Transform standard from pamDP to camtraDP to load to GBIF

"""

import json
import logging

import pandas as pd

from .utils import (
    CSA_EVENTS_COLUMNS,
    parse_catalog_numbers,
    parse_recorder_configuration,
    split_people,
    summarize_media,
)

logger = logging.getLogger(__name__)

def row_to_json(row):
    # reemplaza NaN por None para que sea JSON válido (NaN no es JSON estándar)
    clean = {k: (None if pd.isna(v) else v) for k, v in row.items()}
    return json.dumps(clean)

def from_media_to_media_gbif(media):
    """
    Convert a pamDP media table to the camtrapDP/GBIF media format.

    Conversion steps:
    1. Drop audio-specific columns that have no equivalent in the GBIF
       media format: sampleRate, bitDepth, fileLength, numChannels.
    2. Pack the dropped columns into a new mediaComments column, as a
       JSON object per row (e.g. {"sampleRate": 44100, "bitDepth": 16, ...}),
       so the information is preserved instead of being lost.

    Parameters
    ----------
    media : pandas.DataFrame
        pamDP media table. Must contain the columns sampleRate, bitDepth,
        fileLength and numChannels.

    Returns
    -------
    pandas.DataFrame
        Copy of media with the audio-specific columns replaced by a single
        mediaComments column holding those values as JSON.
    """
    columns_to_drop=['sampleRate' , 'bitDepth' , 'fileLength' , 'numChannels']
    media['exifData'] = media[columns_to_drop].apply(row_to_json, axis=1)
    media_gbif = media.drop(columns=columns_to_drop)
    return media_gbif
    
def from_deployments_to_deployments_gbif(deployments):
    """
    Convert a pamDP deployments table to the camtrapDP/GBIF deployments format.

    Conversion steps:
    1. Rename columns to match GBIF format:
       - recorderID       -> cameraID
       - recorderModel    -> cameraModel
       - recorderHeight   -> cameraHeight
       - recorderDepth    -> cameraDepth
       - recorderTilt     -> cameraTilt
       - recorderHeading  -> cameraHeading
    2. Merge recorderConfiguration into deploymentTags: append its value to
       any existing deploymentTags content, separated by " | ", so multiple
       tag entries are preserved (e.g. "key1:pair1 | key2:pair2"). The
       recorderConfiguration column is dropped afterwards.

    Parameters
    ----------
    deployments : pandas.DataFrame
        pamDP deployments table. Must contain the recorderID, recorderModel,
        recorderHeight, recorderDepth, recorderTilt, recorderHeading and
        recorderConfiguration columns. May optionally contain a
        deploymentTags column.

    Returns
    -------
    pandas.DataFrame
        Copy of deployments with recorder* columns renamed to camera*, and
        recorderConfiguration merged into deploymentTags and removed.
    """
    deployments_gbif = deployments.rename(
        columns={
            "recorderID": "cameraID",
            "recorderModel": "cameraModel",
            "recorderHeight": "cameraHeight",
            "recorderDepth": "cameraDepth",
            "recorderTilt": "cameraTilt",
            "recorderHeading": "cameraHeading",
        }
        )
    
    def _merge_tags(row):
        existing = row.get("deploymentTags")
        new_tags = row.get("recorderConfiguration")

        parts = []
        if isinstance(existing, str) and existing.strip():
            parts.append(existing.strip())
        if new_tags:
            parts.append(new_tags)

        return " | ".join(parts) if parts else existing

    deployments_gbif["deploymentTags"] = deployments_gbif.apply(_merge_tags, axis=1)

    # drop recorderConfiguration column
    deployments_gbif.drop(columns="recorderConfiguration", inplace=True)

    return deployments_gbif

def from_observations_to_observations_gbif(observations, media):
    """
    Convert a pamDP observations table to the camtrapDP/GBIF observations format.

    Conversion steps:
    1. eventStart and eventEnd
       In camtrapDP these are absolute datetime values in ISO 8601 format. In
       pamDP they are given as seconds relative to the timestamp of the audio
       recording (media). To convert:
         - merge observations with media on mediaID to bring in the
           recording's timestamp column
         - add eventStart/eventEnd (seconds) to that timestamp as a timedelta
           to get the absolute datetime
         - format the result back to ISO 8601 to match camtrapDP
    2. Assign observationLevel as 'media' for every row, since pamDP
       observations are always media-level (as opposed to event-level).

    Parameters
    ----------
    observations : pandas.DataFrame
        pamDP observations table. Must contain mediaID, eventStart and
        eventEnd (the latter two as seconds relative to the media timestamp).
    media : pandas.DataFrame
        pamDP media table. Must contain mediaID and timestamp, used to
        resolve eventStart/eventEnd into absolute datetimes.

    Returns
    -------
    pandas.DataFrame
        Copy of observations with eventStart/eventEnd converted to absolute
        ISO 8601 datetimes and a new observationLevel column set to 'media'.
    """
    dwc_observations = observations.merge(
        media[["mediaID", "timestamp"]],
        on="mediaID",
        how="left",
    )

    dwc_observations["timestamp"] = pd.to_datetime(dwc_observations["timestamp"])

    dwc_observations["eventStart"] = (
        dwc_observations["timestamp"]
        + pd.to_timedelta(dwc_observations["eventStart"], unit="s")
    ).dt.strftime("%Y-%m-%dT%H:%M:%S%z")

    dwc_observations["eventEnd"] = (
        dwc_observations["timestamp"]
        + pd.to_timedelta(dwc_observations["eventEnd"], unit="s")
    ).dt.strftime("%Y-%m-%dT%H:%M:%S%z")

    # Drop unnecesary/unsupported columns by camtrapDP
    dwc_observations = dwc_observations.drop(columns=["timestamp", "frequencyLow", "frequencyHigh"])

    dwc_observations = dwc_observations.assign(observationLevel="media")

    return dwc_observations

def from_deployments_to_csa_events(
    deployments, media, field_sheet, parameters, cataloged_date=None
):
    """
    Build the events table of the CSA (Coleccion de Sonidos Ambientales) format.

    One row is produced per deployment with recordings, in the order of the
    field deployments sheet.

    Parameters
    ----------
    deployments : pandas.DataFrame
        pamDP deployments table.
    media : pandas.DataFrame
        pamDP media table.
    field_sheet : pandas.DataFrame
        Field deployments sheet. Besides its usual columns it must contain
        ElevacionMinima. Catalog numbers are read from the start of
        deploymentComments ('catalogNumber:IAvH-CSA-<number> | comment'). A
        catalogNumber column is optional and only used to cross-check them.
    parameters : dict
        The export_csa parameters: constants, localities (locationID prefix to
        area name), periods (deploymentGroups to period label),
        folder_location_template and repository_url_template.
    cataloged_date : str, optional
        ISO 8601 date written to catalogedDate. Left empty if not given.

    Returns
    -------
    pandas.DataFrame
        Table with the columns of the CSA template, in the same order.
    """
    if "ElevacionMinima" not in field_sheet.columns:
        raise ValueError("The field deployments sheet lacks the column ElevacionMinima")

    catalog_numbers = parse_catalog_numbers(field_sheet["deploymentComments"])
    assigned = catalog_numbers.dropna()
    duplicated = sorted(assigned[assigned.duplicated()].unique())
    if duplicated:
        raise ValueError(f"Repeated catalog numbers: {duplicated}")

    # The catalogNumber column is optional; where filled it must agree
    if "catalogNumber" in field_sheet.columns:
        column = field_sheet["catalogNumber"].astype("string").str.strip()
        mismatch = column.notna() & (column != catalog_numbers.fillna(""))
        if mismatch.any():
            raise ValueError(
                "catalogNumber and the prefix of deploymentComments differ for: "
                f"{field_sheet.loc[mismatch, 'deploymentID'].tolist()}"
            )

    media_summary = summarize_media(media)
    deployments = deployments.set_index("deploymentID")
    without_media = [
        deployment_id
        for deployment_id in field_sheet["deploymentID"]
        if deployment_id not in media_summary.index
    ]
    if without_media:
        logger.warning(f"Deployments left out (no recordings): {without_media}")

    unknown = set(media_summary.index) - set(field_sheet["deploymentID"])
    unknown |= set(media_summary.index) - set(deployments.index)
    if unknown:
        raise ValueError(
            "Deployments with recordings that are missing from the field sheet "
            f"or the deployments table: {sorted(unknown)}"
        )

    rows = []
    for index, field in field_sheet.iterrows():
        deployment_id = field["deploymentID"]
        if deployment_id not in media_summary.index:
            continue
        deployment = deployments.loc[deployment_id]
        summary = media_summary.loc[deployment_id]

        elevation = field["ElevacionMinima"]
        if pd.isna(elevation):
            raise ValueError(f"ElevacionMinima is empty for {deployment_id}")

        prefix = str(deployment["locationID"]).strip().rsplit("-", 1)[0]
        if prefix not in parameters["localities"]:
            raise ValueError(
                f"locationID prefix '{prefix}' ({deployment_id}) is not listed "
                "in export_csa.localities"
            )
        locality = parameters["localities"][prefix]

        group = deployment["deploymentGroups"]
        if group not in parameters["periods"]:
            raise ValueError(
                f"deploymentGroups '{group}' ({deployment_id}) is not listed in "
                "export_csa.periods"
            )

        effort, microphone = parse_recorder_configuration(
            field["recorderConfiguration"], deployment["recorderModel"]
        )

        constants = parameters["constants"]
        latitude, longitude = deployment["latitude"], deployment["longitude"]

        row = dict.fromkeys(CSA_EVENTS_COLUMNS)
        row.update(constants)

        catalog_number = catalog_numbers[index]
        if pd.isna(catalog_number):
            logger.warning(f"{deployment_id} has recordings but no catalog number")
        else:
            row["CatalogNumber"] = catalog_number
            row["FolderLocation"] = parameters["folder_location_template"].format(
                catalogNumber=catalog_number
            )
            row["RepositoryURL"] = parameters["repository_url_template"].format(
                catalogNumber=catalog_number
            )

        row.update(
            {
                "catalogedDate": (
                    pd.to_datetime(cataloged_date).date() if cataloged_date else None
                ),
                "RecordingEquipment": deployment["recorderModel"],
                "SamplingRate": summary["sample_rate"] / 1000,
                "Resolution": summary["bit_depth"],
                "Duration(HH:MM:SS)": summary["duration"],
                "Label": deployment_id,
                "OriginalFile": deployment_id,
                "MicrophoneTrademark": microphone,
                "VerbatimLocality": (
                    f"{constants['Country']}, {constants['State']}, "
                    f"{constants['County']}, {locality} Lat:{latitude}, "
                    f"Long:{longitude}, elev: {elevation:g}"
                ),
                "LocalityDescription": locality,
                "Habitat": deployment["habitat"],
                "MinimumEleveation": elevation,
                "Latitude": latitude,
                "Longitude": longitude,
                "StartDate": pd.to_datetime(deployment["deploymentStart"]).date(),
                "EndDate": pd.to_datetime(deployment["deploymentEnd"]).date(),
                "Statum": deployment["recorderHeight"],
                "SampligEffort": effort,
                "RecordNumber": deployment_id,
                "CollectorFirstName1": split_people(field["setupByName"]),
                "CollectorLastName1": split_people(field["setupByLastName"]),
                "eventRemarks": (
                    f"Periodo {parameters['periods'][group]} -Sonopolis "
                    f"{deployment['locationName']}"
                ),
                "CountAmt1": summary["count"],
                "Description1": summary["media_type"].split("/")[-1].lower(),
            }
        )
        rows.append(row)

    # object dtype keeps dates, durations and empty cells as they are
    return pd.DataFrame(rows, columns=CSA_EVENTS_COLUMNS, dtype=object)
