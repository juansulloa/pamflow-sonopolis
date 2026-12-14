"""Helper functions to build the CSA (Coleccion de Sonidos Ambientales) events table."""

import re

import pandas as pd

# Columns of the "Plantilla" sheet of the CSA passive-events format, in order.
# The template repeats the header "QualityOfRecording"; the second occurrence
# is called "QualityOfCut" here so that column names stay unique.
CSA_EVENTS_COLUMNS = [
    "VerbatimCatalogNumber", "CatalogNumber", "exist", "CatalogerFirstName",
    "CatalogerLastName", "catalogedDate", "FolderLocation", "projectName",
    "CommentsOfTheSound", "MediaType", "RecordingEquipment", "SamplingRate",
    "Resolution", "QualityOfRecording", "Duration(HH:MM:SS)", "TypeOfRecording",
    "Label", "OriginalFile", "MicrophoneTrademark", "QualityOfCut",
    "RecordingRemarks", "PublishedRepository", "CommentsOfTheRecording",
    "Kingdom", "IsCurrent1", "VerbatimLocality", "Country", "State", "County",
    "NationalParkName", "LocalityDescription", "Habitat",
    "HabitatCharacteristics", "MinimumEleveation", "MaximumElevation",
    "Latitude", "Longitude", "GeodeticDatum", "geolocationDevice", "StartDate",
    "EndDate", "Statum", "SamplingProtocol", "SampligEffort", "RecordNumber",
    "CollectorFirstName1", "CollectorLastName1", "eventRemarks", "PrepType1",
    "CountAmt1", "Description1", "OtherCatalogNumber1", "PreparedFirstName1",
    "PreparedLastName1", "RepositoryURL",
]  # fmt: skip


def join_values(values):
    """Return the single distinct value, or all of them joined with ' | '."""
    unique = pd.unique(values.dropna())
    if len(unique) == 1:
        return unique[0]
    return " | ".join(str(value) for value in unique)


def split_people(value):
    """Normalise a 'name|name' cell of the field sheet to 'name | name'."""
    if pd.isna(value):
        return None
    return " | ".join(part.strip() for part in str(value).split("|"))


def parse_catalog_numbers(comments):
    """Read the catalog number written at the start of each deploymentComments.

    The convention is 'catalogNumber:IAvH-CSA-<number> | comment', or only the
    prefix when there is no comment. Comments of deployments without a number
    carry no prefix.

    Parameters
    ----------
    comments : pandas.Series
        deploymentComments values.

    Returns
    -------
    pandas.Series
        Catalog numbers, with NaN where the comment has no prefix.
    """
    text = comments.fillna("").astype(str)
    numbers = text.str.extract(r"^\s*catalogNumber:\s*(IAvH-CSA-\d+)\s*(?:\||$)")[0]
    malformed = numbers.isna() & text.str.contains("catalogNumber", case=False)
    if malformed.any():
        raise ValueError(
            "deploymentComments must start with 'catalogNumber:IAvH-CSA-<number> | ', "
            f"got: {text[malformed].tolist()}"
        )
    return numbers


def parse_recorder_configuration(configuration, recorder_model):
    """Get the sampling effort and microphone from a recorderConfiguration string.

    Parameters
    ----------
    configuration : str
        Value such as 'dutyCycle:1min-ON/29min-OFF | microphoneType:internal'.
    recorder_model : str
        Recorder model, used to name a built-in microphone.

    Returns
    -------
    tuple of str
        Sampling effort and microphone descriptions.
    """
    duty_cycle = re.search(r"dutyCycle:\s*(\d+)min-ON/(\d+)min-OFF", str(configuration))
    microphone = re.search(r"microphoneType:\s*([^|]+)", str(configuration))
    if not duty_cycle or not microphone:
        raise ValueError(
            "recorderConfiguration must look like 'dutyCycle:1min-ON/29min-OFF | "
            f"microphoneType:internal', got: {configuration!r}"
        )
    effort = f"{duty_cycle[1]} min cada {duty_cycle[2]} minutos"
    microphone = microphone[1].strip()
    if microphone == "internal":
        microphone = f"Micrófono incorporado {recorder_model}"
    return effort, microphone


def summarize_media(media):
    """Aggregate a pamDP media table into one row per deployment."""
    summary = media.groupby("deploymentID").agg(
        sample_rate=("sampleRate", join_values),
        bit_depth=("bitDepth", join_values),
        duration=("fileLength", "sum"),
        count=("mediaID", "size"),
        media_type=("fileMediatype", join_values),
    )
    summary["duration"] = pd.to_timedelta(summary["duration"].round(), unit="s")
    return summary
