import datetime

import openpyxl
import pandas as pd
import pytest

from pamflow.datasets.csa_events import CSAEventsDataset
from pamflow.pipelines.export.nodes import from_deployments_to_csa_events
from pamflow.pipelines.export.utils import CSA_EVENTS_COLUMNS

PARAMETERS = {
    "constants": {
        "Country": "Colombia",
        "State": "Cundinamarca",
        "County": "Bogotá",
        "QualityOfRecording": "Buen estado",
        "QualityOfCut": "Regular",
    },
    "folder_location_template": "\\\\server\\{catalogNumber}",
    "repository_url_template": "https://example.org/{catalogNumber}",
    "periods": {"PA": "A"},
    "localities": {"EN": "PDEM Entrenubes"},
}


@pytest.fixture
def deployments():
    return pd.DataFrame(
        {
            "deploymentID": ["D1", "D2", "D3"],
            "locationID": ["EN-p01", "EN-p02", "EN-p03"],
            "locationName": ["Entrenubes-p01", "Entrenubes-p02", "Entrenubes-p03"],
            "latitude": [4.5, 4.6, 4.7],
            "longitude": [-74.1, -74.2, -74.3],
            "deploymentStart": ["2026-03-26T09:00:00-05:00"] * 3,
            "deploymentEnd": ["2026-04-17T12:00:00-05:00"] * 3,
            "recorderModel": ["AudioMoth v1.0.0"] * 3,
            "recorderHeight": [1.5] * 3,
            "habitat": ["Bosque"] * 3,
            "deploymentGroups": ["PA"] * 3,
        }
    )


@pytest.fixture
def media():
    return pd.DataFrame(
        {
            "mediaID": ["a", "b", "c"],
            "deploymentID": ["D1", "D1", "D2"],
            "sampleRate": [192000.0] * 3,
            "bitDepth": [16] * 3,
            "fileLength": [60.0, 59.0, 60.0],
            "fileMediatype": ["audio/WAV"] * 3,
        }
    )


@pytest.fixture
def field_sheet():
    return pd.DataFrame(
        {
            "deploymentID": ["D2", "D1", "D3"],
            "recorderConfiguration": [
                "dutyCycle:1min-ON/29min-OFF | microphoneType:internal"
            ]
            * 3,
            "setupByName": ["Ana|Luis", "Eva", "Eva"],
            "setupByLastName": ["Rojas|Pérez", "Díaz", "Díaz"],
            "ElevacionMinima": [2900.0, 2800.5, 2700.0],
            "deploymentComments": ["catalogNumber:IAvH-CSA-2 | ok", "ok", None],
        }
    )


def build(deployments, media, field_sheet):
    return from_deployments_to_csa_events(
        deployments, media, field_sheet, PARAMETERS, "2026-09-02"
    )


def test_one_row_per_deployment_with_media_in_sheet_order(
    deployments, media, field_sheet
):
    events = build(deployments, media, field_sheet)

    assert events["RecordNumber"].tolist() == ["D2", "D1"]
    d1 = events.iloc[1]
    assert d1["CountAmt1"] == 2
    assert d1["Duration(HH:MM:SS)"] == pd.Timedelta(seconds=119)
    assert d1["SamplingRate"] == 192
    assert d1["Resolution"] == 16
    assert d1["Description1"] == "wav"
    assert d1["SampligEffort"] == "1 min cada 29 minutos"
    assert d1["MicrophoneTrademark"] == "Micrófono incorporado AudioMoth v1.0.0"
    assert d1["StartDate"] == datetime.date(2026, 3, 26)
    assert d1["eventRemarks"] == "Periodo A -Sonopolis Entrenubes-p01"


def test_catalog_number_drives_folder_and_url(deployments, media, field_sheet):
    events = build(deployments, media, field_sheet)

    with_number, without_number = events.iloc[0], events.iloc[1]
    assert with_number["FolderLocation"] == "\\\\server\\IAvH-CSA-2"
    assert with_number["RepositoryURL"] == "https://example.org/IAvH-CSA-2"
    assert with_number["CollectorFirstName1"] == "Ana | Luis"
    for column in ["CatalogNumber", "FolderLocation", "RepositoryURL"]:
        assert pd.isna(without_number[column])


@pytest.mark.parametrize(
    ("column", "values", "message"),
    [
        (
            "deploymentComments",
            ["catalogNumber:IAvH-CSA-2", "catalogNumber:IAvH-CSA-2", None],
            "Repeated catalog numbers",
        ),
        (
            "deploymentComments",
            ["catalogNumber IAvH-CSA-2", "ok", None],
            "must start with",
        ),
        ("ElevacionMinima", [None, 2800.0, 2700.0], "ElevacionMinima is empty"),
    ],
)
def test_invalid_field_sheet_raises(
    deployments, media, field_sheet, column, values, message
):
    field_sheet[column] = values

    with pytest.raises(ValueError, match=message):
        build(deployments, media, field_sheet)


def test_catalog_column_is_optional_but_must_agree(deployments, media, field_sheet):
    field_sheet["catalogNumber"] = [None, None, None]
    assert build(deployments, media, field_sheet)["CatalogNumber"][0] == "IAvH-CSA-2"

    field_sheet["catalogNumber"] = ["IAvH-CSA-9", None, None]
    with pytest.raises(ValueError, match="differ for"):
        build(deployments, media, field_sheet)


def test_unknown_locality_raises(deployments, media, field_sheet):
    deployments["locationID"] = ["ZZ-p01"] * 3

    with pytest.raises(ValueError, match="localities"):
        build(deployments, media, field_sheet)


@pytest.fixture
def template(tmp_path):
    """Minimal stand-in for the CSA workbook, which is not versioned."""
    workbook = openpyxl.Workbook()
    workbook.active.title = "Instrucciones"
    sheet = workbook.create_sheet("Plantilla")
    sheet.append(
        [name.replace("QualityOfCut", "QualityOfRecording")
         for name in CSA_EVENTS_COLUMNS]
    )  # fmt: skip
    path = tmp_path / "template.xlsx"
    workbook.save(path)
    return str(path)


def test_dataset_fills_the_template(
    tmp_path, template, deployments, media, field_sheet
):
    path = tmp_path / "csa.xlsx"

    dataset = CSAEventsDataset(str(path), template={"filepath": template})
    dataset.save(build(deployments, media, field_sheet))

    workbook = openpyxl.load_workbook(path)
    sheet = workbook["Plantilla"]
    header = [cell.value for cell in sheet[1]]
    first = dict(zip(header, (cell.value for cell in sheet[3])))
    assert header.count("QualityOfRecording") == 2
    assert [sheet["N3"].value, sheet["T3"].value] == ["Buen estado", "Regular"]
    assert first["CatalogNumber"] == "IAvH-CSA-2"
    assert sheet["O3"].number_format == "[h]:mm:ss"
    assert sheet["A5"].value is None and sheet["Q5"].value is None
    assert "Instrucciones" in workbook.sheetnames
