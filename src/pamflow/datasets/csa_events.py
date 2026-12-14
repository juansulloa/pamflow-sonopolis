"""Kedro dataset for the CSA (Coleccion de Sonidos Ambientales) events format."""

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd
from kedro.io import AbstractDataset

from pamflow.pipelines.export.utils import CSA_EVENTS_COLUMNS

SHEET_NAME = "Plantilla"
FIRST_DATA_ROW = 3  # rows 1 and 2 hold the English and Spanish headers


class CSAEventsDataset(AbstractDataset):
    """Write a CSA events table into the official Excel template.

    Cells are filled by position, so the template keeps its repeated column
    name, styles and instruction and vocabulary sheets.
    """

    def __init__(self, filepath: str, template: dict[str, str]):
        # Nested so that Kedro resolves the template path against the project
        self._filepath = Path(filepath)
        self._template = Path(template["filepath"])

    def _load(self) -> pd.DataFrame:
        return pd.read_excel(
            self._filepath,
            sheet_name=SHEET_NAME,
            names=CSA_EVENTS_COLUMNS,
            skiprows=[1],
        ).dropna(how="all")

    def _save(self, data: pd.DataFrame) -> None:
        workbook = openpyxl.load_workbook(self._template)
        sheet = workbook[SHEET_NAME]

        header = [cell.value for cell in sheet[1]]
        expected = [name.replace("QualityOfCut", "QualityOfRecording")
                    for name in CSA_EVENTS_COLUMNS]  # fmt: skip
        if header != expected or list(data.columns) != CSA_EVENTS_COLUMNS:
            raise ValueError("Data and CSA template columns do not match")

        rows = data.itertuples(index=False, name=None)
        for row_number, row in enumerate(rows, start=FIRST_DATA_ROW):
            for column_number, value in enumerate(row, start=1):
                self._write(sheet.cell(row_number, column_number), value)

        self._filepath.parent.mkdir(parents=True, exist_ok=True)
        workbook.save(self._filepath)

    @staticmethod
    def _write(cell, value: Any) -> None:
        if pd.isna(value):
            return
        if isinstance(value, pd.Timedelta):
            value = value.to_pytimedelta()
        elif hasattr(value, "item"):  # numpy scalar
            value = value.item()
        if isinstance(value, float) and value.is_integer():
            value = int(value)

        cell.value = value
        if isinstance(value, timedelta):
            cell.number_format = "[h]:mm:ss"
        elif isinstance(value, date):
            cell.number_format = "yyyy-mm-dd"
        elif str(value).startswith("https://"):
            cell.hyperlink = value

    def _describe(self) -> dict[str, Any]:
        return {"filepath": self._filepath, "template": self._template}
