import math
import unicodedata
from typing import Iterable

import pandas as pd


def _normalize_numeric_value(value):
    if not isinstance(value, str):
        return value
    normalized = value.replace(",", "").strip()
    normalized = "".join(
        character
        for character in normalized
        if unicodedata.category(character) != "Sc"
    )
    return normalized.strip()


def validate_and_convert_date_column(
    data: pd.DataFrame,
    column: str = "date",
) -> pd.DataFrame:
    dates = pd.to_datetime(data[column], errors="coerce", format="mixed")
    invalid_indexes = data.index[dates.isna()]

    if len(invalid_indexes):
        invalid_rows = [int(index) + 2 for index in invalid_indexes[:5]]
        details = ", ".join(f"{column} at row {row}" for row in invalid_rows)
        remaining = len(invalid_indexes) - len(invalid_rows)
        if remaining:
            details += f", and {remaining} more"
        raise ValueError(f"Invalid date data: {details}. Use valid dates.")

    return data.assign(**{column: dates})


def validate_and_convert_numeric_columns(
    data: pd.DataFrame,
    columns: Iterable[str],
) -> pd.DataFrame:
    converted_columns = {}
    invalid_cells = []
    invalid_count = 0

    for column in columns:
        numeric = pd.to_numeric(
            data[column].map(_normalize_numeric_value),
            errors="coerce",
        )
        is_valid = numeric.map(
            lambda value: pd.notna(value)
            and math.isfinite(float(value))
            and float(value) >= 0
        )
        invalid_indexes = data.index[~is_valid]
        for index in invalid_indexes:
            invalid_count += 1
            if len(invalid_cells) < 5:
                invalid_cells.append(f"{column} at row {int(index) + 2}")
        converted_columns[column] = numeric

    if invalid_count:
        details = ", ".join(invalid_cells)
        remaining = invalid_count - len(invalid_cells)
        if remaining:
            details += f", and {remaining} more"
        raise ValueError(
            f"Invalid numeric data: {details}. Use finite, non-negative numbers; "
            "blank or non-numeric values are not allowed."
        )

    return data.assign(**converted_columns)
