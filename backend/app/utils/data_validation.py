import math
from typing import Iterable

import pandas as pd


def validate_and_convert_numeric_columns(
    data: pd.DataFrame,
    columns: Iterable[str],
) -> pd.DataFrame:
    converted_columns = {}
    invalid_cells = []
    invalid_count = 0

    for column in columns:
        numeric = pd.to_numeric(data[column], errors="coerce")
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
