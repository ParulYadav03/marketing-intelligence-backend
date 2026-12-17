import io

import pandas as pd

from app.utils.data_validation import (
    validate_and_convert_date_column,
    validate_and_convert_numeric_columns,
)

REQUIRED_COLUMNS = [
    "date",
    "campaign",
    "channel",
    "spend",
    "revenue",
    "clicks",
    "conversions",
    "impressions",
]

NUMERIC_COLUMNS = ["spend", "revenue", "clicks", "conversions", "impressions"]
OPTIONAL_COLUMNS = ["campaign_id"]


def parse_csv(file_bytes: bytes) -> tuple[pd.DataFrame, dict]:
    if not file_bytes or not file_bytes.strip():
        raise ValueError("CSV file is empty")

    try:
        df = pd.read_csv(io.BytesIO(file_bytes))
    except pd.errors.EmptyDataError as exc:
        raise ValueError("CSV file is empty") from exc

    if df.empty:
        raise ValueError("CSV file is empty")

    # Normalize column names for validation
    df.columns = [str(col).strip().lower() for col in df.columns]

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    # Keep the supported columns in order; campaign_id is optional input evidence.
    columns = REQUIRED_COLUMNS + [column for column in OPTIONAL_COLUMNS if column in df]
    df = df[columns].copy()

    # Validate metric values before converting them; malformed values must not become zero.
    df = validate_and_convert_date_column(df)
    df = validate_and_convert_numeric_columns(df, NUMERIC_COLUMNS)

    df = df.reset_index(drop=True)

    date_range = {
        "start": df["date"].min().date().isoformat(),
        "end": df["date"].max().date().isoformat(),
    }

    channels = sorted(df["channel"].dropna().astype(str).unique().tolist())

    summary = {
        "total_rows": int(len(df)),
        "columns": list(df.columns),
        "date_range": date_range,
        "channels": channels,
    }

    return df, summary
