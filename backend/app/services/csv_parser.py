import io

import pandas as pd

from app.utils.data_validation import validate_and_convert_numeric_columns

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

    # Keep only expected columns (in order)
    df = df[REQUIRED_COLUMNS].copy()

    # Validate metric values before converting them; malformed values must not become zero.
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = validate_and_convert_numeric_columns(df, NUMERIC_COLUMNS)

    # Drop rows where spend and revenue both 0
    df = df[~((df["spend"] == 0) & (df["revenue"] == 0))].copy()

    if df.empty:
        raise ValueError("CSV file is empty")

    df = df.reset_index(drop=True)

    # Date range (ignore NaT)
    valid_dates = df["date"].dropna()
    if valid_dates.empty:
        date_range = {"start": None, "end": None}
    else:
        date_range = {
            "start": valid_dates.min().date().isoformat(),
            "end": valid_dates.max().date().isoformat(),
        }

    channels = sorted(df["channel"].dropna().astype(str).unique().tolist())

    summary = {
        "total_rows": int(len(df)),
        "columns": list(df.columns),
        "date_range": date_range,
        "channels": channels,
    }

    return df, summary
