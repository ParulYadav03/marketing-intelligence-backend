import io

import pandas as pd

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

    # Type conversions
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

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
