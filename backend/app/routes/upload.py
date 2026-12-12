import pandas as pd
from fastapi import APIRouter, File, UploadFile
from fastapi.responses import JSONResponse

from app.services.csv_parser import parse_csv
from app.utils.sample_data import get_sample_data

router = APIRouter(tags=["upload"])

MAX_FILE_SIZE = 5 * 1024 * 1024  # 5MB


def _df_preview(df, limit: int = 5) -> list[dict]:
    preview_df = df.head(limit).copy()
    if "date" in preview_df.columns:
        preview_df["date"] = preview_df["date"].apply(
            lambda v: v.date().isoformat() if hasattr(v, "date") and pd.notna(v) else None
        )

    records = []
    for row in preview_df.to_dict(orient="records"):
        clean = {}
        for key, value in row.items():
            if hasattr(value, "item"):
                value = value.item()
            if isinstance(value, float) and pd.isna(value):
                value = None
            clean[key] = value
        records.append(clean)
    return records


def _error(message: str, status_code: int = 400) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message})


@router.post("/upload")
async def upload_csv(file: UploadFile = File(...)):
    filename = (file.filename or "").lower()
    if not filename.endswith(".csv"):
        return _error("Only CSV files allowed")

    contents = await file.read()
    if len(contents) > MAX_FILE_SIZE:
        return _error("File size exceeds 5MB limit")

    try:
        df, summary = parse_csv(contents)
    except ValueError as exc:
        return _error(str(exc))

    return {
        "success": True,
        "summary": summary,
        "preview": _df_preview(df),
    }


@router.get("/sample")
def sample_data():
    df = get_sample_data()
    # Reuse parser's summary shape by building it here
    valid_dates = df["date"].dropna()
    date_range = {
        "start": valid_dates.min().date().isoformat() if not valid_dates.empty else None,
        "end": valid_dates.max().date().isoformat() if not valid_dates.empty else None,
    }
    summary = {
        "total_rows": int(len(df)),
        "columns": list(df.columns),
        "date_range": date_range,
        "channels": sorted(df["channel"].dropna().astype(str).unique().tolist()),
    }
    return {
        "success": True,
        "summary": summary,
        "preview": _df_preview(df),
    }
