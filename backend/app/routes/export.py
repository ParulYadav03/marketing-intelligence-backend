import csv
import io
from datetime import datetime, timezone

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse, Response

from app.services.db import get_all_analyses, get_recommendation_states

router = APIRouter(tags=["export"])


def _error(message: str, status_code: int = 400) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message})


def _normalize_status(value: str | None) -> str:
    v = (value or "").strip().lower()
    if v == "applied":
        return "Applied"
    if v == "dismissed":
        return "Dismissed"
    if v == "pending":
        return "Pending"
    return "Pending"


def _format_export_date(value: object) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        date = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return text
    return date.strftime("%m/%d/%y")


def _extract_recommendations_from_analysis(analysis: dict) -> list[dict]:
    # Frontend schema: raw_response.recommendations / recommendations
    raw = analysis.get("raw_response") if isinstance(analysis.get("raw_response"), dict) else {}
    candidates = [
        analysis.get("recommendations"),
        raw.get("recommendations"),
        (raw.get("data") or {}).get("recommendations") if isinstance(raw.get("data"), dict) else None,
    ]
    for candidate in candidates:
        if isinstance(candidate, list) and candidate:
            return [r for r in candidate if isinstance(r, dict)]

    # Backend schema may not store recommendations; return empty
    return []


def _build_rows(user_id: str, status_filter: str) -> list[dict]:
    analyses = get_all_analyses(user_id=user_id)
    states = get_recommendation_states(user_id=user_id)

    state_by_id: dict[str, dict] = {}
    for row in states:
        rec_id = str(row.get("recommendation_id") or row.get("id") or "").strip()
        if rec_id:
            state_by_id[rec_id] = row

    rows: list[dict] = []
    seen: set[str] = set()

    # Primary source: recommendations stored in analyses
    for analysis in analyses:
        recs = _extract_recommendations_from_analysis(analysis)
        for rec in recs:
            rec_id = str(rec.get("id") or rec.get("recommendation_id") or rec.get("title") or "").strip()
            if not rec_id or rec_id in seen:
                continue
            seen.add(rec_id)

            state = state_by_id.get(rec_id, {})
            status = _normalize_status(state.get("status"))
            if status_filter != "all" and status.lower() != status_filter:
                continue

            applied_date = _format_export_date(
                state.get("updated_at") or state.get("created_at") or ""
            )
            rows.append(
                {
                    "Title": rec.get("title", ""),
                    "Channel": rec.get("channel", ""),
                    "Priority": rec.get("priority", ""),
                    "Impact": rec.get("impact", ""),
                    "Effort": rec.get("effort", ""),
                    "Why (evidence from data)": rec.get("reason", rec.get("why", "")),
                    "Status": status,
                    "Applied_Date": applied_date,
                }
            )

    # Fallback: if no recommendations found in analyses, export from state rows
    if not rows:
        for rec_id, state in state_by_id.items():
            status = _normalize_status(state.get("status"))
            if status_filter != "all" and status.lower() != status_filter:
                continue
            rec = state.get("recommendation") if isinstance(state.get("recommendation"), dict) else {}
            rows.append(
                {
                    "Title": rec.get("title") or state.get("title") or rec_id,
                    "Channel": rec.get("channel") or state.get("channel") or "",
                    "Priority": rec.get("priority") or state.get("priority") or "",
                    "Impact": rec.get("impact") or "",
                    "Effort": rec.get("effort") or "",
                    "Why (evidence from data)": rec.get("reason") or rec.get("why") or "",
                    "Status": status,
                    "Applied_Date": _format_export_date(
                        state.get("updated_at") or state.get("created_at") or ""
                    ),
                }
            )

    return rows


@router.get("/export")
def export_recommendations(
    format: str = Query("csv"),
    status: str = Query("all"),
    user_id: str = Query("demo-user"),
):
    fmt = (format or "csv").lower().strip()
    status_filter = (status or "all").lower().strip()

    if fmt != "csv":
        return _error("Only CSV export is supported")
    if status_filter not in {"all", "applied", "pending", "dismissed"}:
        return _error("Invalid status filter")

    rows = _build_rows(user_id=user_id, status_filter=status_filter)
    if not rows:
        return _error("No recommendations to export", status_code=404)

    fieldnames = [
        "Title",
        "Channel",
        "Priority",
        "Impact",
        "Effort",
        "Why (evidence from data)",
        "Status",
        "Applied_Date",
    ]

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)

    csv_text = output.getvalue()
    filename = f"marketing-recommendations-{datetime.now(timezone.utc).strftime('%Y-%m-%d')}.csv"
    headers = {
        "Content-Disposition": f'attachment; filename="{filename}"'
    }
    return Response(content=csv_text, media_type="text/csv; charset=utf-8", headers=headers)
