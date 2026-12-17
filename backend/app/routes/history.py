from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.services.db import (
    delete_analysis_record,
    get_analysis_history,
    is_supabase_configured,
    save_analysis_history,
)

router = APIRouter(tags=["history"])


class HistorySaveRequest(BaseModel):
    market: str | None = Field(default=None, description="Market for the analysis (e.g., China, UK (London), Chile, US)")
    file_name: str | None = Field(default=None, description="Source file name")
    kpis: dict[str, Any] | None = Field(default=None, description="Calculated KPI values")
    recommendations: list[dict[str, Any]] | dict[str, Any] | None = Field(
        default=None,
        description="Recommendations associated with the analysis",
    )


def _error(message: str, status_code: int = 400) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message})


@router.post("/history/save")
def save_history(body: HistorySaveRequest):
    try:
        result = save_analysis_history(
            market=body.market,
            file_name=body.file_name,
            kpis=body.kpis,
            recommendations=body.recommendations,
        )
        if not result.get("ok"):
            return _error(
                "Failed to save analysis history. Please retry.",
                status_code=500,
            )
        return {
            "success": result.get("ok", False),
            "saved": result.get("ok", False),
            "configured": is_supabase_configured(),
            "item": result.get("data"),
            **({"error": result["error"]} if result.get("error") else {}),
        }
    except Exception as exc:
        return _error("Failed to save analysis history. Please retry.", status_code=500)


@router.get("/history")
def list_history(user_id: str = "demo-user", limit: int = 50):
    try:
        safe_limit = max(1, min(limit, 200))
        analyses = get_analysis_history(user_id=user_id)[:safe_limit]
        configured = is_supabase_configured()
        return {
            "success": True,
            "configured": configured,
            "history": analyses,
            "analyses": analyses,
            "items": analyses,
        }
    except Exception as exc:
        return _error("Could not load Analysis History. Please retry.", status_code=500)


@router.delete("/analyses/{analysis_id}")
def delete_saved_analysis(analysis_id: str, user_id: str = "demo-user"):
    result = delete_analysis_record(analysis_id=analysis_id, user_id=user_id)
    if result.get("not_found"):
        return _error("Analysis not found.", status_code=404)
    if not result.get("ok"):
        return _error(
            f"Failed to delete analysis from Supabase: {result.get('error', 'unknown database error')}",
            status_code=500,
        )
    return {"success": True}
