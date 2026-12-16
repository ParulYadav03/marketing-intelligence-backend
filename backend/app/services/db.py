import os
from datetime import datetime, timezone
from typing import Any

try:
    from supabase import create_client
except Exception:  # pragma: no cover - optional dependency/runtime
    create_client = None


def _get_supabase_client():
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_ANON_KEY")
    if not url or not key or create_client is None:
        return None
    try:
        return create_client(url, key)
    except Exception:
        return None


supabase = _get_supabase_client()


def is_supabase_configured() -> bool:
    return supabase is not None


def save_applied(data: dict[str, Any]) -> dict[str, Any]:
    """Upsert an applied recommendation using the shared Supabase schema."""
    if supabase is None:
        return {"ok": False, "saved_to": "memory", "data": data}

    recommendation = {
        key: data.get(key)
        for key in ("title", "channel", "action", "priority")
        if data.get(key) is not None
    }
    payload = {
        "recommendation_id": data.get("recommendation_id"),
        "user_id": data.get("user_id", "demo-user"),
        "status": "applied",
        "recommendation": recommendation,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }

    try:
        response = (
            supabase.table("recommendations_state")
            .upsert(payload, on_conflict="user_id,recommendation_id")
            .execute()
        )
        rows = getattr(response, "data", None) or []
        return {"ok": True, "saved_to": "supabase", "data": rows[0] if rows else payload}
    except Exception as exc:
        return {"ok": False, "saved_to": "memory", "error": str(exc), "data": payload}


def get_applied(user_id: str = "demo-user") -> list[dict[str, Any]]:
    """Fetch applied recommendations for a user from Supabase."""
    applied, _available = get_applied_with_status(user_id)
    return applied


def get_applied_with_status(user_id: str = "demo-user") -> tuple[list[dict[str, Any]], bool]:
    """Fetch applied recommendations and report whether Supabase responded."""
    if supabase is None:
        return [], False

    try:
        response = (
            supabase.table("recommendations_state")
            .select("*")
            .eq("user_id", user_id)
            .eq("status", "applied")
            .order("updated_at", desc=True)
            .execute()
        )
        rows = getattr(response, "data", None) or []
        applied = [
            {
                **(row.get("recommendation") if isinstance(row.get("recommendation"), dict) else {}),
                **row,
            }
            for row in rows
        ]
        return applied, True
    except Exception:
        return [], False


def delete_applied(rec_id: str, user_id: str = "demo-user") -> dict[str, Any]:
    """Delete an applied recommendation row."""
    if supabase is None:
        return {"ok": False, "saved_to": "memory"}

    try:
        (
            supabase.table("recommendations_state")
            .delete()
            .eq("recommendation_id", rec_id)
            .eq("user_id", user_id)
            .execute()
        )
        return {"ok": True}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def save_analysis(
    user_id: str,
    file_name: str,
    kpis: dict[str, Any],
    channel_breakdown: list[dict[str, Any]],
    insights: Any,
) -> dict[str, Any]:
    """Insert an analysis record using columns from the shared Supabase schema."""
    raw_response = {
        "kpis": kpis,
        "channel_breakdown": channel_breakdown,
        "insights": insights,
    }
    payload = {
        "user_id": user_id,
        "file_name": file_name,
        "summary": {
            "kpis": kpis,
            "channel_breakdown": channel_breakdown,
        },
        "insights": insights,
        "raw_response": raw_response,
    }
    if supabase is None:
        return {"ok": False, "saved_to": "memory", "data": payload}

    try:
        response = supabase.table("analyses").insert(payload).execute()
        rows = getattr(response, "data", None) or []
        return {"ok": True, "saved_to": "supabase", "data": rows[0] if rows else payload}
    except Exception as exc:
        return {"ok": False, "saved_to": "memory", "error": str(exc), "data": payload}


def get_latest_analysis(user_id: str = "demo-user") -> dict[str, Any] | None:
    """Fetch the most recent analysis for a user."""
    if supabase is None:
        return None

    try:
        response = (
            supabase.table("analyses")
            .select("*")
            .eq("user_id", user_id)
            .order("created_at", desc=True)
            .limit(1)
            .execute()
        )
        rows = getattr(response, "data", None) or []
        return rows[0] if rows else None
    except Exception:
        return None


def get_analysis_history(user_id: str) -> list[dict[str, Any]]:
    """Fetch analysis metadata for a user's history."""
    if supabase is None:
        return []

    try:
        response = (
            supabase.table("analyses")
            .select("id,file_name,created_at")
            .eq("user_id", user_id)
            .order("created_at", desc=True)
            .execute()
        )
        return getattr(response, "data", None) or []
    except Exception:
        return []


def get_all_analyses(user_id: str = "demo-user") -> list[dict[str, Any]]:
    """Fetch all analyses for a user (newest first)."""
    if supabase is None:
        return []

    try:
        response = (
            supabase.table("analyses")
            .select("*")
            .eq("user_id", user_id)
            .order("created_at", desc=True)
            .execute()
        )
        return getattr(response, "data", None) or []
    except Exception:
        return []


def get_recommendation_states(user_id: str = "demo-user") -> list[dict[str, Any]]:
    """Fetch recommendation status rows from the shared Supabase schema."""
    if supabase is None:
        return []

    try:
        return (
            supabase.table("recommendations_state")
            .select("*")
            .eq("user_id", user_id)
            .execute()
            .data
            or []
        )
    except Exception:
        return []


def save_analysis_history(
    market: str | None,
    file_name: str | None,
    kpis: dict[str, Any] | None,
    recommendations: list[dict[str, Any]] | dict[str, Any] | None,
) -> dict[str, Any]:
    """Insert a row into the analyses_history table."""
    payload: dict[str, Any] = {
        "market": market,
        "file_name": file_name,
        "kpis": kpis,
        "recommendations": recommendations,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if supabase is None:
        return {"ok": False, "saved_to": "memory", "data": payload}

    try:
        response = supabase.table("analyses_history").insert(payload).execute()
        rows = getattr(response, "data", None) or []
        return {"ok": True, "saved_to": "supabase", "data": rows[0] if rows else payload}
    except Exception as exc:
        return {"ok": False, "saved_to": "memory", "error": str(exc), "data": payload}


def get_analyses_history(limit: int = 50) -> tuple[list[dict[str, Any]], bool]:
    """Fetch analysis history rows (newest first) and whether Supabase responded."""
    if supabase is None:
        return [], False

    try:
        response = (
            supabase.table("analyses_history")
            .select("*")
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )
        rows = getattr(response, "data", None) or []
        return rows, True
    except Exception:
        return [], False