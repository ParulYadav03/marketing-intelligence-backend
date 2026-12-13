import os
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
    """Insert an applied recommendation into Supabase. Returns a status dict."""
    if supabase is None:
        return {"ok": False, "saved_to": "memory", "data": data}

    payload = {
        "recommendation_id": data.get("recommendation_id"),
        "title": data.get("title"),
        "channel": data.get("channel"),
        "action": data.get("action"),
        "priority": data.get("priority"),
        "user_id": data.get("user_id", "demo-user"),
    }

    try:
        response = supabase.table("applied_recommendations").insert(payload).execute()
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
            supabase.table("applied_recommendations")
            .select("*")
            .eq("user_id", user_id)
            .order("created_at", desc=True)
            .execute()
        )
        return getattr(response, "data", None) or [], True
    except Exception:
        return [], False


def delete_applied(rec_id: str, user_id: str = "demo-user") -> dict[str, Any]:
    """Delete an applied recommendation row."""
    if supabase is None:
        return {"ok": False, "saved_to": "memory"}

    try:
        (
            supabase.table("applied_recommendations")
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
    """Insert an analysis record into Supabase."""
    payload = {
        "user_id": user_id,
        "file_name": file_name,
        "kpis": kpis,
        "channel_breakdown": channel_breakdown,
        "insights": insights,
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
    """
    Fetch recommendation status rows. Supports both schema variants:
    - recommendations_state (frontend schema)
    - applied_recommendations (backend schema)
    """
    if supabase is None:
        return []

    # Preferred table
    try:
        response = (
            supabase.table("recommendations_state")
            .select("*")
            .eq("user_id", user_id)
            .execute()
        )
        rows = getattr(response, "data", None) or []
        if rows:
            return rows
    except Exception:
        pass

    # Fallback table
    try:
        response = (
            supabase.table("applied_recommendations")
            .select("*")
            .eq("user_id", user_id)
            .execute()
        )
        rows = getattr(response, "data", None) or []
        # Normalize to a common shape
        normalized = []
        for row in rows:
            normalized.append(
                {
                    **row,
                    "recommendation_id": row.get("recommendation_id") or row.get("id"),
                    "status": row.get("status") or "applied",
                }
            )
        return normalized
    except Exception:
        return []