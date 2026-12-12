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
    if supabase is None:
        return []

    try:
        response = (
            supabase.table("applied_recommendations")
            .select("*")
            .eq("user_id", user_id)
            .order("created_at", desc=True)
            .execute()
        )
        return getattr(response, "data", None) or []
    except Exception:
        return []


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