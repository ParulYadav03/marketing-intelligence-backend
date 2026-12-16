import logging
import os
from datetime import datetime, timezone
from typing import Any

try:
    from supabase import create_client
except Exception:  # pragma: no cover - optional dependency/runtime
    create_client = None

logger = logging.getLogger(__name__)

_supabase_client = None
_supabase_initialized = False


def _get_supabase_client():
    """
    Return the shared Supabase client.

    Uses existing env vars only:
    - SUPABASE_URL
    - SUPABASE_ANON_KEY (preferred) / SUPABASE_KEY (fallback alias)
    """
    global _supabase_client, _supabase_initialized
    if _supabase_initialized:
        return _supabase_client

    url = (os.getenv("SUPABASE_URL") or "").strip()
    key = (os.getenv("SUPABASE_ANON_KEY") or os.getenv("SUPABASE_KEY") or "").strip()
    key_source = "SUPABASE_ANON_KEY" if (os.getenv("SUPABASE_ANON_KEY") or "").strip() else (
        "SUPABASE_KEY" if (os.getenv("SUPABASE_KEY") or "").strip() else "none"
    )
    url_prefix = (url[:20] + "...") if url else ""
    msg = (
        "Supabase config: "
        f"SUPABASE_URL present={bool(url)} len={len(url)} prefix={url_prefix}; "
        f"SUPABASE_ANON_KEY/SUPABASE_KEY present={bool(key)} len={len(key)} source={key_source}; "
        f"supabase_package={create_client is not None}"
    )
    logger.info(msg)
    print(msg, flush=True)

    if not url or not key or create_client is None:
        if create_client is None:
            err = "Supabase client unavailable: supabase package not installed/importable"
            logger.error(err)
            print(err, flush=True)
        elif not url or not key:
            err = "Supabase client not configured: missing SUPABASE_URL and/or SUPABASE_ANON_KEY"
            logger.warning(err)
            print(err, flush=True)
        _supabase_initialized = True
        _supabase_client = None
        return None

    try:
        _supabase_client = create_client(url, key)
        ok = "Supabase client initialized successfully (shared client)"
        logger.info(ok)
        print(ok, flush=True)
    except Exception as exc:
        logger.exception("Supabase create_client() failed")
        print(f"Supabase create_client() failed: {type(exc).__name__}: {exc}", flush=True)
        _supabase_client = None
    _supabase_initialized = True
    return _supabase_client


# Shared client used by all DB routes/functions.
supabase = _get_supabase_client()


def _supabase():
    """Lazy accessor so routes share the same client and env vars."""
    global supabase
    if supabase is None:
        supabase = _get_supabase_client()
    return supabase


def is_supabase_configured() -> bool:
    return _supabase() is not None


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
    raw_response: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Insert an analysis record using columns from the shared Supabase schema."""
    full_analysis = {
        "kpis": kpis,
        "channel_breakdown": channel_breakdown,
        "insights": insights,
    }
    if isinstance(raw_response, dict):
        full_analysis.update(raw_response)
    full_analysis.setdefault("file_name", file_name)
    payload = {
        "user_id": user_id,
        "file_name": file_name,
        "summary": {
            "kpis": kpis,
            "channel_breakdown": channel_breakdown,
        },
        "insights": insights,
        "raw_response": full_analysis,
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
    """Fetch complete saved analyses for a user's history."""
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
        rows = getattr(response, "data", None) or []
        history = []
        for row in rows:
            record = dict(row)
            raw_response = record.get("raw_response")
            analysis = dict(raw_response) if isinstance(raw_response, dict) else {}
            summary = record.get("summary")
            if isinstance(summary, dict):
                analysis = {**summary, **analysis}
            insights = record.get("insights")
            if isinstance(insights, dict):
                analysis = {**insights, **analysis}
            elif insights is not None:
                analysis.setdefault("insights", insights)
            if record.get("file_name"):
                analysis.setdefault("file_name", record["file_name"])
            if record.get("market"):
                analysis.setdefault("market", record["market"])
            record["raw_response"] = analysis
            history.append(record)
        return history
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


def save_recommendation_decision(
    analysis_id: str,
    recommendation_id: str,
    status: str,
    user_id: str = "demo-user",
) -> dict[str, Any]:
    """Upsert one review decision scoped to its analysis."""
    if status not in {"approved", "rejected", "later"}:
        return {"ok": False, "error": "Invalid recommendation status"}
    client = _supabase()
    if client is None:
        return {
            "ok": False,
            "configured": False,
            "error": "Supabase is not configured (expected SUPABASE_URL and SUPABASE_ANON_KEY)",
        }

    payload = {
        "user_id": user_id,
        "analysis_id": analysis_id,
        "recommendation_id": recommendation_id,
        "status": status,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        response = (
            client.table("recommendation_decisions")
            .upsert(
                payload,
                on_conflict="user_id,analysis_id,recommendation_id",
            )
            .execute()
        )
        rows = getattr(response, "data", None) or []
        return {"ok": True, "configured": True, "data": rows[0] if rows else payload}
    except Exception as exc:
        return {"ok": False, "configured": True, "error": str(exc)}


def get_recommendation_decisions(
    analysis_id: str,
    user_id: str = "demo-user",
) -> tuple[dict[str, str], bool]:
    """Load saved decisions indexed by recommendation ID."""
    client = _supabase()
    if client is None:
        return {}, False

    response = (
        client.table("recommendation_decisions")
        .select("recommendation_id,status")
        .eq("user_id", user_id)
        .eq("analysis_id", analysis_id)
        .execute()
    )
    rows = getattr(response, "data", None) or []
    return {
        str(row["recommendation_id"]): str(row["status"])
        for row in rows
        if row.get("recommendation_id") and row.get("status")
    }, True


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