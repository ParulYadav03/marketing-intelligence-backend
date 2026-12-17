import logging
from typing import Literal

import httpx
import pandas as pd
from fastapi import APIRouter, File, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.services.csv_parser import parse_csv
from app.services.db import (
    delete_applied,
    get_applied_with_status,
    get_recommendation_decisions,
    is_supabase_configured,
    save_applied,
    save_recommendation_decision,
)
from app.services.insights import calculate_insights
from app.services.recommender import (
    InsufficientICPDataError,
    InvalidRecommendationResponseError,
    RecommendationUnavailableError,
    deduplicate_recommendations,
    generate_icp_profile,
    generate_recommendations,
    has_multiple_recommendation_channels,
    recommendation_opportunity_count,
)
from app.utils.sample_data import get_sample_data

try:
    from brand_context import get_brand_context
except ImportError:  # pragma: no cover - supports alternate import layouts
    from app.brand_context import get_brand_context  # type: ignore

router = APIRouter(tags=["recommendations"])
logger = logging.getLogger(__name__)


class RecommendationStatusRequest(BaseModel):
    recommendation_id: str = Field(..., min_length=1)
    analysis_id: str = Field(..., min_length=1)
    status: Literal["approved", "rejected", "later"]
    user_id: str = "demo-user"


class ICPRequest(BaseModel):
    market: str = Field(..., min_length=1)
    analysis: dict


def _error(message: str, status_code: int = 400) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message})


def _build_response(
    recommendations: list[dict],
    include_note: bool = False,
    max_recommendations: int = 8,
) -> dict:
    recommendations = deduplicate_recommendations(recommendations)[:max_recommendations]
    high_count = sum(1 for r in recommendations if r.get("priority") == "High")
    response = {
        "success": True,
        "count": len(recommendations),
        "recommendations": recommendations,
        "summary": {
            "high_count": high_count,
            "estimated_impact": "Directional; validate results after rollout.",
        },
    }
    if include_note:
        response["note"] = "No more distinct recommendations"
    return response


@router.post("/recommendations/status")
def save_recommendation_status(body: RecommendationStatusRequest):
    result = save_recommendation_decision(
        analysis_id=body.analysis_id,
        recommendation_id=body.recommendation_id,
        status=body.status,
        user_id=body.user_id,
    )
    if not result.get("ok"):
        logger.error("Could not save recommendation decision: %s", result.get("error"))
        return _error(
            "Could not save recommendation decision. Check the database configuration and schema.",
            status_code=503,
        )
    return {
        "success": True,
        "saved": True,
        "analysis_id": body.analysis_id,
        "recommendation_id": body.recommendation_id,
        "status": body.status,
    }


@router.get("/recommendations/status")
def load_recommendation_status(
    analysis_id: str = Query(..., min_length=1),
    user_id: str = "demo-user",
):
    try:
        statuses, configured = get_recommendation_decisions(
            analysis_id=analysis_id,
            user_id=user_id,
        )
    except httpx.TransportError:
        logger.exception("Database connection failed while loading recommendation decisions")
        return _error(
            "Could not load recommendation decisions because the database connection failed.",
            status_code=503,
        )
    except Exception:
        logger.exception("Failed to query recommendation decisions")
        return _error("Failed to load recommendation decisions.", status_code=500)

    if not configured:
        return _error(
            "Could not load recommendation decisions: Supabase is not configured (expected SUPABASE_URL and SUPABASE_ANON_KEY/SUPABASE_SECRET_KEY).",
            status_code=503,
        )
    return {
        "success": True,
        "analysis_id": analysis_id,
        "statuses": statuses,
    }


@router.post("/recommendations/icp")
async def generate_icp(body: ICPRequest):
    market = body.market.strip()
    if not market:
        return _error("A target market is required.")

    try:
        return await run_in_threadpool(
            generate_icp_profile,
            body.analysis,
            market,
            get_brand_context(market),
        )
    except InsufficientICPDataError:
        return {
            "success": True,
            "status": "insufficient_data",
            "message": "Insufficient data to define ICP for this market",
        }
    except RecommendationUnavailableError:
        logger.exception("AI ICP service is unavailable")
        return _error("AI is unavailable, please try again.", status_code=503)
    except InvalidRecommendationResponseError:
        logger.exception("AI returned an invalid ICP response")
        return _error("AI returned an unusable ICP. Please try again.", status_code=502)
    except ValueError as exc:
        return _error(str(exc))
    except Exception:
        logger.exception("Failed to generate ICP")
        return _error("Failed to generate ICP. Please try again.", status_code=500)


def _normalize_insights_payload(body: dict) -> dict:
    """
    Accept flexible shapes:
    - {"insights": {...}} where insights is full analyze response or {kpis, channel_breakdown} or {channel_breakdown}
    - {"insights": [...]} (channel_breakdown list)
    - {"channel_breakdown": [...]} / {"channels": [...]} / {"data": [...]} (treated as insights source)
    """
    if "insights" in body:
        insights = body.get("insights")
        if isinstance(insights, dict):
            return insights
        if isinstance(insights, list):
            return {"channel_breakdown": insights}
        raise ValueError("Invalid insights payload")

    # Allow passing channel_breakdown/channels directly at top-level
    if "channel_breakdown" in body or "channels" in body:
        return body

    return body


@router.post("/recommendations")
async def recommendations(request: Request, file: UploadFile | None = File(None)):
    try:
        insights = None
        market = (request.query_params.get("market") or "").strip() or None

        # If a file was uploaded
        if file is not None and file.filename:
            filename = (file.filename or "").lower()
            if not filename.endswith(".csv"):
                return _error("Only CSV files allowed")
            contents = await file.read()
            if not contents or not contents.strip():
                return _error("CSV file is empty")
            df, _summary = parse_csv(contents)
            insights = calculate_insights(df)
        else:
            content_type = (request.headers.get("content-type") or "").lower()
            if "application/json" in content_type:
                body = await request.json()
                if not isinstance(body, dict):
                    return _error("Invalid JSON body")

                market = (body.get("market") or market or "").strip() or None

                if "insights" in body or "channel_breakdown" in body or "channels" in body:
                    insights = _normalize_insights_payload(body)
                elif "data" in body:
                    data = body.get("data")
                    if not isinstance(data, list) or len(data) == 0:
                        return _error("No data available for analysis")
                    # If data looks like raw marketing rows, compute insights; if it's channel rows, use directly.
                    first = data[0] if data and isinstance(data[0], dict) else {}
                    raw_row_keys = {"date", "campaign", "spend", "revenue", "clicks", "conversions", "impressions"}
                    if isinstance(first, dict) and raw_row_keys.intersection(first.keys()):
                        df = pd.DataFrame(data)
                        insights = calculate_insights(df)
                    else:
                        insights = {"channel_breakdown": data}
                else:
                    return _error("JSON body must contain 'insights', 'data', or 'channel_breakdown'")
            else:
                return _error("Provide a CSV file or JSON body with 'data' or 'insights'")

        brand_context = get_brand_context(market)
        try:
            recs = await run_in_threadpool(generate_recommendations, insights, market, brand_context)
        except TypeError as exc:
            # Backward-compatible with 1-arg generate_recommendations mocks/callers.
            if "positional argument" in str(exc):
                recs = await run_in_threadpool(generate_recommendations, insights)
            else:
                raise
        return _build_response(
            recs,
            include_note=not has_multiple_recommendation_channels(insights),
            max_recommendations=recommendation_opportunity_count(insights),
        )

    except RecommendationUnavailableError:
        logger.exception("AI recommendation service is unavailable")
        return _error("AI is unavailable, please try again.", status_code=503)
    except InvalidRecommendationResponseError:
        logger.exception("AI returned an invalid recommendation response")
        return _error("AI returned an unusable response. Please try again.", status_code=502)
    except ValueError as exc:
        return _error(str(exc))
    except Exception:
        logger.exception("Failed to generate recommendations")
        return _error("Failed to generate recommendations. Please try again.", status_code=500)


@router.get("/recommendations/sample")
def recommendations_sample():
    try:
        df = get_sample_data()
        insights = calculate_insights(df)
        recs = generate_recommendations(insights)
        return _build_response(
            recs,
            include_note=not has_multiple_recommendation_channels(insights),
            max_recommendations=recommendation_opportunity_count(insights),
        )

    except RecommendationUnavailableError:
        logger.exception("AI recommendation service is unavailable")
        return _error("AI is unavailable, please try again.", status_code=503)
    except InvalidRecommendationResponseError:
        logger.exception("AI returned an invalid recommendation response")
        return _error("AI returned an unusable response. Please try again.", status_code=502)
    except ValueError as exc:
        return _error(str(exc))
    except Exception:
        logger.exception("Failed to generate sample recommendations")
        return _error("Failed to generate recommendations. Please try again.", status_code=500)

@router.post("/recommendations/apply")
async def apply_recommendation(request: Request):
    try:
        body = await request.json()
        if not isinstance(body, dict):
            return _error("Invalid JSON body")

        data = {
            "recommendation_id": body.get("recommendation_id"),
            "title": body.get("title"),
            "channel": body.get("channel"),
            "action": body.get("action"),
            "priority": body.get("priority"),
            "user_id": body.get("user_id", "demo-user"),
        }

        if not data["recommendation_id"]:
            return _error("recommendation_id is required")

        result = save_applied(data)
        if result.get("ok"):
            return {"success": True, "saved": True, "configured": True}

        return {
            "success": False,
            "saved": False,
            "configured": is_supabase_configured(),
            **({"error": result["error"]} if result.get("error") else {}),
        }
    except Exception as exc:
        return _error(f"Failed to apply recommendation: {str(exc)}")


@router.get("/recommendations/applied")
def list_applied_recommendations(user_id: str = "demo-user"):
    try:
        applied, configured = get_applied_with_status(user_id=user_id)
        return {
            "success": True,
            "configured": configured,
            "applied": applied,
        }
    except Exception as exc:
        return _error(f"Failed to fetch applied recommendations: {str(exc)}")


@router.delete("/recommendations/applied/{recommendation_id}")
def remove_applied_recommendation(recommendation_id: str, user_id: str = "demo-user"):
    try:
        result = delete_applied(recommendation_id, user_id=user_id)
        if result.get("ok"):
            return {"success": True, "deleted": True}
        # If DB not configured, still respond gracefully
        if result.get("saved_to") == "memory":
            return {
                "success": True,
                "deleted": False,
                "configured": is_supabase_configured(),
                "saved_to": "memory",
            }
        return _error(result.get("error", "Failed to delete recommendation"))
    except Exception as exc:
        return _error(f"Failed to delete recommendation: {str(exc)}")
