import pandas as pd
from fastapi import APIRouter, File, Request, UploadFile
from fastapi.responses import JSONResponse

from app.services.csv_parser import parse_csv
from app.services.insights import calculate_insights
from app.services.recommender import generate_recommendations
from app.utils.sample_data import get_sample_data

router = APIRouter(tags=["recommendations"])


def _error(message: str, status_code: int = 400) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message})


def _build_response(recommendations: list[dict]) -> dict:
    high_count = sum(1 for r in recommendations if r.get("priority") == "High")
    estimated_impact = f"+{high_count * 15}% Revenue" if high_count > 0 else "+10% Revenue"
    return {
        "success": True,
        "count": len(recommendations),
        "recommendations": recommendations,
        "summary": {
            "high_count": high_count,
            "estimated_impact": estimated_impact,
        },
    }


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

        recs = generate_recommendations(insights)
        return _build_response(recs)

    except ValueError as exc:
        return _error(str(exc))
    except Exception as exc:
        return _error(f"Failed to generate recommendations: {str(exc)}")


@router.get("/recommendations/sample")
def recommendations_sample():
    try:
        df = get_sample_data()
        insights = calculate_insights(df)
        recs = generate_recommendations(insights)
        return _build_response(recs)
    except ValueError as exc:
        return _error(str(exc))
    except Exception as exc:
        return _error(f"Failed to generate recommendations: {str(exc)}")
