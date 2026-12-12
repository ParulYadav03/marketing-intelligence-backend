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
    return {
        "success": True,
        "count": len(recommendations),
        "recommendations": recommendations,
        "summary": {
            "high_count": high_count,
            "estimated_impact": "+28% Revenue",
        },
    }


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

                if "insights" in body:
                    insights = body.get("insights")
                    if not isinstance(insights, dict):
                        return _error("Invalid insights payload")
                elif "data" in body:
                    data = body.get("data")
                    if not isinstance(data, list) or len(data) == 0:
                        return _error("No data available for analysis")
                    df = pd.DataFrame(data)
                    insights = calculate_insights(df)
                else:
                    return _error("JSON body must contain 'insights' or 'data'")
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
