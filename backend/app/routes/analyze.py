import pandas as pd
from fastapi import APIRouter, File, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from app.services.csv_parser import parse_csv
from app.services.db import get_analysis_history, get_latest_analysis, is_supabase_configured, save_analysis
from app.services.insights import calculate_insights
from app.utils.sample_data import get_sample_data

router = APIRouter(tags=["analyze"])


class AnalysisSaveRequest(BaseModel):
    user_id: str = "demo-user"
    file_name: str
    kpis: dict
    channel_breakdown: list[dict]
    insights: object
    raw_response: dict | None = None


def _error(message: str, status_code: int = 400) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message})


@router.post("/analyze")
async def analyze_data(request: Request, file: UploadFile | None = File(None)):
    try:
        df = None
        market = (request.query_params.get("market") or "").strip() or None

        # If a file was actually uploaded (multipart)
        if file is not None and file.filename:
            filename = (file.filename or "").lower()
            if not filename.endswith(".csv"):
                return _error("Only CSV files allowed")

            contents = await file.read()
            if not contents or not contents.strip():
                return _error("CSV file is empty")
            df, _summary = parse_csv(contents)
            form = await request.form()
            market = str(form.get("market") or market or "").strip() or None
        else:
            # Try JSON body: { "data": [...] }
            content_type = (request.headers.get("content-type") or "").lower()
            if "application/json" in content_type:
                body = await request.json()
                if not isinstance(body, dict) or "data" not in body:
                    return _error("JSON body must contain a 'data' field")
                market = str(body.get("market") or market or "").strip() or None
                data = body.get("data")
                if not isinstance(data, list) or len(data) == 0:
                    return _error("No data available for analysis")
                df = pd.DataFrame(data)
            else:
                return _error("Provide a CSV file or JSON body with 'data'")

        result = await run_in_threadpool(calculate_insights, df, market=market)
        return {"success": True, **result}

    except ValueError as exc:
        return _error(str(exc))
    except Exception as exc:
        return _error(f"Failed to analyze data: {str(exc)}")


@router.post("/analysis/save")
def save_analysis_data(body: AnalysisSaveRequest):
    result = save_analysis(
        user_id=body.user_id,
        file_name=body.file_name,
        kpis=body.kpis,
        channel_breakdown=body.channel_breakdown,
        insights=body.insights,
        raw_response=body.raw_response,
    )
    if not result.get("ok"):
        return _error("Failed to save analysis. Please retry.", status_code=500)
    return {
        "success": result.get("ok", False),
        "saved": result.get("ok", False),
        "configured": is_supabase_configured(),
        **({"error": result["error"]} if result.get("error") else {}),
    }


@router.get("/analysis/latest")
def latest_analysis(user_id: str = "demo-user"):
    analysis = get_latest_analysis(user_id=user_id)
    return {
        "success": True,
        "configured": is_supabase_configured(),
        "analysis": analysis,
    }


@router.get("/analysis/history")
def analysis_history(user_id: str = "demo-user"):
    try:
        history = get_analysis_history(user_id=user_id)
        return {
            "success": True,
            "configured": is_supabase_configured(),
            "history": history,
            "analyses": history,
        }
    except Exception:
        return _error("Could not load Analysis History. Please retry.", status_code=500)


@router.get("/analyze/sample")
def analyze_sample(market: str | None = None):
    try:
        df = get_sample_data()
        result = calculate_insights(df, market=market)
        return {"success": True, **result}
    except ValueError as exc:
        return _error(str(exc))
    except Exception as exc:
        return _error(f"Failed to analyze data: {str(exc)}")
