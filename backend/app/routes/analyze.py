import pandas as pd
from fastapi import APIRouter, File, Request, UploadFile
from fastapi.responses import JSONResponse

from app.services.csv_parser import parse_csv
from app.services.insights import calculate_insights
from app.utils.sample_data import get_sample_data

router = APIRouter(tags=["analyze"])


def _error(message: str, status_code: int = 400) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message})


@router.post("/analyze")
async def analyze_data(request: Request, file: UploadFile | None = File(None)):
    try:
        df = None

        # If a file was actually uploaded (multipart)
        if file is not None and file.filename:
            filename = (file.filename or "").lower()
            if not filename.endswith(".csv"):
                return _error("Only CSV files allowed")

            contents = await file.read()
            if not contents or not contents.strip():
                return _error("CSV file is empty")
            df, _summary = parse_csv(contents)
        else:
            # Try JSON body: { "data": [...] }
            content_type = (request.headers.get("content-type") or "").lower()
            if "application/json" in content_type:
                body = await request.json()
                if not isinstance(body, dict) or "data" not in body:
                    return _error("JSON body must contain a 'data' field")
                data = body.get("data")
                if not isinstance(data, list) or len(data) == 0:
                    return _error("No data available for analysis")
                df = pd.DataFrame(data)
            else:
                return _error("Provide a CSV file or JSON body with 'data'")

        result = calculate_insights(df)
        return {"success": True, **result}

    except ValueError as exc:
        return _error(str(exc))
    except Exception as exc:
        return _error(f"Failed to analyze data: {str(exc)}")


@router.get("/analyze/sample")
def analyze_sample():
    try:
        df = get_sample_data()
        result = calculate_insights(df)
        return {"success": True, **result}
    except ValueError as exc:
        return _error(str(exc))
    except Exception as exc:
        return _error(f"Failed to analyze data: {str(exc)}")
