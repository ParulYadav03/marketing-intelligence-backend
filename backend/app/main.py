import json
import logging
import os
from typing import Any, Literal, Optional

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

load_dotenv()

from app.routes import analyze, export, history, recommendations, upload

try:
    from brand_context import BRAND_CONTEXT, BRAND_NAME, get_market_context
except ImportError:  # pragma: no cover - supports alternate import layouts
    from app.brand_context import BRAND_CONTEXT, BRAND_NAME, get_market_context  # type: ignore

try:
    from google import genai
except ImportError:  # pragma: no cover - surfaced as a service error at runtime
    genai = None

logger = logging.getLogger(__name__)
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

app = FastAPI(title="Marketing Intelligence Backend")

allow_origins = [
    "http://localhost:5173",
    "http://localhost:5174",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:5174",
    "https://marketing-intelligence-frontend-mu.vercel.app",
    "https://marketing-intelligence-frontend.vercel.app",
]

frontend_url = os.getenv("FRONTEND_URL")
if frontend_url and frontend_url not in allow_origins:
    allow_origins.append(frontend_url)

# CORS middleware must be added before routes.
app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(upload.router, prefix="/api")
app.include_router(analyze.router, prefix="/api")
app.include_router(recommendations.router, prefix="/api")
app.include_router(export.router, prefix="/api")
app.include_router(history.router, prefix="/api")


class AskHistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question to interpret the analysis")
    market: str = Field(..., min_length=1, description="Target market (e.g., China, UK (London), Chile, US)")
    analysis: Optional[dict[str, Any]] = None
    context: Optional[dict[str, Any]] = None
    history: Optional[list[AskHistoryMessage]] = Field(default_factory=list)
    compare_data: Optional[dict[str, Any]] = None


def _ask_error(message: str, status_code: int = 503) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message})


def _build_ask_prompt(
    question: str,
    market: str,
    analysis: dict[str, Any],
    history: list[AskHistoryMessage] | None = None,
    compare_data: Optional[dict[str, Any]] = None,
) -> str:
    market_context = get_market_context(market)
    analysis_json = json.dumps(analysis, ensure_ascii=False, allow_nan=False, indent=2)
    history_json = json.dumps(
        [
            {"role": message.role, "content": message.content}
            for message in (history or [])[-6:]
        ],
        ensure_ascii=False,
        allow_nan=False,
        indent=2,
    )
    compare_data_json = (
        json.dumps(compare_data, ensure_ascii=False, allow_nan=False, indent=2)
        if compare_data
        else "Not provided."
    )
    return f"""You are a senior marketing strategist for {BRAND_NAME}.

BRAND CONTEXT:
{BRAND_CONTEXT}

MARKET CONTEXT:
{market_context}

PRE-CALCULATED ANALYSIS (already computed; do NOT recalculate, do NOT invent new KPIs, do NOT guess missing numbers):
{analysis_json}

CONVERSATION HISTORY (up to the last 6 messages; use it to resolve follow-up references):
{history_json}

Previous Market Analysis (optional; use only when the user asks for a cross-market comparison):
{compare_data_json}

USER QUESTION:
{question}

INSTRUCTIONS:
- Interpret the provided analysis only; do not recalculate KPIs or derive new metrics.
- Use conversation history to understand references in the current question, but verify claims against the supplied analysis.
- Treat the current analysis as belonging to the selected market. Use previous market analysis only for explicit cross-market comparisons.
- Base every claim on supplied analysis values and the selected market context.
- Give clear, actionable guidance aligned with Maison Allelique's ultra-luxury positioning.
- Never suggest discounting, promotions, coupons, mass marketing, or volume-driven tactics.
- If the data is insufficient for a conclusion, say so plainly and state what is missing.
- Respond with a concise, well-structured answer in plain text.
"""


def _call_gemini_for_answer(prompt: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured")
    if genai is None:
        raise RuntimeError("The Google Gen AI package is not installed")

    client = genai.Client(api_key=api_key)
    response = client.interactions.create(
        model=os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL,
        input=prompt,
    )
    answer = getattr(response, "output_text", None)
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("AI provider returned an empty response")
    return answer.strip()


@app.post("/api/ask")
async def ask(payload: AskRequest):
    try:
        analysis = payload.analysis or payload.context or {}
        prompt = _build_ask_prompt(
            question=payload.question.strip(),
            market=payload.market.strip(),
            analysis=analysis,
            history=payload.history,
            compare_data=payload.compare_data,
        )
        answer = await run_in_threadpool(_call_gemini_for_answer, prompt)
        return {"answer": answer}
    except Exception:
        logger.exception("AI ask request failed")
        return _ask_error("AI unavailable, please try again", status_code=503)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "ai_available": bool(os.getenv("GEMINI_API_KEY")) and genai is not None,
    }
