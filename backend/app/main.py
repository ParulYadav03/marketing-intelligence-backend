import asyncio
import json
import logging
import os
import re
import time
import uuid
from functools import partial
from typing import Any, Literal, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, Request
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
ASK_PROVIDER_TIMEOUT_MS = 10_000
ASK_TOTAL_TIMEOUT_SECONDS = 24
ASK_MODEL_FAILOVER_DELAY_SECONDS = 1
ASK_FALLBACK_RETRY_DELAY_SECONDS = 2
ASK_FALLBACK_RETRY_LIMIT = 1
ASK_FREE_FALLBACK_MODEL = "gemini-3.1-flash-lite"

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


def _ask_error(reason: str, request_id: str) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={
            "error": "AI service temporarily unavailable",
            "retryable": True,
            "reason": reason,
        },
        headers={"X-Request-ID": request_id},
    )


def _provider_status_code(error: Exception) -> int | None:
    status_code = getattr(error, "code", None) or getattr(error, "status_code", None)
    try:
        return int(status_code)
    except (TypeError, ValueError):
        return None


def _ask_failure_reason(error: Exception) -> str:
    status_code = _provider_status_code(error)

    error_name = type(error).__name__.casefold()
    error_message = str(error).casefold()
    if (
        isinstance(error, TimeoutError)
        or "timeout" in error_name
        or "timed out" in error_message
        or status_code in {408, 504}
    ):
        return "llm_timeout"
    if status_code == 429 or "quota" in error_message or "resource_exhausted" in error_message:
        return "llm_quota"
    if status_code == 503:
        return "llm_provider_503"
    return "llm_provider_error"


def _should_fail_over_model(error: Exception) -> bool:
    return isinstance(error, TimeoutError) or _provider_status_code(error) == 503


def _ask_model_chain() -> list[str]:
    primary_model = os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
    if primary_model == ASK_FREE_FALLBACK_MODEL:
        return [primary_model]
    return [primary_model, ASK_FREE_FALLBACK_MODEL]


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
- Use ONLY numbers from the PROVIDED analysis JSON. Do NOT recalculate, estimate, or round differently.
- Keep scopes separate: channel numbers belong only to that named channel; campaign numbers belong only to that named campaign; totals belong only to totals.
- Treat comparison deltas as their own scope and use only precomputed comparison delta values.
- Label every numeric claim with its scope, such as "Total Revenue: X" or "Google Ads channel revenue: Y". Never state an unscoped number.
- When you say "Campaign X spent $Y", $Y MUST equal campaign_breakdown for X, field spend.
- When you say "Total spend is $Y", $Y MUST equal kpis.total_spend.
- If a number is not present for that exact entity and field, say "Not available in provided data"; do not guess or reuse a similar channel/campaign/total value.
- Identify the source path for every numeric claim, for example "(source: campaign_breakdown[1].spend)".
- Use conversation history to understand references in the current question, but verify claims against the supplied analysis.
- Treat the current analysis as belonging to the selected market. Use previous market analysis only for explicit cross-market comparisons.
- Base every claim on supplied analysis values and the selected market context.
- Give clear, actionable guidance aligned with Maison Allelique's ultra-luxury positioning.
- Never suggest discounting, promotions, coupons, mass marketing, or volume-driven tactics.
- If the data is insufficient for a conclusion, say so plainly and state what is missing.
- Respond with a concise, well-structured answer in plain text.
"""


_ASK_FIELD_ALIASES = {
    "spend": {"spend", "totalspend", "investment", "cost"},
    "revenue": {"revenue", "totalrevenue", "sales"},
    "roi": {"roi", "returnoninvestment"},
    "roas": {"roas", "returnonadspend"},
    "conversions": {"conversion", "conversions", "totalconversions", "orders"},
    "conversion_rate": {"conversionrate"},
    "clicks": {"click", "clicks", "totalclicks"},
    "impressions": {"impression", "impressions", "totalimpressions"},
    "ctr": {"ctr", "clickthroughrate"},
    "cpc": {"cpc", "costperclick"},
    "cost_per_conversion": {
        "costperconversion",
        "costperacquisition",
        "cpa",
    },
}
_ASK_FIELD_PATTERNS = (
    (re.compile(r"\bcost\s+per\s+(?:conversion|acquisition)\b|\bcpa\b", re.I), "cost_per_conversion"),
    (re.compile(r"\bcost\s+per\s+click\b|\bcpc\b", re.I), "cpc"),
    (re.compile(r"\bconversion\s+rate\b", re.I), "conversion_rate"),
    (re.compile(r"\bclick[\s-]*through\s+rate\b|\bctr\b", re.I), "ctr"),
    (re.compile(r"\breturn\s+on\s+investment\b|\broi\b", re.I), "roi"),
    (re.compile(r"\breturn\s+on\s+ad\s+spend\b|\broas\b", re.I), "roas"),
    (re.compile(r"\b(?:spend|spent|spending|investment|costs?)\b", re.I), "spend"),
    (re.compile(r"\b(?:revenue|sales|returned)\b", re.I), "revenue"),
    (re.compile(r"\b(?:conversions?|orders?)\b", re.I), "conversions"),
    (re.compile(r"\bclicks?\b", re.I), "clicks"),
    (re.compile(r"\bimpressions?\b", re.I), "impressions"),
)
_ASK_NUMBER_PATTERN = re.compile(
    r"(?<![\w/])(?P<number>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)%?"
)
_ASK_TOTAL_SCOPE_PATTERN = re.compile(
    r"\b(?:total|overall|combined|across\s+all)\b",
    re.I,
)
_ASK_DELTA_SCOPE_PATTERN = re.compile(r"\b(?:delta|difference|change)\b", re.I)
_ASK_SOURCE_PATH_PATTERN = re.compile(
    r"\b(?:campaign_breakdown|channel_breakdown|daily_trend|kpis)"
    r"\s*\[\s*\d+\s*\](?:\.[A-Za-z_]\w*)?",
    re.I,
)


def _normalized_ask_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def _numeric_ask_fields(value: Any) -> dict[str, float]:
    if not isinstance(value, dict):
        return {}
    aliases = {
        alias: field
        for field, names in _ASK_FIELD_ALIASES.items()
        for alias in names
    }
    fields = {}
    for key, raw_value in value.items():
        field = aliases.get(_normalized_ask_key(key))
        if not field or isinstance(raw_value, bool):
            continue
        try:
            number = float(str(raw_value).replace(",", "").replace("$", "").strip())
        except (TypeError, ValueError):
            continue
        if number == number and abs(number) != float("inf"):
            fields.setdefault(field, number)
    return fields


def _walk_ask_objects(value: Any):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk_ask_objects(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_ask_objects(child)


def _ask_evidence(analysis: dict[str, Any], compare_data: dict[str, Any] | None = None):
    sources = [("analysis", analysis)]
    if isinstance(compare_data, dict):
        compared_analysis = compare_data.get("analysis")
        if not isinstance(compared_analysis, dict):
            compared_analysis = compare_data
        sources.append((str(compare_data.get("market") or "comparison"), compared_analysis))

    totals: list[tuple[str, dict[str, float]]] = []
    entities: list[tuple[str, str, dict[str, float]]] = []
    deltas: list[dict[str, float]] = []
    campaign_keys = {
        "campaignbreakdown", "campaigns", "topcampaigns", "campaigndata",
    }
    channel_keys = {
        "channelbreakdown", "channels", "channeldata",
    }

    for source_name, source in sources:
        objects = list(_walk_ask_objects(source))
        market = source.get("market") if isinstance(source, dict) else None
        if source_name != "analysis" and not market:
            market = source_name
        delta_totals = (
            source.get("delta_totals", [])
            if isinstance(source, dict)
            else []
        )
        delta_total_ids = {
            id(item) for item in delta_totals if isinstance(item, dict)
        } if isinstance(delta_totals, list) else set()

        source_totals: list[tuple[str, dict[str, float]]] = []
        for item in objects:
            if id(item) in delta_total_ids:
                delta_fields = _numeric_ask_fields(item.get("kpis"))
                if delta_fields:
                    deltas.append(delta_fields)
                continue

            kpis = item.get("kpis")
            fields = _numeric_ask_fields(kpis)
            if fields:
                item_market = (
                    item.get("market")
                    if isinstance(item.get("market"), str) and item.get("market").strip()
                    else market
                )
                source_totals.append((str(item_market or source_name), fields))
                if isinstance(item_market, str) and item_market.strip():
                    entities.append(("market", item_market, fields))
            if item is source:
                fields = _numeric_ask_fields(item)
                if fields:
                    source_totals.append((str(market or source_name), fields))

            for key, rows in item.items():
                normalized_key = _normalized_ask_key(key)
                if normalized_key not in campaign_keys | channel_keys or not isinstance(rows, list):
                    continue
                entity_type = "campaign" if normalized_key in campaign_keys else "channel"
                for row in rows:
                    if not isinstance(row, dict):
                        continue
                    name_keys = (
                        ("campaign", "campaign_name", "campaignName", "name")
                        if entity_type == "campaign"
                        else ("channel", "name")
                    )
                    name = next(
                        (
                            str(row[name_key]).strip()
                            for name_key in name_keys
                            if row.get(name_key) is not None and str(row[name_key]).strip()
                        ),
                        "",
                    )
                    fields = _numeric_ask_fields(row)
                    if name and fields:
                        entities.append((entity_type, name, fields))

        totals.extend(source_totals)
        comparison = source.get("comparison") if isinstance(source, dict) else None
        comparison_deltas = (
            comparison.get("deltas", [])
            if isinstance(comparison, dict)
            else []
        )
        if isinstance(comparison_deltas, list):
            for delta in comparison_deltas:
                if not isinstance(delta, dict):
                    continue
                metric = delta.get("metric")
                value = delta.get("deltaValue")
                if metric is not None and value is not None:
                    fields = _numeric_ask_fields({str(metric): value})
                    if fields:
                        deltas.append(fields)
        if isinstance(market, str) and market.strip():
            for total_scope, fields in source_totals:
                if total_scope == str(market) and fields:
                    entities.append(("market", str(market), fields))

    return totals, entities, deltas


def _ask_metric_near_number(text: str, start: int, end: int) -> str | None:
    left = max(0, start - 60)
    right = min(len(text), end + 60)
    context = text[left:right]
    matches = []
    for pattern, field in _ASK_FIELD_PATTERNS:
        for match in pattern.finditer(context):
            absolute_start = left + match.start()
            absolute_end = left + match.end()
            distance = max(start - absolute_end, absolute_start - end, 0)
            matches.append((distance, field))
    return min(matches)[1] if matches else None


def _number_matches_ask_value(number: float, expected: float) -> bool:
    return number == expected or (
        expected != 0 and abs(number - expected) <= abs(expected) * 0.005
    )


def _ask_scope_distance(
    text: str,
    start: int,
    pattern: re.Pattern[str],
) -> int | None:
    matches = [
        match for match in pattern.finditer(text)
        if match.end() <= start
    ]
    if not matches:
        return None
    return min(start - match.end() for match in matches)


def _find_unverified_ask_numbers(
    answer: str,
    analysis: dict[str, Any],
    compare_data: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Validate each numeric claim against the named entity and metric in the analysis."""
    totals, entities, deltas = _ask_evidence(analysis, compare_data)
    text = _ASK_SOURCE_PATH_PATTERN.sub("", answer)
    text = re.sub(r"(^|\n)\s*\d+[.)]\s+", r"\1", text)
    mismatches = []

    for sentence in re.split(r"(?<=[.!?;])\s+|\n+", text):
        for match in _ASK_NUMBER_PATTERN.finditer(sentence):
            number_text = match.group("number")
            number = float(number_text.replace(",", ""))
            list_marker = re.match(r"^\s*\d+[.)]\s+", sentence)
            if list_marker and match.start() < list_marker.end():
                continue
            if any(
                date_match.start() <= match.start() < date_match.end()
                for date_match in re.finditer(r"\b\d{4}-\d{2}-\d{2}\b", sentence)
            ):
                continue

            entity_matches = []
            number_is_entity_name = False
            for entity_type, name, values in entities:
                for name_match in re.finditer(re.escape(name), sentence, re.I):
                    if name_match.start() <= match.start() and match.end() <= name_match.end():
                        number_is_entity_name = True
                        break
                    distance = max(
                        match.start() - name_match.end(),
                        name_match.start() - match.end(),
                        0,
                    )
                    entity_matches.append(
                        (distance, entity_type, name, values, name_match.start())
                    )
            if number_is_entity_name:
                continue
            nearest_entity = min(
                entity_matches,
                key=lambda entity_match: entity_match[0],
                default=None,
            )
            field = _ask_metric_near_number(sentence, match.start(), match.end())
            scope_matches = []
            for scope_type, pattern in (
                ("total", _ASK_TOTAL_SCOPE_PATTERN),
                ("delta", _ASK_DELTA_SCOPE_PATTERN),
            ):
                distance = _ask_scope_distance(sentence, match.start(), pattern)
                if distance is not None:
                    scope_matches.append((scope_type, distance))
            nearest_scope = min(scope_matches, key=lambda scope: scope[1], default=None)
            if nearest_scope and (
                nearest_entity is None or nearest_scope[1] < nearest_entity[0]
            ):
                scope_type = nearest_scope[0]
                scope_records = deltas if scope_type == "delta" else [
                    record[1] for record in totals
                ]
                if (
                    scope_type == "total"
                    and nearest_entity
                    and nearest_entity[1] == "market"
                ):
                    market_name = nearest_entity[2]
                    scope_records = [
                        fields for source, fields in totals if source == market_name
                    ]
                expected_values = sorted(
                    {
                        record[field]
                        for record in scope_records
                        if field and field in record
                    }
                )
                if not any(
                    _number_matches_ask_value(number, expected)
                    for expected in expected_values
                ):
                    mismatches.append(
                        {
                            "token": number_text,
                            "value": number,
                            "entity": (
                                "comparison delta"
                                if scope_type == "delta"
                                else "analysis total"
                            ),
                            "entity_type": scope_type,
                            "field": field,
                            "expected": expected_values,
                            "claim": sentence.strip()[:240],
                        }
                    )
                continue

            if nearest_entity:
                entity_type = nearest_entity[1]
                entity_name = nearest_entity[2]
                values = nearest_entity[3]
                expected = values.get(field) if field else None
                is_grounded = (
                    expected is not None
                    and _number_matches_ask_value(number, expected)
                )
                if not is_grounded:
                    mismatches.append(
                        {
                            "token": number_text,
                            "value": number,
                            "entity": entity_name,
                            "entity_type": entity_type,
                            "field": field,
                            "expected": expected,
                            "claim": sentence.strip()[:240],
                        }
                    )
                continue

            entity_type_match = re.search(r"\b(campaign|channel)\b", sentence, re.I)
            if entity_type_match:
                entity_type = entity_type_match.group(1).casefold()
                expected_values = sorted(
                    {
                        entity[2][field]
                        for entity in entities
                        if entity[0] == entity_type and field and field in entity[2]
                    }
                )
                mismatches.append(
                    {
                        "token": number_text,
                        "value": number,
                        "entity": f"unspecified {entity_type}",
                        "entity_type": entity_type,
                        "field": field,
                        "expected": expected_values,
                        "claim": sentence.strip()[:240],
                    }
                )
                continue

            expected_values = sorted(
                {
                    record[field]
                    for record in totals
                    if field and field in record[1]
                }
            )
            is_grounded = any(
                _number_matches_ask_value(number, expected)
                for expected in expected_values
            )
            if not is_grounded:
                mismatches.append(
                    {
                        "token": number_text,
                        "value": number,
                        "entity": "analysis total",
                        "entity_type": "total",
                        "field": field,
                        "expected": expected_values,
                        "claim": sentence.strip()[:240],
                    }
                )
    return mismatches


def _ask_mismatch_details(mismatches: list[dict[str, Any]]) -> str:
    return json.dumps(
        [
            {
                "claim": mismatch.get("claim"),
                "entity": mismatch.get("entity"),
                "entity_type": mismatch.get("entity_type"),
                "field": mismatch.get("field"),
                "actual": mismatch.get("value"),
                "expected": mismatch.get("expected"),
            }
            for mismatch in mismatches[:10]
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _format_ask_fallback_value(value: float) -> str:
    if value.is_integer():
        return str(int(value))
    return str(value)


def _ask_fallback_entity_claims(
    entity_type: str,
    name: str,
    fields: dict[str, float],
) -> list[str]:
    labels = {
        "spend": "Spend",
        "revenue": "Revenue",
        "roi": "ROI",
        "roas": "ROAS",
        "conversions": "Conversions",
        "conversion_rate": "Conversion rate",
        "clicks": "Clicks",
        "impressions": "Impressions",
        "cpc": "CPC",
        "cost_per_conversion": "Cost per conversion",
        "ctr": "CTR",
    }
    return [
        f"{entity_type.title()} {name} {labels[field]}: "
        f"{_format_ask_fallback_value(value)}"
        f"{'%' if field in {'roi', 'conversion_rate', 'ctr'} else ''}."
        for field, value in fields.items()
        if field in labels
    ]


def _build_deterministic_ask_fallback(
    question: str,
    analysis: dict[str, Any],
    compare_data: dict[str, Any] | None = None,
    market: str | None = None,
) -> str | None:
    if not isinstance(analysis, dict):
        return None

    comparison = analysis.get("comparison")
    if isinstance(comparison, dict):
        entries = comparison.get("entries")
        entries_by_id = {
            str(entry.get("id")): str(entry.get("market"))
            for entry in entries
            if isinstance(entry, dict) and entry.get("id") and entry.get("market")
        } if isinstance(entries, list) else {}
        lines = ["Deterministic comparison fallback based on supplied data."]
        overall_winner = comparison.get("overallWinner")
        if overall_winner == "tie" or comparison.get("status") == "tie":
            lines.append("Overall comparison result: tie.")
        elif overall_winner is not None:
            winner_market = entries_by_id.get(str(overall_winner))
            if winner_market:
                lines.append(f"Overall winner: {winner_market}.")
        elif comparison.get("status") == "cannot_determine":
            lines.append("Overall winner cannot be determined from the provided data.")

        metric_winners = comparison.get("metricWinners")
        if isinstance(metric_winners, dict):
            for metric, winner_id in metric_winners.items():
                if winner_id == "tie":
                    lines.append(f"Winner for {metric}: tie.")
                elif winner_id is not None and str(winner_id) in entries_by_id:
                    lines.append(
                        f"Winner for {metric}: {entries_by_id[str(winner_id)]}."
                    )

        deltas = comparison.get("deltas")
        if isinstance(deltas, list):
            for delta in deltas:
                if not isinstance(delta, dict):
                    continue
                label = delta.get("label") or delta.get("metric")
                value = delta.get("deltaValue")
                if (
                    label
                    and isinstance(value, (int, float))
                    and not isinstance(value, bool)
                ):
                    lines.append(
                        f"Comparison {label} delta: "
                        f"{_format_ask_fallback_value(float(value))}."
                    )

        _, entities, _ = _ask_evidence(analysis, compare_data)
        seen_entities = set()
        for entity_type in ("campaign", "channel"):
            for candidate_type, name, fields in entities:
                if candidate_type != entity_type or (entity_type, name) in seen_entities:
                    continue
                seen_entities.add((entity_type, name))
                lines.extend(_ask_fallback_entity_claims(entity_type, name, fields))
                if len(seen_entities) >= 4:
                    break
        if len(lines) > 1:
            return "\n".join(lines)

    totals, entities, _ = _ask_evidence(analysis, compare_data)
    if not totals and not entities:
        return None

    lines = [
        "I couldn't verify the generated numeric claims. "
        "Verified values from the supplied analysis:"
    ]
    seen_totals = set()
    for scope_name, fields in totals:
        key = (scope_name, tuple(sorted(fields.items())))
        if key in seen_totals:
            continue
        seen_totals.add(key)
        for field, value in fields.items():
            total_scope = (
                scope_name
                if scope_name not in {"analysis", "comparison"}
                else market or "selected market"
            )
            lines.append(
                f"Total {field.replace('_', ' ').title()} for {total_scope}: "
                f"{_format_ask_fallback_value(value)}."
            )
        if len(seen_totals) >= 2:
            break

    question_lower = question.casefold()
    requested_entity_type = (
        "campaign"
        if re.search(r"\bcampaign", question_lower)
        else "channel"
        if re.search(r"\bchannel", question_lower)
        else None
    )
    entity_candidates = [
        entity for entity in entities
        if entity[0] in {"campaign", "channel"}
        and (requested_entity_type is None or entity[0] == requested_entity_type)
    ]
    wants_attention = bool(
        re.search(r"\b(attention|worst|underperform\w*|inefficien\w*)\b", question_lower)
    )
    if wants_attention and requested_entity_type:
        with_roi = [
            entity for entity in entity_candidates if "roi" in entity[2]
        ]
        if with_roi:
            lowest_roi = min(with_roi, key=lambda entity: entity[2]["roi"])
            entity_candidates = [lowest_roi]
            lines.append(
                f"Lowest recorded {requested_entity_type} ROI in the provided data: "
                f"{lowest_roi[1]}."
            )

    seen_entities = set()
    for entity_type, name, fields in entity_candidates:
        if (entity_type, name) in seen_entities:
            continue
        seen_entities.add((entity_type, name))
        lines.extend(_ask_fallback_entity_claims(entity_type, name, fields))
        if len(seen_entities) >= 3:
            break

    return "\n".join(lines) if len(lines) > 1 else None


def _call_gemini_for_answer(prompt: str, model_name: str | None = None) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured")
    if genai is None:
        raise RuntimeError("The Google Gen AI package is not installed")

    client = genai.Client(
        api_key=api_key,
        http_options=genai.types.HttpOptions(
            timeout=ASK_PROVIDER_TIMEOUT_MS,
            retry_options=genai.types.HttpRetryOptions(attempts=1),
        ),
    )
    response = client.interactions.create(
        model=model_name or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL,
        input=prompt,
    )
    answer = getattr(response, "output_text", None)
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("AI provider returned an empty response")
    return answer.strip()


@app.post("/api/ask")
async def ask(payload: AskRequest, request: Request):
    request_id = request.headers.get("x-request-id", "")
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", request_id):
        request_id = uuid.uuid4().hex

    request_started = time.perf_counter()
    serialized_payload = json.dumps(
        payload.model_dump(mode="json"),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    payload_size = len(serialized_payload.encode("utf-8"))
    prompt_size = 0
    total_llm_latency_ms = 0
    deadline = request_started + ASK_TOTAL_TIMEOUT_SECONDS
    failure_logged = False
    model_chain = _ask_model_chain()
    fallback_retry_count = 0

    async def request_answer(prompt: str) -> str:
        nonlocal failure_logged, fallback_retry_count
        nonlocal prompt_size, total_llm_latency_ms
        prompt_size = len(prompt.encode("utf-8"))
        llm_started = time.perf_counter()
        selected_model = model_chain[0]
        answer_received = False
        for model_index, model_name in enumerate(model_chain):
            selected_model = model_name
            while True:
                try:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        raise TimeoutError("Ask request deadline exceeded")
                    answer = await asyncio.wait_for(
                        run_in_threadpool(
                            partial(_call_gemini_for_answer, model_name=model_name),
                            prompt,
                        ),
                        timeout=remaining,
                    )
                    answer_received = True
                    break
                except Exception as exc:
                    fallback_budget = (
                        ASK_PROVIDER_TIMEOUT_MS / 1000
                        + ASK_MODEL_FAILOVER_DELAY_SECONDS
                    )
                    if (
                        model_index + 1 < len(model_chain)
                        and _should_fail_over_model(exc)
                        and time.perf_counter() + fallback_budget < deadline
                    ):
                        logger.warning(
                            "Ask LLM model unavailable; switching to free fallback "
                            "request_id=%s primary_model=%s fallback_model=%s "
                            "payload_size_bytes=%d prompt_size_bytes=%d "
                            "llm_error_code=%s provider_error_type=%s",
                            request_id,
                            model_name,
                            model_chain[model_index + 1],
                            payload_size,
                            prompt_size,
                            _provider_status_code(exc) or type(exc).__name__,
                            type(exc).__name__,
                        )
                        await asyncio.sleep(ASK_MODEL_FAILOVER_DELAY_SECONDS)
                        break

                    if (
                        model_index > 0
                        and _provider_status_code(exc) == 503
                        and fallback_retry_count < ASK_FALLBACK_RETRY_LIMIT
                        and (
                            time.perf_counter()
                            + ASK_FALLBACK_RETRY_DELAY_SECONDS
                            < deadline
                        )
                    ):
                        fallback_retry_count += 1
                        logger.warning(
                            "Ask LLM fallback returned 503; retrying once "
                            "request_id=%s fallback_model=%s retry=%d/%d "
                            "retry_delay_seconds=%d payload_size_bytes=%d "
                            "prompt_size_bytes=%d",
                            request_id,
                            model_name,
                            fallback_retry_count,
                            ASK_FALLBACK_RETRY_LIMIT,
                            ASK_FALLBACK_RETRY_DELAY_SECONDS,
                            payload_size,
                            prompt_size,
                        )
                        await asyncio.sleep(ASK_FALLBACK_RETRY_DELAY_SECONDS)
                        continue

                    llm_latency_ms = round((time.perf_counter() - llm_started) * 1000)
                    total_llm_latency_ms += llm_latency_ms
                    error_code = (
                        _provider_status_code(exc)
                        or type(exc).__name__
                    )
                    if model_index > 0:
                        logger.error(
                            "Ask LLM fallback failed request_id=%s fallback_model=%s "
                            "fallback_attempt=%d llm_error_code=%s "
                            "provider_error_type=%s",
                            request_id,
                            model_name,
                            fallback_retry_count + 1,
                            error_code,
                            type(exc).__name__,
                        )
                    logger.exception(
                        "Ask LLM call failed request_id=%s payload_size_bytes=%d "
                        "prompt_size_bytes=%d llm_latency_ms=%d model=%s "
                        "llm_error_code=%s",
                        request_id,
                        payload_size,
                        prompt_size,
                        llm_latency_ms,
                        model_name,
                        error_code,
                    )
                    failure_logged = True
                    raise
            if answer_received:
                break
        else:
            raise RuntimeError("No Gemini model produced an answer")

        llm_latency_ms = round((time.perf_counter() - llm_started) * 1000)
        total_llm_latency_ms += llm_latency_ms
        if selected_model != model_chain[0]:
            logger.info(
                "Ask LLM fallback succeeded request_id=%s primary_model=%s "
                "fallback_model=%s fallback_retries=%d llm_latency_ms=%d",
                request_id,
                model_chain[0],
                selected_model,
                fallback_retry_count,
                llm_latency_ms,
            )
        logger.info(
            "Ask LLM call completed request_id=%s payload_size_bytes=%d "
            "prompt_size_bytes=%d llm_latency_ms=%d model=%s fallback_used=%s",
            request_id,
            payload_size,
            prompt_size,
            llm_latency_ms,
            selected_model,
            selected_model != model_chain[0],
        )
        return answer

    try:
        analysis = payload.analysis or payload.context or {}
        prompt = _build_ask_prompt(
            question=payload.question.strip(),
            market=payload.market.strip(),
            analysis=analysis,
            history=payload.history,
            compare_data=payload.compare_data,
        )
        answer = await request_answer(prompt)
        mismatches = _find_unverified_ask_numbers(
            answer,
            analysis,
            payload.compare_data,
        )
        if mismatches:
            mismatch_fields_for_retry = sorted(
                {mismatch.get("field") or "unmapped" for mismatch in mismatches}
            )
            mismatch_entity_types_for_retry = sorted(
                {mismatch.get("entity_type") or "unmapped" for mismatch in mismatches}
            )
            logger.warning(
                "Ask AI numeric claims failed validation; retrying "
                "request_id=%s claims=%d mismatch_fields=%s "
                "mismatch_entity_types=%s mismatch_details=%s",
                request_id,
                len(mismatches),
                ",".join(mismatch_fields_for_retry),
                ",".join(mismatch_entity_types_for_retry),
                _ask_mismatch_details(mismatches),
            )
            retry_prompt = (
                f"{prompt}\n\n"
                "Your previous answer had wrong or unscoped numbers for "
                f"{', '.join(mismatch_fields_for_retry)}. Correct these claims using "
                "ONLY the exact entity and field values in the provided JSON. "
                "Do not repeat or rephrase these failed claims:\n"
                f"{json.dumps(mismatches, ensure_ascii=False)}\n"
                "Keep channel, campaign, market, total, and comparison-delta values separate. "
                "Do not calculate, estimate, compare, or infer numeric values. "
                "If a requested fact cannot be supported, say 'Not available in "
                "provided data'. Label every number with its entity scope and "
                "include its source path."
            )
            answer = await request_answer(retry_prompt)
            mismatches = _find_unverified_ask_numbers(
                answer,
                analysis,
                payload.compare_data,
            )
        if mismatches:
            rejected_mismatches = mismatches
            deterministic_answer = _build_deterministic_ask_fallback(
                payload.question.strip(),
                analysis,
                payload.compare_data,
                payload.market.strip(),
            )
            if deterministic_answer:
                fallback_mismatches = _find_unverified_ask_numbers(
                    deterministic_answer,
                    analysis,
                    payload.compare_data,
                )
                if not fallback_mismatches:
                    logger.warning(
                        "Ask AI response rejected; using deterministic fallback "
                        "request_id=%s claims=%d mismatch_fields=%s "
                        "mismatch_entity_types=%s mismatch_details=%s",
                        request_id,
                        len(rejected_mismatches),
                        ",".join(
                            sorted(
                                {
                                    item.get("field") or "unmapped"
                                    for item in rejected_mismatches
                                }
                            )
                        ),
                        ",".join(
                            sorted(
                                {
                                    item.get("entity_type") or "unmapped"
                                    for item in rejected_mismatches
                                }
                            )
                        ),
                        _ask_mismatch_details(rejected_mismatches),
                    )
                    answer = deterministic_answer
                    mismatches = []
                else:
                    logger.error(
                        "Ask deterministic fallback failed validation "
                        "request_id=%s claims=%d original_rejected_claims=%s "
                        "fallback_rejected_claims=%s",
                        request_id,
                        len(fallback_mismatches),
                        _ask_mismatch_details(rejected_mismatches),
                        _ask_mismatch_details(fallback_mismatches),
                    )
                    mismatches = fallback_mismatches
            if mismatches:
                mismatch_fields = sorted(
                    {mismatch.get("field") or "unmapped" for mismatch in mismatches}
                )
                mismatch_entity_types = sorted(
                    {
                        mismatch.get("entity_type") or "unmapped"
                        for mismatch in mismatches
                    }
                )
                logger.warning(
                    "Ask AI response rejected request_id=%s payload_size_bytes=%d "
                    "prompt_size_bytes=%d llm_latency_ms=%d "
                    "llm_error_code=response_validation claims=%d "
                    "mismatch_fields=%s mismatch_entity_types=%s "
                    "mismatch_details=%s",
                    request_id,
                    payload_size,
                    prompt_size,
                    total_llm_latency_ms,
                    len(mismatches),
                    ",".join(mismatch_fields),
                    ",".join(mismatch_entity_types),
                    _ask_mismatch_details(mismatches),
                )
                return _ask_error(
                    "response_validation",
                    request_id,
                )
        logger.info(
            "Ask request completed request_id=%s payload_size_bytes=%d "
            "prompt_size_bytes=%d llm_latency_ms=%d",
            request_id,
            payload_size,
            prompt_size,
            total_llm_latency_ms,
        )
        return JSONResponse(
            content={"answer": answer},
            headers={"X-Request-ID": request_id},
        )
    except Exception as exc:
        if not failure_logged:
            logger.exception(
                "Ask request failed request_id=%s payload_size_bytes=%d "
                "prompt_size_bytes=%d llm_latency_ms=%d llm_error_code=%s",
                request_id,
                payload_size,
                prompt_size,
                total_llm_latency_ms,
                getattr(exc, "code", None)
                or getattr(exc, "status_code", None)
                or type(exc).__name__,
            )
        return _ask_error(_ask_failure_reason(exc), request_id)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "ai_available": bool(os.getenv("GEMINI_API_KEY")) and genai is not None,
    }
