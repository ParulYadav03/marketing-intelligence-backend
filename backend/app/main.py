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
- NEVER compute / derive / average / recompute any ROI / ROAS / CPA / CTR / Revenue / Spend / Impressions. ONLY copy the exact numbers already given in the data blocks below.
- In Strategic Notes / Recommendations / Insights, do NOT write any new number. If you compare channels, reuse the exact ROI values already listed above; do not recalculate lowest / highest from memory.
- If a number is not present in the data, write "not available" - do not estimate.
- BAD: "lowest overall ROI (114.51%)" when the data says Search ROI is 263.44%.
- GOOD: "Search ROI is 263.44% as given in channel data."
- Keep scopes separate: channel numbers belong only to that named channel; campaign numbers belong only to that named campaign; totals belong only to totals.
- Treat comparison deltas as their own scope and use only precomputed comparison delta values.
- Label every numeric claim with its scope, such as "Total Revenue: X" or "Google Ads channel revenue: Y". Never state an unscoped number.
- When you say "Campaign X spent $Y", $Y MUST equal campaign_breakdown for X, field spend.
- When you say "Total spend is $Y", $Y MUST equal kpis.total_spend.
- If a number is not present for that exact entity and field, say "Not available in provided data"; do not guess or reuse a similar channel/campaign/total value.
- Include "(source: ...)" in your DRAFT for validation, but the FINAL answer MUST NOT contain any "(source: ...)" text.
- Format the final answer as Markdown, using headings and bullets when helpful.
- GOOD: "- **Lune d'Or Discovery (Social) Revenue:** ¥5,329.12"
- BAD: "- **Lune d'Or Discovery (Social) Revenue:** ¥5,329.12 (source: campaign_breakdown[13].revenue)"
- Use conversation history to understand references in the current question, but verify claims against the supplied analysis.
- Treat the current analysis as belonging to the selected market. Use previous market analysis only for explicit cross-market comparisons.
- Base every claim on supplied analysis values and the selected market context.
- Give clear, actionable guidance aligned with Maison Allelique's ultra-luxury positioning.
- Never suggest discounting, promotions, coupons, mass marketing, or volume-driven tactics.
- If the data is insufficient for a conclusion, say so plainly and state what is missing.
- Respond with a concise, well-structured Markdown answer.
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
    "cpm": {"cpm", "costperthousand", "costpermille"},
    "cost_per_conversion": {
        "costperconversion",
        "costperacquisition",
        "cpa",
    },
}
_ASK_FIELD_PATTERNS = (
    (re.compile(r"\bcost\s+per\s+(?:conversion|acquisition)\b|\bcpa\b", re.I), "cost_per_conversion"),
    (re.compile(r"\bcost\s+per\s+click\b|\bcpc\b", re.I), "cpc"),
    (re.compile(r"\bcost\s+per\s+(?:thousand|mille)\b|\bcpm\b", re.I), "cpm"),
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
    r"(?<![\w/])(?P<currency>[$¥￥£€])?\s*"
    r"(?P<number>[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"(?P<percent>%?)"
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
_ASK_SOURCE_CITATION_CLEANUP_PATTERN = re.compile(
    r"\s*\(source:[^)]+\)",
    re.I,
)
_ASK_SOURCE_PATH_CLEANUP_PATTERN = re.compile(
    r"\b(?:campaign_breakdown|channel_breakdown)\s*\[\s*\d+\s*\]"
    r"\s*\.\s*\w+\b|\bkpis\s*\.\s*\w+\b",
    re.I,
)


def _clean_ask_answer(answer: str) -> str:
    cleaned = _ASK_SOURCE_CITATION_CLEANUP_PATTERN.sub("", answer)
    cleaned = _ASK_SOURCE_PATH_CLEANUP_PATTERN.sub("", cleaned)
    cleaned = re.sub(r"[ \t]+([,.;:!?])", r"\1", cleaned)
    return cleaned.strip()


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
            number = float(
                re.sub(r"[,¥￥£€$%]", "", str(raw_value)).strip()
            )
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


def _derive_ask_metrics(fields: dict[str, float]) -> None:
    spend = fields.get("spend")
    revenue = fields.get("revenue")
    conversions = fields.get("conversions")
    clicks = fields.get("clicks")
    impressions = fields.get("impressions")

    if spend is not None and spend > 0:
        if revenue is not None:
            fields["roi"] = (revenue - spend) / spend * 100
            fields["roas"] = revenue / spend
        if conversions is not None and conversions > 0:
            fields["cost_per_conversion"] = spend / conversions
        if clicks is not None and clicks > 0:
            fields["cpc"] = spend / clicks
        if impressions is not None and impressions > 0:
            fields["cpm"] = spend / impressions * 1000
    if clicks is not None and clicks > 0 and conversions is not None:
        fields["conversion_rate"] = conversions / clicks * 100
    if impressions is not None and impressions > 0 and clicks is not None:
        fields["ctr"] = clicks / impressions * 100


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
    campaign_channel_rows: list[dict[str, Any]] = []
    market_channel_rows: list[dict[str, Any]] = []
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
        campaign_aggregates: dict[tuple[str, str], dict[str, float]] = {}
        campaign_names: dict[tuple[str, str], str] = {}
        top_campaigns: list[tuple[str, dict[str, float], str]] = []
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
                if (
                    normalized_key not in channel_keys
                    and normalized_key not in {
                        "campaignbreakdown",
                        "campaigns",
                        "topcampaigns",
                        "campaigndata",
                    }
                ) or not isinstance(rows, list):
                    continue
                entity_type = (
                    "channel"
                    if normalized_key in channel_keys
                    else "campaign"
                )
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
                    if not name or not fields:
                        continue
                    if entity_type == "channel":
                        entities.append((entity_type, name, fields))
                        row_market = row.get("market")
                        if not isinstance(row_market, str) or not row_market.strip():
                            row_market = market or source_name
                        market_channel_rows.append(
                            {
                                "market": str(row_market),
                                "channel": name,
                                "fields": fields,
                            }
                        )
                        continue

                    row_market = row.get("market")
                    row_market = (
                        str(row_market).strip()
                        if isinstance(row_market, str) and row_market.strip()
                        else str(market or source_name)
                    )
                    campaign_key = (row_market.casefold(), name.casefold())
                    if normalized_key == "campaignbreakdown":
                        channel = next(
                            (
                                str(row[channel_key]).strip()
                                for channel_key in ("channel", "channel_name", "channelName")
                                if row.get(channel_key) is not None
                                and str(row[channel_key]).strip()
                            ),
                            "",
                        )
                        if channel:
                            campaign_channel_rows.append(
                                {
                                    "market": row_market,
                                    "campaign": name,
                                    "channel": channel,
                                    "fields": fields,
                                }
                            )
                            campaign_names[campaign_key] = name
                            aggregate = campaign_aggregates.setdefault(campaign_key, {})
                            for metric in (
                                "spend",
                                "revenue",
                                "conversions",
                                "clicks",
                                "impressions",
                            ):
                                if metric in fields:
                                    aggregate[metric] = aggregate.get(metric, 0) + fields[metric]
                        else:
                            top_campaigns.append((name, fields, row_market))
                    else:
                        top_campaigns.append((name, fields, row_market))

        for campaign_key, fields in campaign_aggregates.items():
            _derive_ask_metrics(fields)
            entities.append(
                ("campaign", campaign_names[campaign_key], fields)
            )
        aggregated_campaign_keys = set(campaign_aggregates)
        seen_campaigns = set()
        for name, fields, campaign_market in top_campaigns:
            campaign_key = (campaign_market.casefold(), name.casefold())
            if campaign_key in aggregated_campaign_keys or campaign_key in seen_campaigns:
                continue
            seen_campaigns.add(campaign_key)
            entities.append(("campaign", name, fields))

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

    return totals, entities, deltas, campaign_channel_rows, market_channel_rows


def _ask_metric_near_number(text: str, start: int, end: int) -> str | None:
    left = max(0, start - 60)
    right = min(len(text), end + 60)
    context = text[left:right]
    matches = []
    for priority, (pattern, field) in enumerate(_ASK_FIELD_PATTERNS):
        for match in pattern.finditer(context):
            absolute_start = left + match.start()
            absolute_end = left + match.end()
            distance = max(start - absolute_end, absolute_start - end, 0)
            matches.append((distance, priority, field))
    return min(matches)[2] if matches else None


def _ask_metric_value(fields: dict[str, float], field: str | None) -> float | None:
    if not field:
        return None
    available = dict(fields)
    _derive_ask_metrics(available)
    return available.get(field)


def _number_matches_ask_value(
    number: float,
    expected: float,
    field: str | None,
) -> bool:
    if number == expected:
        return True
    difference = abs(number - expected)
    if field in {"spend", "revenue", "conversions", "clicks", "impressions"}:
        return difference <= 1
    if field in {"roi", "conversion_rate", "ctr"}:
        return difference <= 0.5
    if field in {"cost_per_conversion", "cpc", "cpm"}:
        return difference <= 0.01
    return expected != 0 and difference <= abs(expected) * 0.005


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
    """Validate numeric claims only against evidence with the same scope."""
    totals, entities, deltas, campaign_channel_rows, market_channel_rows = _ask_evidence(
        analysis,
        compare_data,
    )
    text = _ASK_SOURCE_PATH_PATTERN.sub("", answer)
    text = re.sub(r"(^|\n)\s*\d+[.)]\s+", r"\1", text)
    mismatches = []

    def nearest_named_entity(sentence: str, start: int, end: int, kind: str):
        candidates = []
        for entity_type, name, fields in entities:
            if entity_type != kind:
                continue
            for name_match in re.finditer(re.escape(name), sentence, re.I):
                distance = max(
                    start - name_match.end(),
                    name_match.start() - end,
                    0,
                )
                candidates.append((distance, name, fields))
        if kind == "channel":
            for row in campaign_channel_rows:
                name = row["channel"]
                for name_match in re.finditer(re.escape(name), sentence, re.I):
                    distance = max(
                        start - name_match.end(),
                        name_match.start() - end,
                        0,
                    )
                    candidates.append((distance, name, row["fields"]))
        return min(candidates, key=lambda item: item[0], default=None)

    def aggregate_fields(rows: list[dict[str, Any]]) -> dict[str, float]:
        fields: dict[str, float] = {}
        for row in rows:
            for name in ("spend", "revenue", "conversions", "clicks", "impressions"):
                value = row["fields"].get(name)
                if value is not None:
                    fields[name] = fields.get(name, 0) + value
        _derive_ask_metrics(fields)
        return fields

    for sentence in re.split(r"(?<=[.!?;])\s+|\n+", text):
        for match in _ASK_NUMBER_PATTERN.finditer(sentence):
            number_text = match.group("number")
            number = float(number_text.replace(",", ""))
            currency = match.group("currency")
            has_percent = bool(match.group("percent"))
            list_marker = re.match(r"^\s*\d+[.)]\s+", sentence)
            if list_marker and match.start() < list_marker.end():
                continue
            if any(
                date_match.start() <= match.start() < date_match.end()
                for date_match in re.finditer(r"\b\d{4}-\d{2}-\d{2}\b", sentence)
            ):
                continue

            all_names = [
                entity[1] for entity in entities
            ] + [
                row[key]
                for row in campaign_channel_rows
                for key in ("campaign", "channel")
            ]
            if any(
                name_match.start() <= match.start()
                and match.end() <= name_match.end()
                for name in all_names
                for name_match in re.finditer(re.escape(name), sentence, re.I)
            ):
                continue
            field = _ask_metric_near_number(sentence, match.start(), match.end())
            if not field:
                continue
            if re.search(r"\bcost\s+per\b|\brate\b", sentence, re.I) and field not in {
                "cost_per_conversion",
                "cpc",
                "cpm",
                "conversion_rate",
                "ctr",
            }:
                continue

            if has_percent and field not in {"roi", "conversion_rate", "ctr"}:
                continue
            if currency and field in {"conversions", "clicks", "impressions"}:
                continue

            campaign_entity = nearest_named_entity(
                sentence,
                match.start(),
                match.end(),
                "campaign",
            )
            channel_entity = nearest_named_entity(
                sentence,
                match.start(),
                match.end(),
                "channel",
            )
            market_entity = nearest_named_entity(
                sentence,
                match.start(),
                match.end(),
                "market",
            )
            campaign_named = campaign_entity is not None
            channel_named = channel_entity is not None
            campaign_and_channel_claim = campaign_named and channel_named
            total_distance = _ask_scope_distance(
                sentence,
                match.start(),
                _ASK_TOTAL_SCOPE_PATTERN,
            )

            expected: float | None = None
            evidence_key = ""
            entity_type = ""
            entity_name = ""
            if campaign_and_channel_claim:
                campaign_name = campaign_entity[1]
                channel_name = channel_entity[1]
                matching_rows = [
                    row
                    for row in campaign_channel_rows
                    if row["campaign"].casefold() == campaign_name.casefold()
                    and row["channel"].casefold() == channel_name.casefold()
                ]
                mentioned_markets = [
                    row[1]
                    for row in entities
                    if row[0] == "market"
                    and re.search(re.escape(row[1]), sentence, re.I)
                ]
                if mentioned_markets:
                    matching_rows = [
                        row for row in matching_rows
                        if row["market"].casefold()
                        in {name.casefold() for name in mentioned_markets}
                    ]
                else:
                    analysis_market = (
                        analysis.get("market")
                        if isinstance(analysis.get("market"), str)
                        else None
                    )
                    if analysis_market:
                        matching_rows = [
                            row for row in matching_rows
                            if row["market"].casefold() == analysis_market.casefold()
                        ]
                if not matching_rows:
                    continue
                matching_values = {
                    _ask_metric_value(row["fields"], field)
                    for row in matching_rows
                }
                matching_values.discard(None)
                if len(matching_values) != 1:
                    continue
                expected = next(iter(matching_values))
                entity_type = "campaign_channel"
                entity_name = f"{campaign_name} / {channel_name}"
                market_name = matching_rows[0].get("market")
                evidence_key = (
                    f"market={market_name}, campaign={campaign_name}, "
                    f"channel={channel_name}"
                    if market_name and market_name != "analysis"
                    else f"campaign={campaign_name}, channel={channel_name}"
                )
            elif campaign_named and market_entity:
                campaign_name = campaign_entity[1]
                market_name = market_entity[1]
                matching_rows = [
                    row
                    for row in campaign_channel_rows
                    if row["campaign"].casefold() == campaign_name.casefold()
                    and row["market"].casefold() == market_name.casefold()
                ]
                if not matching_rows:
                    continue
                expected = _ask_metric_value(aggregate_fields(matching_rows), field)
                entity_type = "market_campaign"
                entity_name = f"{market_name} / {campaign_name}"
                evidence_key = f"market={market_name}, campaign={campaign_name}"
            elif campaign_named:
                entity_name = campaign_entity[1]
                expected = _ask_metric_value(campaign_entity[2], field)
                entity_type = "campaign"
                evidence_key = f"campaign={entity_name}"
            elif channel_named and market_entity:
                channel_name = channel_entity[1]
                market_name = market_entity[1]
                matching_rows = [
                    row
                    for row in market_channel_rows
                    if row["channel"].casefold() == channel_name.casefold()
                    and row["market"].casefold() == market_name.casefold()
                ]
                if not matching_rows:
                    continue
                expected = _ask_metric_value(aggregate_fields(matching_rows), field)
                entity_type = "market_channel"
                entity_name = f"{market_name} / {channel_name}"
                evidence_key = f"market={market_name}, channel={channel_name}"
            elif channel_named and not (
                total_distance is not None
                and total_distance < channel_entity[0]
            ):
                entity_name = channel_entity[1]
                expected = _ask_metric_value(channel_entity[2], field)
                entity_type = "channel"
                evidence_key = f"channel={entity_name}"
            else:
                delta_distance = _ask_scope_distance(
                    sentence,
                    match.start(),
                    _ASK_DELTA_SCOPE_PATTERN,
                )
                if delta_distance is not None and (
                    total_distance is None or delta_distance < total_distance
                ):
                    expected_values = {
                        _ask_metric_value(fields, field)
                        for fields in deltas
                    }
                    expected_values.discard(None)
                    entity_type = "delta"
                    entity_name = "comparison delta"
                    evidence_key = f"delta={field}"
                elif total_distance is not None or market_entity:
                    market_name = market_entity[1] if market_entity else None
                    scoped_totals = [
                        fields for source, fields in totals
                        if market_name is None or source.casefold() == market_name.casefold()
                    ]
                    expected_values = {
                        _ask_metric_value(fields, field)
                        for fields in scoped_totals
                    }
                    expected_values.discard(None)
                    entity_type = "total"
                    entity_name = market_name or "analysis total"
                    evidence_key = (
                        f"market={market_name}, total"
                        if market_name
                        else "total"
                    )
                else:
                    continue

                if expected_values:
                    if any(
                        _number_matches_ask_value(number, value, field)
                        for value in expected_values
                    ):
                        continue
                    mismatches.append(
                        {
                            "token": number_text,
                            "value": number,
                            "entity": entity_name,
                            "entity_type": entity_type,
                            "field": field,
                            "expected": sorted(expected_values),
                            "evidence_key": evidence_key,
                            "claim": sentence.strip()[:240],
                        }
                    )
                    continue
                else:
                    continue

            if expected is None:
                continue
            if not _number_matches_ask_value(number, expected, field):
                mismatches.append(
                    {
                        "token": number_text,
                        "value": number,
                        "entity": entity_name,
                        "entity_type": entity_type,
                        "field": field,
                        "expected": expected,
                        "evidence_key": evidence_key,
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
                "evidence_key": mismatch.get("evidence_key"),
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

        _, entities, _, _, _ = _ask_evidence(analysis, compare_data)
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

    totals, entities, _, _, _ = _ask_evidence(analysis, compare_data)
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

    def deterministic_fallback_response(
        stage: str,
        error: BaseException,
    ) -> JSONResponse:
        try:
            deterministic_answer = _build_deterministic_ask_fallback(
                payload.question.strip(),
                payload.analysis or payload.context or {},
                payload.compare_data,
                payload.market.strip(),
            )
        except Exception:
            logger.exception(
                "Ask deterministic fallback generation failed "
                "request_id=%s stage=%s",
                request_id,
                stage,
            )
            deterministic_answer = None

        error_code = _provider_status_code(error) or type(error).__name__
        if isinstance(error, (TimeoutError, asyncio.TimeoutError)):
            logger.warning(
                "Ask LLM timeout, returning deterministic fallback "
                "request_id=%s stage=%s error_type=%s llm_error_code=%s",
                request_id,
                stage,
                type(error).__name__,
                error_code,
            )
        else:
            logger.warning(
                "Ask LLM failure, returning deterministic fallback "
                "request_id=%s stage=%s error_type=%s llm_error_code=%s",
                request_id,
                stage,
                type(error).__name__,
                error_code,
            )

        if deterministic_answer:
            answer = _clean_ask_answer(deterministic_answer)
            grounded = True
            source = "deterministic_fallback"
        else:
            logger.error(
                "Ask deterministic fallback unavailable request_id=%s stage=%s",
                request_id,
                stage,
            )
            answer = (
                "The AI request failed, and no verified deterministic insight "
                "is available from the supplied data."
            )
            grounded = False
            source = "fallback_unavailable"

        return JSONResponse(
            content={
                "answer": answer,
                "grounded": grounded,
                "source": source,
            },
            headers={"X-Request-ID": request_id},
        )

    async def request_answer_with_fallback(
        prompt: str,
        stage: str,
    ) -> str | JSONResponse:
        try:
            return await request_answer(prompt)
        except asyncio.CancelledError as exc:
            return deterministic_fallback_response(stage, exc)
        except Exception as exc:
            return deterministic_fallback_response(stage, exc)

    try:
        analysis = payload.analysis or payload.context or {}
        prompt = _build_ask_prompt(
            question=payload.question.strip(),
            market=payload.market.strip(),
            analysis=analysis,
            history=payload.history,
            compare_data=payload.compare_data,
        )
        answer = await request_answer_with_fallback(prompt, "initial")
        if isinstance(answer, JSONResponse):
            return answer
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
            answer = await request_answer_with_fallback(retry_prompt, "validator_retry")
            if isinstance(answer, JSONResponse):
                return answer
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
                logger.warning(
                    "Ask AI response rejected; returning deterministic fallback "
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
                logger.info(
                    "Ask deterministic fallback succeeded request_id=%s",
                    request_id,
                )
                return JSONResponse(
                    content={
                        "answer": _clean_ask_answer(deterministic_answer),
                        "grounded": True,
                        "source": "deterministic_fallback",
                    },
                    headers={"X-Request-ID": request_id},
                )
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
            content={"answer": _clean_ask_answer(answer)},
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
