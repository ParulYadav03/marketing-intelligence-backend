import json
import logging
import math
import os
import re
from typing import Any

try:
    from google import genai
except ImportError:  # pragma: no cover - surfaced as a service error at runtime
    genai = None

PRIORITY_ORDER = {"High": 0, "Medium": 1, "Low": 2}
ALLOWED_LEVELS = {"High", "Medium", "Low"}
MAX_RECOMMENDATIONS = 8
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
logger = logging.getLogger(__name__)
RECOMMENDATION_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "recommendations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "description": {"type": "string"},
                    "priority": {"type": "string", "enum": ["High", "Medium", "Low"]},
                    "channel": {"type": "string"},
                    "campaign": {"type": "string"},
                    "campaign_id": {"type": "string"},
                    "impact": {"type": "string", "enum": ["High", "Medium", "Low"]},
                    "effort": {"type": "string", "enum": ["High", "Medium", "Low"]},
                    "action": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": [
                    "title",
                    "description",
                    "priority",
                    "channel",
                    "impact",
                    "effort",
                    "action",
                    "reason",
                ],
            },
        },
    },
    "required": ["recommendations"],
}
ICP_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "who": {
            "type": "object",
            "properties": {
                "age_band": {"type": "string"},
                "motivation": {"type": "string"},
                "occasion": {"type": "string"},
                "evidence": {"type": "string"},
            },
            "required": ["age_band", "motivation", "occasion", "evidence"],
        },
        "behaviour": {"type": "string"},
        "best_channels": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "channel": {"type": "string"},
                    "why": {"type": "string"},
                },
                "required": ["channel", "why"],
            },
        },
        "what_not_to_do": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": ["who", "behaviour", "best_channels", "what_not_to_do"],
}


class RecommendationUnavailableError(RuntimeError):
    """The configured AI provider could not generate recommendations."""


class InvalidRecommendationResponseError(RuntimeError):
    """The AI provider returned recommendations that do not match the contract."""


class UnknownRecommendationChannelError(InvalidRecommendationResponseError):
    """The AI provider selected a channel that is absent from the supplied data."""

    def __init__(self, channel: str):
        super().__init__("AI returned an unknown channel")
        self.channel = channel


class InsufficientICPDataError(ValueError):
    """The supplied analysis has no usable marketing performance evidence."""


def _build_icp_prompt(
    context: dict[str, Any],
    market: str,
    brand_context: str,
    strict_json: bool = False,
) -> str:
    metrics_json = json.dumps(context, ensure_ascii=False, allow_nan=False, indent=2)
    channels = [row["channel"] for row in context["channels"]]
    retry_instruction = ""
    if strict_json:
        retry_instruction = (
            "\nRETRY REQUIREMENT: Return ONLY valid JSON, no markdown, no extra text, "
            f"exactly this schema: {json.dumps(ICP_RESPONSE_SCHEMA, ensure_ascii=False)}"
        )
    return f"""You are a luxury customer-insight analyst for Maison Allelique.

BRAND AND MARKET CONTEXT:
{brand_context}

SELECTED MARKET:
{market}

SUPPLIED ANALYSIS DATA:
{metrics_json}

Create a concise, market-specific Ideal Customer Profile using the supplied analysis and brand/market context.
Return JSON matching this shape:
{{
  "who": {{
    "age_band": "Core audience/age-band label, maximum 6 words; if unavailable, say Age not measured",
    "motivation": "Up to 3 evidence-backed tags, 1-2 words each, separated by |; otherwise Not measured",
    "occasion": "One or two evidence-backed words; otherwise Not measured",
    "evidence": "Based on: [exact campaign or channel name present in supplied data]"
  }},
  "behaviour": "One line, maximum 12 words, using observed behavior only",
  "best_channels": [{{"channel": "exact supplied channel name", "why": "one compact metric fragment, maximum 6 words"}}],
  "what_not_to_do": ["three luxury-protective bullets, maximum 8 words each"]
}}

Rules:
- Never invent customer demographics, motivations, occasions, or behaviors. Do not write strategic hypotheses or explanatory stories. Use "Not measured" when customer-level evidence is absent.
- When behavioral data is absent, use only: "Based on top channels (behaviour not measured): [exact supplied channel names]". Do not add a narrative.
- Every market-specific observation must relate to the selected market context above. Do not copy generic audience claims from another market.
- Use only these channel names in best_channels: {json.dumps(channels, ensure_ascii=False)}. Include up to 3 channels, and include at least 2 when the dataset contains 2 or more channels. Choose channels with the strongest supplied results. Do not make up channels.
- For each channel, give one metric only (ROI, revenue, or conversions); no full sentences, causal claims, or audience claims.
- Keep evidence concise and use exactly "Based on: " followed by an exact campaign or channel name from the supplied data.
- Return exactly three luxury-protective what_not_to_do bullets, each no longer than 8 words. Never recommend discounts, promotions, coupons, mass advertising, broad untargeted outreach, or mass distribution.
- Do not invent KPI values, causes, benchmarks, or projected outcomes. State when the data does not support a conclusion.
{retry_instruction}
"""


def _extract_icp_json(response_text: str) -> dict[str, Any]:
    if not isinstance(response_text, str):
        raise InvalidRecommendationResponseError("AI response was not valid JSON")

    text = re.sub(r"^\s*```(?:json)?\s*", "", response_text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```\s*$", "", text)
    decoder = json.JSONDecoder()
    for start, character in enumerate(text):
        if character != "{":
            continue
        try:
            payload, _end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    raise InvalidRecommendationResponseError("AI response was not valid JSON")


def _redact_icp_log_output(response_text: Any) -> str:
    text = str(response_text)
    text = re.sub(
        r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
        "[redacted email]",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\+?\d[\d\s().-]{8,}\d", "[redacted phone]", text)
    text = re.sub(
        r"\b(?:AIza[0-9A-Za-z_-]{20,}|(?:sk-|sb_secret_)[A-Za-z0-9_-]{16,}|eyJ[A-Za-z0-9_-]{30,})\b",
        "[redacted credential]",
        text,
    )
    return text


def _parse_icp_response(
    response_text: str,
    channels: list[dict[str, Any]],
    campaigns: list[dict[str, Any]],
) -> dict[str, Any]:
    payload = _extract_icp_json(response_text)

    who = payload.get("who") if isinstance(payload, dict) else None
    if not isinstance(who, dict):
        raise InvalidRecommendationResponseError("AI ICP response did not contain a valid who block")

    unavailable = "Not available in provided data"
    normalized_who = {
        key: str(who.get(key)).strip()
        if isinstance(who.get(key), str) and who[key].strip()
        else unavailable
        for key in ("age_band", "motivation", "occasion", "evidence")
    }
    behaviour_value = payload.get("behaviour")
    behaviour = (
        behaviour_value.strip()
        if isinstance(behaviour_value, str) and behaviour_value.strip()
        else unavailable
    )
    raw_channels = payload.get("best_channels")
    raw_avoid = payload.get("what_not_to_do")
    if not isinstance(raw_channels, list):
        raise InvalidRecommendationResponseError("AI ICP response is missing its core channel profile")

    allowed_channels = {
        str(row.get("channel") or "").strip().casefold(): str(row.get("channel") or "").strip()
        for row in channels
        if str(row.get("channel") or "").strip()
    }
    normalized_channels = []
    for item in raw_channels[:3]:
        if not isinstance(item, dict):
            continue
        requested = str(item.get("channel") or "").strip()
        channel = allowed_channels.get(requested.casefold())
        if not channel:
            continue
        raw_why = item.get("why")
        why = raw_why.strip() if isinstance(raw_why, str) and raw_why.strip() else unavailable
        normalized_channels.append({"channel": channel, "why": why})
    if not normalized_channels:
        raise InvalidRecommendationResponseError("AI ICP response did not identify a supported channel")

    source_names = {
        str(row.get("campaign") or row.get("name") or "").strip().casefold()
        for row in campaigns
        if str(row.get("campaign") or row.get("name") or "").strip()
    }
    source_names.update(allowed_channels)
    evidence = normalized_who["evidence"]
    if evidence != unavailable and (
        not evidence.casefold().startswith("based on: ")
        or not any(
            name in evidence.casefold() for name in source_names
        )
    ):
        normalized_who["evidence"] = unavailable

    avoid = (
        [
            item.strip()
            for item in raw_avoid
            if isinstance(item, str) and item.strip()
        ][:3]
        if isinstance(raw_avoid, list)
        else []
    )
    avoid.extend([unavailable] * (3 - len(avoid)))

    return {
        "who": normalized_who,
        "behaviour": behaviour,
        "best_channels": normalized_channels,
        "what_not_to_do": avoid,
    }


def _has_customer_attribute(insights: Any, aliases: set[str]) -> bool:
    if isinstance(insights, dict):
        for key, value in insights.items():
            normalized_key = "".join(character for character in str(key).casefold() if character.isalnum())
            if normalized_key in aliases and value is not None and value != "":
                return True
            if _has_customer_attribute(value, aliases):
                return True
    elif isinstance(insights, list):
        return any(_has_customer_attribute(item, aliases) for item in insights)
    return False


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _extract_channel_breakdown(insights: Any) -> list[dict[str, Any]]:
    if isinstance(insights, list):
        return [row for row in insights if isinstance(row, dict)]
    if not isinstance(insights, dict):
        return []

    for key in ("channel_breakdown", "channels", "data"):
        value = insights.get(key)
        if isinstance(value, list):
            return [row for row in value if isinstance(row, dict)]

    nested = insights.get("insights")
    if isinstance(nested, (dict, list)):
        return _extract_channel_breakdown(nested)
    return []


def _extract_kpis(insights: Any) -> dict[str, Any]:
    if not isinstance(insights, dict):
        return {}
    kpis = insights.get("kpis")
    if isinstance(kpis, dict):
        return kpis
    nested = insights.get("insights")
    if isinstance(nested, dict) and isinstance(nested.get("kpis"), dict):
        return nested["kpis"]
    if any(key in insights for key in ("roi", "total_spend", "ctr")):
        return insights
    return {}


def _optional_float(row: dict[str, Any], key: str) -> float | None:
    if key not in row or row[key] is None:
        return None
    try:
        number = float(row[key])
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _extract_campaign_breakdown(insights: Any) -> list[dict[str, Any]]:
    if not isinstance(insights, dict):
        return []
    for key in ("campaign_breakdown", "top_campaigns"):
        rows = insights.get(key)
        if isinstance(rows, list):
            return [row for row in rows if isinstance(row, dict)]
    nested = insights.get("insights")
    if isinstance(nested, dict):
        return _extract_campaign_breakdown(nested)
    return []


def _build_metrics_context(
    insights: Any,
) -> tuple[
    dict[str, Any],
    dict[str, dict[str, Any]],
    dict[tuple[str, str], dict[str, Any]],
]:
    channels: list[dict[str, Any]] = []
    channel_metrics: dict[str, dict[str, Any]] = {}

    for row in _extract_channel_breakdown(insights):
        name = str(row.get("channel") or row.get("name") or "").strip()
        if not name:
            continue
        metrics = {
            key: value
            for key in ("spend", "revenue", "roi", "conversions", "clicks")
            if (value := _optional_float(row, key)) is not None
        }
        spend = metrics.get("spend")
        revenue = metrics.get("revenue")
        if "roi" not in metrics and spend is not None and revenue is not None and spend > 0:
            metrics["roi"] = ((revenue - spend) / spend) * 100
        if "campaign_id" in row and row["campaign_id"] is not None:
            metrics["campaign_id"] = str(row["campaign_id"])
        channels.append({"channel": name, **metrics})
        channel_metrics[name.casefold()] = metrics

    kpis = _extract_kpis(insights)
    context: dict[str, Any] = {
        "kpis": {
            key: value
            for key in (
                "total_spend",
                "total_revenue",
                "total_conversions",
                "total_clicks",
                "total_impressions",
                "roi",
                "ctr",
                "cpc",
                "cost_per_conversion",
            )
            if (value := _optional_float(kpis, key)) is not None
        },
        "channels": channels,
    }

    campaign_metrics: dict[tuple[str, str], dict[str, Any]] = {}
    campaigns = []
    for row in _extract_campaign_breakdown(insights):
        name = str(row.get("campaign") or row.get("name") or "").strip()
        channel = str(row.get("channel") or "").strip()
        if not name or not channel:
            continue
        metrics = {
            key: value
            for key in ("spend", "revenue", "roi", "conversions", "clicks")
            if (value := _optional_float(row, key)) is not None
        }
        spend = metrics.get("spend")
        revenue = metrics.get("revenue")
        if "roi" not in metrics and spend is not None and revenue is not None and spend > 0:
            metrics["roi"] = ((revenue - spend) / spend) * 100
        campaign_id = row.get("campaign_id")
        if campaign_id is not None:
            metrics["campaign_id"] = str(campaign_id)
        campaign = {"campaign": name, "channel": channel, **metrics}
        campaigns.append(campaign)
        campaign_metrics[(name.casefold(), channel.casefold())] = campaign

    if campaigns:
        context["campaign_breakdown"] = campaigns

    if isinstance(insights, dict):
        raw = insights.get("insights")
        for key, limit in (("top_campaigns", 5), ("daily_trend", 14), ("insights_text", 5)):
            value = insights.get(key)
            if value is None and isinstance(raw, dict):
                value = raw.get(key)
            if isinstance(value, list):
                context[key] = value[:limit]

    if not channels and not context["kpis"]:
        raise ValueError("No marketing metrics available to generate recommendations")
    return context, channel_metrics, campaign_metrics


def _get_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RecommendationUnavailableError("GEMINI_API_KEY is not configured")
    if genai is None:
        raise RecommendationUnavailableError("The Google Gen AI package is not installed")
    try:
        return genai.Client(api_key=api_key)
    except Exception as exc:
        raise RecommendationUnavailableError("Could not initialize the AI provider") from exc


def _recommendation_prompt(
    context: dict[str, Any],
    invalid_channel: str | None = None,
    market: str | None = None,
    brand_context: str | None = None,
) -> str:
    metrics_json = json.dumps(context, ensure_ascii=False, allow_nan=False)
    allowed_channels = [
        row["channel"]
        for row in context["channels"]
        if isinstance(row, dict) and isinstance(row.get("channel"), str)
    ] or ["All"]
    retry_instruction = ""
    if invalid_channel is not None:
        retry_instruction = (
            f"\nYour previous response used the unknown channel {invalid_channel!r}. "
            f"Regenerate the full response using only these allowed channel names: "
            f"{json.dumps(allowed_channels, ensure_ascii=False)}."
        )

    market_label = (market or "Unspecified market").strip() or "Unspecified market"
    brand_block = (brand_context or "").strip()
    if not brand_block:
        brand_block = (
            "Brand: Maison Allelique. Ultra-luxury niche fragrance house. "
            "No discounting. No mass marketing. Protect exclusivity, selective distribution, and VIP clienteling."
        )
    requested_count = min(MAX_RECOMMENDATIONS, max(1, len(context["channels"])))

    return f"""You are a senior luxury marketing strategist for Maison Allelique.

BRAND CONTEXT (must follow):
{brand_block}
- Maison Allelique is an ultra-luxury fragrance house.
- NEVER suggest discounting, promotions, coupons, price cuts, or mass marketing.
- Prioritize exclusivity, selective distribution, VIP clienteling, private appointments, and curated experiences.

MARKET:
{market_label}

MANDATORY RULES:
- Every recommendation must reference the selected market's specific context/channel realities (from the brand/market context above) and must respect Maison Allelique brand rules.
- Reference concrete market touchpoints named in the market context when relevant (for example Harrods / UK VIP clienteling for UK London; Xiaohongshu, gifting, Tier-1 for China).
- Reject/avoid any recommendation that suggests discounts, promotions, coupons, broad mass-media blasts, or mass-market tactics.
- Use only the supplied metrics for performance evidence; do not recalculate KPIs or invent benchmarks/causes/predicted revenue.

TASK:
Generate {requested_count} DISTINCT recommendations using only the supplied metrics. Each must use a DIFFERENT channel or a DIFFERENT campaign. NEVER reuse the same ROI, spend, and conversions with a different title. If only 1 distinct opportunity exists, return only 1.
Return a JSON object with one key, "recommendations", containing up to {requested_count} recommendations.
Each item must contain: title, description, priority, channel, impact, effort, action, reason; include campaign and campaign_id when using campaign-level evidence.
priority, impact, and effort must each be exactly High, Medium, or Low.
The only allowed channel names are: {json.dumps(allowed_channels, ensure_ascii=False)}. Use one exactly as written.
Use campaign names and campaign_id values only from campaign_breakdown. When using campaign-level evidence, cite that campaign and use only its own figures. Otherwise use the selected channel's own figures. Never copy top-channel figures onto another recommendation.
If there are no channel rows, use "All".
Ground each reason in the supplied figures. Do not invent benchmarks, causes, or predicted percentages/revenue.
Do not return a recommendation unless the data supports a specific action. Return an empty array if no action is justified.
{retry_instruction}

Supplied metrics:
{metrics_json}
"""


def _parse_recommendations(
    response_text: str,
    channel_metrics: dict[str, dict[str, Any]],
    channel_names: dict[str, str],
    campaign_metrics: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    try:
        payload = json.loads(response_text)
    except (TypeError, json.JSONDecodeError) as exc:
        raise InvalidRecommendationResponseError("AI response was not valid JSON") from exc

    raw_recommendations = (
        payload.get("recommendations") if isinstance(payload, dict) else None
    )
    if not isinstance(raw_recommendations, list):
        raise InvalidRecommendationResponseError("AI response did not contain a recommendations list")
    if len(raw_recommendations) > MAX_RECOMMENDATIONS:
        raise InvalidRecommendationResponseError("AI returned too many recommendations")

    recommendations: list[dict[str, Any]] = []
    for item in raw_recommendations:
        if not isinstance(item, dict):
            raise InvalidRecommendationResponseError("AI returned an invalid recommendation")

        channel = str(item.get("channel") or "").strip()
        normalized_channel = channel.casefold()
        metrics = channel_metrics.get(normalized_channel)
        if metrics is None and not (not channel_metrics and channel.casefold() == "all"):
            raise UnknownRecommendationChannelError(channel)
        campaign_name = str(item.get("campaign") or "").strip()
        if campaign_name:
            metrics = (campaign_metrics or {}).get(
                (campaign_name.casefold(), normalized_channel)
            )
            if metrics is None:
                raise InvalidRecommendationResponseError(
                    "AI recommendation used an unsupported campaign"
                )
            channel = str(metrics["channel"])

        text_fields = ("title", "description", "action", "reason")
        normalized = {
            key: str(item.get(key) or "").strip()
            for key in text_fields
        }
        if not all(normalized.values()):
            raise InvalidRecommendationResponseError("AI recommendation is missing required text")

        levels = {
            key: str(item.get(key) or "").strip().title()
            for key in ("priority", "impact", "effort")
        }
        if any(value not in ALLOWED_LEVELS for value in levels.values()):
            raise InvalidRecommendationResponseError("AI recommendation has an invalid priority or effort")

        recommendation = {
            "id": f"rec-{len(recommendations) + 1}",
            **normalized,
            **levels,
            "channel": channel_names.get(channel.casefold(), "All"),
        }
        if campaign_name:
            recommendation["campaign"] = str(metrics["campaign"])
            if metrics.get("campaign_id") is not None:
                recommendation["campaign_id"] = metrics["campaign_id"]
        if metrics is not None:
            recommendation.update(
                {
                    key: value
                    for key, value in metrics.items()
                    if key not in {"campaign", "channel", "campaign_id"}
                }
            )
        recommendations.append(recommendation)

    recommendations.sort(
        key=lambda item: PRIORITY_ORDER[item["priority"]],
    )
    return deduplicate_recommendations(recommendations)[:max(1, len(channel_metrics))]


def _dedupe_number(value: Any) -> float | str | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value).strip().casefold()
    return round(number, 8) if math.isfinite(number) else None


def deduplicate_recommendations(
    recommendations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep only recommendations with distinct channel/campaign performance evidence."""
    deduplicated = []
    seen: dict[tuple[Any, ...], list[str | None]] = {}
    for recommendation in recommendations:
        if not isinstance(recommendation, dict):
            continue
        campaign_identity = recommendation.get("campaign_id") or recommendation.get("campaign")
        base_key = (
            str(recommendation.get("channel") or "").strip().casefold(),
            _dedupe_number(recommendation.get("roi")),
            _dedupe_number(recommendation.get("spend")),
            _dedupe_number(recommendation.get("conversions")),
        )
        identity = (
            str(campaign_identity).strip().casefold()
            if campaign_identity is not None
            else None
        )
        previous_identities = seen.setdefault(base_key, [])
        if any(
            previous is None or identity is None or previous == identity
            for previous in previous_identities
        ):
            continue
        previous_identities.append(identity)
        item = dict(recommendation)
        item["id"] = f"rec-{len(deduplicated) + 1}"
        deduplicated.append(item)
    return deduplicated


def has_multiple_recommendation_channels(insights: Any) -> bool:
    return recommendation_opportunity_count(insights) > 1


def recommendation_opportunity_count(insights: Any) -> int:
    channel_names = {
        str(row.get("channel") or row.get("name") or "").strip().casefold()
        for row in _extract_channel_breakdown(insights)
        if str(row.get("channel") or row.get("name") or "").strip()
    }
    return min(MAX_RECOMMENDATIONS, max(1, len(channel_names)))


def generate_recommendations(
    insights: dict,
    market: str | None = None,
    brand_context: str | None = None,
) -> list[dict[str, Any]]:
    """Ask the configured LLM to produce recommendations grounded in analysis metrics."""
    context, channel_metrics, campaign_metrics = _build_metrics_context(insights)
    channel_names = {
        row["channel"].casefold(): row["channel"]
        for row in context["channels"]
    }

    if brand_context is None:
        try:
            from brand_context import get_brand_context
        except ImportError:  # pragma: no cover
            try:
                from app.brand_context import get_brand_context  # type: ignore
            except ImportError:
                get_brand_context = None
        if get_brand_context is not None:
            brand_context = get_brand_context(market)

    client = _get_client()

    def request_response(prompt: str) -> str:
        try:
            response = client.interactions.create(
                model=os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL,
                input=prompt,
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": RECOMMENDATION_RESPONSE_SCHEMA,
                },
            )
        except Exception as exc:
            raise RecommendationUnavailableError(
                "The AI provider could not generate recommendations"
            ) from exc

        response_text = getattr(response, "output_text", None)
        if not isinstance(response_text, str) or not response_text.strip():
            raise InvalidRecommendationResponseError("AI provider returned an empty response")
        return response_text

    try:
        response_text = request_response(
            _recommendation_prompt(
                context,
                market=market,
                brand_context=brand_context,
            )
        )
        return _parse_recommendations(
            response_text,
            channel_metrics,
            channel_names,
            campaign_metrics,
        )
    except UnknownRecommendationChannelError as exc:
        response_text = request_response(
            _recommendation_prompt(
                context,
                invalid_channel=exc.channel,
                market=market,
                brand_context=brand_context,
            )
        )
        return _parse_recommendations(
            response_text,
            channel_metrics,
            channel_names,
            campaign_metrics,
        )


def generate_icp_profile(
    insights: dict[str, Any],
    market: str,
    brand_context: str,
) -> dict[str, Any]:
    """Generate an evidence-grounded, market-specific ICP from an existing analysis."""
    try:
        context, _channel_metrics, _campaign_metrics = _build_metrics_context(insights)
    except ValueError as exc:
        raise InsufficientICPDataError(
            "Insufficient data to define ICP for this market"
        ) from exc
    metric_names = {
        "spend",
        "revenue",
        "roi",
        "conversions",
        "clicks",
        "total_spend",
        "total_revenue",
        "total_conversions",
        "total_clicks",
    }
    channel_rows = _extract_channel_breakdown(insights)
    kpis = _extract_kpis(insights)
    has_metric = any(
        key in row and row.get(key) is not None
        for row in channel_rows
        for key in metric_names
    ) or any(key in kpis and kpis.get(key) is not None for key in metric_names)
    if not context["channels"] or not has_metric:
        raise InsufficientICPDataError("Insufficient data to define ICP for this market")

    client = _get_client()
    profile = None
    for attempt in range(2):
        try:
            response = client.interactions.create(
                model=os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL,
                input=_build_icp_prompt(
                    context,
                    market,
                    brand_context,
                    strict_json=attempt == 1,
                ),
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": ICP_RESPONSE_SCHEMA,
                },
            )
        except Exception as exc:
            raise RecommendationUnavailableError(
                "The AI provider could not generate an ICP"
            ) from exc

        response_text = getattr(response, "output_text", None)
        try:
            if not isinstance(response_text, str) or not response_text.strip():
                raise InvalidRecommendationResponseError(
                    "AI provider returned an empty ICP response"
                )
            profile = _parse_icp_response(
                response_text,
                context["channels"],
                context.get("top_campaigns", []),
            )
            break
        except InvalidRecommendationResponseError as exc:
            logger.warning(
                "ICP response validation failed on attempt %d/2: %s; raw output=%r",
                attempt + 1,
                exc,
                _redact_icp_log_output(response_text),
            )
            if attempt == 1:
                raise

    if profile is None:
        raise InvalidRecommendationResponseError("AI provider returned an unusable ICP")

    who = profile["who"]
    if not _has_customer_attribute(
        insights,
        {"age", "ageband", "agerange", "customerage", "customerageband"},
    ):
        who["age_band"] = "Not available in supplied dataset; customer age was not measured."
    for field, aliases in (
        (
            "motivation",
            {"motivation", "motives", "purchasemotivation", "buyingmotivation"},
        ),
        (
            "occasion",
            {"occasion", "purchaseoccasion", "buyingoccasion"},
        ),
    ):
        if not _has_customer_attribute(insights, aliases):
            value = who[field]
            if not any(term in value.casefold() for term in ("hypothesis", "not available", "not measured")):
                who[field] = (
                    f"Strategic hypothesis, not measured in the supplied dataset: {value}"
                )
    if not _has_customer_attribute(
        insights,
        {"behaviour", "behavior", "purchasebehaviour", "purchasebehavior", "customerjourney"},
    ):
        behaviour = profile["behaviour"]
        if not any(
            marker in behaviour.casefold()
            for marker in ("hypothesis", "not measured", "not available")
        ):
            profile["behaviour"] = (
                "Strategic hypothesis based on market context, not directly measured: "
                f"{behaviour}"
            )
    return {
        "success": True,
        "status": "generated",
        "market": market,
        **profile,
    }
