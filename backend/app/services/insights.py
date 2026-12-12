import os

import pandas as pd

try:
    import google.generativeai as genai
except Exception:  # pragma: no cover - optional dependency/runtime
    genai = None


def _safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator) / float(denominator)


def _round2(value: float) -> float:
    return round(float(value) + 1e-12, 2)


def _native(value):
    """Convert numpy/pandas scalars to native Python types."""
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and pd.isna(value):
        return 0.0
    return value


def _get_gemini_model():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or genai is None:
        return None
    try:
        genai.configure(api_key=api_key)
        return genai.GenerativeModel("gemini-1.5-flash")
    except Exception:
        return None


def _gemini_text(model, prompt: str, fallback: str) -> str:
    if model is None:
        return fallback
    try:
        response = model.generate_content(prompt)
        text = (getattr(response, "text", None) or "").strip()
        return text or fallback
    except Exception:
        return fallback


def calculate_insights(df: pd.DataFrame) -> dict:
    if df is None or df.empty:
        raise ValueError("No data available for analysis")

    data = df.copy()
    data.columns = [str(col).strip().lower() for col in data.columns]

    required = [
        "date",
        "campaign",
        "channel",
        "spend",
        "revenue",
        "clicks",
        "conversions",
        "impressions",
    ]
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    for col in ["spend", "revenue", "clicks", "conversions", "impressions"]:
        data[col] = pd.to_numeric(data[col], errors="coerce").fillna(0)

    data = data.dropna(subset=["date"])
    if data.empty:
        raise ValueError("No valid dated rows available for analysis")

    total_spend = float(data["spend"].sum())
    total_revenue = float(data["revenue"].sum())
    total_conversions = float(data["conversions"].sum())
    total_clicks = float(data["clicks"].sum())
    total_impressions = float(data["impressions"].sum())

    roi = _safe_div((total_revenue - total_spend), total_spend) * 100
    ctr = _safe_div(total_clicks, total_impressions) * 100
    cpc = _safe_div(total_spend, total_clicks)
    cost_per_conversion = _safe_div(total_spend, total_conversions)

    kpis = {
        "total_spend": _round2(total_spend),
        "total_revenue": _round2(total_revenue),
        "total_conversions": _round2(total_conversions),
        "total_clicks": _round2(total_clicks),
        "total_impressions": _round2(total_impressions),
        "roi": _round2(roi),
        "ctr": _round2(ctr),
        "cpc": _round2(cpc),
        "cost_per_conversion": _round2(cost_per_conversion),
    }

    # Channel breakdown
    channel_breakdown = []
    channel_group = (
        data.groupby("channel", dropna=False)[["spend", "revenue", "conversions", "clicks"]]
        .sum()
        .reset_index()
    )
    for _, row in channel_group.iterrows():
        spend = float(row["spend"])
        revenue = float(row["revenue"])
        channel_breakdown.append(
            {
                "channel": str(row["channel"]),
                "spend": _round2(spend),
                "revenue": _round2(revenue),
                "conversions": _round2(float(row["conversions"])),
                "roi": _round2(_safe_div((revenue - spend), spend) * 100),
                "clicks": _round2(float(row["clicks"])),
            }
        )
    channel_breakdown.sort(key=lambda x: x["roi"], reverse=True)

    # Daily trend
    daily = (
        data.groupby(data["date"].dt.date)[["spend", "revenue", "conversions"]]
        .sum()
        .reset_index()
        .rename(columns={"date": "date"})
    )
    daily_trend = []
    for _, row in daily.iterrows():
        daily_trend.append(
            {
                "date": row["date"].isoformat() if hasattr(row["date"], "isoformat") else str(row["date"]),
                "spend": _round2(float(row["spend"])),
                "revenue": _round2(float(row["revenue"])),
                "conversions": _round2(float(row["conversions"])),
            }
        )
    daily_trend.sort(key=lambda x: x["date"])

    # Top campaigns (top 5 by revenue)
    campaign_agg = (
        data.groupby("campaign", dropna=False)
        .agg(
            spend=("spend", "sum"),
            revenue=("revenue", "sum"),
            channel=("channel", lambda s: s.mode().iloc[0] if not s.mode().empty else str(s.iloc[0])),
        )
        .reset_index()
    )
    campaign_agg = campaign_agg.sort_values("revenue", ascending=False).head(5)
    top_campaigns = []
    for _, row in campaign_agg.iterrows():
        spend = float(row["spend"])
        revenue = float(row["revenue"])
        top_campaigns.append(
            {
                "campaign": str(row["campaign"]),
                "channel": str(row["channel"]),
                "spend": _round2(spend),
                "revenue": _round2(revenue),
                "roi": _round2(_safe_div((revenue - spend), spend) * 100),
            }
        )

    # Insights text (3 simple strings) - rule-based defaults
    insights_text = []
    if channel_breakdown:
        best_channel = max(channel_breakdown, key=lambda x: x["roi"])
        insights_text.append(
            f"{best_channel['channel']} gives highest ROI of {best_channel['roi']}%"
        )
    else:
        insights_text.append("No channel data available to determine ROI leader.")

    if daily_trend:
        best_day = max(daily_trend, key=lambda x: x["revenue"])
        insights_text.append(
            f"Best day was {best_day['date']} with ?{best_day['revenue']} revenue"
        )
    else:
        insights_text.append("No daily trend data available.")

    if top_campaigns:
        top = top_campaigns[0]
        insights_text.append(f"Top campaign is {top['campaign']}")
    else:
        insights_text.append("No campaign data available.")

    # Optional Gemini enrichment for insights text (fallback to rule-based on any failure)
    model = _get_gemini_model()
    if model is not None:
        try:
            context = {
                "kpis": kpis,
                "top_channel": channel_breakdown[0] if channel_breakdown else None,
                "best_day": max(daily_trend, key=lambda x: x["revenue"]) if daily_trend else None,
                "top_campaign": top_campaigns[0] if top_campaigns else None,
            }
            prompt = (
                "Write exactly 3 short business-tone marketing insight lines as a plain numbered-free list separated by newlines. "
                "Use this data: " + str(context)
            )
            response = model.generate_content(prompt)
            text_out = (getattr(response, "text", None) or "").strip()
            if text_out:
                lines = [line.strip('-* 0123456789.\t') for line in text_out.splitlines() if line.strip()]
                if len(lines) >= 3:
                    insights_text = lines[:3]
        except Exception:
            pass  # keep rule-based insights_text

    return {
        "kpis": kpis,
        "channel_breakdown": channel_breakdown,
        "daily_trend": daily_trend,
        "top_campaigns": top_campaigns,
        "insights_text": insights_text,
    }
