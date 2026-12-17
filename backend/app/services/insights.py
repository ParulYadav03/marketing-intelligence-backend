import pandas as pd

from app.utils.data_validation import (
    validate_and_convert_date_column,
    validate_and_convert_numeric_columns,
)

def _safe_div(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0:
        return None
    return float(numerator) / float(denominator)


def _round2(value: float | None) -> float | None:
    if value is None:
        return None
    return round(float(value) + 1e-12, 2)


def _roi_percentage(revenue: float, spend: float) -> float | None:
    ratio = _safe_div(revenue - spend, spend)
    return None if ratio is None else ratio * 100


def _currency_prefix(market: str | None) -> str:
    normalized_market = "".join(
        character for character in str(market or "").casefold() if character.isalnum()
    )
    if "china" in normalized_market:
        return "\u00a5"
    if "unitedkingdom" in normalized_market or normalized_market.startswith("uk") or "london" in normalized_market:
        return "\u00a3"
    if "chile" in normalized_market:
        return "$"
    if "unitedstates" in normalized_market or normalized_market in {"us", "usa", ""}:
        return "$"
    return "USD "


def _native(value):
    """Convert numpy/pandas scalars to native Python types."""
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and pd.isna(value):
        return 0.0
    return value


def calculate_insights(df: pd.DataFrame, market: str | None = None) -> dict:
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

    data = validate_and_convert_date_column(data)
    data = validate_and_convert_numeric_columns(
        data,
        ["spend", "revenue", "clicks", "conversions", "impressions"],
    )
    if data.empty:
        raise ValueError("No valid dated rows available for analysis")

    total_spend = float(data["spend"].sum())
    total_revenue = float(data["revenue"].sum())
    total_conversions = float(data["conversions"].sum())
    total_clicks = float(data["clicks"].sum())
    total_impressions = float(data["impressions"].sum())

    roi = _roi_percentage(total_revenue, total_spend)
    ctr_ratio = _safe_div(total_clicks, total_impressions)
    ctr = None if ctr_ratio is None else ctr_ratio * 100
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
                "roi": _round2(_roi_percentage(revenue, spend)),
                "clicks": _round2(float(row["clicks"])),
            }
        )
    channel_breakdown.sort(
        key=lambda item: (item["roi"] is not None, item["roi"] or 0),
        reverse=True,
    )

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
    campaign_group_columns = ["campaign"]
    if "campaign_id" in data.columns:
        campaign_group_columns.append("campaign_id")
    campaign_agg = (
        data.groupby(campaign_group_columns, dropna=False)
        .agg(
            spend=("spend", "sum"),
            revenue=("revenue", "sum"),
            conversions=("conversions", "sum"),
            channel=("channel", lambda s: s.mode().iloc[0] if not s.mode().empty else str(s.iloc[0])),
        )
        .reset_index()
    )
    campaign_detail_columns = ["campaign", "channel"]
    if "campaign_id" in data.columns:
        campaign_detail_columns.insert(1, "campaign_id")
    campaign_details = (
        data.groupby(campaign_detail_columns, dropna=False)
        .agg(
            spend=("spend", "sum"),
            revenue=("revenue", "sum"),
            conversions=("conversions", "sum"),
        )
        .reset_index()
    )
    campaign_breakdown = []
    for _, row in campaign_details.iterrows():
        spend = float(row["spend"])
        revenue = float(row["revenue"])
        campaign = {
            "campaign": str(row["campaign"]),
            "channel": str(row["channel"]),
            "spend": _round2(spend),
            "revenue": _round2(revenue),
            "conversions": _round2(float(row["conversions"])),
            "roi": _round2(_roi_percentage(revenue, spend)),
        }
        if "campaign_id" in row.index:
            campaign["campaign_id"] = str(row["campaign_id"])
        campaign_breakdown.append(campaign)

    campaign_agg = campaign_agg.sort_values("revenue", ascending=False).head(5)
    top_campaigns = []
    for _, row in campaign_agg.iterrows():
        spend = float(row["spend"])
        revenue = float(row["revenue"])
        campaign = {
            "campaign": str(row["campaign"]),
            "channel": str(row["channel"]),
            "spend": _round2(spend),
            "revenue": _round2(revenue),
            "conversions": _round2(float(row["conversions"])),
            "roi": _round2(_roi_percentage(revenue, spend)),
        }
        if "campaign_id" in row.index:
            campaign["campaign_id"] = str(row["campaign_id"])
        top_campaigns.append(campaign)

    # Insights text (3 simple strings) - rule-based defaults
    insights_text = []
    channels_with_roi = [channel for channel in channel_breakdown if channel["roi"] is not None]
    if channels_with_roi:
        best_channel = max(channels_with_roi, key=lambda channel: channel["roi"])
        insights_text.append(
            f"{best_channel['channel']} gives highest ROI of {best_channel['roi']}%"
        )
    elif channel_breakdown:
        insights_text.append("ROI is N/A (no spend).")
    else:
        insights_text.append("No channel data available to determine ROI leader.")

    if daily_trend:
        best_day = max(daily_trend, key=lambda x: x["revenue"])
        insights_text.append(
            f"Best day was {best_day['date']} with {_currency_prefix(market)}{best_day['revenue']} revenue"
        )
    else:
        insights_text.append("No daily trend data available.")

    if top_campaigns:
        top = top_campaigns[0]
        insights_text.append(f"Top campaign is {top['campaign']}")
    else:
        insights_text.append("No campaign data available.")

    return {
        "kpis": kpis,
        "channel_breakdown": channel_breakdown,
        "daily_trend": daily_trend,
        "top_campaigns": top_campaigns,
        "campaign_breakdown": campaign_breakdown,
        "insights_text": insights_text,
    }
