import os
from typing import Any

try:
    import google.generativeai as genai
except Exception:  # pragma: no cover - optional dependency/runtime
    genai = None


PRIORITY_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _rec(
    rec_id: str,
    *,
    title: str,
    description: str,
    priority: str,
    channel: str,
    impact: str,
    effort: str,
    action: str,
    reason: str,
    roi: float = 0.0,
) -> dict[str, Any]:
    return {
        "id": rec_id,
        "title": title,
        "description": description,
        "priority": priority,
        "channel": channel,
        "impact": impact,
        "effort": effort,
        "action": action,
        "reason": reason,
        "_roi": roi,  # internal sort aid; stripped before returning
    }


def _extract_channel_breakdown(insights: Any) -> list[dict[str, Any]]:
    """Accept flexible input shapes and extract channel rows."""
    if isinstance(insights, list):
        # Could be a raw channel_breakdown list
        return [x for x in insights if isinstance(x, dict)]

    if not isinstance(insights, dict):
        return []

    # Common shapes:
    # - full analyze response: {kpis, channel_breakdown, ...}
    # - {insights: {...}} wrapper
    # - {channels: [...]}
    # - {data: [...]}
    # - {channel_breakdown: [...]}
    for key in ("channel_breakdown", "channels", "data"):
        val = insights.get(key)
        if isinstance(val, list):
            return [x for x in val if isinstance(x, dict)]

    # Nested wrapper: {"insights": {"channel_breakdown": ...}}
    nested = insights.get("insights")
    if isinstance(nested, dict):
        return _extract_channel_breakdown(nested)
    if isinstance(nested, list):
        return [x for x in nested if isinstance(x, dict)]

    return []


def _extract_kpis(insights: Any) -> dict[str, Any]:
    if not isinstance(insights, dict):
        return {}
    kpis = insights.get("kpis")
    if isinstance(kpis, dict):
        return kpis
    nested = insights.get("insights")
    if isinstance(nested, dict):
        kpis = nested.get("kpis")
        if isinstance(kpis, dict):
            return kpis
    # Sometimes the insights object itself is KPI-like
    if "roi" in insights or "total_spend" in insights or "ctr" in insights:
        return insights
    return {}


def _get_gemini_model():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or genai is None:
        return None
    try:
        genai.configure(api_key=api_key)
        return genai.GenerativeModel("gemini-1.5-flash")
    except Exception:
        return None


def _gemini_reason(model: Any, *, channel: str, roi: float, action: str, fallback: str) -> str:
    if model is None:
        return fallback
    try:
        prompt = (
            f"Write 1 line human-readable reason why {channel} with ROI {roi}% should {action}. "
            "Keep it short, business tone."
        )
        response = model.generate_content(prompt)
        text = (getattr(response, "text", None) or "").strip()
        return text or fallback
    except Exception:
        return fallback


def generate_recommendations(insights: dict) -> list[dict[str, Any]]:
    """Generate prioritized per-channel recommendations from insights output."""
    channel_breakdown = _extract_channel_breakdown(insights)
    kpis = _extract_kpis(insights)

    recommendations: list[dict[str, Any]] = []
    counter = 1

    def next_id() -> str:
        nonlocal counter
        rec_id = f"rec-{counter}"
        counter += 1
        return rec_id

    # Per-channel rules - loop over EVERY channel
    for ch in channel_breakdown:
        channel = str(ch.get("channel") or ch.get("name") or "Unknown")
        spend = _to_float(ch.get("spend"), 0.0)
        revenue = _to_float(ch.get("revenue"), 0.0)
        roi = _to_float(ch.get("roi"), 0.0)
        clicks = _to_float(ch.get("clicks"), 0.0)
        conversions = _to_float(ch.get("conversions"), 0.0)

        # a) High ROI - scale
        if roi >= 300:
            recommendations.append(
                _rec(
                    next_id(),
                    title=f"Increase budget for {channel}",
                    description=(
                        f"{channel} is delivering exceptional returns. "
                        f"Scaling budget can compound revenue growth."
                    ),
                    priority="High",
                    channel=channel,
                    impact="High",
                    effort="Low",
                    action=f"Increase budget by 20-30% for {channel}",
                    reason=(
                        f"{channel} has ROI {roi}% with spend ${spend} - "
                        f"highest return, scaling will increase revenue"
                    ),
                    roi=roi,
                )
            )

        # b) Low ROI - reduce/pause
        elif roi < 100:
            recommendations.append(
                _rec(
                    next_id(),
                    title=f"Reduce spend on {channel}",
                    description=(
                        f"{channel} is underperforming relative to spend. "
                        f"Reducing budget limits downside while you optimize."
                    ),
                    priority="High",
                    channel=channel,
                    impact="High",
                    effort="Medium",
                    action=f"Reduce budget by 30-50% or pause low-performing campaigns in {channel}",
                    reason=(
                        f"{channel} ROI is only {roi}% - spending ${spend} for ${revenue} revenue"
                    ),
                    roi=roi,
                )
            )

        # c) Average ROI - optimize
        elif 100 <= roi < 200:
            recommendations.append(
                _rec(
                    next_id(),
                    title=f"Optimize {channel} targeting",
                    description=(
                        f"{channel} shows moderate ROI. Targeted optimization can lift returns."
                    ),
                    priority="Medium",
                    channel=channel,
                    impact="Medium",
                    effort="Medium",
                    action="Test new creatives / audiences",
                    reason=f"{channel} ROI {roi}% is average - optimization can improve it",
                    roi=roi,
                )
            )

        # 200 <= roi < 300: strong but below the "scale hard" threshold.
        # Give an actionable recommendation so the channel is not ignored.
        else:  # 200 <= roi < 300
            recommendations.append(
                _rec(
                    next_id(),
                    title=f"Scale up {channel} gradually",
                    description=(
                        f"{channel} has strong ROI. Gradual scaling can grow revenue with controlled risk."
                    ),
                    priority="High",
                    channel=channel,
                    impact="High",
                    effort="Low",
                    action=f"Increase budget by 10-20% for {channel}",
                    reason=(
                        f"{channel} has ROI {roi}% with spend ${spend} - strong return, scaling is recommended"
                    ),
                    roi=roi,
                )
            )

        # d) Low conversion rate
        if clicks > 0 and (conversions / clicks) < 0.02:
            conv_rate = (conversions / clicks) * 100
            recommendations.append(
                _rec(
                    next_id(),
                    title=f"Improve landing page for {channel}",
                    description=(
                        f"{channel} is driving clicks but converting poorly. "
                        f"Landing page and offer improvements can lift conversions."
                    ),
                    priority="Medium",
                    channel=channel,
                    impact="Medium",
                    effort="Medium",
                    action=f"Review and optimize landing page experience for {channel} traffic",
                    reason=(
                        f"{channel} conversion rate is {conv_rate:.2f}% ({conversions} conversions from {clicks} clicks)"
                    ),
                    roi=roi,
                )
            )

    # If no channel breakdown but KPIs exist, generate at least 1 KPI-based recommendation.
    if not channel_breakdown and kpis:
        overall_roi = _to_float(kpis.get("roi"), 0.0)
        ctr = _to_float(kpis.get("ctr"), 0.0)
        cpc = _to_float(kpis.get("cpc"), 0.0)
        cost_per_conversion = _to_float(kpis.get("cost_per_conversion"), 0.0)
        total_spend = _to_float(kpis.get("total_spend"), 0.0)
        total_revenue = _to_float(kpis.get("total_revenue"), 0.0)

        if overall_roi < 100:
            recommendations.append(
                _rec(
                    next_id(),
                    title="Reduce overall spend",
                    description="Overall ROI is below target. Tighten spend while improving efficiency.",
                    priority="High",
                    channel="All",
                    impact="High",
                    effort="Medium",
                    action="Reduce budget by 20-30% across underperforming campaigns",
                    reason=f"Overall ROI is only {overall_roi}% - spending ${total_spend} for ${total_revenue} revenue",
                    roi=overall_roi,
                )
            )
        elif overall_roi >= 300:
            recommendations.append(
                _rec(
                    next_id(),
                    title="Scale overall budget",
                    description="Overall ROI is strong. Scaling can increase total revenue.",
                    priority="High",
                    channel="All",
                    impact="High",
                    effort="Low",
                    action="Increase total budget by 20-30%",
                    reason=f"Overall ROI is {overall_roi}% with spend ${total_spend} - strong return",
                    roi=overall_roi,
                )
            )
        else:
            recommendations.append(
                _rec(
                    next_id(),
                    title="Optimize campaign targeting",
                    description="Overall ROI is moderate. Optimization can improve returns.",
                    priority="Medium",
                    channel="All",
                    impact="Medium",
                    effort="Medium",
                    action="Test new creatives / audiences across campaigns",
                    reason=f"Overall ROI {overall_roi}% is average - optimization can improve it",
                    roi=overall_roi,
                )
            )

        if ctr > 0 and ctr < 2:
            recommendations.append(
                _rec(
                    next_id(),
                    title="Improve ad creatives",
                    description="CTR is below benchmark, limiting traffic quality.",
                    priority="Medium",
                    channel="All",
                    impact="Medium",
                    effort="Medium",
                    action="Test new ad creatives and refresh messaging",
                    reason=f"CTR is low at {ctr}%",
                    roi=overall_roi,
                )
            )

        if cpc > 100:
            recommendations.append(
                _rec(
                    next_id(),
                    title="Optimize targeting to reduce CPC",
                    description="High CPC is reducing efficiency.",
                    priority="Medium",
                    channel="All",
                    impact="Medium",
                    effort="Medium",
                    action="Refine audience targeting and bidding strategy",
                    reason=f"CPC is high at {cpc}",
                    roi=overall_roi,
                )
            )

        if cost_per_conversion > 100:
            recommendations.append(
                _rec(
                    next_id(),
                    title="Improve landing page",
                    description="Conversion efficiency is low relative to spend.",
                    priority="Medium",
                    channel="All",
                    impact="Medium",
                    effort="Medium",
                    action="Optimize landing page UX and conversion funnel",
                    reason=f"Cost per conversion is high at {cost_per_conversion}",
                    roi=overall_roi,
                )
            )

    # Fallback only when there is truly no channel data and no KPIs
    if not recommendations:
        recommendations.append(
            _rec(
                "rec-1",
                title="Keep monitoring performance",
                description="No channel or KPI data available to generate recommendations.",
                priority="Low",
                channel="All",
                impact="Low",
                effort="Low",
                action="Continue monitoring KPIs and trends",
                reason="No analyzable data was provided",
                roi=0.0,
            )
        )

    # Optional Gemini enrichment (fallback to rule-based reason on any failure)
    model = _get_gemini_model()
    if model is not None:
        for rec in recommendations:
            fallback_reason = rec.get("reason", "")
            ai_reason = _gemini_reason(
                model,
                channel=str(rec.get("channel", "Unknown")),
                roi=_to_float(rec.get("_roi"), 0.0),
                action=str(rec.get("action", "")),
                fallback=fallback_reason,
            )
            if ai_reason:
                rec["reason"] = ai_reason
                rec["description"] = ai_reason

    # Sort: High priority first, then by ROI difference (more extreme first)
    def sort_key(r: dict[str, Any]):
        priority_rank = PRIORITY_ORDER.get(r.get("priority", "Low"), 99)
        roi = _to_float(r.get("_roi"), 0.0)
        roi_diff = abs(roi - 100)
        return (priority_rank, -roi_diff)

    recommendations.sort(key=sort_key)

    # Strip internal field
    for r in recommendations:
        r.pop("_roi", None)

    return recommendations
