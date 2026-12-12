from typing import Any


PRIORITY_ORDER = {"High": 0, "Medium": 1, "Low": 2}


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
    }


def generate_recommendations(insights: dict) -> list[dict[str, Any]]:
    """Generate prioritized recommendations from calculate_insights() output."""
    kpis = insights.get("kpis", {}) or {}
    channel_breakdown = insights.get("channel_breakdown", []) or []
    top_campaigns = insights.get("top_campaigns", []) or []

    recommendations: list[dict[str, Any]] = []
    counter = 1

    def next_id() -> str:
        nonlocal counter
        rec_id = f"rec-{counter}"
        counter += 1
        return rec_id

    # Rule 1: Any channel ROI < 50% (includes negative ROI)
    for ch in channel_breakdown:
        roi = float(ch.get("roi", 0) or 0)
        channel = str(ch.get("channel", "Unknown"))
        if roi < 50:
            is_negative = roi < 0
            recommendations.append(
                _rec(
                    next_id(),
                    title=f"Pause or reduce spend on {channel}",
                    description=(
                        f"{channel} is losing money with negative ROI."
                        if is_negative
                        else f"{channel} has low ROI and may be underperforming."
                    ),
                    priority="High",
                    channel=channel,
                    impact="High",
                    effort="Low",
                    action="Reduce budget by 30%",
                    reason=f"ROI is {roi}% which is below target",
                )
            )

    # Rule 2: Any channel ROI > 200%
    for ch in channel_breakdown:
        roi = float(ch.get("roi", 0) or 0)
        channel = str(ch.get("channel", "Unknown"))
        if roi > 200:
            recommendations.append(
                _rec(
                    next_id(),
                    title=f"Scale up {channel}",
                    description=f"{channel} is delivering strong returns and can absorb more budget.",
                    priority="High",
                    channel=channel,
                    impact="High",
                    effort="Low",
                    action="Increase budget by 20%",
                    reason=f"High ROI of {roi}% indicates efficient performance",
                )
            )

    # Rule 3: Overall CTR < 2%
    ctr = float(kpis.get("ctr", 0) or 0)
    if ctr < 2:
        recommendations.append(
            _rec(
                next_id(),
                title="Improve ad creatives",
                description="Overall click-through rate is below the 2% benchmark.",
                priority="Medium",
                channel="All",
                impact="Medium",
                effort="Medium",
                action="Test new ad creatives and refresh messaging",
                reason=f"CTR is low at {ctr}%",
            )
        )

    # Rule 4: CPC > 100
    cpc = float(kpis.get("cpc", 0) or 0)
    if cpc > 100:
        recommendations.append(
            _rec(
                next_id(),
                title="Optimize targeting to reduce CPC",
                description="Cost per click is high, which may be reducing efficiency.",
                priority="Medium",
                channel="All",
                impact="Medium",
                effort="Medium",
                action="Refine audience targeting and bidding strategy",
                reason=f"CPC is high at {cpc}",
            )
        )

    # Rule 5: Top campaign exists
    if top_campaigns:
        top = top_campaigns[0]
        campaign_name = str(top.get("campaign", "top campaign"))
        campaign_channel = str(top.get("channel", "Unknown"))
        recommendations.append(
            _rec(
                next_id(),
                title=f"Double down on {campaign_name}",
                description=f"{campaign_name} is the top revenue-generating campaign.",
                priority="Low",
                channel=campaign_channel,
                impact="High",
                effort="Medium",
                action="Duplicate winning campaign and scale its budget",
                reason="Top revenue campaign",
            )
        )

    # Rule 6: Cost per conversion high
    cost_per_conversion = float(kpis.get("cost_per_conversion", 0) or 0)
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
            )
        )

    # Default if no rules matched
    if not recommendations:
        recommendations.append(
            _rec(
                "rec-1",
                title="Keep monitoring performance",
                description="No major issues detected based on current thresholds.",
                priority="Low",
                channel="All",
                impact="Low",
                effort="Low",
                action="Continue monitoring KPIs and trends",
                reason="Current performance is within expected ranges",
            )
        )

    # Sort: High first, then Medium, then Low (stable within same priority)
    recommendations.sort(key=lambda r: PRIORITY_ORDER.get(r.get("priority", "Low"), 99))
    return recommendations
