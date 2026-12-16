"""Maison Allelique brand context for AI-assisted marketing interpretation."""

BRAND_NAME = "Maison Allelique"

BRAND_CONTEXT = """
Maison Allelique is an ultra-luxury niche fragrance house.
- Positioning: ultra-luxury, artisanal, and rare; every touchpoint must feel exclusive and refined.
- Distribution: highly selective (flagship boutiques, curated luxury partners, private appointments); no mass distribution.
- Experiences: exclusive, high-touch experiences (private scent consultations, invitation-only events, bespoke services).
- Pricing: premium pricing that protects brand equity; never compete on price.
- Brand guardrails: never suggest discounting, promotions, coupons, mass marketing, mass-media blasts, or volume-driven tactics.
- Voice: elegant, restrained, and confident; prioritize long-term brand desirability over short-term volume.
""".strip()

MARKET_CONTEXTS = {
    "China": (
        "China: luxury discovery is strongly digital and social-commerce influenced; "
        "clients value prestige, gifting, craftsmanship storytelling, and VIP treatment. "
        "Favor private-clienteling, appointment-led experiences, and selective presence on premium platforms; "
        "avoid mass promotions."
    ),
    "UK (London)": (
        "UK (London): sophisticated, heritage-aware luxury market with discerning niche-fragrance clientele; "
        "values discretion, curation, and in-person boutique experiences. "
        "Favor private events, editorial credibility, and selective partnerships; avoid mass marketing."
    ),
    "Chile": (
        "Chile: smaller, relationship-driven luxury audience concentrated around high-net-worth circles; "
        "trust, personal service, and exclusivity matter. "
        "Favor intimate experiences, concierge outreach, and selective brand collaborations; avoid mass marketing."
    ),
    "US": (
        "US: diverse luxury market with strong demand for personalization and premium experiences; "
        "niche fragrance clients respond to storytelling, craftsmanship, and exclusive access. "
        "Favor targeted high-intent outreach, private appointments, and selective partnerships; avoid mass marketing."
    ),
}


def get_market_context(market: str) -> str:
    """Return market-specific guidance, with a safe fallback for unknown markets."""
    if not market:
        return "Market not specified: apply the global ultra-luxury, selective-distribution brand guardrails."
    market_key = market.strip()
    # Exact match first
    if market_key in MARKET_CONTEXTS:
        return MARKET_CONTEXTS[market_key]
    # Case-insensitive match
    lowered = market_key.casefold()
    for name, context in MARKET_CONTEXTS.items():
        if name.casefold() == lowered:
            return context
    return (
        f"{market_key}: market-specific behavior details are not configured. "
        "Apply Maison Allelique's global ultra-luxury positioning, selective distribution, "
        "exclusive experiences, and premium pricing. Never suggest discounting or mass marketing."
    )
