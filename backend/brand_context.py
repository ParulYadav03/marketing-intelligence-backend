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
        "China: luxury discovery is strongly digital and social-commerce influenced (Xiaohongshu/RED, WeChat, Douyin for selective brand storytelling). "
        "Clients value prestige, gifting rituals, craftsmanship storytelling, and VIP treatment, especially in Tier-1 cities (Shanghai, Beijing, Shenzhen). "
        "Favor private clienteling, appointment-led experiences, KOL/KOC seeding with curated voices, and selective premium-platform presence; "
        "avoid mass promotions."
    ),
    "UK (London)": (
        "UK (London): sophisticated, heritage-aware luxury market with discerning niche-fragrance clientele. "
        "Key touchpoints include Harrods, Selfridges, and Mayfair/Bond Street private appointments; UK VIP clienteling and invitation-only salon experiences are critical. "
        "Favor private events, editorial credibility, selective department-store partnerships, and discreet concierge outreach; avoid mass marketing."
    ),
    "Chile": (
        "Chile: smaller, relationship-driven luxury audience concentrated around high-net-worth circles in Santiago (e.g., Vitacura/Las Condes). "
        "Trust, personal service, and exclusivity matter. "
        "Favor intimate experiences, concierge outreach, private previews, and selective brand collaborations; avoid mass marketing."
    ),
    "US": (
        "US: diverse luxury market with strong demand for personalization and premium experiences. "
        "Niche fragrance clients respond to storytelling, craftsmanship, and exclusive access in key cities (New York, Los Angeles, Miami). "
        "Favor targeted high-intent outreach, private appointments, VIP clienteling, and selective luxury-retail partnerships (e.g., Saks/Fifth Avenue-style selective presence); "
        "avoid mass marketing."
    ),
}

MARKET_ALIASES = {
    "china": "China",
    "chile": "Chile",
    "uk (london)": "UK (London)",
    "united kingdom (london)": "UK (London)",
    "united kingdom": "UK (London)",
    "uk": "UK (London)",
    "us": "US",
    "usa": "US",
    "united states": "US",
    "united states of america": "US",
}


def _normalize_market_key(market: str | None) -> str:
    return " ".join((market or "").strip().split()).casefold()


def resolve_market_name(market: str | None) -> str | None:
    """Resolve a market label/alias to a canonical market name."""
    key = _normalize_market_key(market)
    if not key:
        return None
    return MARKET_ALIASES.get(key)


def get_market_context(market: str) -> str:
    """Return market-specific guidance, with a safe fallback for unknown markets."""
    canonical = resolve_market_name(market)
    if canonical and canonical in MARKET_CONTEXTS:
        return MARKET_CONTEXTS[canonical]

    # Fallback: direct case-insensitive match on canonical keys
    key = _normalize_market_key(market)
    for name, context in MARKET_CONTEXTS.items():
        if name.casefold() == key:
            return context

    if not key:
        return "Market not specified: apply the global ultra-luxury, selective-distribution brand guardrails."

    original = " ".join((market or "").strip().split())
    return (
        f"{original}: market-specific behavior details are not configured. "
        "Apply Maison Allelique's global ultra-luxury positioning, selective distribution, "
        "exclusive experiences, and premium pricing. Never suggest discounting or mass marketing."
    )


def get_brand_context(market: str | None = None) -> str:
    """Return combined brand context and market-specific positioning."""
    market_label = resolve_market_name(market) or (" ".join((market or "").strip().split()) or "Unspecified market")
    market_context = get_market_context(market or "")
    return (
        f"Brand: {BRAND_NAME}. Ultra-luxury niche fragrance house. "
        "No discounting. No mass marketing. Protect exclusivity, selective distribution, and VIP clienteling.\n"
        f"Market: {market_label}\n"
        f"Market positioning: {market_context}"
    )
