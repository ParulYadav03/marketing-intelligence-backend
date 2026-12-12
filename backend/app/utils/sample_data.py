from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def get_sample_data() -> pd.DataFrame:
    """Return 20 rows of realistic synthetic marketing data for the last 30 days."""
    rng = np.random.default_rng(42)
    channels = ["Meta", "Google", "Email", "LinkedIn"]
    campaigns = {
        "Meta": ["Meta_Retargeting_Q2", "Meta_Prospecting_Spring"],
        "Google": ["Google_Search_Brand", "Google_Display_Remarketing"],
        "Email": ["Email_Newsletter_Promo", "Email_Abandoned_Cart"],
        "LinkedIn": ["LinkedIn_LeadGen_B2B", "LinkedIn_Brand_Awareness"],
    }

    base = {
        "Meta": {"spend": (300, 900), "cpc": (0.8, 1.8), "cvr": (0.02, 0.05), "aov": (60, 140)},
        "Google": {"spend": (400, 1200), "cpc": (1.2, 2.5), "cvr": (0.03, 0.07), "aov": (70, 160)},
        "Email": {"spend": (50, 250), "cpc": (0.1, 0.4), "cvr": (0.05, 0.12), "aov": (40, 120)},
        "LinkedIn": {"spend": (250, 800), "cpc": (2.0, 4.5), "cvr": (0.01, 0.03), "aov": (90, 220)},
    }

    end_date = datetime.now().date()
    rows = []
    for i in range(20):
        channel = channels[i % len(channels)]
        campaign = campaigns[channel][(i // len(channels)) % len(campaigns[channel])]
        date = end_date - timedelta(days=(29 - (i * 29 // 19)))  # spread over last 30 days
        b = base[channel]
        spend = round(float(rng.uniform(*b["spend"])), 2)
        cpc = float(rng.uniform(*b["cpc"]))
        clicks = max(1, int(spend / cpc))
        impressions = int(clicks * float(rng.uniform(20, 60)))
        cvr = float(rng.uniform(*b["cvr"]))
        conversions = max(0, int(clicks * cvr))
        aov = float(rng.uniform(*b["aov"]))
        revenue = round(conversions * aov, 2)
        # Ensure some rows are clearly profitable / varied
        if conversions == 0 and i % 5 == 0:
            conversions = 1
            revenue = round(aov, 2)

        rows.append(
            {
                "date": date.isoformat(),
                "campaign": campaign,
                "channel": channel,
                "spend": spend,
                "revenue": revenue,
                "clicks": clicks,
                "conversions": conversions,
                "impressions": impressions,
            }
        )

    df = pd.DataFrame(rows)
    # Ensure dtypes are friendly
    df["date"] = pd.to_datetime(df["date"])
    return df
