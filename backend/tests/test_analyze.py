from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


SAMPLE_DATA = [
    {
        "date": "2026-04-01",
        "campaign": "Spring Sale",
        "channel": "Meta",
        "spend": 500,
        "revenue": 1200,
        "clicks": 300,
        "conversions": 20,
        "impressions": 10000,
    },
    {
        "date": "2026-04-02",
        "campaign": "Spring Sale",
        "channel": "Meta",
        "spend": 450,
        "revenue": 900,
        "clicks": 280,
        "conversions": 15,
        "impressions": 9500,
    },
    {
        "date": "2026-04-03",
        "campaign": "Brand Search",
        "channel": "Google",
        "spend": 700,
        "revenue": 2100,
        "clicks": 400,
        "conversions": 35,
        "impressions": 12000,
    },
    {
        "date": "2026-04-04",
        "campaign": "Newsletter",
        "channel": "Email",
        "spend": 100,
        "revenue": 600,
        "clicks": 150,
        "conversions": 25,
        "impressions": 3000,
    },
]


def test_analyze_post_json_returns_200_and_kpis():
    response = client.post("/api/analyze", json={"data": SAMPLE_DATA})
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True

    kpis = body["kpis"]
    for key in [
        "total_spend",
        "total_revenue",
        "total_conversions",
        "total_clicks",
        "total_impressions",
        "roi",
        "ctr",
        "cpc",
        "cost_per_conversion",
    ]:
        assert key in kpis

    assert kpis["total_spend"] == 1750.0
    assert kpis["total_revenue"] == 4800.0
    assert kpis["total_conversions"] == 95.0
    assert isinstance(body["channel_breakdown"], list)
    assert isinstance(body["daily_trend"], list)
    assert isinstance(body["top_campaigns"], list)
    assert isinstance(body["insights_text"], list)
    assert len(body["insights_text"]) == 3


def test_analyze_processes_two_different_csvs_in_sequence():
    def csv_for(spend, revenue):
        return (
            "date,campaign,channel,spend,revenue,clicks,conversions,impressions\n"
            f"2026-04-01,Campaign,Search,{spend},{revenue},20,4,1000"
        )

    first = client.post(
        "/api/analyze",
        files={"file": ("first.csv", csv_for(100, 200).encode(), "text/csv")},
    )
    second = client.post(
        "/api/analyze",
        files={"file": ("second.csv", csv_for(700, 1400).encode(), "text/csv")},
    )

    assert first.status_code == second.status_code == 200
    assert first.json()["kpis"]["total_spend"] == 100
    assert second.json()["kpis"]["total_spend"] == 700
    assert second.json()["kpis"]["total_revenue"] == 1400


def test_analyze_normalizes_currency_formatted_csv_values():
    csv_data = (
        "date,campaign,channel,spend,revenue,clicks,conversions,impressions\n"
        '2026-04-01,China Search,Google Ads,"¥9,700","¥20,000",100,10,1000'
    )
    response = client.post(
        "/api/analyze",
        files={"file": ("sample-data.csv", csv_data.encode(), "text/csv")},
    )

    assert response.status_code == 200
    assert response.json()["kpis"]["total_spend"] == 9700
    assert response.json()["kpis"]["total_revenue"] == 20000


def test_analyze_preserves_optional_campaign_id_in_breakdown():
    response = client.post(
        "/api/analyze",
        json={
            "data": [
                {
                    **SAMPLE_DATA[0],
                    "campaign_id": "campaign-1",
                }
            ]
        },
    )

    assert response.status_code == 200
    assert response.json()["campaign_breakdown"][0]["campaign_id"] == "campaign-1"
    assert response.json()["campaign_breakdown"][0]["conversions"] == 20


def test_zero_denominators_return_null_and_describe_roi_as_unavailable():
    response = client.post(
        "/api/analyze",
        json={
            "data": [
                {
                    **SAMPLE_DATA[0],
                    "spend": 0,
                    "revenue": 500,
                    "clicks": 0,
                    "conversions": 0,
                    "impressions": 0,
                }
            ]
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["kpis"]["roi"] is None
    assert body["kpis"]["ctr"] is None
    assert body["kpis"]["cpc"] is None
    assert body["kpis"]["cost_per_conversion"] is None
    assert body["channel_breakdown"][0]["roi"] is None
    assert body["campaign_breakdown"][0]["roi"] is None
    assert any("ROI is N/A (no spend)" in item for item in body["insights_text"])


def test_zero_revenue_with_nonzero_spend_keeps_negative_one_hundred_percent_roi():
    response = client.post(
        "/api/analyze",
        json={
            "data": [
                {
                    **SAMPLE_DATA[0],
                    "spend": 100,
                    "revenue": 0,
                    "clicks": 10,
                    "conversions": 5,
                    "impressions": 100,
                }
            ]
        },
    )

    assert response.status_code == 200
    assert response.json()["kpis"]["roi"] == -100
    assert response.json()["kpis"]["cpc"] == 10
    assert response.json()["kpis"]["cost_per_conversion"] == 20


def test_analyze_insight_currency_uses_selected_market():
    expected_symbols = {
        "United States": "$",
        "United Kingdom (London)": "£",
        "China": "¥",
        "Chile": "$",
    }

    for market, symbol in expected_symbols.items():
        response = client.post(
            "/api/analyze",
            data={"market": market},
            files={
                "file": (
                    "campaign.csv",
                    (
                        "date,campaign,channel,spend,revenue,clicks,conversions,impressions\n"
                        "2026-04-01,Campaign,Search,100,500,10,5,100"
                    ).encode(),
                    "text/csv",
                )
            },
        )

        assert response.status_code == 200
        insights_text = " ".join(response.json()["insights_text"])
        assert f"{symbol}500.0 revenue" in insights_text
        assert "?500" not in insights_text


def test_analyze_sample_returns_200_and_channel_breakdown():
    response = client.get("/api/analyze/sample")
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert "kpis" in body
    assert isinstance(body["channel_breakdown"], list)
    assert len(body["channel_breakdown"]) > 0
    assert len(body["daily_trend"]) > 0


def test_analyze_empty_data_returns_400():
    response = client.post("/api/analyze", json={"data": []})
    assert response.status_code == 400
    body = response.json()
    assert "error" in body


def test_analyze_json_rejects_invalid_numeric_values():
    invalid_data = [dict(SAMPLE_DATA[0], spend="not-a-number")]

    response = client.post("/api/analyze", json={"data": invalid_data})

    assert response.status_code == 400
    assert "Invalid numeric data" in response.json()["error"]
    assert "spend at row 2" in response.json()["error"]


def test_analyze_json_rejects_invalid_dates_instead_of_dropping_rows():
    invalid_data = [
        SAMPLE_DATA[0],
        dict(SAMPLE_DATA[1], date="not-a-date"),
    ]

    response = client.post("/api/analyze", json={"data": invalid_data})

    assert response.status_code == 400
    assert "Invalid date data" in response.json()["error"]
    assert "date at row 3" in response.json()["error"]
