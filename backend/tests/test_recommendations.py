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
        "campaign": "Brand Search",
        "channel": "Google",
        "spend": 700,
        "revenue": 300,
        "clicks": 100,
        "conversions": 5,
        "impressions": 12000,
    },
    {
        "date": "2026-04-03",
        "campaign": "Newsletter",
        "channel": "Email",
        "spend": 100,
        "revenue": 900,
        "clicks": 150,
        "conversions": 25,
        "impressions": 3000,
    },
]


def test_recommendations_post_json_returns_200_and_valid_items():
    response = client.post("/api/recommendations", json={"data": SAMPLE_DATA})
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["count"] == len(body["recommendations"])
    assert len(body["recommendations"]) > 0

    required_keys = {
        "id",
        "title",
        "description",
        "priority",
        "channel",
        "impact",
        "effort",
        "action",
        "reason",
    }
    for rec in body["recommendations"]:
        assert required_keys.issubset(rec.keys())
        assert rec["priority"] in {"High", "Medium", "Low"}
        assert isinstance(rec["action"], str) and rec["action"]
        assert isinstance(rec["reason"], str) and rec["reason"]


def test_recommendations_sample_returns_200():
    response = client.get("/api/recommendations/sample")
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["count"] > 0
    assert "summary" in body
    assert "high_count" in body["summary"]
    high_count = body["summary"]["high_count"]
    expected_impact = f"+{high_count * 15}% Revenue" if high_count > 0 else "+10% Revenue"
    assert body["summary"]["estimated_impact"] == expected_impact


def test_recommendations_sorted_high_first():
    response = client.post("/api/recommendations", json={"data": SAMPLE_DATA})
    assert response.status_code == 200
    recs = response.json()["recommendations"]
    rank = {"High": 0, "Medium": 1, "Low": 2}
    ranks = [rank[r["priority"]] for r in recs]
    assert ranks == sorted(ranks)


def test_recommendations_per_channel_high_roi_case():
    # Spec case: Email ROI 642%, Google ROI 308% => at least 2 recs, both High
    payload = {
        "insights": {
            "channel_breakdown": [
                {"channel": "Email", "spend": 907, "revenue": 6740, "roi": 642, "clicks": 4993, "conversions": 341},
                {"channel": "Google", "spend": 2672, "revenue": 10910, "roi": 308, "clicks": 1736, "conversions": 163},
            ]
        }
    }
    response = client.post("/api/recommendations", json=payload)
    assert response.status_code == 200
    body = response.json()
    recs = body["recommendations"]
    assert len(recs) >= 2
    assert all(r["priority"] == "High" for r in recs)
    channels = {r["channel"] for r in recs}
    assert "Email" in channels
    assert "Google" in channels
    assert body["summary"]["high_count"] == len(recs)
    assert body["summary"]["estimated_impact"] == f"+{len(recs) * 15}% Revenue"
