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
    assert body["summary"]["estimated_impact"] == "+28% Revenue"


def test_recommendations_sorted_high_first():
    response = client.post("/api/recommendations", json={"data": SAMPLE_DATA})
    assert response.status_code == 200
    recs = response.json()["recommendations"]
    rank = {"High": 0, "Medium": 1, "Low": 2}
    ranks = [rank[r["priority"]] for r in recs]
    assert ranks == sorted(ranks)
