from fastapi.testclient import TestClient

from app.main import app
from app.routes import analyze as analyze_routes, history as history_routes

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_save_analysis_endpoint(monkeypatch):
    saved = {}

    def save(**kwargs):
        saved.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(analyze_routes, "save_analysis", save)
    monkeypatch.setattr(analyze_routes, "is_supabase_configured", lambda: True)
    payload = {
        "user_id": "demo-user",
        "file_name": "campaigns.csv",
        "kpis": {"roi": 25},
        "channel_breakdown": [{"channel": "Search"}],
        "insights": {"insights_text": ["Strong ROI"]},
        "raw_response": None,
    }

    response = client.post("/api/analysis/save", json=payload)

    assert response.status_code == 200
    assert response.json()["saved"] is True
    assert saved == payload


def test_analysis_latest_and_history_endpoints(monkeypatch):
    analysis = {"id": 5, "file_name": "campaigns.csv"}
    history = [{"id": 5, "file_name": "campaigns.csv", "created_at": "2026-12-12"}]
    monkeypatch.setattr(analyze_routes, "get_latest_analysis", lambda user_id: analysis)
    monkeypatch.setattr(analyze_routes, "get_analysis_history", lambda user_id: history)
    monkeypatch.setattr(analyze_routes, "is_supabase_configured", lambda: True)

    latest = client.get("/api/analysis/latest", params={"user_id": "demo-user"})
    past = client.get("/api/analysis/history", params={"user_id": "demo-user"})

    assert latest.status_code == 200
    assert latest.json()["analysis"] == analysis
    assert past.status_code == 200
    assert past.json()["history"] == history
    assert past.json()["analyses"] == history


def test_history_endpoint_returns_full_analysis_under_legacy_and_current_keys(monkeypatch):
    history = [
        {
            "id": "analysis-1",
            "file_name": "campaigns.csv",
            "raw_response": {
                "kpis": {"total_revenue": 500},
                "channel_breakdown": [{"channel": "Search", "revenue": 500}],
                "top_campaigns": [{"campaign": "Spring"}],
            },
        }
    ]
    monkeypatch.setattr(history_routes, "get_analysis_history", lambda user_id: history)
    monkeypatch.setattr(history_routes, "is_supabase_configured", lambda: True)

    response = client.get("/api/history", params={"user_id": "demo-user"})

    assert response.status_code == 200
    assert response.json()["history"] == history
    assert response.json()["analyses"] == history
    assert response.json()["items"] == history
