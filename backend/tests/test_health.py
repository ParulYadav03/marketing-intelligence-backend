from fastapi.testclient import TestClient

from app import main
from app.main import app
from app.routes import analyze as analyze_routes, history as history_routes

client = TestClient(app)


def test_health_reports_ai_configuration(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(main, "genai", object())

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "ai_available": True}


def test_health_reports_ai_unavailable_without_configuration(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "ai_available": False}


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


def test_save_analysis_endpoint_reports_database_failure(monkeypatch):
    monkeypatch.setattr(
        analyze_routes,
        "save_analysis",
        lambda **_kwargs: {"ok": False, "error": "database unavailable"},
    )

    response = client.post(
        "/api/analysis/save",
        json={
            "user_id": "demo-user",
            "file_name": "campaigns.csv",
            "kpis": {},
            "channel_breakdown": [],
            "insights": {},
        },
    )

    assert response.status_code == 500
    assert response.json()["error"] == "Failed to save analysis. Please retry."


def test_history_save_endpoint_reports_database_failure(monkeypatch):
    monkeypatch.setattr(
        history_routes,
        "save_analysis_history",
        lambda **_kwargs: {
            "ok": False,
            "error": "database unavailable",
            "data": {},
        },
    )

    response = client.post("/api/history/save", json={"market": "China"})

    assert response.status_code == 500
    assert response.json()["error"] == "Failed to save analysis history. Please retry."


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


def test_analysis_history_endpoint_reports_database_failure(monkeypatch):
    def fail(**_kwargs):
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(analyze_routes, "get_analysis_history", fail)

    response = client.get("/api/analysis/history", params={"user_id": "demo-user"})

    assert response.status_code == 500
    assert response.json()["error"] == "Could not load Analysis History. Please retry."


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


def test_history_endpoint_reports_database_failure(monkeypatch):
    def fail(**_kwargs):
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(history_routes, "get_analysis_history", fail)

    response = client.get("/api/history", params={"user_id": "demo-user"})

    assert response.status_code == 500
    assert response.json()["error"] == "Could not load Analysis History. Please retry."


def test_delete_analysis_endpoint_returns_success(monkeypatch):
    deleted = {}

    def delete_analysis_record(analysis_id, user_id):
        deleted.update(analysis_id=analysis_id, user_id=user_id)
        return {"ok": True, "deleted": True}

    monkeypatch.setattr(history_routes, "delete_analysis_record", delete_analysis_record)

    response = client.delete(
        "/api/analyses/analysis-1",
        params={"user_id": "demo-user"},
    )

    assert response.status_code == 200
    assert response.json() == {"success": True}
    assert deleted == {"analysis_id": "analysis-1", "user_id": "demo-user"}


def test_delete_analysis_endpoint_returns_404_when_missing(monkeypatch):
    monkeypatch.setattr(
        history_routes,
        "delete_analysis_record",
        lambda analysis_id, user_id: {"ok": False, "not_found": True},
    )

    response = client.delete("/api/analyses/missing")

    assert response.status_code == 404
    assert response.json()["error"] == "Analysis not found."


def test_delete_analysis_endpoint_surfaces_supabase_failure(monkeypatch):
    monkeypatch.setattr(
        history_routes,
        "delete_analysis_record",
        lambda analysis_id, user_id: {"ok": False, "error": "table unavailable"},
    )

    response = client.delete("/api/analyses/analysis-1")

    assert response.status_code == 500
    assert "table unavailable" in response.json()["error"]
