from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.routes.export import router


def _make_client():
    app = FastAPI()
    app.include_router(router, prefix="/api")
    return TestClient(app)


def test_export_returns_csv_with_status_column(monkeypatch):
    from app.routes import export as export_route

    def fake_get_all_analyses(user_id="demo-user"):
        return [
            {
                "id": "a1",
                "user_id": user_id,
                "file_name": "sample.csv",
                "raw_response": {
                    "recommendations": [
                        {
                            "id": "rec-1",
                            "title": "Increase Meta Budget",
                            "channel": "Meta",
                            "priority": "High",
                            "impact": "+18% Revenue",
                            "effort": "Low",
                            "reason": "Meta ROI is strongest.",
                        },
                        {
                            "id": "rec-2",
                            "title": "Pause LinkedIn Campaign",
                            "channel": "LinkedIn",
                            "priority": "Medium",
                            "impact": "Save budget",
                            "effort": "Low",
                            "reason": "Low conversions.",
                        },
                    ]
                },
            }
        ]

    def fake_get_recommendation_states(user_id="demo-user"):
        return [
            {
                "recommendation_id": "rec-1",
                "status": "applied",
                "updated_at": "2026-04-15T10:00:00Z",
                "user_id": user_id,
            }
        ]

    monkeypatch.setattr(export_route, "get_all_analyses", fake_get_all_analyses)
    monkeypatch.setattr(export_route, "get_recommendation_states", fake_get_recommendation_states)

    client = _make_client()
    response = client.get("/api/export?format=csv&status=all&user_id=demo-user")
    assert response.status_code == 200
    assert "text/csv" in response.headers.get("content-type", "")

    body = response.text
    lines = [line for line in body.splitlines() if line.strip()]
    assert lines[0].startswith(
        "Title,Channel,Priority,Impact,Effort,Why (evidence from data),Status,Applied_Date"
    )
    assert "Increase Meta Budget" in body
    assert "04/15/26" in body
    assert "2026-04-15T10:00:00Z" not in body
    assert "Applied" in body
    assert "Pending" in body


def test_export_applied_only(monkeypatch):
    from app.routes import export as export_route

    def fake_get_all_analyses(user_id="demo-user"):
        return [
            {
                "raw_response": {
                    "recommendations": [
                        {
                            "id": "rec-1",
                            "title": "A",
                            "channel": "Meta",
                            "priority": "High",
                            "impact": "+10%",
                            "effort": "Low",
                            "reason": "r1",
                        },
                        {
                            "id": "rec-2",
                            "title": "B",
                            "channel": "Google",
                            "priority": "Low",
                            "impact": "+1%",
                            "effort": "Low",
                            "reason": "r2",
                        },
                    ]
                }
            }
        ]

    def fake_get_recommendation_states(user_id="demo-user"):
        return [{"recommendation_id": "rec-1", "status": "applied", "updated_at": "2026-04-15T10:00:00Z"}]

    monkeypatch.setattr(export_route, "get_all_analyses", fake_get_all_analyses)
    monkeypatch.setattr(export_route, "get_recommendation_states", fake_get_recommendation_states)

    client = _make_client()
    response = client.get("/api/export?format=csv&status=applied&user_id=demo-user")
    assert response.status_code == 200
    body = response.text
    assert "A" in body
    assert ",B," not in f",{body},"
    assert "Applied" in body
