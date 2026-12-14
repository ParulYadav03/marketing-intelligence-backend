from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from app.services import db


def test_supabase_schema_matches_runtime_tables_and_columns():
    schema_path = Path(__file__).resolve().parents[2] / "supabase" / "schema.sql"
    schema = schema_path.read_text(encoding="utf-8").lower()

    assert "create table if not exists public.uploaded_files" in schema
    assert "create table if not exists public.analyses" in schema
    assert "summary jsonb" in schema
    assert "raw_response jsonb" in schema
    assert "create table if not exists public.recommendations_state" in schema
    assert "status text not null check (status in ('applied', 'dismissed'))" in schema
    assert "from public.applied_recommendations" in schema
    assert "where summary is null" in schema
    assert "create table if not exists public.applied_recommendations" not in schema


def test_save_analysis_uses_columns_from_shared_schema(monkeypatch):
    client = Mock()
    query = client.table.return_value
    query.insert.return_value.execute.return_value = SimpleNamespace(data=[{"id": "analysis-1"}])
    monkeypatch.setattr(db, "supabase", client)

    result = db.save_analysis(
        user_id="demo-user",
        file_name="campaigns.csv",
        kpis={"total_spend": 100},
        channel_breakdown=[{"channel": "Search", "spend": 100}],
        insights={"insights_text": ["Search performed well"]},
    )

    payload = query.insert.call_args.args[0]
    assert client.table.call_args.args == ("analyses",)
    assert set(payload) == {"user_id", "file_name", "summary", "insights", "raw_response"}
    assert payload["summary"] == {
        "kpis": {"total_spend": 100},
        "channel_breakdown": [{"channel": "Search", "spend": 100}],
    }
    assert payload["raw_response"]["insights"] == {
        "insights_text": ["Search performed well"]
    }
    assert result["ok"] is True


def test_save_applied_uses_recommendations_state_schema(monkeypatch):
    client = Mock()
    query = client.table.return_value
    query.upsert.return_value.execute.return_value = SimpleNamespace(data=[])
    monkeypatch.setattr(db, "supabase", client)

    result = db.save_applied(
        {
            "recommendation_id": "rec-1",
            "user_id": "demo-user",
            "title": "Scale Search",
            "channel": "Search",
            "action": "Increase budget gradually",
            "priority": "High",
        }
    )

    payload = query.upsert.call_args.args[0]
    assert client.table.call_args.args == ("recommendations_state",)
    assert query.upsert.call_args.kwargs == {
        "on_conflict": "user_id,recommendation_id"
    }
    assert {
        key: value for key, value in payload.items() if key != "updated_at"
    } == {
        "recommendation_id": "rec-1",
        "user_id": "demo-user",
        "status": "applied",
        "recommendation": {
            "title": "Scale Search",
            "channel": "Search",
            "action": "Increase budget gradually",
            "priority": "High",
        },
    }
    assert payload["updated_at"].endswith("+00:00")
    assert result["ok"] is True


def test_get_applied_and_delete_use_recommendations_state(monkeypatch):
    client = Mock()
    query = client.table.return_value
    ordered_query = query.select.return_value.eq.return_value.eq.return_value.order
    ordered_query.return_value.execute.return_value = (
        SimpleNamespace(
            data=[
                {
                    "recommendation_id": "rec-1",
                    "user_id": "demo-user",
                    "status": "applied",
                    "recommendation": {"title": "Scale Search"},
                }
            ]
        )
    )
    query.delete.return_value.eq.return_value.eq.return_value.execute.return_value = (
        SimpleNamespace(data=[])
    )
    monkeypatch.setattr(db, "supabase", client)

    applied, configured = db.get_applied_with_status("demo-user")
    deleted = db.delete_applied("rec-1", "demo-user")

    assert configured is True
    assert applied[0]["title"] == "Scale Search"
    assert applied[0]["recommendation_id"] == "rec-1"
    assert ordered_query.call_args.args == ("updated_at",)
    assert ordered_query.call_args.kwargs == {"desc": True}
    assert client.table.call_args.args == ("recommendations_state",)
    assert deleted["ok"] is True


def test_get_recommendation_states_does_not_query_legacy_table(monkeypatch):
    client = Mock()
    query = client.table.return_value
    query.select.return_value.eq.return_value.execute.return_value = SimpleNamespace(
        data=[{"recommendation_id": "rec-1", "status": "applied"}]
    )
    monkeypatch.setattr(db, "supabase", client)

    states = db.get_recommendation_states("demo-user")

    assert states == [{"recommendation_id": "rec-1", "status": "applied"}]
    client.table.assert_called_once_with("recommendations_state")
