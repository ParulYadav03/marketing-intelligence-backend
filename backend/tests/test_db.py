from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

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
    assert "create table if not exists public.recommendation_decisions" in schema
    assert "status in ('approved', 'rejected', 'later')" in schema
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


def test_get_analysis_history_returns_full_raw_analysis(monkeypatch):
    raw_response = {
        "kpis": {"total_revenue": 500},
        "channel_breakdown": [{"channel": "Search", "revenue": 500}],
        "top_campaigns": [{"campaign": "Spring"}],
    }
    client = Mock()
    query = client.table.return_value
    query.select.return_value.eq.return_value.order.return_value.execute.return_value = (
        SimpleNamespace(
            data=[
                {
                    "id": "analysis-1",
                    "file_name": "campaigns.csv",
                    "raw_response": raw_response,
                }
            ]
        )
    )
    monkeypatch.setattr(db, "supabase", client)

    history = db.get_analysis_history("demo-user")

    assert client.table.call_args.args == ("analyses",)
    assert query.select.call_args.args == ("*",)
    assert history[0]["raw_response"]["kpis"] == raw_response["kpis"]
    assert history[0]["raw_response"]["channel_breakdown"] == raw_response["channel_breakdown"]
    assert history[0]["raw_response"]["top_campaigns"] == [{"campaign": "Spring"}]
    assert history[0]["raw_response"]["file_name"] == "campaigns.csv"


def test_get_analysis_history_raises_when_supabase_is_not_configured(monkeypatch):
    monkeypatch.setattr(db, "supabase", None)

    with pytest.raises(RuntimeError, match="Supabase is not configured"):
        db.get_analysis_history("demo-user")


def test_get_analysis_history_raises_on_query_failure(monkeypatch):
    client = Mock()
    client.table.return_value.select.return_value.eq.return_value.order.return_value.execute.side_effect = (
        RuntimeError("database unavailable")
    )
    monkeypatch.setattr(db, "supabase", client)

    with pytest.raises(RuntimeError, match="database unavailable"):
        db.get_analysis_history("demo-user")


def test_get_analyses_history_raises_on_query_failure(monkeypatch):
    client = Mock()
    client.table.return_value.select.return_value.order.return_value.limit.return_value.execute.side_effect = (
        RuntimeError("history table unavailable")
    )
    monkeypatch.setattr(db, "supabase", client)

    with pytest.raises(RuntimeError, match="history table unavailable"):
        db.get_analyses_history()


def test_delete_analysis_record_removes_analysis_and_all_review_decision_scopes(monkeypatch):
    analysis_id = "20"
    client_analysis_id = "client-analysis-1"
    analyses_query = Mock()
    decisions_query = Mock()
    analyses_query.select.return_value.eq.return_value.eq.return_value.limit.return_value.execute.return_value = (
        SimpleNamespace(
            data=[
                {
                    "id": analysis_id,
                    "raw_response": {"client_analysis_id": client_analysis_id},
                }
            ]
        )
    )
    decisions_query.delete.return_value.eq.return_value.eq.return_value.execute.return_value = (
        SimpleNamespace(data=[])
    )
    analyses_query.delete.return_value.eq.return_value.eq.return_value.select.return_value.execute.return_value = (
        SimpleNamespace(data=[{"id": analysis_id}])
    )
    client = Mock()
    client.table.side_effect = lambda name: {
        "analyses": analyses_query,
        "recommendation_decisions": decisions_query,
    }[name]
    monkeypatch.setattr(db, "_supabase", lambda: client)

    result = db.delete_analysis_record(analysis_id, user_id="demo-user")

    assert result == {"ok": True, "deleted": True}
    deleted_scopes = {
        call.args[1]
        for call in decisions_query.delete.return_value.eq.return_value.eq.call_args_list
        if call.args[0] == "analysis_id"
    }
    assert deleted_scopes == {analysis_id, client_analysis_id}
    analyses_query.delete.assert_called_once_with()
    assert client.table.call_args_list[-1].args == ("analyses",)


def test_delete_analysis_record_returns_not_found_without_deleting(monkeypatch):
    analyses_query = Mock()
    analyses_query.select.return_value.eq.return_value.eq.return_value.limit.return_value.execute.return_value = (
        SimpleNamespace(data=[])
    )
    client = Mock()
    client.table.return_value = analyses_query
    monkeypatch.setattr(db, "_supabase", lambda: client)

    result = db.delete_analysis_record(
        "10000000-0000-4000-8000-000000000001",
        user_id="demo-user",
    )

    assert result == {"ok": False, "not_found": True}
    analyses_query.delete.assert_not_called()
    assert client.table.call_count == 1


def test_delete_analysis_record_does_not_claim_success_when_decision_delete_fails(monkeypatch):
    analysis_id = "10000000-0000-4000-8000-000000000001"
    analyses_query = Mock()
    decisions_query = Mock()
    analyses_query.select.return_value.eq.return_value.eq.return_value.limit.return_value.execute.return_value = (
        SimpleNamespace(data=[{"id": analysis_id, "raw_response": {}}])
    )
    decisions_query.delete.return_value.eq.return_value.eq.return_value.execute.side_effect = (
        RuntimeError("decision table unavailable")
    )
    client = Mock()
    client.table.side_effect = lambda name: {
        "analyses": analyses_query,
        "recommendation_decisions": decisions_query,
    }[name]
    monkeypatch.setattr(db, "_supabase", lambda: client)

    result = db.delete_analysis_record(analysis_id, user_id="demo-user")

    assert result["ok"] is False
    assert "decision table unavailable" in result["error"]
    analyses_query.delete.assert_not_called()


def test_save_and_load_recommendation_decisions(monkeypatch):
    client = Mock()
    query = client.table.return_value
    query.upsert.return_value.execute.return_value = SimpleNamespace(data=[])
    query.select.return_value.eq.return_value.eq.return_value.execute.return_value = (
        SimpleNamespace(
            data=[
                {"recommendation_id": "rec-1", "status": "approved"},
                {"recommendation_id": "rec-2", "status": "later"},
            ]
        )
    )
    monkeypatch.setattr(db, "supabase", client)

    saved = db.save_recommendation_decision(
        analysis_id="analysis-1",
        recommendation_id="rec-1",
        status="approved",
        user_id="demo-user",
    )
    statuses, configured = db.get_recommendation_decisions(
        analysis_id="analysis-1",
        user_id="demo-user",
    )

    assert saved["ok"] is True
    assert client.table.call_args.args == ("recommendation_decisions",)
    assert query.upsert.call_args.kwargs == {
        "on_conflict": "user_id,analysis_id,recommendation_id"
    }
    assert query.upsert.call_args.args[0]["analysis_id"] == "analysis-1"
    assert configured is True
    assert statuses == {"rec-1": "approved", "rec-2": "later"}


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
