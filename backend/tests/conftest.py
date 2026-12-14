import pytest


@pytest.fixture(autouse=True)
def disable_insights_llm_for_tests(monkeypatch):
    from app.services import insights

    monkeypatch.setattr(insights, "_get_gemini_client", lambda: None)
