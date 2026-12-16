import pytest
from fastapi.testclient import TestClient

from app import main

client = TestClient(main.app)


@pytest.mark.parametrize(
    ("provided_analysis", "expected_analysis"),
    [
        ({"analysis": {"kpis": {"total_revenue": 200}}}, {"kpis": {"total_revenue": 200}}),
        ({"context": {"kpis": {"total_spend": 100}}}, {"kpis": {"total_spend": 100}}),
        ({}, {}),
        (
            {
                "analysis": {"source": "analysis"},
                "context": {"source": "context"},
            },
            {"source": "analysis"},
        ),
    ],
)
def test_ask_accepts_analysis_context_or_neither(
    monkeypatch, provided_analysis, expected_analysis
):
    received = {}

    def build_prompt(question, market, analysis):
        received.update(question=question, market=market, analysis=analysis)
        return "mock prompt"

    async def run_in_threadpool(_function, _prompt):
        return "Grounded response"

    monkeypatch.setattr(main, "_build_ask_prompt", build_prompt)
    monkeypatch.setattr(main, "run_in_threadpool", run_in_threadpool)

    response = client.post(
        "/api/ask",
        json={
            "question": "Summarize performance",
            "market": "Chile",
            **provided_analysis,
        },
    )

    assert response.status_code == 200
    assert response.json() == {"answer": "Grounded response"}
    assert received == {
        "question": "Summarize performance",
        "market": "Chile",
        "analysis": expected_analysis,
    }
