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

    def build_prompt(question, market, analysis, history, compare_data):
        received.update(
            question=question,
            market=market,
            analysis=analysis,
            history=history,
            compare_data=compare_data,
        )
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
        "history": [],
        "compare_data": None,
    }


def test_ask_forwards_history_and_previous_market_analysis(monkeypatch):
    received = {}

    def build_prompt(question, market, analysis, history, compare_data):
        received.update(
            question=question,
            market=market,
            analysis=analysis,
            history=history,
            compare_data=compare_data,
        )
        return "mock prompt"

    async def run_in_threadpool(_function, _prompt):
        return "Grounded follow-up"

    history = [
        {"role": "user", "content": "Which campaign is best?"},
        {"role": "assistant", "content": "The Spring Atelier campaign is best."},
    ]
    compare_data = {
        "market": "Chile",
        "analysis": {"top_campaigns": [{"campaign": "Chile Discovery"}]},
    }
    monkeypatch.setattr(main, "_build_ask_prompt", build_prompt)
    monkeypatch.setattr(main, "run_in_threadpool", run_in_threadpool)

    response = client.post(
        "/api/ask",
        json={
            "question": "Why is it outperforming?",
            "market": "China",
            "analysis": {"top_campaigns": [{"campaign": "Spring Atelier"}]},
            "history": history,
            "compare_data": compare_data,
        },
    )

    assert response.status_code == 200
    assert response.json() == {"answer": "Grounded follow-up"}
    assert received == {
        "question": "Why is it outperforming?",
        "market": "China",
        "analysis": {"top_campaigns": [{"campaign": "Spring Atelier"}]},
        "history": [main.AskHistoryMessage(**message) for message in history],
        "compare_data": compare_data,
    }


def test_ask_prompt_includes_only_the_latest_six_history_messages_before_question():
    history = [
        main.AskHistoryMessage(role="user", content="Older question"),
        main.AskHistoryMessage(role="assistant", content="Older answer"),
        main.AskHistoryMessage(role="user", content="Which campaign is best?"),
        main.AskHistoryMessage(
            role="assistant",
            content="The Spring Atelier campaign is best.",
        ),
        main.AskHistoryMessage(role="user", content="Can you compare markets?"),
        main.AskHistoryMessage(role="assistant", content="China has higher ROI."),
        main.AskHistoryMessage(role="user", content="What about conversions?"),
        main.AskHistoryMessage(role="assistant", content="China has 40 conversions."),
    ]
    compare_data = {
        "market": "Chile",
        "analysis": {"top_campaigns": [{"campaign": "Chile Discovery"}]},
    }

    prompt = main._build_ask_prompt(
        question="Why is Spring Atelier outperforming?",
        market="China",
        analysis={"top_campaigns": [{"campaign": "Spring Atelier"}]},
        history=history,
        compare_data=compare_data,
    )

    assert "Older question" not in prompt
    assert "Older answer" not in prompt
    assert "Which campaign is best?" in prompt
    assert "The Spring Atelier campaign is best." in prompt
    assert "Previous Market Analysis" in prompt
    assert "Chile Discovery" in prompt
    assert prompt.index("CONVERSATION HISTORY") < prompt.index("USER QUESTION")
    assert prompt.index("The Spring Atelier campaign is best.") < prompt.index("USER QUESTION")
    assert prompt.index("Why is Spring Atelier outperforming?") > prompt.index("USER QUESTION")
