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
    assert "NEVER compute / derive / average / recompute" in prompt
    assert "Strategic Notes / Recommendations / Insights" in prompt
    assert "Search ROI is 263.44% as given in channel data" in prompt
    assert prompt.index("CONVERSATION HISTORY") < prompt.index("USER QUESTION")
    assert prompt.index("The Spring Atelier campaign is best.") < prompt.index("USER QUESTION")
    assert prompt.index("Why is Spring Atelier outperforming?") > prompt.index("USER QUESTION")


def test_ask_strips_source_citation_without_changing_currency(monkeypatch):
    def build_prompt(**_kwargs):
        return "mock prompt"

    async def return_cited_answer(_function, _prompt):
        return "Total Revenue: ¥5,329.12 (source: campaign_breakdown[13].revenue)"

    monkeypatch.setattr(main, "_build_ask_prompt", build_prompt)
    monkeypatch.setattr(main, "run_in_threadpool", return_cited_answer)

    response = client.post(
        "/api/ask",
        json={
            "question": "What was total revenue?",
            "market": "China",
            "analysis": {"kpis": {"total_revenue": 5329.12}},
        },
    )

    assert response.status_code == 200
    answer = response.json()["answer"]
    assert answer == "Total Revenue: ¥5,329.12"
    assert "source:" not in answer
    assert "campaign_breakdown" not in answer


def test_ask_cleans_deterministic_fallback_citations_without_revalidation(monkeypatch):
    async def return_answer(_function, _prompt):
        return "Unverified ROI: 999%."

    def force_mismatch(*_args, **_kwargs):
        return [{"field": "roi", "entity_type": "campaign", "value": 999, "expected": 200}]

    monkeypatch.setattr(main, "_build_ask_prompt", lambda **_kwargs: "mock prompt")
    monkeypatch.setattr(main, "run_in_threadpool", return_answer)
    monkeypatch.setattr(main, "_find_unverified_ask_numbers", force_mismatch)
    monkeypatch.setattr(
        main,
        "_build_deterministic_ask_fallback",
        lambda *_args, **_kwargs: (
            "Revenue: ¥5,329.12 (source: campaign_breakdown[13].revenue)"
        ),
    )

    response = client.post(
        "/api/ask",
        json={
            "question": "Summarize revenue",
            "market": "China",
            "analysis": {},
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "Revenue: ¥5,329.12"
    assert response.json()["grounded"] is True
    assert response.json()["source"] == "deterministic_fallback"


def test_ask_numeric_validation_rejects_campaign_total_mix():
    analysis = {
        "kpis": {"total_spend": 300, "total_revenue": 750, "roi": 150},
        "campaign_breakdown": [
            {
                "campaign": "Gift Set Retargeting",
                "spend": 200,
                "revenue": 250,
                "conversions": 4,
            }
        ],
        "channel_breakdown": [
            {"channel": "Social", "spend": 200, "revenue": 250, "conversions": 4}
        ],
    }

    mismatches = main._find_unverified_ask_numbers(
        "Gift Set Retargeting spent $300.",
        analysis,
    )

    assert len(mismatches) == 1
    assert mismatches[0]["value"] == 300
    assert mismatches[0]["entity"] == "Gift Set Retargeting"
    assert mismatches[0]["field"] == "spend"


@pytest.mark.parametrize(
    "answer",
    [
        "Gift Set Retargeting spent $200.",
        "Total spend is $300.",
    ],
)
def test_ask_numeric_validation_accepts_correct_campaign_and_total_values(answer):
    analysis = {
        "kpis": {"total_spend": 300, "total_revenue": 750, "roi": 150},
        "campaign_breakdown": [
            {
                "campaign": "Gift Set Retargeting",
                "spend": 200,
                "revenue": 250,
                "conversions": 4,
            }
        ],
        "channel_breakdown": [
            {"channel": "Social", "spend": 200, "revenue": 250, "conversions": 4}
        ],
    }

    assert main._find_unverified_ask_numbers(answer, analysis) == []


def test_ask_numeric_validation_handles_campaign_and_total_in_one_answer():
    analysis = {
        "kpis": {"total_spend": 300},
        "campaign_breakdown": [
            {"campaign": "Gift Set Retargeting", "spend": 200}
        ],
    }

    assert main._find_unverified_ask_numbers(
        "Gift Set Retargeting spend was $200; total spend was $300.",
        analysis,
    ) == []


def test_ask_numeric_validation_separates_channel_values_from_totals():
    analysis = {
        "kpis": {
            "total_spend": 2750,
            "total_revenue": 12900,
            "total_conversions": 285,
            "roi": 369.09,
        },
        "channel_breakdown": [
            {
                "channel": "Google Ads",
                "spend": 1550,
                "revenue": 7500,
                "conversions": 165,
                "roi": 383.87,
            }
        ],
    }

    answer = (
        "Google Ads spend: 1550, while total spend: 2750. "
        "Google Ads conversions: 165, while total conversions: 285. "
        "Google Ads ROI: 383.87%, while total ROI: 369.09%."
    )
    assert main._find_unverified_ask_numbers(answer, analysis) == []

    mismatches = main._find_unverified_ask_numbers(
        "Google Ads conversions: 165, while total conversions: 165.",
        analysis,
    )
    assert len(mismatches) == 1
    assert mismatches[0]["entity_type"] == "total"
    assert mismatches[0]["expected"] == [285.0]


def test_ask_numeric_validation_uses_campaign_channel_slice_not_channel_total():
    analysis = {
        "market": "China",
        "kpis": {"total_spend": 10000},
        "channel_breakdown": [
            {"channel": "Search", "spend": 2177.52},
        ],
        "campaign_breakdown": [
            {
                "campaign": "Jardin Secret Holiday",
                "channel": "Search",
                "spend": 657.65,
            },
            {
                "campaign": "Lune d'Or",
                "channel": "Discovery",
                "spend": 276.22,
            },
            {
                "campaign": "Lune d'Or",
                "channel": "Display",
                "spend": 4964.78,
            },
        ],
    }

    assert main._find_unverified_ask_numbers(
        "Jardin Secret Holiday Search spend: 657.65.",
        analysis,
    ) == []
    assert main._find_unverified_ask_numbers(
        "Jardin Secret Holiday Display spend: 657.65.",
        analysis,
    ) == []
    assert main._find_unverified_ask_numbers(
        "Lune d'Or Discovery spend: 276.22.",
        analysis,
    ) == []
    assert main._find_unverified_ask_numbers(
        "Lune d'Or total campaign spend: 5241.",
        analysis,
    ) == []


def test_ask_numeric_validation_does_not_compare_cost_per_conversion_to_conversions():
    analysis = {
        "market": "China",
        "kpis": {"total_spend": 22283.25, "total_conversions": 2035},
    }

    assert main._find_unverified_ask_numbers(
        "Total Cost Per Conversion for China: 10.95.",
        analysis,
    ) == []


def test_ask_numeric_validation_still_rejects_wrong_channel_total():
    analysis = {
        "market": "China",
        "channel_breakdown": [{"channel": "Search", "spend": 2177.52}],
    }

    mismatches = main._find_unverified_ask_numbers(
        "Search spend: 99999.",
        analysis,
    )

    assert len(mismatches) == 1
    assert mismatches[0]["expected"] == 2177.52
    assert mismatches[0]["evidence_key"] == "channel=Search"


def test_ask_numeric_validation_uses_market_channel_scope():
    analysis = {
        "market": "China",
        "channel_breakdown": [{"channel": "Search", "spend": 2177.52}],
    }
    compare_data = {
        "market": "Chile",
        "analysis": {
            "channel_breakdown": [{"channel": "Search", "spend": 1200}],
        },
    }

    assert main._find_unverified_ask_numbers(
        "China Search spend: 2177.52.",
        analysis,
        compare_data,
    ) == []


def test_ask_retries_once_when_numeric_attribution_is_invalid(monkeypatch):
    answers = iter(
        [
            "Gift Set Retargeting spent $300.",
            "Gift Set Retargeting spent $200 (source: campaign_breakdown[0].spend).",
        ]
    )
    prompts = []

    def generate_answer(prompt, model_name=None):
        prompts.append(prompt)
        return next(answers)

    async def run_in_threadpool(function, prompt):
        return function(prompt)

    monkeypatch.setattr(main, "_call_gemini_for_answer", generate_answer)
    monkeypatch.setattr(main, "run_in_threadpool", run_in_threadpool)

    response = client.post(
        "/api/ask",
        json={
            "question": "How much did Gift Set Retargeting spend?",
            "market": "China",
            "analysis": {
                "kpis": {"total_spend": 300},
                "campaign_breakdown": [
                    {"campaign": "Gift Set Retargeting", "spend": 200}
                ],
            },
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"].startswith("Gift Set Retargeting spent $200")
    assert len(prompts) == 2
    assert "previous answer had wrong or unscoped numbers" in prompts[1].lower()
    assert '"token": "300"' in prompts[1]
    assert '"field": "spend"' in prompts[1]


def test_ask_uses_deterministic_fallback_if_retry_still_misattributed(monkeypatch):
    answers = iter(
        [
            "Gift Set Retargeting spent $300.",
            "Gift Set Retargeting spent $300.",
        ]
    )

    def generate_answer(_prompt, model_name=None):
        return next(answers)

    async def run_in_threadpool(function, prompt):
        return function(prompt)

    monkeypatch.setattr(main, "_call_gemini_for_answer", generate_answer)
    monkeypatch.setattr(main, "run_in_threadpool", run_in_threadpool)

    response = client.post(
        "/api/ask",
        json={
            "question": "How much did Gift Set Retargeting spend?",
            "market": "China",
            "analysis": {
                "kpis": {"total_spend": 300},
                "campaign_breakdown": [
                    {"campaign": "Gift Set Retargeting", "spend": 200}
                ],
            },
        },
    )

    assert response.status_code == 200
    answer = response.json()["answer"]
    assert "Campaign Gift Set Retargeting Spend: 200." in answer
    assert "Total Spend for China: 300." in answer


def test_ask_wrong_roi_retries_then_returns_grounded_fallback(monkeypatch, caplog):
    answers = iter(
        [
            "Spring Sale ROI: 100%.",
            "Spring Sale ROI: 100%.",
        ]
    )
    prompts = []

    def generate_answer(prompt, model_name=None):
        prompts.append(prompt)
        return next(answers)

    async def run_in_threadpool(function, prompt):
        return function(prompt)

    original_validator = main._find_unverified_ask_numbers

    def reject_only_llm_answers(answer, analysis, compare_data=None):
        assert not answer.startswith("I couldn't verify the generated numeric claims.")
        return original_validator(answer, analysis, compare_data)

    monkeypatch.setattr(main, "_call_gemini_for_answer", generate_answer)
    monkeypatch.setattr(main, "run_in_threadpool", run_in_threadpool)
    monkeypatch.setattr(
        main,
        "_find_unverified_ask_numbers",
        reject_only_llm_answers,
    )

    with caplog.at_level("WARNING", logger=main.__name__):
        response = client.post(
            "/api/ask",
            json={
                "question": "Which campaign needs attention?",
                "market": "China",
                "analysis": {
                    "campaign_breakdown": [
                        {
                            "campaign": "Spring Sale",
                            "spend": 2150,
                            "revenue": 9700,
                            "roi": 351.16,
                            "conversions": 165,
                        },
                        {
                            "campaign": "Brand Search",
                            "spend": 600,
                            "revenue": 3200,
                            "roi": 433.33,
                            "conversions": 120,
                        },
                    ],
                },
            },
        )

    assert response.status_code == 200
    answer = response.json()["answer"]
    assert "Lowest recorded campaign ROI in the provided data: Spring Sale." in answer
    assert "Campaign Spring Sale ROI: 351.16%." in answer
    assert len(prompts) == 2
    assert '"expected":351.16' in caplog.text
    assert '"actual":100.0' in caplog.text
    assert "returning deterministic fallback" in caplog.text
    assert response.json()["grounded"] is True
    assert response.json()["source"] == "deterministic_fallback"


def test_ask_comparison_fallback_keeps_tie_and_precomputed_delta(monkeypatch):
    answers = iter(
        [
            "The ROI delta is 1%.",
            "The ROI delta is 1%.",
        ]
    )

    def generate_answer(_prompt, model_name=None):
        return next(answers)

    async def run_in_threadpool(function, prompt):
        return function(prompt)

    monkeypatch.setattr(main, "_call_gemini_for_answer", generate_answer)
    monkeypatch.setattr(main, "run_in_threadpool", run_in_threadpool)
    response = client.post(
        "/api/ask",
        json={
            "question": "Compare the selected markets",
            "market": "China vs Chile",
            "analysis": {
                "comparison": {
                    "status": "tie",
                    "overallWinner": "tie",
                    "metricWinners": {"roi": "tie"},
                    "entries": [
                        {"id": "china", "market": "China", "kpis": {"roi": 100}},
                        {"id": "chile", "market": "Chile", "kpis": {"roi": 100}},
                    ],
                    "deltas": [
                        {"metric": "roi", "label": "ROI", "deltaValue": 0}
                    ],
                },
                "delta_totals": [{"kpis": {"roi": 0}}],
                "campaign_breakdown": [
                    {
                        "campaign": "Spring Sale",
                        "spend": 200,
                        "revenue": 500,
                        "roi": 150,
                    }
                ],
                "channel_breakdown": [
                    {
                        "channel": "Google Ads",
                        "spend": 200,
                        "revenue": 500,
                        "roi": 150,
                        "conversions": 10,
                    }
                ],
            },
        },
    )

    assert response.status_code == 200
    answer = response.json()["answer"]
    assert "Overall comparison result: tie." in answer
    assert "Winner for roi: tie." in answer
    assert "Comparison ROI delta: 0." in answer
    assert "Campaign Spring Sale ROI: 150%." in answer
    assert "Channel Google Ads Conversions: 10." in answer


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (TimeoutError("provider timed out"), "llm_timeout"),
        (type("QuotaError", (Exception,), {"code": 429})("quota exceeded"), "llm_quota"),
    ],
)
def test_ask_provider_failures_return_deterministic_fallback_and_log_request_details(
    monkeypatch,
    caplog,
    error,
    reason,
):
    models = []

    async def fail_in_threadpool(function, _prompt):
        models.append(function.keywords["model_name"])
        raise error

    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr(main, "run_in_threadpool", fail_in_threadpool)

    with caplog.at_level("WARNING", logger=main.__name__):
        response = client.post(
            "/api/ask",
            headers={"x-request-id": "ask-request-123"},
            json={
                "question": "Compare the results",
                "market": "China vs Chile",
                "analysis": {"kpis": {"total_revenue": 500}},
            },
        )

    assert response.status_code == 200
    assert "Total Revenue for China vs Chile: 500." in response.json()["answer"]
    assert response.json()["grounded"] is True
    assert response.json()["source"] == "deterministic_fallback"
    assert response.headers["x-request-id"] == "ask-request-123"
    assert "request_id=ask-request-123" in caplog.text
    assert "payload_size_bytes=" in caplog.text
    assert "llm_latency_ms=" in caplog.text
    if reason == "llm_timeout":
        assert "Ask LLM timeout, returning deterministic fallback" in caplog.text
    else:
        assert "Ask LLM failure, returning deterministic fallback" in caplog.text
    assert len(models) == (2 if reason == "llm_timeout" else 1)


def test_ask_validator_retry_timeout_returns_fallback_without_second_validation_retry(
    monkeypatch,
    caplog,
):
    received_prompts = []

    async def timeout_on_retry(_function, prompt):
        received_prompts.append(prompt)
        if len(received_prompts) == 1:
            return (
                "*Strategic Note:* Demonstrating the lowest overall ROI "
                "(114.51%), this search placement requires immediate re-curation."
            )
        raise TimeoutError("provider timed out")

    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr(main, "run_in_threadpool", timeout_on_retry)

    with caplog.at_level("WARNING", logger=main.__name__):
        response = client.post(
            "/api/ask",
            json={
                "question": "Summarize Search channel performance",
                "market": "China",
                "analysis": {
                    "market": "China",
                    "kpis": {
                        "total_spend": 100,
                        "total_revenue": 363.44,
                        "roi": 263.44,
                    },
                    "channel_breakdown": [
                        {
                            "channel": "Search",
                            "spend": 100,
                            "revenue": 363.44,
                            "roi": 263.44,
                        }
                    ],
                },
            },
        )

    assert response.status_code == 200
    assert response.json()["source"] == "deterministic_fallback"
    assert "Channel Search ROI: 263.44%" in response.json()["answer"]
    assert len(set(received_prompts)) == 2
    retry_prompts = {
        prompt for prompt in received_prompts
        if "Your previous answer had wrong or unscoped numbers" in prompt
    }
    assert len(retry_prompts) == 1
    assert "Ask LLM timeout, returning deterministic fallback" in caplog.text


def test_ask_fails_over_to_free_model_when_primary_returns_503(monkeypatch, caplog):
    class ProviderUnavailableError(Exception):
        code = 503

    models = []
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    async def fail_primary_then_succeed(function, _prompt):
        model_name = function.keywords["model_name"]
        models.append(model_name)
        if model_name == main.DEFAULT_GEMINI_MODEL:
            raise ProviderUnavailableError("Gemini is experiencing high demand")
        return "Grounded response"

    monkeypatch.setattr(main, "run_in_threadpool", fail_primary_then_succeed)

    with caplog.at_level("WARNING", logger=main.__name__):
        response = client.post(
            "/api/ask",
            json={
                "question": "Summarize performance",
                "market": "China",
                "analysis": {"kpis": {"total_revenue": 500}},
            },
        )

    assert response.status_code == 200
    assert response.json() == {"answer": "Grounded response"}
    assert models == [
        main.DEFAULT_GEMINI_MODEL,
        main.ASK_FREE_FALLBACK_MODEL,
    ]
    assert "switching to free fallback" in caplog.text


def test_ask_returns_deterministic_fallback_when_primary_and_free_fallback_fail(
    monkeypatch, caplog
):
    class ProviderUnavailableError(Exception):
        code = 503

    models = []
    delays = []

    async def always_unavailable(function, _prompt):
        models.append(function.keywords["model_name"])
        raise ProviderUnavailableError("Gemini is experiencing high demand")

    async def record_sleep(delay):
        delays.append(delay)

    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr(main, "run_in_threadpool", always_unavailable)
    monkeypatch.setattr(main.asyncio, "sleep", record_sleep)
    with caplog.at_level("WARNING", logger=main.__name__):
        response = client.post(
            "/api/ask",
            json={
                "question": "Summarize performance",
                "market": "China",
                "analysis": {"kpis": {"total_revenue": 500}},
            },
        )

    assert response.status_code == 200
    assert "Total Revenue for China: 500." in response.json()["answer"]
    assert response.json()["grounded"] is True
    assert response.json()["source"] == "deterministic_fallback"
    assert models == [
        main.DEFAULT_GEMINI_MODEL,
        main.ASK_FREE_FALLBACK_MODEL,
        main.ASK_FREE_FALLBACK_MODEL,
    ]
    assert delays == [
        main.ASK_MODEL_FAILOVER_DELAY_SECONDS,
        main.ASK_FALLBACK_RETRY_DELAY_SECONDS,
    ]
    assert "Ask LLM fallback failed" in caplog.text
    assert "fallback_attempt=2" in caplog.text
    assert "Ask LLM failure, returning deterministic fallback" in caplog.text


def test_ask_fallback_retries_once_and_can_recover(monkeypatch, caplog):
    class ProviderUnavailableError(Exception):
        code = 503

    models = []
    delays = []

    async def fail_twice_then_succeed(function, _prompt):
        model_name = function.keywords["model_name"]
        models.append(model_name)
        if len(models) < 3:
            raise ProviderUnavailableError("Gemini is experiencing high demand")
        return "Grounded response"

    async def record_sleep(delay):
        delays.append(delay)

    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr(main, "run_in_threadpool", fail_twice_then_succeed)
    monkeypatch.setattr(main.asyncio, "sleep", record_sleep)

    with caplog.at_level("INFO", logger=main.__name__):
        response = client.post(
            "/api/ask",
            json={
                "question": "Summarize performance",
                "market": "China",
                "analysis": {"kpis": {"total_revenue": 500}},
            },
        )

    assert response.status_code == 200
    assert response.json() == {"answer": "Grounded response"}
    assert models == [
        main.DEFAULT_GEMINI_MODEL,
        main.ASK_FREE_FALLBACK_MODEL,
        main.ASK_FREE_FALLBACK_MODEL,
    ]
    assert delays == [
        main.ASK_MODEL_FAILOVER_DELAY_SECONDS,
        main.ASK_FALLBACK_RETRY_DELAY_SECONDS,
    ]
    assert "Ask LLM fallback succeeded" in caplog.text


def test_ask_uses_bounded_gemini_timeout_without_retries(monkeypatch):
    received = {}

    class FakeInteractions:
        def create(self, *, model, input):
            received["model"] = model
            return type("Response", (), {"output_text": "Grounded response"})()

    class FakeClient:
        interactions = FakeInteractions()

    def create_client(*, api_key, http_options):
        received["api_key"] = api_key
        received["http_options"] = http_options
        return FakeClient()

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(main.genai, "Client", create_client)

    assert (
        main._call_gemini_for_answer(
            "prompt",
            model_name=main.ASK_FREE_FALLBACK_MODEL,
        )
        == "Grounded response"
    )
    assert received["model"] == main.ASK_FREE_FALLBACK_MODEL
    assert received["api_key"] == "test-key"
    assert received["http_options"].timeout == main.ASK_PROVIDER_TIMEOUT_MS
    assert received["http_options"].retry_options.attempts == 1
