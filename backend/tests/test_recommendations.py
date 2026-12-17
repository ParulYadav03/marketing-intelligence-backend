import json
import logging
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.routes import recommendations as recommendations_route
from app.services import recommender

client = TestClient(app)


@pytest.fixture(autouse=True)
def mock_route_recommendations(monkeypatch):
    def generate(insights, *_args):
        channels = recommender._extract_channel_breakdown(insights)
        names = [str(row.get("channel") or row.get("name") or "Unknown") for row in channels] or ["All"]
        return [
            {
                "id": f"rec-{index}",
                "title": f"Review {channel} performance",
                "description": f"Review the supplied metrics for {channel}.",
                "priority": "High",
                "channel": channel,
                "impact": "Medium",
                "effort": "Low",
                "action": f"Review {channel} campaign allocation",
                "reason": f"Use the supplied performance data for {channel}.",
                **next(
                    (
                        row
                        for row in channels
                        if str(row.get("channel") or row.get("name") or "Unknown") == channel
                    ),
                    {},
                ),
            }
            for index, channel in enumerate(names, start=1)
        ]

    monkeypatch.setattr(recommendations_route, "generate_recommendations", generate)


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


def test_recommendations_endpoint_deduplicates_china_response_before_returning(monkeypatch):
    metrics = {
        "channel": "Google Ads",
        "roi": 383.87,
        "spend": 1550.0,
        "conversions": 165,
    }

    def duplicate_recommendations(_insights, *_args):
        return [
            {"id": "rec-1", "title": "Increase Google budget", **metrics},
            {"id": "rec-2", "title": "Scale Brand Search", **metrics},
        ]

    monkeypatch.setattr(
        recommendations_route,
        "generate_recommendations",
        duplicate_recommendations,
    )
    response = client.post(
        "/api/recommendations",
        json={"market": "China", "data": SAMPLE_DATA},
    )

    assert response.status_code == 200
    recommendations = response.json()["recommendations"]
    assert len(recommendations) == 1
    assert recommendations[0]["title"] == "Increase Google budget"


def test_recommendations_one_channel_returns_one_recommendation_and_note():
    response = client.post(
        "/api/recommendations",
        json={"data": [SAMPLE_DATA[0]]},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 1
    assert body["note"] == "No more distinct recommendations"


def test_recommendations_two_channels_return_distinct_grounded_figures():
    response = client.post(
        "/api/recommendations",
        json={"data": SAMPLE_DATA[:2]},
    )

    assert response.status_code == 200
    recommendations = response.json()["recommendations"]
    assert len(recommendations) == 2
    assert {item["channel"] for item in recommendations} == {"Meta", "Google"}
    evidence = {
        (
            item["channel"],
            item.get("roi"),
            item.get("spend"),
            item.get("conversions"),
        )
        for item in recommendations
    }
    assert len(evidence) == 2
    assert all(item.get("spend") is not None for item in recommendations)
    assert all(item.get("conversions") is not None for item in recommendations)


def test_recommendation_status_endpoints_persist_and_load_all_review_states(monkeypatch):
    saved = {}

    def save_decision(**kwargs):
        saved.update(kwargs)
        return {"ok": True}

    def get_decisions(analysis_id, user_id):
        assert analysis_id == "analysis-1"
        assert user_id == "demo-user"
        return {"rec-1": "approved", "rec-2": "rejected", "rec-3": "later"}, True

    monkeypatch.setattr(recommendations_route, "save_recommendation_decision", save_decision)
    monkeypatch.setattr(recommendations_route, "get_recommendation_decisions", get_decisions)

    response = client.post(
        "/api/recommendations/status",
        json={
            "analysis_id": "analysis-1",
            "recommendation_id": "rec-1",
            "status": "approved",
        },
    )
    loaded = client.get(
        "/api/recommendations/status",
        params={"analysis_id": "analysis-1"},
    )

    assert response.status_code == 200
    assert response.json()["saved"] is True
    assert saved == {
        "analysis_id": "analysis-1",
        "recommendation_id": "rec-1",
        "status": "approved",
        "user_id": "demo-user",
    }
    assert loaded.status_code == 200
    assert loaded.json()["statuses"] == {
        "rec-1": "approved",
        "rec-2": "rejected",
        "rec-3": "later",
    }


def test_recommendation_status_returns_empty_statuses_when_no_decisions(monkeypatch):
    monkeypatch.setattr(
        recommendations_route,
        "get_recommendation_decisions",
        lambda analysis_id, user_id: ({}, True),
    )

    response = client.get(
        "/api/recommendations/status",
        params={"analysis_id": "analysis-with-no-decisions"},
    )

    assert response.status_code == 200
    assert response.json()["statuses"] == {}


def test_recommendation_status_logs_query_exception_and_returns_500(monkeypatch, caplog):
    def fail_query(**_kwargs):
        raise RuntimeError("recommendation_decisions table is unavailable")

    monkeypatch.setattr(recommendations_route, "get_recommendation_decisions", fail_query)

    with caplog.at_level(logging.ERROR, logger=recommendations_route.__name__):
        response = client.get(
            "/api/recommendations/status",
            params={"analysis_id": "analysis-1"},
        )

    assert response.status_code == 500
    assert "recommendation_decisions table is unavailable" in caplog.text


def test_recommendation_status_returns_503_for_connection_failure(monkeypatch, caplog):
    def fail_connection(**_kwargs):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(recommendations_route, "get_recommendation_decisions", fail_connection)

    with caplog.at_level(logging.ERROR, logger=recommendations_route.__name__):
        response = client.get(
            "/api/recommendations/status",
            params={"analysis_id": "analysis-1"},
        )

    assert response.status_code == 503
    assert "connection refused" in caplog.text


def test_recommendation_status_rejects_unknown_decision():
    response = client.post(
        "/api/recommendations/status",
        json={
            "analysis_id": "analysis-1",
            "recommendation_id": "rec-1",
            "status": "pending",
        },
    )

    assert response.status_code == 422


@pytest.mark.parametrize("status", ["approved", "rejected", "later"])
def test_recommendation_status_endpoint_accepts_each_review_decision(monkeypatch, status):
    saved = {}

    def save_decision(**kwargs):
        saved.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(recommendations_route, "save_recommendation_decision", save_decision)
    response = client.post(
        "/api/recommendations/status",
        json={
            "analysis_id": "analysis-1",
            "recommendation_id": "rec-1",
            "status": status,
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == status
    assert saved["status"] == status


def test_recommendations_sample_returns_200():
    response = client.get("/api/recommendations/sample")
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["count"] > 0
    assert "summary" in body
    assert "high_count" in body["summary"]
    high_count = body["summary"]["high_count"]
    assert body["summary"]["estimated_impact"] == "Directional; validate results after rollout."


def test_ai_unavailable_returns_friendly_error(monkeypatch):
    def unavailable(_insights):
        raise recommender.RecommendationUnavailableError("missing credentials")

    monkeypatch.setattr(recommendations_route, "generate_recommendations", unavailable)
    response = client.post("/api/recommendations", json={"data": SAMPLE_DATA})

    assert response.status_code == 503
    assert response.json()["error"] == "AI is unavailable, please try again."


def test_llm_duplicate_recommendations_are_deduplicated_and_source_metrics_attached(monkeypatch):
    generated_prompt = {}

    class FakeInteractions:
        def create(self, *, model, input, response_format):
            generated_prompt["model"] = model
            generated_prompt["input"] = input
            generated_prompt["response_format"] = response_format
            return SimpleNamespace(
                output_text=json.dumps(
                    {
                        "recommendations": [
                            {
                                "title": "Test a smaller budget adjustment",
                                "description": "Use a controlled test before scaling.",
                                "priority": "Medium",
                                "channel": "Meta",
                                "impact": "Medium",
                                "effort": "Low",
                                "action": "Run a controlled budget test",
                                "reason": "Meta produced $300 revenue from $100 spend.",
                                "spend": 999999,
                                "roi": 999999,
                            },
                            {
                                "title": "Scale the proven campaign",
                                "description": "Increase investment gradually.",
                                "priority": "High",
                                "channel": "Meta",
                                "impact": "High",
                                "effort": "Medium",
                                "action": "Increase budget gradually",
                                "reason": "Meta ROI is 200% based on supplied spend and revenue.",
                            },
                        ]
                    }
                )
            )

    class FakeClient:
        interactions = FakeInteractions()

    monkeypatch.setattr(recommender, "_get_client", lambda: FakeClient())
    generated = recommender.generate_recommendations(
        {
            "kpis": {"total_spend": 100, "total_revenue": 300},
            "channel_breakdown": [
                {"channel": "Meta", "spend": 100, "revenue": 300, "roi": 200}
            ],
        }
    )

    assert "Meta" in generated_prompt["input"]
    assert generated_prompt["response_format"]["mime_type"] == "application/json"
    assert generated_prompt["response_format"]["schema"]["required"] == ["recommendations"]
    assert generated[0]["priority"] == "High"
    assert generated[0]["spend"] == 100
    assert generated[0]["roi"] == 200
    assert len(generated) == 1
    assert "Generate 1 DISTINCT recommendations" in generated_prompt["input"]
    assert "NEVER reuse the same ROI, spend, and conversions" in generated_prompt["input"]


def test_llm_campaign_recommendation_uses_campaign_level_source_metrics(monkeypatch):
    recorded_prompt = {}

    class FakeInteractions:
        def create(self, *, model, input, response_format):
            recorded_prompt["input"] = input
            return SimpleNamespace(
                output_text=json.dumps(
                    {
                        "recommendations": [
                            {
                                "title": "Review Brand Search",
                                "description": "Review the campaign allocation.",
                                "priority": "Medium",
                                "channel": "Meta",
                                "campaign": "Brand Search",
                                "impact": "Medium",
                                "effort": "Low",
                                "action": "Review the campaign allocation.",
                                "reason": "Brand Search generated four conversions.",
                            }
                        ]
                    }
                )
            )

    class FakeClient:
        interactions = FakeInteractions()

    monkeypatch.setattr(recommender, "_get_client", lambda: FakeClient())
    generated = recommender.generate_recommendations(
        {
            "channel_breakdown": [
                {"channel": "Meta", "spend": 1000, "revenue": 2000, "conversions": 80}
            ],
            "campaign_breakdown": [
                {
                    "campaign": "Brand Search",
                    "campaign_id": "campaign-1",
                    "channel": "Meta",
                    "spend": 30,
                    "revenue": 100,
                    "conversions": 4,
                }
            ],
        },
    )

    assert "campaign_breakdown" in recorded_prompt["input"]
    assert len(generated) == 1
    assert generated[0]["campaign_id"] == "campaign-1"
    assert generated[0]["spend"] == 30
    assert generated[0]["conversions"] == 4
    assert generated[0]["roi"] == pytest.approx((100 - 30) / 30 * 100)


def test_llm_invalid_json_is_rejected(monkeypatch):
    class FakeInteractions:
        def create(self, *, model, input, response_format):
            return SimpleNamespace(output_text="not json")

    class FakeClient:
        interactions = FakeInteractions()

    monkeypatch.setattr(recommender, "_get_client", lambda: FakeClient())
    with pytest.raises(recommender.InvalidRecommendationResponseError):
        recommender.generate_recommendations(
            {"channel_breakdown": [{"channel": "Meta", "spend": 100, "revenue": 300}]}
        )


def test_llm_unknown_channel_retries_and_normalizes_matching_channel(monkeypatch):
    class FakeInteractions:
        def __init__(self):
            self.calls = []
            self.responses = [
                {
                    "recommendations": [
                        {
                            "title": "Improve TikTok performance",
                            "description": "Review the campaign.",
                            "priority": "Medium",
                            "channel": "TikTok",
                            "impact": "Medium",
                            "effort": "Low",
                            "action": "Review the campaign",
                            "reason": "The input includes channel performance data.",
                        }
                    ]
                },
                {
                    "recommendations": [
                        {
                            "title": "Improve Meta performance",
                            "description": "Review the campaign.",
                            "priority": "Medium",
                            "channel": " meta ",
                            "impact": "Medium",
                            "effort": "Low",
                            "action": "Review the campaign",
                            "reason": "Meta produced $300 revenue from $100 spend.",
                        }
                    ]
                },
            ]

        def create(self, *, model, input, response_format):
            self.calls.append(input)
            return SimpleNamespace(
                output_text=json.dumps(self.responses[len(self.calls) - 1])
            )

    interactions = FakeInteractions()

    class FakeClient:
        pass

    FakeClient.interactions = interactions
    monkeypatch.setattr(recommender, "_get_client", lambda: FakeClient())

    generated = recommender.generate_recommendations(
        {
            "channel_breakdown": [
                {"channel": "Meta", "spend": 100, "revenue": 300}
            ]
        }
    )

    assert len(interactions.calls) == 2
    assert "TikTok" in interactions.calls[1]
    assert '["Meta"]' in interactions.calls[1]
    assert generated[0]["channel"] == "Meta"
    assert generated[0]["spend"] == 100


def test_llm_unknown_channel_after_retry_is_rejected(monkeypatch):
    invalid_response = json.dumps(
        {
            "recommendations": [
                {
                    "title": "Review performance",
                    "description": "Review the campaign.",
                    "priority": "Medium",
                    "channel": "TikTok",
                    "impact": "Medium",
                    "effort": "Low",
                    "action": "Review the campaign",
                    "reason": "The input includes channel performance data.",
                }
            ]
        }
    )

    class FakeInteractions:
        def __init__(self):
            self.calls = 0

        def create(self, *, model, input, response_format):
            self.calls += 1
            return SimpleNamespace(output_text=invalid_response)

    interactions = FakeInteractions()

    class FakeClient:
        pass

    FakeClient.interactions = interactions
    monkeypatch.setattr(recommender, "_get_client", lambda: FakeClient())

    with pytest.raises(recommender.UnknownRecommendationChannelError):
        recommender.generate_recommendations(
            {
                "channel_breakdown": [
                    {"channel": "Meta", "spend": 100, "revenue": 300}
                ]
            }
        )

    assert interactions.calls == 2


def test_recommendations_require_gemini_configuration(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(recommender.RecommendationUnavailableError):
        recommender._get_client()


def test_recommendations_per_channel_high_roi_case():
    # Spec case: Email ROI 642%, Google ROI 308% => at least 2 recs, both High
    payload = {
        "insights": {
            "channel_breakdown": [
                {"channel": "Email", "spend": 907, "revenue": 6740, "roi": 642, "clicks": 4993, "conversions": 341},
                {"channel": "Google", "spend": 2672, "revenue": 10910, "roi": 308, "clicks": 1736, "conversions": 163},
            ]
        }
    }
    response = client.post("/api/recommendations", json=payload)
    assert response.status_code == 200
    body = response.json()
    recs = body["recommendations"]
    assert len(recs) >= 2
    assert all(r["priority"] == "High" for r in recs)
    channels = {r["channel"] for r in recs}
    assert "Email" in channels
    assert "Google" in channels
    assert body["summary"]["high_count"] == len(recs)
    assert body["summary"]["estimated_impact"] == "Directional; validate results after rollout."


def test_icp_endpoint_uses_selected_market_analysis_and_brand_context(monkeypatch):
    received = {}
    profile = {
        "success": True,
        "status": "generated",
        "market": "Chile",
        "who": {
            "age_band": "Not present in the supplied dataset",
            "motivation": "Strategic hypothesis based on the market context.",
            "occasion": "Not present in the supplied dataset",
            "evidence": "Based on: Email",
        },
        "behaviour": "Profile grounded in the supplied campaign results.",
        "best_channels": [{"channel": "Email", "why": "Highest supplied ROI."}],
        "what_not_to_do": ["Avoid discounts.", "Avoid mass ads.", "Avoid mass distribution."],
    }

    def generate_icp(analysis, market, brand_context):
        received.update(analysis=analysis, market=market, brand_context=brand_context)
        return profile

    monkeypatch.setattr(recommendations_route, "generate_icp_profile", generate_icp)
    analysis = {
        "kpis": {"total_spend": 100, "total_revenue": 300},
        "channel_breakdown": [{"channel": "Email", "spend": 100, "revenue": 300}],
    }

    response = client.post(
        "/api/recommendations/icp",
        json={"market": "Chile", "analysis": analysis},
    )

    assert response.status_code == 200
    assert response.json() == profile
    assert received["analysis"] == analysis
    assert received["market"] == "Chile"
    assert "Chile" in received["brand_context"]
    assert "no mass marketing" in received["brand_context"].lower()


def test_icp_endpoint_reports_insufficient_data_without_persona(monkeypatch):
    def no_data(*_args):
        raise recommender.InsufficientICPDataError()

    monkeypatch.setattr(recommendations_route, "generate_icp_profile", no_data)
    response = client.post(
        "/api/recommendations/icp",
        json={"market": "China", "analysis": {"channel_breakdown": []}},
    )

    assert response.status_code == 200
    assert response.json() == {
        "success": True,
        "status": "insufficient_data",
        "message": "Insufficient data to define ICP for this market",
    }


def test_icp_llm_profile_is_market_and_evidence_grounded(monkeypatch):
    output = {
        "who": {
            "age_band": "Age is not available in the supplied dataset.",
            "motivation": "Strategic hypothesis: gifting may matter in this market.",
            "occasion": "Occasion is not available in the supplied dataset.",
            "evidence": "Based on: Private Client Email",
        },
        "behaviour": "The dataset shows conversions through email; research behaviors are not measured.",
        "best_channels": [
            {"channel": "Email", "why": "It generated 18 conversions from $100 spend."}
        ],
        "what_not_to_do": [
            "Avoid discounts.",
            "Avoid mass advertising.",
            "Avoid broad distribution.",
        ],
    }
    recorded = {}

    class FakeInteractions:
        def create(self, *, model, input, response_format):
            recorded.update(model=model, input=input, response_format=response_format)
            return SimpleNamespace(output_text=json.dumps(output))

    class FakeClient:
        interactions = FakeInteractions()

    monkeypatch.setattr(recommender, "_get_client", lambda: FakeClient())
    analysis = {
        "kpis": {"total_spend": 100, "total_revenue": 300},
        "channel_breakdown": [
            {"channel": "Email", "spend": 100, "revenue": 300, "conversions": 18}
        ],
        "top_campaigns": [
            {"campaign": "Private Client Email", "channel": "Email", "roi": 200}
        ],
    }

    profile = recommender.generate_icp_profile(
        analysis,
        market="China",
        brand_context="China: selective fragrance gifting. No discounts or mass marketing.",
    )

    assert profile["status"] == "generated"
    assert profile["market"] == "China"
    assert profile["who"]["age_band"].startswith("Not available in supplied dataset")
    assert profile["who"]["motivation"].startswith("Strategic hypothesis")
    assert profile["best_channels"][0]["channel"] == "Email"
    assert "not measured" in profile["behaviour"].lower()
    assert "China" in recorded["input"]
    assert "Private Client Email" in recorded["input"]
    assert "Never invent customer demographics" in recorded["input"]
    assert "maximum 6 words" in recorded["input"]
    assert "maximum 12 words" in recorded["input"]
    assert "one metric only" in recorded["input"]
    assert recorded["response_format"]["schema"] == recommender.ICP_RESPONSE_SCHEMA


def test_icp_llm_rejects_an_unobserved_channel(monkeypatch):
    invalid_output = {
        "who": {
            "age_band": "Not in data",
            "motivation": "Not in data",
            "occasion": "Not in data",
            "evidence": "Based on: Email",
        },
        "behaviour": "Not measured in supplied data.",
        "best_channels": [{"channel": "TikTok", "why": "Invented channel."}],
        "what_not_to_do": ["Avoid discounts.", "Avoid mass ads.", "Avoid broad distribution."],
    }

    class FakeInteractions:
        def create(self, *, model, input, response_format):
            return SimpleNamespace(output_text=json.dumps(invalid_output))

    class FakeClient:
        interactions = FakeInteractions()

    monkeypatch.setattr(recommender, "_get_client", lambda: FakeClient())
    with pytest.raises(recommender.InvalidRecommendationResponseError):
        recommender.generate_icp_profile(
            {"channel_breakdown": [{"channel": "Email", "spend": 100, "revenue": 200}]},
            market="China",
            brand_context="Brand context.",
        )


@pytest.mark.parametrize(
    "analysis",
    [{}, {"channel_breakdown": [{"channel": "Email"}]}],
)
def test_icp_llm_does_not_run_without_channel_metrics(monkeypatch, analysis):
    monkeypatch.setattr(
        recommender,
        "_get_client",
        lambda: pytest.fail("The LLM must not be called without evidence"),
    )

    with pytest.raises(recommender.InsufficientICPDataError):
        recommender.generate_icp_profile(
            analysis,
            market="China",
            brand_context="Brand context.",
        )


def test_icp_parses_fenced_json_with_extra_text_and_missing_optional_fields():
    response_text = """The profile follows:
```json
{
  "who": {"evidence": "Based on: Gift Set Retargeting"},
  "best_channels": [{"channel": "Social"}]
}
```
End of profile."""

    profile = recommender._parse_icp_response(
        response_text,
        [{"channel": "Social"}],
        [{"campaign": "Gift Set Retargeting"}],
    )

    assert profile["who"]["age_band"] == "Not available in provided data"
    assert profile["who"]["motivation"] == "Not available in provided data"
    assert profile["who"]["occasion"] == "Not available in provided data"
    assert profile["who"]["evidence"] == "Based on: Gift Set Retargeting"
    assert profile["behaviour"] == "Not available in provided data"
    assert profile["best_channels"] == [
        {"channel": "Social", "why": "Not available in provided data"}
    ]
    assert profile["what_not_to_do"] == ["Not available in provided data"] * 3


def test_icp_route_returns_502_when_core_profile_is_missing(monkeypatch):
    class FakeInteractions:
        def create(self, *, model, input, response_format):
            return SimpleNamespace(
                output_text=json.dumps(
                    {
                        "behaviour": "Not measured.",
                        "best_channels": [{"channel": "Email", "why": "Top observed ROI."}],
                        "what_not_to_do": ["Avoid discounts.", "Avoid mass ads.", "Avoid broad reach."],
                    }
                )
            )

    class FakeClient:
        interactions = FakeInteractions()

    monkeypatch.setattr(recommender, "_get_client", lambda: FakeClient())
    response = client.post(
        "/api/recommendations/icp",
        json={
            "market": "China",
            "analysis": {
                "kpis": {"total_spend": 300, "total_revenue": 750},
                "channel_breakdown": [
                    {"channel": "Email", "spend": 300, "revenue": 750}
                ],
            },
        },
    )

    assert response.status_code == 502
    assert response.json()["error"] == "ICP generation failed, please retry."


def test_icp_retries_once_after_invalid_output_then_returns_generated_profile(monkeypatch):
    valid_output = {
        "who": {
            "age_band": "Not measured",
            "motivation": "Not measured",
            "occasion": "Not measured",
            "evidence": "Based on: Gift Set Retargeting",
        },
        "behaviour": "Not measured in provided data.",
        "best_channels": [
            {"channel": "Social", "why": "Highest observed revenue."}
        ],
        "what_not_to_do": [
            "Avoid discounts.",
            "Avoid mass ads.",
            "Avoid broad distribution.",
        ],
    }

    class FakeInteractions:
        def __init__(self):
            self.calls = []
            self.outputs = ["not valid JSON", json.dumps(valid_output)]

        def create(self, *, model, input, response_format):
            self.calls.append(input)
            return SimpleNamespace(output_text=self.outputs[len(self.calls) - 1])

    interactions = FakeInteractions()

    class FakeClient:
        pass

    FakeClient.interactions = interactions
    monkeypatch.setattr(recommender, "_get_client", lambda: FakeClient())
    response = client.post(
        "/api/recommendations/icp",
        json={
            "market": "China",
            "analysis": {
                "kpis": {"total_spend": 300, "total_revenue": 750},
                "channel_breakdown": [
                    {"channel": "Social", "spend": 200, "revenue": 250}
                ],
                "campaign_breakdown": [
                    {
                        "campaign": "Gift Set Retargeting",
                        "channel": "Social",
                        "spend": 200,
                        "revenue": 250,
                    }
                ],
            },
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "generated"
    assert response.json()["market"] == "China"
    assert len(interactions.calls) == 2
    assert "Return ONLY valid JSON" in interactions.calls[1]
