from contextgate.config import Settings
from contextgate.models import QueryResponse, TriageProposal, UserContext


def test_settings_defaults_and_cost_table():
    settings = Settings(jwt_secret="test-secret")
    assert settings.openrouter_base_url == "https://openrouter.ai/api/v1"
    assert settings.min_relevance_score == 0.15
    assert settings.hitl_confidence_threshold == 0.80


def test_models_validate_contracts():
    user = UserContext(user_id="u1", roles=["engineering"])
    assert "engineering" in user.roles
    proposal = TriageProposal(
        category="access",
        priority="high",
        risk_level="high",
        proposed_action="Grant prod DB read access",
        confidence=0.92,
        reasoning="Matches engineering onboarding policy",
        citations=["eng-runbook-01"],
    )
    assert proposal.confidence == 0.92
    resp = QueryResponse(
        request_id="req-1",
        answer="Use Cloud Run.",
        citations=[],
        model_used="google/gemini-2.5-flash",
        fallback_triggered=False,
        latency_ms=120,
        input_tokens=100,
        output_tokens=20,
        estimated_cost_usd=0.0001,
    )
    assert resp.fallback_triggered is False
