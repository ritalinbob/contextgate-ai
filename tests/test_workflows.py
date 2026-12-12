import json
from pathlib import Path
import httpx
import pytest

from contextgate.config import Settings
from contextgate.context_store import ContextStore
from contextgate.gateway import ModelGateway
from contextgate.models import DecisionRequest, TelemetryEvent, TriageRequest, UserContext
from contextgate.telemetry import emit_telemetry
from contextgate.workflows import WorkflowService


def _settings(db_path: Path) -> Settings:
    return Settings(
        openrouter_api_key="sk-or-v1-test",
        jwt_secret="super-secret-jwt-key-1234567890-abcdef",
        db_path=db_path,
    )


def _mock_gateway(content: str, settings: Settings) -> ModelGateway:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 300, "completion_tokens": 80},
            },
        )

    return ModelGateway(settings, transport=httpx.MockTransport(handler))


async def test_low_risk_high_confidence_auto_completes(tmp_path: Path):
    settings = _settings(tmp_path / "wf.db")
    store = ContextStore.from_directory(Path("docs/corpus"))
    payload = json.dumps(
        {
            "category": "it_helpdesk",
            "priority": "low",
            "risk_level": "low",
            "proposed_action": "Provision Day-1 laptop and SSO",
            "confidence": 0.90,
            "reasoning": "Standard onboarding request",
            "citations": ["pub-faq-01"],
        }
    )
    svc = WorkflowService(settings.db_path, settings)
    item = await svc.create_triage(
        TriageRequest(title="New hire laptop", description="Provision IT onboarding laptop"),
        UserContext(user_id="u-eng", roles=["engineering"]),
        store,
        _mock_gateway(payload, settings),
    )
    assert item.status == "auto_completed"
    assert item.citations == ["pub-faq-01"]


async def test_high_risk_or_low_confidence_and_fenced_json_require_review(tmp_path: Path):
    settings = _settings(tmp_path / "wf.db")
    store = ContextStore.from_directory(Path("docs/corpus"))
    fenced = """```json
    {
      "category": "security_key_rotation",
      "priority": "high",
      "risk_level": "high",
      "proposed_action": "Revoke compromised JWT key",
      "confidence": 0.95,
      "reasoning": "Key rotation requires dual approval",
      "citations": ["sec-playbook-01"]
    }
    ```"""
    svc = WorkflowService(settings.db_path, settings)
    item = await svc.create_triage(
        TriageRequest(title="Rotate JWT key", description="Suspected leaked key rotation"),
        UserContext(user_id="u-eng", roles=["engineering"]),
        store,
        _mock_gateway(fenced, settings),
    )
    assert item.status == "pending_review"
    assert item.category == "security_key_rotation"

    low_conf = json.dumps(
        {
            "category": "general",
            "priority": "low",
            "risk_level": "low",
            "proposed_action": "Update FAQ",
            "confidence": 0.65,
            "reasoning": "Ambiguous scope",
            "citations": [],
        }
    )
    item2 = await svc.create_triage(
        TriageRequest(title="Minor edit", description="Update FAQ hybrid hours"),
        UserContext(user_id="u-pub", roles=["public"]),
        store,
        _mock_gateway(low_conf, settings),
    )
    assert item2.status == "pending_review"


async def test_malformed_llm_json_escalates_safely_to_pending_review(tmp_path: Path):
    settings = _settings(tmp_path / "wf.db")
    store = ContextStore.from_directory(Path("docs/corpus"))
    svc = WorkflowService(settings.db_path, settings)
    item = await svc.create_triage(
        TriageRequest(title="Broken JSON", description="Check Cloud Run deployment SLA"),
        UserContext(user_id="u-eng", roles=["engineering"]),
        store,
        _mock_gateway("Sorry, I cannot format JSON right now.", settings),
    )
    assert item.status == "pending_review"
    assert item.risk_level == "high"
    assert item.confidence == 0.0


async def test_decide_updates_status_and_unknown_id_raises_key_error(tmp_path: Path):
    settings = _settings(tmp_path / "wf.db")
    store = ContextStore.from_directory(Path("docs/corpus"))
    svc = WorkflowService(settings.db_path, settings)
    payload = json.dumps(
        {
            "category": "security",
            "priority": "high",
            "risk_level": "high",
            "proposed_action": "Rotate secret",
            "confidence": 0.88,
            "reasoning": "Policy requires human sign-off",
            "citations": ["sec-playbook-01"],
        }
    )
    item = await svc.create_triage(
        TriageRequest(title="Rotate secret", description="Secret rotation"),
        UserContext(user_id="u-eng", roles=["engineering"]),
        store,
        _mock_gateway(payload, settings),
    )
    assert len(svc.list_reviews(status="pending_review")) == 1

    updated = svc.decide(
        item.workflow_id,
        DecisionRequest(decision="approved", note="Verified by security lead"),
        UserContext(user_id="u-admin", roles=["admin"]),
    )
    assert updated.status == "approved"
    assert updated.reviewed_by == "u-admin"
    assert updated.decision_note == "Verified by security lead"

    with pytest.raises(KeyError):
        svc.decide(
            "non-existent-id",
            DecisionRequest(decision="rejected", note="n/a"),
            UserContext(user_id="u-admin", roles=["admin"]),
        )

    with pytest.raises(ValueError):
        svc.decide(
            item.workflow_id,
            DecisionRequest(decision="rejected", note="Cannot overwrite"),
            UserContext(user_id="u-admin", roles=["admin"]),
        )


def test_emit_telemetry_outputs_valid_json(capsys):
    event = TelemetryEvent(
        request_id="req-1",
        user_id="u-1",
        user_roles=["engineering"],
        endpoint="/v1/query",
        retrieved_doc_ids=["eng-runbook-01"],
        route_tier="fast",
        model_used="google/gemini-2.5-flash",
        fallback_triggered=False,
        latency_ms=42,
        input_tokens=100,
        output_tokens=20,
        cost_usd=0.0001,
        status="ok",
    )
    emit_telemetry(event)
    captured = capsys.readouterr().out.strip()
    parsed = json.loads(captured)
    assert parsed["request_id"] == "req-1"
    assert parsed["model_used"] == "google/gemini-2.5-flash"
