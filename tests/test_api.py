import json
from pathlib import Path
import httpx
from fastapi.testclient import TestClient

from contextgate.config import Settings
from contextgate.main import create_app


def _test_settings(tmp_path: Path, enable_demo_tokens: bool = True) -> Settings:
    return Settings(
        openrouter_api_key="sk-or-v1-test",
        jwt_secret="super-secret-jwt-key-1234567890-abcdef",
        enable_demo_tokens=enable_demo_tokens,
        db_path=tmp_path / "api.db",
        corpus_dir=Path("docs/corpus"),
    )


def _ok_transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        if body.get("response_format"):
            content = json.dumps(
                {
                    "category": "security",
                    "priority": "high",
                    "risk_level": "high",
                    "proposed_action": "Rotate JWT signing key in Secret Manager",
                    "confidence": 0.91,
                    "reasoning": "Key rotation requires dual approval.",
                    "citations": ["sec-playbook-01"],
                }
            )
        else:
            content = "Services deploy to Cloud Run europe-west3 [eng-runbook-01]."
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 250, "completion_tokens": 45},
            },
        )

    return httpx.MockTransport(handler)


def test_health_and_unauthenticated_query_rejected(tmp_path: Path):
    app = create_app(_test_settings(tmp_path), transport=_ok_transport())
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["docs_loaded"] > 0

    unauth = client.post("/v1/query", json={"question": "How do we deploy?"})
    assert unauth.status_code == 401


def test_demo_token_query_grounding_and_zero_context_short_circuit(tmp_path: Path):
    app = create_app(_test_settings(tmp_path), transport=_ok_transport())
    client = TestClient(app)

    tok_resp = client.post("/v1/auth/demo-token", json={"role": "engineering"})
    assert tok_resp.status_code == 200
    token = tok_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    q_resp = client.post(
        "/v1/query",
        headers=headers,
        json={"question": "How is Cloud Run deployed in europe-west3?"},
    )
    assert q_resp.status_code == 200
    body = q_resp.json()
    assert body["citations"][0]["doc_id"] == "eng-runbook-01"
    assert body["input_tokens"] == 250

    short_resp = client.post(
        "/v1/query",
        headers=headers,
        json={"question": "quantum banana submarine recipe"},
    )
    assert short_resp.status_code == 200
    short_body = short_resp.json()
    assert short_body["citations"] == []
    assert short_body["input_tokens"] == 0
    assert short_body["output_tokens"] == 0
    assert short_body["estimated_cost_usd"] == 0.0


def test_demo_token_disabled_returns_403(tmp_path: Path):
    app = create_app(
        _test_settings(tmp_path, enable_demo_tokens=False),
        transport=_ok_transport(),
    )
    client = TestClient(app)
    resp = client.post("/v1/auth/demo-token", json={"role": "public"})
    assert resp.status_code == 403


def test_gateway_outage_returns_502(tmp_path: Path):
    def fail_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "down"})

    app = create_app(
        _test_settings(tmp_path),
        transport=httpx.MockTransport(fail_handler),
    )
    client = TestClient(app)
    token = client.post("/v1/auth/demo-token", json={"role": "engineering"}).json()["access_token"]
    resp = client.post(
        "/v1/query",
        headers={"Authorization": f"Bearer {token}"},
        json={"question": "How is Cloud Run deployed?"},
    )
    assert resp.status_code == 502
    assert "detail" in resp.json()


def test_workflow_triage_and_rbac_decision(tmp_path: Path):
    app = create_app(_test_settings(tmp_path), transport=_ok_transport())
    client = TestClient(app)

    eng_token = client.post("/v1/auth/demo-token", json={"role": "engineering"}).json()["access_token"]
    adm_token = client.post("/v1/auth/demo-token", json={"role": "admin"}).json()["access_token"]

    triage = client.post(
        "/v1/workflows/triage",
        headers={"Authorization": f"Bearer {eng_token}"},
        json={"title": "Rotate JWT key", "description": "Rotate leaked key in Secret Manager"},
    )
    assert triage.status_code == 200
    wf_id = triage.json()["workflow_id"]
    assert triage.json()["status"] == "pending_review"

    denied = client.post(
        f"/v1/workflows/{wf_id}/decision",
        headers={"Authorization": f"Bearer {eng_token}"},
        json={"decision": "approved", "note": "Self approve"},
    )
    assert denied.status_code == 403

    approved = client.post(
        f"/v1/workflows/{wf_id}/decision",
        headers={"Authorization": f"Bearer {adm_token}"},
        json={"decision": "approved", "note": "Dual approval granted"},
    )
    assert approved.status_code == 200
    assert approved.json()["status"] == "approved"

    reviews = client.get(
        "/v1/workflows/reviews",
        headers={"Authorization": f"Bearer {adm_token}"},
    )
    assert reviews.status_code == 200
    assert len(reviews.json()) == 1


def test_demo_ui_served(tmp_path: Path):
    app = create_app(_test_settings(tmp_path), transport=_ok_transport())
    client = TestClient(app)

    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    html = resp.text
    assert "ContextGate" in html
    assert "engineering" in html
    assert "pending_review" in html or "Review Queue" in html


def test_package_data_includes_static_html_for_wheel_builds():
    import tomllib

    pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    pkg_data = pyproject.get("tool", {}).get("setuptools", {}).get("package-data", {})
    assert "static/*.html" in pkg_data.get("contextgate", [])


def test_workflow_double_decision_returns_409_and_reviews_scoped_by_role(tmp_path: Path, capsys):
    app = create_app(_test_settings(tmp_path), transport=_ok_transport())
    client = TestClient(app)

    hr_tok = client.post("/v1/auth/demo-token", json={"role": "hr"}).json()["access_token"]
    pub_tok = client.post("/v1/auth/demo-token", json={"role": "public"}).json()["access_token"]
    adm_tok = client.post("/v1/auth/demo-token", json={"role": "admin"}).json()["access_token"]

    triage = client.post(
        "/v1/workflows/triage",
        headers={"Authorization": f"Bearer {hr_tok}"},
        json={"title": "HR salary adjustment", "description": "Update E3 salary band"},
    )
    assert triage.status_code == 200
    wf_id = triage.json()["workflow_id"]

    # Triage telemetry captures real gateway tokens
    out_lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines() if line.strip()]
    triage_events = [e for e in out_lines if e["endpoint"] == "/v1/workflows/triage"]
    assert triage_events and triage_events[-1]["input_tokens"] == 250

    # Public role cannot view HR-created workflows
    pub_reviews = client.get("/v1/workflows/reviews", headers={"Authorization": f"Bearer {pub_tok}"})
    assert pub_reviews.status_code == 200
    assert pub_reviews.json() == []

    # First approval succeeds; second decision on finalized item returns 409
    first = client.post(
        f"/v1/workflows/{wf_id}/decision",
        headers={"Authorization": f"Bearer {adm_tok}"},
        json={"decision": "approved", "note": "OK"},
    )
    assert first.status_code == 200

    second = client.post(
        f"/v1/workflows/{wf_id}/decision",
        headers={"Authorization": f"Bearer {adm_tok}"},
        json={"decision": "rejected", "note": "Too late"},
    )
    assert second.status_code == 409


def test_http_401_for_malformed_expired_and_wrong_secret_tokens(tmp_path: Path):
    from contextgate.auth import create_access_token

    settings = _test_settings(tmp_path)
    app = create_app(settings, transport=_ok_transport())
    client = TestClient(app)

    expired = create_access_token("u1", ["engineering"], settings, expires_minutes=-1)
    wrong_secret = create_access_token(
        "u1",
        ["engineering"],
        Settings(jwt_secret="completely-different-secret-key-12345678"),
    )

    for bad_token in ("not-a-jwt", expired, wrong_secret):
        resp = client.post(
            "/v1/query",
            headers={"Authorization": f"Bearer {bad_token}"},
            json={"question": "How is Cloud Run deployed?"},
        )
        assert resp.status_code == 401

