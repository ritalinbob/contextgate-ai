# ContextGate AI — Design Spec (v1 MVP)

> **Target Deployment:** Google Cloud Run (`europe-west3`)
> **LLM Provider:** OpenRouter (`https://openrouter.ai/api/v1/chat/completions`)
> **Demo UI:** Served directly from FastAPI (`GET /`) — $0 extra hosting cost
> **Project Root:** `/Users/Geza/.gemini/antigravity/scratch/contextgate-ai`

---

## 1. Goal

Build and deploy a production-style **Model-Agnostic AI Gateway, Permission-Aware Context Layer, Human-in-the-Loop (HITL) Workflow Engine, and Automated Evaluation Harness** in time for a Sunday night job application, while serving as a clean foundation for a deep-dive interview Case Study.

---

## 2. Core Components & Responsibilities

1. **Auth & RBAC Middleware (`auth.py`)**
   - HS256 JWT verification via `PyJWT` (`Authorization: Bearer <token>`).
   - Extracts `user_id` and `roles` (`public`, `engineering`, `hr`, `admin`).
   - Demo token endpoint (`POST /v1/auth/demo-token`, gated by `ENABLE_DEMO_TOKENS`) mints real signed JWTs so interviewers can switch roles live in the Demo UI.
   - Missing/invalid/expired JWT returns `401 Unauthorized`. Approving/rejecting HITL workflows requires `hr` or `admin` role (`403 Forbidden` otherwise).

2. **Permission-Aware Context Layer (`context_store.py`)**
   - Loads Markdown knowledge docs (`docs/corpus/*.md`) with YAML-style metadata headers (`doc_id`, `title`, `department`, `allowed_roles`, `classification`) and chunks them cleanly.
   - **Pre-Retrieval ACL Filter:** Filters chunks by `allowed_roles ∩ user.roles != ∅` *before* relevance scoring and *before* prompt assembly. Unauthorized docs never enter the LLM prompt.
   - **Hybrid Scorer (Pure Python):** Combines BM25 lexical scoring + bigram/token cosine overlap (zero heavy ML/numpy dependencies for fast Python 3.12/3.14 builds and sub-second Cloud Run cold starts).
   - **Short-Circuit Guard:** If top score < `min_relevance_score` (default `0.15`) or `0` authorized chunks match, short-circuits before calling the LLM (`0` tokens spent) and returns a safe refusal with `citations=[]`.

3. **Model-Agnostic Gateway (`gateway.py`)**
   - Async `httpx` client targeting OpenRouter (`https://openrouter.ai/api/v1/chat/completions`) with OpenAI-compatible payloads.
   - Routes by policy tier (`fast` -> `FAST_MODEL`, `reasoning` -> `REASONING_MODEL`) or explicit allowed model override.
   - **Automatic Fallback:** Retries/fails over to `FALLBACK_MODEL` on `429`, `5xx`, or request timeout, recording `fallback_triggered=True`.
   - Computes `latency_ms`, `input_tokens`, `output_tokens`, and `estimated_cost_usd` from a configurable model pricing table.
   - Raises `GatewayUnavailableError` (`502`) only if both primary and fallback fail.

4. **HITL Workflow Engine (`workflows.py`)**
   - `POST /v1/workflows/triage`: Retrieves authorized context -> prompts gateway for structured JSON matching `TriageProposal` (`category`, `priority`, `proposed_action`, `confidence`, `reasoning`, `citations`).
   - Strips markdown code fences if present before Pydantic validation; if parsing fails safely, falls back to a `pending_review` escalation or returns `502`.
   - **Deterministic Policy Gate:** Sets `status = "auto_completed"` only when `risk_level == "low"` AND `confidence >= 0.80`; otherwise sets `status = "pending_review"`.
   - Persists workflow items in SQLite (`DB_PATH`, defaulting to `/tmp/contextgate.db`).
   - `GET /v1/workflows/reviews` lists items; `POST /v1/workflows/{workflow_id}/decision` records `approved` or `rejected` with reviewer ID and note (`hr` or `admin` role required).

5. **Telemetry (`telemetry.py`)**
   - Emits one structured JSON log line per request (`timestamp`, `request_id`, `user_role`, `endpoint`, `retrieved_doc_ids`, `route_tier`, `model_used`, `fallback_triggered`, `latency_ms`, `cost_usd`, `status`) compatible with Google Cloud Logging.

6. **Interactive Demo UI (`static/index.html`)**
   - Served from FastAPI at `GET /` with zero extra hosting cost.
   - Role selector (`public`, `engineering`, `hr`, `admin`) -> acquires real demo JWT -> runs live `/v1/query` and `/v1/workflows/triage` -> displays grounded citations, model used, fallback badge, latency, cost, and HITL approval queue.

7. **Automated Evaluation Suite (`tests/test_evals.py`)**
   - 16 deterministic golden eval cases verifying: RBAC zero-leak across roles and prompt-injection attempts, grounded citation presence, out-of-scope zero-token refusal, primary->fallback resilience, and structured workflow schema + policy gate compliance.

---

## 3. Global Constraints

- Python `>=3.11` (compatible with local Python `3.14.3` and Docker `python:3.12-slim`).
- Pure-Python runtime dependencies only (`fastapi`, `uvicorn[standard]`, `pydantic`, `pydantic-settings`, `httpx`, `pyjwt`, `pytest`) — no `torch`, `numpy`, or heavy C extensions so container size stays small and Cloud Run cold starts stay fast.
- Never commit secrets (`.env` gitignored; Cloud Run uses GCP Secret Manager).
- All non-trivial business logic covered by offline TDD unit + eval tests using `httpx.MockTransport` (zero external network calls required to run `pytest`).
