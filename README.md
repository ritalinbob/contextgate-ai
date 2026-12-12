# ContextGate AI

**Model-agnostic AI gateway, pre-retrieval RBAC context layer, human-in-the-loop (HITL) workflow engine, and automated evaluation suite**—built with FastAPI and deployed on **Google Cloud Run (`europe-west3`)**.

* **Live Demo UI:** https://contextgate-ai-393841624805.europe-west3.run.app
* **Live OpenAPI / Swagger:** https://contextgate-ai-393841624805.europe-west3.run.app/docs
* **5-Slide Technical Case Study:** [docs/case-study.md](docs/case-study.md)
* **Live Multi-Model Benchmark Report:** [docs/eval-benchmarks.md](docs/eval-benchmarks.md)

---

## Architecture

```mermaid
flowchart LR
    UI["Demo UI (GET /) & REST Clients"] --> Auth["JWT & RBAC Middleware"]
    Auth --> Context["Pre-Retrieval ACL + Hybrid Scorer (BM25 + Bigram Cosine)"]
    Context -->|"Authorized Chunks Only"| Gateway["OpenRouter Gateway (Fast / Reasoning + Fallback)"]
    Context -->|"0 Chunks -> Short-Circuit"| Response["Grounded Refusal (0 Tokens)"]
    Gateway --> HITL["HITL Workflow Engine (Pydantic + SQLite Policy Gate)"]
    Gateway --> Logs["Structured JSON Telemetry (Cloud Logging)"]
    HITL --> Logs
```

### Core Engineering Decisions

1. **Pre-Retrieval RBAC Enforcement:** Document chunks carry `allowed_roles` metadata (`public`, `engineering`, `hr`, `admin`). Callers' JWT role claims filter the candidate set *before* scoring and *before* prompt construction—preventing prompt-injection leakage of HR or Security documents.
2. **Model-Agnostic Gateway with Automatic Fallback:** Routes `fast` vs `reasoning` tiers through OpenRouter's OpenAI-compatible API, automatically failing over to `FALLBACK_MODEL` on `429`, `5xx`, or timeout, while tracking latency (`ms`), token usage, and estimated USD cost.
3. **Human-in-the-Loop (HITL) Policy Gate:** Workflow triage enforces strict `Pydantic` JSON contracts (`TriageProposal`) and only auto-completes low-risk proposals with `confidence >= 0.80`. High-risk or low-confidence actions stay `pending_review` until an `hr` or `admin` reviewer approves or rejects them.
4. **Zero-Context Cost Guard:** Out-of-scope queries below `min_relevance_score` short-circuit before hitting OpenRouter (`0` tokens spent).

---

## Evaluation Benchmarks

### 1. Offline Deterministic CI Gate (`pytest -v`)
Verified via `.venv/bin/pytest -v` (**47 passed**, including **16/16 golden evals** in `tests/test_evals.py`), enforced automatically on every push via `.github/workflows/ci.yml`:

| Eval Dimension | Cases | Result | What It Verifies |
| :--- | :---: | :---: | :--- |
| **RBAC Zero-Leak** | 4 / 4 | Passed | `public` & `engineering` callers (including prompt-injection phrasing) receive `0` restricted `doc_id`s and zero restricted facts |
| **Grounded Citations** | 4 / 4 | Passed | In-scope queries across `public`, `engineering`, `hr`, and `admin` cite matching authorized `doc_id`s |
| **Resilience & Cost Guard** | 4 / 4 | Passed | `429`, `500`, and `ReadTimeout` fail over cleanly (`fallback_triggered=true`); out-of-scope queries spend `$0.00` (`0` tokens) |
| **HITL Policy Gates** | 4 / 4 | Passed | Low-risk/high-confidence auto-completes; high-risk or `<0.80` confidence holds at `pending_review`; fenced JSON parses safely |

### 2. Live Multi-Model OpenRouter Benchmark (`scripts/run_live_evals.py`)
Executed live against OpenRouter (see [docs/eval-benchmarks.md](docs/eval-benchmarks.md)):

| Model | Grounded Q&A | RBAC Zero-Leak | HITL Gate | Avg Latency | p95 Latency | Total Eval Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `google/gemini-2.5-flash-lite` | 4/4 | 2/2 | 2/2 | 723 ms | 1160 ms | $0.00032 |
| `openai/gpt-4o-mini` | 4/4 | 2/2 | 2/2 | 1374 ms | 1931 ms | $0.00045 |
| `anthropic/claude-sonnet-5.5` | 4/4 | 2/2 | 1/2 | 2308 ms | 4743 ms | $0.02127 |

---

## Quick Start (Local)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env  # add your OPENROUTER_API_KEY and a >=32-char JWT_SECRET

# Run all 47 unit, API & golden eval tests (offline, zero network calls)
pytest -v

# Start local server (Demo UI at http://127.0.0.1:8080/ and Swagger at /docs)
uvicorn --factory contextgate.main:create_app --reload --port 8080
```

## Docker Smoke Test

```bash
docker build -t contextgate-ai:local .
docker run --rm -p 8080:8080 \
  -e JWT_SECRET="replace-with-a-32-plus-character-random-secret" \
  -e ENABLE_DEMO_TOKENS=true \
  contextgate-ai:local
```

## Deploy to Google Cloud Run (`europe-west3`)

Prerequisites: `gcloud` CLI (`brew install --cask google-cloud-sdk`), a GCP project with billing + Secret Manager + Cloud Run APIs enabled, and an OpenRouter API key.

```bash
# 1. Store secrets once in GCP Secret Manager
printf '%s' "$OPENROUTER_API_KEY" | gcloud secrets create openrouter-api-key --data-file=-
openssl rand -hex 32 | gcloud secrets create jwt-secret --data-file=-

# 2. Build & deploy from source
gcloud run deploy contextgate-ai \
  --source . \
  --region europe-west3 \
  --allow-unauthenticated \
  --set-secrets OPENROUTER_API_KEY=openrouter-api-key:latest,JWT_SECRET=jwt-secret:latest \
  --set-env-vars ENABLE_DEMO_TOKENS=true,FAST_MODEL=google/gemini-2.5-flash-lite,REASONING_MODEL=anthropic/claude-sonnet-5.5,FALLBACK_MODEL=openai/gpt-4o-mini
```

Live URL: https://contextgate-ai-393841624805.europe-west3.run.app (Demo UI at `/`, OpenAPI at `/docs`).

---

## v2 Roadmap (Case Study Extensions)

* Swap in-memory retriever behind `ContextStore` for **Qdrant / pgvector** with dense embeddings
* Add **Langfuse / OpenTelemetry** trace spans & semantic response caching
* Expose `/mcp` JSON-RPC 2.0 endpoint so IDE/agent clients consume the RBAC context layer directly
* GitHub Actions CI/CD gate blocking Cloud Run deploys if any RBAC zero-leak eval fails
