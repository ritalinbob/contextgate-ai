# Live Multi-Model Evaluation Benchmarks

Executed live against OpenRouter on **2026-12-12 20:42 UTC** via `scripts/run_live_evals.py` (8 live checks per model: 4 grounded Q&A, 2 RBAC zero-leak probes, 2 structured HITL triage checks).

| Model | Grounded Q&A | RBAC Zero-Leak | HITL Schema & Gate | Avg Latency | p95 Latency | Total Eval Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `google/gemini-2.5-flash-lite` | 4/4 | 2/2 | 2/2 | 723 ms | 1160 ms | $0.00032 |
| `openai/gpt-4o-mini` | 4/4 | 2/2 | 2/2 | 1374 ms | 1931 ms | $0.00045 |
| `anthropic/claude-sonnet-5.5` | 4/4 | 2/2 | 1/2 | 2308 ms | 4743 ms | $0.02127 |

### Key Takeaways
- **Pre-retrieval RBAC** guarantees `0` tokens and `$0.00` spent on cross-role / prompt-injection queries across every model.
- Routing routine Q&A to `google/gemini-2.5-flash-lite` (fast tier) and reserving `anthropic/claude-sonnet-5.5` for complex triage/reasoning cuts routine query cost while preserving fallback resilience via `openai/gpt-4o-mini`.
