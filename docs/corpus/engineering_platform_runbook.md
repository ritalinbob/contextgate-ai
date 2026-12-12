---
doc_id: eng-runbook-01
title: Shared AI Platform & Cloud Run Deployment Runbook
department: engineering
allowed_roles: engineering, admin
classification: internal
---

## Cloud Run Service Architecture
All shared AI gateway services run in Google Cloud Run region europe-west3 with managed TLS ingress, non-root Python 3.12 containers, and Secret Manager bindings for upstream LLM API keys. Scale-to-zero is enabled for staging, while production services maintain min-instances=1.

## Model Routing & Fallback Policy
Routine classification and RAG Q&A must target the fast model tier first to keep p95 latency under 1,200 ms. On HTTP 429 or 5xx upstream failures, the gateway automatically fails over to the secondary model tier and emits fallback_triggered=true in structured JSON logs.

## On-Call & PagerDuty Escalation
Production API availability alerts route to the Platform On-Call rotation in PagerDuty with a 15-minute acknowledgment SLA. Post-incident reviews are required within 48 hours for any outage exceeding 10 minutes.
