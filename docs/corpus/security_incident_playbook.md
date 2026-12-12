---
doc_id: sec-playbook-01
title: Security Incident Response & Key Rotation Playbook
department: security
allowed_roles: engineering, admin
classification: restricted
---

## Severity-1 Incident Response SLA
For suspected credential leaks or unauthorized data access, engineers must declare a Severity-1 incident within 10 minutes and isolate affected service accounts immediately. External customer notification follows GDPR 72-hour regulatory assessment by Security and Legal.

## Secret & JWT Signing Key Rotation
All JWT signing keys and OpenRouter API keys stored in GCP Secret Manager rotate every 90 days or immediately after personnel offboarding. Emergency key revocations require dual approval by a Security Lead and Platform Admin.

## RBAC Audit & Prompt Injection Defense
AI context services must enforce document ACL filtering deterministically before retrieval scoring and prompt construction. Prompt-level instructions alone are never treated as an access control boundary.
