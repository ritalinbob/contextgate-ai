"""Pydantic v2 data contracts for ContextGate AI."""

from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, Field


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class UserContext(BaseModel):
    """Authenticated caller identity and RBAC role claims."""

    user_id: str
    roles: list[str] = Field(min_length=1)


class DemoTokenRequest(BaseModel):
    """Request body for minting a scoped demo JWT."""

    role: Literal["public", "engineering", "hr", "admin"]
    user_id: str | None = None


class KnowledgeChunk(BaseModel):
    """Chunked document with pre-retrieval RBAC metadata."""

    chunk_id: str
    doc_id: str
    title: str
    department: str
    allowed_roles: list[str]
    classification: str
    content: str


class Citation(BaseModel):
    """Grounded citation returned to callers."""

    doc_id: str
    chunk_id: str
    title: str
    department: str
    score: float


class QueryRequest(BaseModel):
    """Permission-aware knowledge query payload."""

    question: str = Field(min_length=1, max_length=2000)
    route_tier: Literal["fast", "reasoning"] = "fast"
    top_k: int = Field(default=4, ge=1, le=10)


class QueryResponse(BaseModel):
    """Grounded answer with routing, latency, and cost telemetry."""

    request_id: str
    answer: str
    citations: list[Citation]
    model_used: str
    fallback_triggered: bool
    latency_ms: int
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float


class TriageRequest(BaseModel):
    """Automated workflow triage input."""

    title: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=4000)
    route_tier: Literal["fast", "reasoning"] = "reasoning"


class TriageProposal(BaseModel):
    """Structured LLM output contract for workflow triage."""

    category: str = Field(min_length=1)
    priority: Literal["low", "medium", "high"]
    risk_level: Literal["low", "high"]
    proposed_action: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = Field(min_length=1)
    citations: list[str] = Field(default_factory=list)


class WorkflowItem(BaseModel):
    """Persisted HITL workflow record."""

    workflow_id: str
    title: str
    description: str
    requester_id: str
    requester_roles: list[str]
    category: str
    priority: Literal["low", "medium", "high"]
    risk_level: Literal["low", "high"]
    proposed_action: str
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    citations: list[str]
    status: Literal["auto_completed", "pending_review", "approved", "rejected"]
    model_used: str
    fallback_triggered: bool
    latency_ms: int
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float
    reviewed_by: str | None = None
    decision_note: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class DecisionRequest(BaseModel):
    """Human reviewer approval or rejection decision."""

    decision: Literal["approved", "rejected"]
    note: str = Field(default="", max_length=1000)


class TelemetryEvent(BaseModel):
    """Structured JSON telemetry log event."""

    timestamp: datetime = Field(default_factory=utc_now)
    request_id: str
    user_id: str
    user_roles: list[str]
    endpoint: str
    retrieved_doc_ids: list[str]
    route_tier: str
    model_used: str
    fallback_triggered: bool
    latency_ms: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    status: str
