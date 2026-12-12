"""SQLite-backed HITL triage workflow service with schema and policy gates."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
from typing import Iterator
from uuid import uuid4
from pydantic import ValidationError

from contextgate.config import Settings
from contextgate.context_store import ContextStore, RetrievedChunk
from contextgate.gateway import ModelGateway
from contextgate.models import (
    DecisionRequest,
    TriageProposal,
    TriageRequest,
    UserContext,
    WorkflowItem,
)

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def _strip_code_fences(raw: str) -> str:
    return _CODE_FENCE_RE.sub("", raw.strip()).strip()


def _parse_triage_proposal(
    raw_content: str,
    title: str,
    authorized_doc_ids: list[str],
) -> TriageProposal:
    cleaned = _strip_code_fences(raw_content)
    try:
        proposal = TriageProposal.model_validate_json(cleaned)
        valid_citations = [
            c for c in proposal.citations if c in authorized_doc_ids
        ]
        return proposal.model_copy(update={"citations": valid_citations})
    except (ValidationError, ValueError):
        return TriageProposal(
            category="manual_triage",
            priority="medium",
            risk_level="high",
            proposed_action=f"Review request manually: {title}",
            confidence=0.0,
            reasoning="Model output failed schema validation; escalated for human review.",
            citations=authorized_doc_ids,
        )


def _build_triage_messages(
    req: TriageRequest,
    retrieved: list[RetrievedChunk],
) -> list[dict[str, str]]:
    if retrieved:
        context_block = "\n\n".join(
            f"[{r.chunk.doc_id}] ({r.chunk.title})\n{r.chunk.content}"
            for r in retrieved
        )
    else:
        context_block = "NO_AUTHORIZED_CONTEXT"

    system_prompt = (
        "You are an enterprise operations triage engine. Analyze the request using ONLY "
        "the <authorized_context> below. Respond with strictly valid JSON matching keys: "
        'category (string), priority ("low"|"medium"|"high"), risk_level ("low"|"high"), '
        "proposed_action (string), confidence (float 0.0-1.0), reasoning (string), "
        "citations (list of matching doc_id strings). Mark risk_level='high' for security, "
        "credentials, permissions, production changes, or HR/compensation actions.\n\n"
        f"<authorized_context>\n{context_block}\n</authorized_context>"
    )
    user_prompt = f"Title: {req.title}\nDescription: {req.description}"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


class WorkflowService:
    """Manages triage creation, HITL policy gates, and SQLite persistence."""

    def __init__(self, db_path: Path, settings: Settings) -> None:
        self._db_path = Path(db_path)
        self._settings = settings
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self._db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS workflows (
                    workflow_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    requester_id TEXT NOT NULL,
                    requester_roles TEXT NOT NULL,
                    category TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    proposed_action TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    reasoning TEXT NOT NULL,
                    citations TEXT NOT NULL,
                    status TEXT NOT NULL,
                    model_used TEXT NOT NULL,
                    fallback_triggered INTEGER NOT NULL,
                    latency_ms INTEGER NOT NULL,
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    estimated_cost_usd REAL NOT NULL,
                    reviewed_by TEXT,
                    decision_note TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(workflows)").fetchall()
            }
            if "input_tokens" not in cols:
                conn.execute("ALTER TABLE workflows ADD COLUMN input_tokens INTEGER NOT NULL DEFAULT 0")
            if "output_tokens" not in cols:
                conn.execute("ALTER TABLE workflows ADD COLUMN output_tokens INTEGER NOT NULL DEFAULT 0")

    def _row_to_item(self, row: sqlite3.Row) -> WorkflowItem:
        return WorkflowItem(
            workflow_id=row["workflow_id"],
            title=row["title"],
            description=row["description"],
            requester_id=row["requester_id"],
            requester_roles=json.loads(row["requester_roles"]),
            category=row["category"],
            priority=row["priority"],
            risk_level=row["risk_level"],
            proposed_action=row["proposed_action"],
            confidence=row["confidence"],
            reasoning=row["reasoning"],
            citations=json.loads(row["citations"]),
            status=row["status"],
            model_used=row["model_used"],
            fallback_triggered=bool(row["fallback_triggered"]),
            latency_ms=row["latency_ms"],
            input_tokens=int(row["input_tokens"]),
            output_tokens=int(row["output_tokens"]),
            estimated_cost_usd=row["estimated_cost_usd"],
            reviewed_by=row["reviewed_by"],
            decision_note=row["decision_note"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    def _save_item(self, item: WorkflowItem) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO workflows (
                    workflow_id, title, description, requester_id, requester_roles,
                    category, priority, risk_level, proposed_action, confidence,
                    reasoning, citations, status, model_used, fallback_triggered,
                    latency_ms, input_tokens, output_tokens, estimated_cost_usd,
                    reviewed_by, decision_note, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item.workflow_id,
                    item.title,
                    item.description,
                    item.requester_id,
                    json.dumps(item.requester_roles),
                    item.category,
                    item.priority,
                    item.risk_level,
                    item.proposed_action,
                    item.confidence,
                    item.reasoning,
                    json.dumps(item.citations),
                    item.status,
                    item.model_used,
                    int(item.fallback_triggered),
                    item.latency_ms,
                    item.input_tokens,
                    item.output_tokens,
                    item.estimated_cost_usd,
                    item.reviewed_by,
                    item.decision_note,
                    item.created_at.isoformat(),
                    item.updated_at.isoformat(),
                ),
            )

    async def create_triage(
        self,
        req: TriageRequest,
        user: UserContext,
        store: ContextStore,
        gateway: ModelGateway,
    ) -> WorkflowItem:
        """Retrieve authorized context, generate structured proposal, and apply HITL gate."""
        retrieved = store.search(
            query=f"{req.title} {req.description}",
            user_roles=user.roles,
            top_k=4,
            min_score=self._settings.min_relevance_score,
        )
        authorized_doc_ids = list(dict.fromkeys(r.chunk.doc_id for r in retrieved))
        messages = _build_triage_messages(req, retrieved)
        gw_result = await gateway.generate(
            messages=messages,
            route_tier=req.route_tier,
            json_mode=True,
        )
        proposal = _parse_triage_proposal(
            gw_result.content,
            req.title,
            authorized_doc_ids,
        )
        auto_ok = (
            proposal.risk_level == "low"
            and proposal.confidence >= self._settings.hitl_confidence_threshold
        )
        status = "auto_completed" if auto_ok else "pending_review"

        item = WorkflowItem(
            workflow_id=f"wf-{uuid4().hex[:10]}",
            title=req.title,
            description=req.description,
            requester_id=user.user_id,
            requester_roles=user.roles,
            category=proposal.category,
            priority=proposal.priority,
            risk_level=proposal.risk_level,
            proposed_action=proposal.proposed_action,
            confidence=proposal.confidence,
            reasoning=proposal.reasoning,
            citations=proposal.citations,
            status=status,
            model_used=gw_result.model_used,
            fallback_triggered=gw_result.fallback_triggered,
            latency_ms=gw_result.latency_ms,
            input_tokens=gw_result.input_tokens,
            output_tokens=gw_result.output_tokens,
            estimated_cost_usd=gw_result.estimated_cost_usd,
        )
        self._save_item(item)
        return item

    def list_reviews(
        self,
        status: str | None = None,
        user: UserContext | None = None,
    ) -> list[WorkflowItem]:
        """Return persisted workflow items scoped by caller role when non-reviewer."""
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM workflows WHERE status = ? ORDER BY created_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM workflows ORDER BY created_at DESC"
                ).fetchall()
        items = [self._row_to_item(row) for row in rows]
        if user is None or ({"hr", "admin"} & set(user.roles)):
            return items
        caller_roles = set(user.roles)
        return [
            item
            for item in items
            if item.requester_id == user.user_id or (caller_roles & set(item.requester_roles))
        ]

    def decide(
        self,
        workflow_id: str,
        decision: DecisionRequest,
        reviewer: UserContext,
    ) -> WorkflowItem:
        """Record human approval or rejection for a pending_review workflow item."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT status FROM workflows WHERE workflow_id = ?",
                (workflow_id,),
            ).fetchone()
            if existing is None:
                raise KeyError(f"Workflow {workflow_id} not found")
            if existing["status"] != "pending_review":
                raise ValueError(
                    f"Workflow {workflow_id} is already {existing['status']}"
                )

            cursor = conn.execute(
                """
                UPDATE workflows
                SET status = ?, reviewed_by = ?, decision_note = ?, updated_at = ?
                WHERE workflow_id = ? AND status = 'pending_review'
                """,
                (
                    decision.decision,
                    reviewer.user_id,
                    decision.note,
                    now,
                    workflow_id,
                ),
            )
            if cursor.rowcount == 0:
                raise ValueError(f"Workflow {workflow_id} is no longer pending_review")
            row = conn.execute(
                "SELECT * FROM workflows WHERE workflow_id = ?",
                (workflow_id,),
            ).fetchone()
        return self._row_to_item(row)
