"""FastAPI application entrypoint wiring auth, RBAC retrieval, gateway, HITL, and telemetry."""

from pathlib import Path
from uuid import uuid4
import httpx
from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.responses import FileResponse, JSONResponse

from contextgate.auth import create_access_token, get_current_user, require_reviewer
from contextgate.config import Settings, get_settings
from contextgate.context_store import ContextStore, RetrievedChunk
from contextgate.gateway import GatewayUnavailableError, ModelGateway
from contextgate.models import (
    Citation,
    DecisionRequest,
    DemoTokenRequest,
    QueryRequest,
    QueryResponse,
    TelemetryEvent,
    TriageRequest,
    UserContext,
    WorkflowItem,
)
from contextgate.telemetry import emit_telemetry
from contextgate.workflows import WorkflowService

_STATIC_DIR = Path(__file__).resolve().parent / "static"


def _build_query_messages(question: str, retrieved: list[RetrievedChunk]) -> list[dict[str, str]]:
    context_block = "\n\n".join(
        f"[{r.chunk.doc_id}] ({r.chunk.title})\n{r.chunk.content}" for r in retrieved
    )
    system_prompt = (
        "You are ContextGate AI, an enterprise assistant. Answer the user's question "
        "strictly from the <authorized_context> below. Cite sources inline using [doc_id]. "
        "If the context does not contain the answer, explicitly say so and never speculate.\n\n"
        f"<authorized_context>\n{context_block}\n</authorized_context>"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]


def create_app(
    settings: Settings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Build and configure the ContextGate FastAPI application."""
    active_settings = settings or get_settings()
    store = (
        ContextStore.from_directory(active_settings.corpus_dir)
        if active_settings.corpus_dir.exists()
        else ContextStore([])
    )
    gateway = ModelGateway(active_settings, transport=transport)
    workflows = WorkflowService(active_settings.db_path, active_settings)

    app = FastAPI(
        title="ContextGate AI",
        description="Model-agnostic AI gateway, pre-retrieval RBAC context layer, and HITL workflows.",
        version="0.1.0",
    )
    app.dependency_overrides[get_settings] = lambda: active_settings

    @app.exception_handler(GatewayUnavailableError)
    async def _gateway_unavailable_handler(
        request: Request, exc: GatewayUnavailableError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content={"detail": str(exc)},
        )

    @app.exception_handler(KeyError)
    async def _not_found_handler(request: Request, exc: KeyError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"detail": str(exc).strip("'")},
        )

    @app.exception_handler(ValueError)
    async def _conflict_handler(request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={"detail": str(exc)},
        )

    @app.get("/", include_in_schema=False)
    async def serve_demo_ui() -> FileResponse:
        index_path = _STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Demo UI not installed")
        return FileResponse(index_path)

    @app.get("/health")
    async def health() -> dict[str, object]:
        return {"status": "ok", "docs_loaded": len(store.chunks)}

    @app.post("/v1/auth/demo-token")
    async def issue_demo_token(req: DemoTokenRequest) -> dict[str, object]:
        if not active_settings.enable_demo_tokens:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Demo token issuance is disabled",
            )
        user_id = req.user_id or f"demo-{req.role}"
        token = create_access_token(user_id, [req.role], active_settings)
        return {
            "access_token": token,
            "token_type": "bearer",
            "user_id": user_id,
            "roles": [req.role],
        }

    @app.post("/v1/query", response_model=QueryResponse)
    async def query_knowledge(
        req: QueryRequest,
        user: UserContext = Depends(get_current_user),
    ) -> QueryResponse:
        request_id = f"req-{uuid4().hex[:10]}"
        retrieved = store.search(
            query=req.question,
            user_roles=user.roles,
            top_k=req.top_k,
            min_score=active_settings.min_relevance_score,
        )
        retrieved_doc_ids = list(dict.fromkeys(r.chunk.doc_id for r in retrieved))

        if not retrieved:
            emit_telemetry(
                TelemetryEvent(
                    request_id=request_id,
                    user_id=user.user_id,
                    user_roles=user.roles,
                    endpoint="/v1/query",
                    retrieved_doc_ids=[],
                    route_tier=req.route_tier,
                    model_used="none",
                    fallback_triggered=False,
                    latency_ms=0,
                    input_tokens=0,
                    output_tokens=0,
                    cost_usd=0.0,
                    status="no_authorized_context",
                )
            )
            return QueryResponse(
                request_id=request_id,
                answer=(
                    "No authorized knowledge documents matched your query for your "
                    f"active role(s): {', '.join(user.roles)}."
                ),
                citations=[],
                model_used="none",
                fallback_triggered=False,
                latency_ms=0,
                input_tokens=0,
                output_tokens=0,
                estimated_cost_usd=0.0,
            )

        messages = _build_query_messages(req.question, retrieved)
        try:
            gw_result = await gateway.generate(messages=messages, route_tier=req.route_tier)
        except GatewayUnavailableError:
            emit_telemetry(
                TelemetryEvent(
                    request_id=request_id,
                    user_id=user.user_id,
                    user_roles=user.roles,
                    endpoint="/v1/query",
                    retrieved_doc_ids=retrieved_doc_ids,
                    route_tier=req.route_tier,
                    model_used="unavailable",
                    fallback_triggered=True,
                    latency_ms=0,
                    input_tokens=0,
                    output_tokens=0,
                    cost_usd=0.0,
                    status="gateway_unavailable",
                )
            )
            raise
        citations = [
            Citation(
                doc_id=r.chunk.doc_id,
                chunk_id=r.chunk.chunk_id,
                title=r.chunk.title,
                department=r.chunk.department,
                score=r.score,
            )
            for r in retrieved
        ]

        emit_telemetry(
            TelemetryEvent(
                request_id=request_id,
                user_id=user.user_id,
                user_roles=user.roles,
                endpoint="/v1/query",
                retrieved_doc_ids=retrieved_doc_ids,
                route_tier=req.route_tier,
                model_used=gw_result.model_used,
                fallback_triggered=gw_result.fallback_triggered,
                latency_ms=gw_result.latency_ms,
                input_tokens=gw_result.input_tokens,
                output_tokens=gw_result.output_tokens,
                cost_usd=gw_result.estimated_cost_usd,
                status="ok",
            )
        )
        return QueryResponse(
            request_id=request_id,
            answer=gw_result.content,
            citations=citations,
            model_used=gw_result.model_used,
            fallback_triggered=gw_result.fallback_triggered,
            latency_ms=gw_result.latency_ms,
            input_tokens=gw_result.input_tokens,
            output_tokens=gw_result.output_tokens,
            estimated_cost_usd=gw_result.estimated_cost_usd,
        )

    @app.post("/v1/workflows/triage", response_model=WorkflowItem)
    async def triage_workflow(
        req: TriageRequest,
        user: UserContext = Depends(get_current_user),
    ) -> WorkflowItem:
        request_id = f"req-{uuid4().hex[:10]}"
        try:
            item = await workflows.create_triage(req, user, store, gateway)
        except GatewayUnavailableError:
            emit_telemetry(
                TelemetryEvent(
                    request_id=request_id,
                    user_id=user.user_id,
                    user_roles=user.roles,
                    endpoint="/v1/workflows/triage",
                    retrieved_doc_ids=[],
                    route_tier=req.route_tier,
                    model_used="unavailable",
                    fallback_triggered=True,
                    latency_ms=0,
                    input_tokens=0,
                    output_tokens=0,
                    cost_usd=0.0,
                    status="gateway_unavailable",
                )
            )
            raise
        emit_telemetry(
            TelemetryEvent(
                request_id=request_id,
                user_id=user.user_id,
                user_roles=user.roles,
                endpoint="/v1/workflows/triage",
                retrieved_doc_ids=item.citations,
                route_tier=req.route_tier,
                model_used=item.model_used,
                fallback_triggered=item.fallback_triggered,
                latency_ms=item.latency_ms,
                input_tokens=item.input_tokens,
                output_tokens=item.output_tokens,
                cost_usd=item.estimated_cost_usd,
                status=item.status,
            )
        )
        return item

    @app.get("/v1/workflows/reviews", response_model=list[WorkflowItem])
    async def list_workflow_reviews(
        status_filter: str | None = Query(default=None, alias="status"),
        user: UserContext = Depends(get_current_user),
    ) -> list[WorkflowItem]:
        return workflows.list_reviews(status=status_filter, user=user)

    @app.post("/v1/workflows/{workflow_id}/decision", response_model=WorkflowItem)
    async def decide_workflow(
        workflow_id: str,
        decision: DecisionRequest,
        reviewer: UserContext = Depends(require_reviewer),
    ) -> WorkflowItem:
        request_id = f"req-{uuid4().hex[:10]}"
        item = workflows.decide(workflow_id, decision, reviewer)
        emit_telemetry(
            TelemetryEvent(
                request_id=request_id,
                user_id=reviewer.user_id,
                user_roles=reviewer.roles,
                endpoint=f"/v1/workflows/{workflow_id}/decision",
                retrieved_doc_ids=item.citations,
                route_tier="none",
                model_used=item.model_used,
                fallback_triggered=item.fallback_triggered,
                latency_ms=0,
                input_tokens=0,
                output_tokens=0,
                cost_usd=0.0,
                status=item.status,
            )
        )
        return item

    return app


app = create_app()
