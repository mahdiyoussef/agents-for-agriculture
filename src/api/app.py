"""Secure FastAPI application for the agriculture RAG platform."""

from __future__ import annotations

from collections import defaultdict, deque
import logging
import asyncio
from dataclasses import asdict
import os
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response
import httpx
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from src.core.entities.evidence import QueryContext
from src.infrastructure.query_runtime import build_query_service
from src.utils.tracing import current_trace_id, span, trace_scope

from .auth import build_current_user, issue_token, verify_password
from src.agents.agriculture import AgentMemoryStore, AgentRequest, build_default_registry
from .guardrails import redact_secrets, validate_question
from .mcp import MCPClient
from .models import (
    AgentInfo,
    AgentRunRequest,
    AgentRunResponse,
    MemoryEntryResponse,
    QueryRequest,
    QueryResponse,
    SearchRequest,
    TokenRequest,
    TokenResponse,
)
from .settings import APISettings
from .web_search import WebSearchAgent


def create_app(settings: APISettings | None = None, validate_settings: bool = True, *, query_service=None) -> FastAPI:
    """Create a configured API instance; dependency injection keeps tests isolated."""
    settings = settings or APISettings()
    query_service = query_service or build_query_service(settings)
    query_slots = asyncio.Semaphore(settings.query_max_inflight)
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if validate_settings:
            settings.validate()
        try:
            yield
        finally:
            await run_in_threadpool(query_service.close)

    app = FastAPI(title=settings.api_title, version=settings.api_version, lifespan=lifespan)
    app.state.query_service = query_service
    agent_registry = build_default_registry()
    memory_store = AgentMemoryStore(
        settings.agent_memory_db,
        settings.agent_memory_max_entries,
        settings.agent_memory_retention_days,
    )
    audit_logger = logging.getLogger("agriculture_rag.audit")
    request_windows: dict[str, deque[float]] = defaultdict(deque)

    @app.middleware("http")
    async def request_controls(request, call_next):
        with trace_scope() as trace_id, span("http.request", {"method": request.method}) as request_span:
            client = request.client.host if request.client else "unknown"
            now = time.monotonic()
            window = request_windows[client]
            while window and now - window[0] >= 60:
                window.popleft()
            if len(window) >= settings.rate_limit_per_minute:
                response = JSONResponse(status_code=429, content={"detail": "Rate limit exceeded"})
            else:
                window.append(now)
                response = await call_next(request)
            request_span.set("http_status", response.status_code)
            response.headers["X-Request-ID"] = trace_id
            audit_logger.info("%s %s", request.method, response.status_code)
            return response
    if settings.allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.allowed_origins),
            allow_credentials=True,
            allow_methods=["GET", "POST", "PATCH", "DELETE"],
            allow_headers=["Authorization", "Content-Type"],
        )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "provider": settings.provider}

    @app.post("/auth/token", response_model=TokenResponse)
    async def token(request: TokenRequest) -> TokenResponse:
        if settings.auth_mode != "local":
            raise HTTPException(status_code=404, detail="Local token issuance is disabled")
        configured = settings.admin_password_hash
        valid_password = (
            verify_password(request.password, configured)
            if configured
            else request.password == settings.admin_password
        )
        if request.username != settings.admin_username or not valid_password:
            raise HTTPException(status_code=401, detail="Invalid credentials")
        return TokenResponse(
            access_token=issue_token(request.username, "admin", settings),
            expires_in=settings.access_token_minutes * 60,
        )

    bearer_dependency = Depends(build_current_user(settings))

    @app.get("/agents", response_model=list[AgentInfo])
    async def agents(user: dict = bearer_dependency) -> list[AgentInfo]:
        return [AgentInfo(name=name) for name in agent_registry.names()]

    @app.post("/agents/{agent_name}/run", response_model=AgentRunResponse)
    async def run_agent(
        agent_name: str,
        request: AgentRunRequest,
        user: dict = bearer_dependency,
    ) -> AgentRunResponse:
        question = validate_question(request.question)
        memories = memory_store.recall(str(user.get("sub", "authenticated-user")), request.farm_id)
        context = dict(request.context)
        context["recent_memory"] = [
            {"role": item.role, "agent": item.agent_name, "content": item.content}
            for item in memories
        ]
        try:
            result = agent_registry.run(
                agent_name,
                AgentRequest(
                    user_id=str(user.get("sub", "authenticated-user")),
                    farm_id=request.farm_id,
                    question=question,
                    context=context,
                ),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        memory_store.remember(
            str(user.get("sub", "authenticated-user")),
            request.farm_id,
            "user",
            result.agent_name,
            question,
        )
        memory_store.remember(
            str(user.get("sub", "authenticated-user")),
            request.farm_id,
            "assistant",
            result.agent_name,
            result.answer,
        )
        return AgentRunResponse(**result.to_dict())

    @app.get("/agents/memory", response_model=list[MemoryEntryResponse])
    async def agent_memory(
        farm_id: str = "default",
        user: dict = bearer_dependency,
    ) -> list[MemoryEntryResponse]:
        entries = memory_store.recall(str(user.get("sub", "authenticated-user")), farm_id)
        return [MemoryEntryResponse(**entry.__dict__) for entry in entries]

    @app.delete("/agents/memory", status_code=204, response_class=Response, response_model=None)
    async def clear_agent_memory(
        farm_id: str = "default",
        user: dict = bearer_dependency,
    ) -> None:
        memory_store.forget(str(user.get("sub", "authenticated-user")), farm_id)

    @app.post("/query", response_model=QueryResponse)
    async def query(request: QueryRequest, user: dict = bearer_dependency) -> QueryResponse:
        question = validate_question(request.question)
        if request.use_agent or request.agent_name:
            agent_name = request.agent_name or "farm-copilot"
            try:
                result = agent_registry.run(
                    agent_name,
                    AgentRequest(
                        user_id=str(user.get("sub", "authenticated-user")),
                        farm_id="default",
                        question=question,
                        context={},
                    ),
                )
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            return QueryResponse(
                answer=redact_secrets(result.answer),
                provider="agriculture-agent",
                model=result.agent_name,
                sources=[item.source for item in result.evidence],
                trace_id=current_trace_id(),
            )
        context = QueryContext(str(user.get("sub", "authenticated-user")),
                               current_trace_id(), request.top_k, request.mode)
        # Retain default managed-provider direct inference; explicit rag mode
        # supplies the same public evidence pipeline to either generator.
        if request.mode == "default" and settings.provider == "bedrock":
            context = QueryContext(context.user_id, context.request_id, context.top_k, "direct")
        try:
            await asyncio.wait_for(query_slots.acquire(), timeout=settings.request_timeout_seconds)
        except TimeoutError as exc:
            raise HTTPException(503, "Query capacity is temporarily exhausted") from exc
        try:
            result = await run_in_threadpool(query_service.run, question, context)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(503, "Query provider unavailable") from exc
        finally:
            query_slots.release()
        return QueryResponse(answer=redact_secrets(result.answer), provider=result.provider,
            model=result.model, sources=[redact_secrets(source) for source in result.sources],
            evidence=[{**asdict(item), "text": redact_secrets(item.text)} for item in result.evidence],
            status=result.status, warnings=result.warnings, trace_id=context.request_id)

    @app.post("/web/search")
    async def web_search(request: SearchRequest, user: dict = bearer_dependency) -> dict:
        agent = WebSearchAgent(settings.web_search_url, settings.request_timeout_seconds)
        try:
            return {"results": await agent.search(request.query, request.limit)}
        except (httpx.HTTPError, ValueError) as exc:
            raise HTTPException(status_code=502, detail="Web search failed") from exc

    @app.get("/mcp/{server_index}/tools")
    async def mcp_tools(server_index: int, user: dict = bearer_dependency) -> dict:
        if server_index < 0 or server_index >= len(settings.mcp_servers):
            raise HTTPException(status_code=404, detail="MCP server is not configured")
        client = MCPClient(settings.mcp_servers, settings.request_timeout_seconds)
        try:
            return {"tools": await client.list_tools(settings.mcp_servers[server_index])}
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=502, detail="MCP request failed") from exc

    if os.getenv("FARM_MONITOR_DB") or os.getenv("FARM_MONITOR_DATABASE_URL"):
        from .farms import build_router
        from src.infrastructure.satellite.store import MonitorStore

        app.include_router(build_router(MonitorStore.configured(), build_current_user(settings), settings))

    return app


app = create_app(APISettings())
