"""FastAPI server exposing AUIP and official AG-UI standard streaming endpoints.

Provides:
- ``POST /agent``: Standard AG-UI protocol endpoint consumed by ``@assistant-ui/react-ag-ui`` / ``@ag-ui/client``.
- ``POST /api/v1/auip/stream``: Canonical AUIP Server-Sent Events endpoint.
- ``GET /profiles``: Enumerate discoverable agent profiles for UI selectors.
- ``GET /health``: Liveness check.
"""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing, asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Literal

from ag_ui.core import RunAgentInput
from ag_ui.encoder import EventEncoder
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from loguru import logger
from pydantic import BaseModel, Field

from genai_tk.agents.harness import create_harness
from genai_tk.agents.harness.base import BaseHarness
from genai_tk.agents.harness.events import ClarificationEvent, EndEvent, ErrorEvent, StreamEvent, TokenEvent
from genai_tk.agents.harness.registry import list_harness_profiles, lookup_profile
from genai_tk.protocols.auip.ag_ui_bridge import harness_events_to_ag_ui
from genai_tk.protocols.auip.config import AuipServerSettings, AuipTask, auip_config


class AuipChatRequest(BaseModel):
    """Payload for the canonical AUIP SSE endpoint."""

    message: str = Field(..., description="User query message")
    profile: str | None = Field(default=None, description="Target agent profile key")
    thread_id: str | None = Field(default=None, description="Conversation thread identifier")


class ProfileCapabilities(BaseModel):
    """Features supported end to end by the current HTTP gateway."""

    uploads: bool = False
    artifacts: bool = False
    clarification: bool = False
    thread_history: bool = False
    todos: bool = False
    subagents: bool = False


class ProfileSummary(BaseModel):
    """Summary of an available agent profile."""

    key: str
    name: str
    kind: str = ""
    description: str = ""
    harness: str = ""
    capabilities: ProfileCapabilities = Field(default_factory=ProfileCapabilities)


class TaskSummary(AuipTask):
    """A configured task and the profiles currently available to run it."""

    key: str


class ThreadMessage(BaseModel):
    """A completed user or assistant message."""

    role: Literal["user", "assistant"]
    content: str


class ThreadSummary(BaseModel):
    """An in-process conversation."""

    thread_id: str
    profile: str
    created_at: str
    updated_at: str
    resumable: bool = True


class ThreadDetail(ThreadSummary):
    """Conversation and completed visible messages."""

    messages: list[ThreadMessage] = Field(default_factory=list)


class _ThreadSession:
    def __init__(self, thread_id: str, profile: str, harness: BaseHarness) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self.detail = ThreadDetail(thread_id=thread_id, profile=profile, created_at=now, updated_at=now)
        self.harness = harness
        # Never pass a caller-controlled ID to a persistent harness checkpointer.
        self.runtime_thread_id = uuid.uuid4().hex
        self.busy = False
        self.closed = False


async def _close_harness(harness: BaseHarness) -> None:
    """Close the harness and its owned DeerFlow SQLite connection, if initialized."""
    try:
        await harness.aclose()
    finally:
        if harness.name == "deerflow":
            client = getattr(harness, "_client", None)
            checkpointer = client.get_checkpointer() if client is not None else None
            conn = getattr(checkpointer, "conn", None)
            if conn is not None:
                conn.close()


def _extract_query_text(input_data: RunAgentInput) -> str:
    """Extract plain text message from incoming AG-UI RunAgentInput."""
    if not input_data.messages:
        return ""
    last_msg = input_data.messages[-1]
    content = getattr(last_msg, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if hasattr(part, "text"):
                parts.append(str(part.text))
            elif isinstance(part, dict) and "text" in part:
                parts.append(str(part["text"]))
        return " ".join(parts)
    return str(content)


def create_app(settings: AuipServerSettings | None = None, *, tasks: dict[str, AuipTask] | None = None) -> FastAPI:
    """Create and configure the FastAPI AUIP / AG-UI application."""
    if settings is None or tasks is None:
        config = auip_config()
        active_settings = settings if settings is not None else config.server
        active_tasks = tasks if tasks is not None else config.tasks
    else:
        active_settings = settings
        active_tasks = tasks

    threads: dict[str, _ThreadSession] = {}
    running: set[asyncio.Task[None]] = set()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
        try:
            yield
        finally:
            if running:
                await asyncio.gather(*running, return_exceptions=True)
            for session in threads.values():
                try:
                    if not session.closed:
                        await _close_harness(session.harness)
                except Exception:
                    logger.exception("Failed to close AUIP thread harness")
            threads.clear()

    app = FastAPI(
        title=active_settings.title,
        version="0.1.0",
        description="GenAI Toolkit Agent-User Interaction Protocol (AUIP) and AG-UI Gateway",
        lifespan=lifespan,
    )

    # CORS configuration for web clients
    app.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-AUIP-Thread-ID"],
    )

    def reserve_thread(thread_id: str, profile: str | None) -> _ThreadSession:
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", thread_id):
            raise HTTPException(status_code=400, detail="Invalid thread ID")
        session = threads.get(thread_id)
        if session is not None:
            if profile and profile != session.detail.profile:
                raise HTTPException(status_code=409, detail="Thread belongs to a different profile")
            if session.busy:
                raise HTTPException(status_code=409, detail="Thread already has an active run")
            if not session.detail.resumable:
                raise HTTPException(
                    status_code=409, detail="Thread cannot be resumed after a failed or interrupted run"
                )
        else:
            if len(threads) >= active_settings.max_threads:
                raise HTTPException(status_code=503, detail="Thread capacity reached")
            resolved_profile = profile or active_settings.default_profile
            try:
                profile_config = lookup_profile(resolved_profile)
                checkpointer_config = getattr(profile_config, "checkpointer", None)
                force_memory = profile_config.harness == "langchain" and (
                    checkpointer_config is None or checkpointer_config.type == "none"
                )
                harness = create_harness(resolved_profile, force_memory_checkpointer=force_memory)
            except Exception:
                logger.exception("Failed to initialize AUIP thread harness")
                raise HTTPException(status_code=400, detail="Could not initialize agent profile") from None
            session = _ThreadSession(thread_id, resolved_profile, harness)
            threads[thread_id] = session
        session.busy = True
        return session

    def thread_events(session: _ThreadSession, message: str) -> AsyncGenerator[StreamEvent]:
        queue: asyncio.Queue[StreamEvent | None] = asyncio.Queue(maxsize=1024)
        disconnected = asyncio.Event()

        def deliver(event: StreamEvent | None) -> None:
            if disconnected.is_set():
                return
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                disconnected.set()
                while not queue.empty():
                    queue.get_nowait()
                queue.put_nowait(ErrorEvent(message="Stream consumer too slow"))
                queue.put_nowait(EndEvent())
                queue.put_nowait(None)

        async def run() -> None:
            chunks: list[str] = []
            failed = False
            finished = False
            try:
                async for event in session.harness.astream(message, thread_id=session.runtime_thread_id):
                    if isinstance(event, TokenEvent):
                        chunks.append(event.text)
                    elif isinstance(event, ErrorEvent):
                        failed = True
                    elif isinstance(event, ClarificationEvent):
                        failed = True
                        deliver(event)
                        deliver(ErrorEvent(message="Interactive clarification is not supported by this gateway"))
                        continue
                    elif isinstance(event, EndEvent):
                        finished = True
                    deliver(event)
                if not finished:
                    failed = True
                    deliver(ErrorEvent(message="Agent stream ended before completion"))
                    deliver(EndEvent())
                if finished and not failed:
                    session.detail.messages.extend(
                        [
                            ThreadMessage(role="user", content=message),
                            ThreadMessage(role="assistant", content="".join(chunks)),
                        ]
                    )
                    session.detail.updated_at = datetime.now(timezone.utc).isoformat()
            except Exception:
                failed = True
                logger.exception("AUIP thread run failed")
                deliver(ErrorEvent(message="Agent run failed"))
                deliver(EndEvent())
            finally:
                if failed:
                    session.detail.resumable = False
                    try:
                        await _close_harness(session.harness)
                    except Exception:
                        logger.exception("Failed to close failed AUIP thread harness")
                    else:
                        session.closed = True
                session.busy = False
                deliver(None)

        task = asyncio.create_task(run())
        running.add(task)
        task.add_done_callback(running.discard)

        async def consume() -> AsyncGenerator[StreamEvent]:
            try:
                while (event := await queue.get()) is not None:
                    yield event
            finally:
                disconnected.set()
                while not queue.empty():
                    queue.get_nowait()

        return consume()

    @app.get("/api/v1/auip/threads", response_model=list[ThreadSummary])
    async def list_threads() -> list[ThreadSummary]:
        if not active_settings.thread_history_enabled:
            raise HTTPException(status_code=404, detail="Thread history is disabled")
        return [ThreadSummary.model_validate(session.detail.model_dump()) for session in threads.values()]

    @app.get("/api/v1/auip/threads/{thread_id}", response_model=ThreadDetail)
    async def get_thread(thread_id: str) -> ThreadDetail:
        if not active_settings.thread_history_enabled or thread_id not in threads:
            raise HTTPException(status_code=404, detail="Thread not found")
        return threads[thread_id].detail

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "protocol": "auip/1.0",
            "default_profile": active_settings.default_profile,
        }

    @app.get("/profiles", response_model=list[ProfileSummary])
    async def get_profiles() -> list[ProfileSummary]:
        """List all available agent profiles across both harnesses."""
        profiles = list_harness_profiles()
        return [
            ProfileSummary(
                key=p.key,
                name=p.name,
                kind=p.kind,
                description=p.description,
                harness=p.harness,
                capabilities=ProfileCapabilities(
                    thread_history=(
                        active_settings.thread_history_enabled
                        and p.harness == "langchain"
                        and p.kind in {"React", "DeepAgent"}
                        and p.key.lower() != "docgraph"
                    )
                ),
            )
            for p in profiles
        ]

    @app.get("/tasks", response_model=list[TaskSummary])
    async def get_tasks() -> list[TaskSummary]:
        """List tasks with only mappings to currently available matching profiles."""
        profiles = {profile.key: profile.harness for profile in list_harness_profiles()}
        result: list[TaskSummary] = []
        for key, task in active_tasks.items():
            available = {
                harness: profile for harness, profile in task.profiles.items() if profiles.get(profile) == harness
            }
            if available:
                result.append(TaskSummary(key=key, **task.model_dump(exclude={"profiles"}), profiles=available))
        return result

    @app.post(active_settings.endpoint)
    async def stream_ag_ui(
        input_data: RunAgentInput,
        request: Request,
        profile: str | None = Query(default=None, description="Agent profile override"),
    ) -> StreamingResponse:
        """Standard AG-UI protocol endpoint for assistant-ui and @ag-ui/client."""
        # 1. Resolve agent profile from query param, forwarded props, header, or default
        resolved_profile = profile
        if not resolved_profile and input_data.forwarded_props:
            resolved_profile = input_data.forwarded_props.get("profile")
        if not resolved_profile:
            resolved_profile = request.headers.get("x-agent-profile")
        thread_id = input_data.thread_id or f"thread_{uuid.uuid4().hex[:10]}"
        run_id = input_data.run_id or f"run_{uuid.uuid4().hex[:10]}"
        query_text = _extract_query_text(input_data)
        session = reserve_thread(thread_id, resolved_profile) if active_settings.thread_history_enabled else None
        events = thread_events(session, query_text) if session else None
        resolved_profile = session.detail.profile if session else resolved_profile or active_settings.default_profile

        logger.info(
            "Serving AG-UI run {} on thread {} using profile '{}'",
            run_id,
            thread_id,
            resolved_profile,
        )

        encoder = EventEncoder()

        async def event_generator() -> AsyncIterator[str]:
            if events is not None:
                async with aclosing(events):
                    async for ag_ui_event in harness_events_to_ag_ui(events, thread_id=thread_id, run_id=run_id):
                        yield encoder.encode(ag_ui_event)
                return
            try:
                harness = create_harness(resolved_profile)
            except Exception as exc:
                logger.error("Failed to initialize harness profile '{}': {}", resolved_profile, exc)
                from ag_ui.core import EventType, RunErrorEvent, RunFinishedEvent

                yield encoder.encode(
                    RunErrorEvent(
                        type=EventType.RUN_ERROR,
                        message=f"Agent profile '{resolved_profile}' initialization failed: {exc}",
                    )
                )
                yield encoder.encode(
                    RunFinishedEvent(
                        type=EventType.RUN_FINISHED,
                        thread_id=thread_id,
                        run_id=run_id,
                    )
                )
                return

            try:
                event_stream = harness.astream(query_text, thread_id=thread_id)
                async for ag_ui_event in harness_events_to_ag_ui(
                    event_stream,
                    thread_id=thread_id,
                    run_id=run_id,
                ):
                    yield encoder.encode(ag_ui_event)
            finally:
                await harness.aclose()

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-AUIP-Thread-ID": thread_id,
            },
        )

    @app.post("/api/v1/auip/stream")
    async def stream_auip(req: AuipChatRequest) -> StreamingResponse:
        """Canonical AUIP SSE endpoint emitting strongly-typed AUIP JSON events."""
        thread_id = req.thread_id or f"thread_{uuid.uuid4().hex[:10]}"
        session = reserve_thread(thread_id, req.profile) if active_settings.thread_history_enabled else None
        events = thread_events(session, req.message) if session else None
        resolved_profile = session.detail.profile if session else req.profile or active_settings.default_profile

        logger.info("Serving AUIP SSE stream for profile '{}'", resolved_profile)

        async def auip_sse_generator() -> AsyncIterator[str]:
            if events is not None:
                from genai_tk.protocols.auip.converters import harness_event_to_auip
                from genai_tk.protocols.auip.models import AuipEndEvent

                failed = False
                interrupted = False
                async with aclosing(events):
                    async for event in events:
                        if isinstance(event, ErrorEvent):
                            failed = True
                        elif isinstance(event, ClarificationEvent):
                            interrupted = True
                        auip_event = harness_event_to_auip(event, turn_id=thread_id)
                        if isinstance(auip_event, AuipEndEvent) and (failed or interrupted):
                            auip_event = auip_event.model_copy(
                                update={"status": "interrupted" if interrupted else "error"}
                            )
                        yield f"event: {auip_event.type}\ndata: {auip_event.model_dump_json()}\n\n"
                return
            try:
                harness = create_harness(resolved_profile)
            except Exception as exc:
                logger.error("Failed to create harness for profile '{}': {}", resolved_profile, exc)
                error_payload = json.dumps({"type": "turn.error", "message": str(exc)})
                yield f"event: turn.error\ndata: {error_payload}\n\n"
                return

            try:
                async for auip_event in harness.astream_auip(req.message, thread_id=thread_id):
                    json_data = auip_event.model_dump_json()
                    yield f"event: {auip_event.type}\ndata: {json_data}\n\n"
            finally:
                await harness.aclose()

        return StreamingResponse(
            auip_sse_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-AUIP-Thread-ID": thread_id,
            },
        )

    return app


def serve(
    *,
    host: str | None = None,
    port: int | None = None,
    profile: str | None = None,
    reload: bool = False,
) -> None:
    """Run the AUIP / AG-UI server via uvicorn.

    Args:
        host: Listen host IP or domain.
        port: Listen TCP port.
        profile: Default agent profile key override.
        reload: Enable uvicorn auto-reload for development.
    """
    import uvicorn

    cfg = auip_config().server
    target_host = host or cfg.host
    target_port = port or cfg.port
    if profile:
        cfg.default_profile = profile

    app = create_app(cfg)
    logger.info(
        "Starting AUIP / AG-UI server at http://{}:{} (default profile: {})",
        target_host,
        target_port,
        cfg.default_profile,
    )
    uvicorn.run(app, host=target_host, port=target_port, reload=reload)
