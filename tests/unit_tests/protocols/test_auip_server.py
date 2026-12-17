"""Unit tests for AUIP / AG-UI FastAPI server endpoints."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from genai_tk.agents.harness.registry import HarnessProfileRef
from genai_tk.protocols.auip.config import AuipServerSettings, AuipTask
from genai_tk.protocols.auip.server import create_app


@pytest.fixture
def test_app():
    settings = AuipServerSettings(
        host="127.0.0.1",
        port=8000,
        default_profile="fake",
        allowed_profiles=["*"],
        cors_origins=["*"],
    )
    return create_app(settings)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_endpoint(test_app) -> None:
    transport = httpx.ASGITransport(app=test_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["protocol"] == "auip/1.0"
        assert data["default_profile"] == "fake"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_profiles_endpoint(test_app) -> None:
    transport = httpx.ASGITransport(app=test_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/profiles")
        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data, list)
        assert len(data) > 0
        keys = [p["key"] for p in data]
        assert "research" in keys or "browser_agent" in keys or "fake" in keys
        assert all(not enabled for profile in data for enabled in profile["capabilities"].values())


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tasks_only_offer_available_matching_harnesses(monkeypatch) -> None:
    monkeypatch.setattr(
        "genai_tk.protocols.auip.server.list_harness_profiles",
        lambda: [
            HarnessProfileRef(key="research", harness="langchain", name="Research"),
            HarnessProfileRef(key="df", harness="deerflow", name="DeerFlow"),
        ],
    )
    tasks = {
        "research": AuipTask(name="Research", profiles={"langchain": "research", "deerflow": "df"}),
        "partial": AuipTask(name="Partial", profiles={"langchain": "df", "deerflow": "df"}),
        "missing": AuipTask(name="Missing", profiles={"langchain": "absent"}),
    }
    app = create_app(AuipServerSettings(), tasks=tasks)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/tasks")
    assert response.status_code == 200
    result = {item["key"]: item["profiles"] for item in response.json()}
    assert result == {"research": {"langchain": "research", "deerflow": "df"}, "partial": {"deerflow": "df"}}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ag_ui_stream_endpoint(test_app, monkeypatch) -> None:
    from collections.abc import AsyncIterator

    from genai_tk.agents.harness.events import EndEvent, TokenEvent

    class FakeMockHarness:
        async def astream(self, message: str, **kwargs) -> AsyncIterator:
            yield TokenEvent(text=f"Echo: {message}")
            yield EndEvent()

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(
        "genai_tk.protocols.auip.server.create_harness",
        lambda profile: FakeMockHarness(),
    )

    transport = httpx.ASGITransport(app=test_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        payload = {
            "threadId": "test_th_1",
            "runId": "test_run_1",
            "messages": [{"id": "msg_user", "role": "user", "content": "What is 2+2?"}],
        }
        resp = await client.post("/agent", json=payload)
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]

        body = resp.text
        assert "RUN_STARTED" in body
        assert "TEXT_MESSAGE_CONTENT" in body
        assert "Echo: What is 2+2?" in body
        assert "RUN_FINISHED" in body


@pytest.mark.unit
@pytest.mark.asyncio
async def test_auip_stream_endpoint(test_app, monkeypatch) -> None:
    from collections.abc import AsyncIterator

    from genai_tk.protocols.auip.models import AuipEndEvent, AuipTokenEvent

    class FakeMockHarness:
        async def astream_auip(self, message: str, **kwargs) -> AsyncIterator:
            yield AuipTokenEvent(text=f"AUIP: {message}")
            yield AuipEndEvent()

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(
        "genai_tk.protocols.auip.server.create_harness",
        lambda profile: FakeMockHarness(),
    )

    transport = httpx.ASGITransport(app=test_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        payload = {
            "message": "Hello AUIP",
            "profile": "fake",
            "thread_id": "th_auip_1",
        }
        resp = await client.post("/api/v1/auip/stream", json=payload)
        assert resp.status_code == 200
        body = resp.text
        assert "event: stream.token" in body
        assert "AUIP: Hello AUIP" in body
        assert "event: turn.end" in body


@pytest.mark.unit
@pytest.mark.asyncio
async def test_history_disabled_by_default(test_app) -> None:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=test_app), base_url="http://test") as client:
        assert (await client.get("/api/v1/auip/threads")).status_code == 404


@pytest.mark.unit
@pytest.mark.asyncio
async def test_history_capability_is_conservative(monkeypatch) -> None:
    monkeypatch.setattr(
        "genai_tk.protocols.auip.server.list_harness_profiles",
        lambda: [
            HarnessProfileRef(key="react", name="React", harness="langchain", kind="React"),
            HarnessProfileRef(key="deep", name="Deep", harness="langchain", kind="DeepAgent"),
            HarnessProfileRef(key="deer", name="Deer", harness="deerflow", kind="DeerFlow"),
        ],
    )
    app = create_app(AuipServerSettings(thread_history_enabled=True), tasks={})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        profiles = (await client.get("/profiles")).json()
        assert {p["key"]: p["capabilities"]["thread_history"] for p in profiles} == {
            "react": True,
            "deep": True,
            "deer": False,
        }


@pytest.mark.unit
@pytest.mark.fake_models
@pytest.mark.asyncio
@pytest.mark.parametrize("agent_type", ["react", "deep"])
async def test_langchain_thread_continuity_across_protocols(fake_llm_id, monkeypatch, agent_type) -> None:
    from langchain_core.language_models.fake_chat_models import ParrotFakeChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    from genai_tk.agents.harness.langchain_harness import LangChainHarness
    from genai_tk.agents.langchain.config import AgentProfileConfig, CheckpointerConfig

    if agent_type == "deep":

        class ToolReadyParrot(ParrotFakeChatModel):
            model_name: str = "test-fake"

            def bind_tools(self, tools, **kwargs):
                return self

            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content=messages[-1].content))])

        monkeypatch.setattr("genai_tk.agents.langchain.factory.get_llm", lambda *args, **kwargs: ToolReadyParrot())

    harnesses = []
    profile_config = AgentProfileConfig(
        name="test", type=agent_type, llm=fake_llm_id, checkpointer=CheckpointerConfig(type="none")
    )

    def create(profile, *, force_memory_checkpointer):
        assert force_memory_checkpointer
        harness = LangChainHarness(
            profile_config,
            force_memory_checkpointer=force_memory_checkpointer,
        )
        harnesses.append(harness)
        return harness

    monkeypatch.setattr("genai_tk.protocols.auip.server.create_harness", create)
    monkeypatch.setattr("genai_tk.protocols.auip.server.lookup_profile", lambda _: profile_config)
    app = create_app(AuipServerSettings(thread_history_enabled=True), tasks={})
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            first = await client.post("/api/v1/auip/stream", json={"message": "first", "profile": "test"})
            assert first.status_code == 200 and "turn.error" not in first.text
            thread_id = first.headers["x-auip-thread-id"]
            second = await client.post(
                "/agent",
                json={
                    "threadId": thread_id,
                    "runId": "run",
                    "messages": [{"id": "msg", "role": "user", "content": "second"}],
                },
            )
            assert second.status_code == 200 and "RUN_ERROR" not in second.text
            assert second.headers["x-auip-thread-id"] == thread_id
            detail = (await client.get(f"/api/v1/auip/threads/{thread_id}")).json()
            assert [m["content"] for m in detail["messages"] if m["role"] == "user"] == ["first", "second"]
            assert len(harnesses) == 1
            checkpointer = await harnesses[0].get_checkpointer()
            checkpoints = list(checkpointer.list(None))
            graph = await harnesses[0].get_graph()
            state = await graph.aget_state(
                {"configurable": {"thread_id": checkpoints[0].config["configurable"]["thread_id"]}}
            )
            assert [m.content for m in state.values["messages"] if m.type == "human"] == ["first", "second"]
            if agent_type == "deep":
                assert [m.type for m in state.values["messages"]] == ["human", "ai", "human", "ai"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_thread_lock_profile_and_shutdown(monkeypatch) -> None:
    from genai_tk.agents.harness.events import EndEvent, TokenEvent
    from genai_tk.agents.langchain.config import AgentProfileConfig

    started = asyncio.Event()
    release = asyncio.Event()
    closed = asyncio.Event()
    internal_ids = []

    class FakeHarness:
        name = "fake"

        async def astream(self, message, *, thread_id):
            internal_ids.append(thread_id)
            started.set()
            await release.wait()
            yield TokenEvent(text=message)
            yield EndEvent()

        async def aclose(self):
            closed.set()

    monkeypatch.setattr("genai_tk.protocols.auip.server.create_harness", lambda *args, **kwargs: FakeHarness())
    monkeypatch.setattr("genai_tk.protocols.auip.server.lookup_profile", lambda _: AgentProfileConfig(name="test"))
    app = create_app(AuipServerSettings(thread_history_enabled=True, max_threads=1), tasks={})
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            run = asyncio.create_task(
                client.post("/api/v1/auip/stream", json={"thread_id": "id", "message": "one", "profile": "a"})
            )
            await started.wait()
            assert (await client.get("/api/v1/auip/threads/id")).json()["messages"] == []
            assert (
                await client.post("/api/v1/auip/stream", json={"thread_id": "id", "message": "two"})
            ).status_code == 409
            assert (
                await client.post("/api/v1/auip/stream", json={"thread_id": "id", "message": "two", "profile": "b"})
            ).status_code == 409
            assert (
                await client.post("/api/v1/auip/stream", json={"thread_id": "other", "message": "x"})
            ).status_code == 503
            assert (
                await client.post("/api/v1/auip/stream", json={"thread_id": "../unsafe", "message": "x"})
            ).status_code == 400
            release.set()
            assert (await run).status_code == 200
            assert internal_ids[0] != "id"
            assert [t["thread_id"] for t in (await client.get("/api/v1/auip/threads")).json()] == ["id"]
    assert closed.is_set()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_disconnected_run_remains_locked_until_harness_finishes(monkeypatch) -> None:
    from genai_tk.agents.harness.events import EndEvent
    from genai_tk.agents.langchain.config import AgentProfileConfig

    started = asyncio.Event()
    release = asyncio.Event()

    class FakeHarness:
        name = "langchain"

        async def astream(self, message, *, thread_id):
            started.set()
            await release.wait()
            yield EndEvent()

        async def aclose(self):
            pass

    monkeypatch.setattr("genai_tk.protocols.auip.server.create_harness", lambda *args, **kwargs: FakeHarness())
    monkeypatch.setattr("genai_tk.protocols.auip.server.lookup_profile", lambda _: AgentProfileConfig(name="test"))
    app = create_app(AuipServerSettings(thread_history_enabled=True), tasks={})
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            run = asyncio.create_task(client.post("/api/v1/auip/stream", json={"thread_id": "id", "message": "one"}))
            await started.wait()
            run.cancel()
            with pytest.raises(asyncio.CancelledError):
                await run
            assert (
                await client.post("/api/v1/auip/stream", json={"thread_id": "id", "message": "two"})
            ).status_code == 409
            release.set()
        # Lifespan waits for the detached producer before closing the harness.


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("interrupted", [False, True])
async def test_failed_or_interrupted_thread_preserves_history_but_cannot_resume(monkeypatch, interrupted) -> None:
    from genai_tk.agents.harness.events import ClarificationEvent, EndEvent, ErrorEvent, TokenEvent
    from genai_tk.agents.langchain.config import AgentProfileConfig, CheckpointerConfig

    closed = False
    requested_force = []

    class FakeHarness:
        name = "langchain"

        async def astream(self, message, *, thread_id):
            if message == "one":
                yield TokenEvent(text="answer")
            else:
                yield ClarificationEvent(question="more?") if interrupted else ErrorEvent(message="failed")
            yield EndEvent()

        async def aclose(self):
            nonlocal closed
            closed = True

    def create(profile, *, force_memory_checkpointer):
        requested_force.append(force_memory_checkpointer)
        return FakeHarness()

    monkeypatch.setattr("genai_tk.protocols.auip.server.create_harness", create)
    monkeypatch.setattr(
        "genai_tk.protocols.auip.server.lookup_profile",
        lambda _: AgentProfileConfig(name="test", checkpointer=CheckpointerConfig(type="class", class_path="x.y")),
    )
    app = create_app(AuipServerSettings(thread_history_enabled=True), tasks={})
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            await client.post("/api/v1/auip/stream", json={"thread_id": "id", "message": "one"})
            response = await client.post("/api/v1/auip/stream", json={"thread_id": "id", "message": "two"})
            assert f'"status":"{"interrupted" if interrupted else "error"}"' in response.text
            detail = (await client.get("/api/v1/auip/threads/id")).json()
            assert detail["messages"] == [
                {"role": "user", "content": "one"},
                {"role": "assistant", "content": "answer"},
            ]
            assert detail["resumable"] is False
            assert (
                await client.post("/api/v1/auip/stream", json={"thread_id": "id", "message": "three"})
            ).status_code == 409
    assert closed and requested_force == [False]
