"""Offline contract test for the real embedded DeerFlow runtime."""

import importlib
import json
from pathlib import Path

import httpx
import pytest


@pytest.mark.integration
@pytest.mark.asyncio
async def test_embedded_deerflow_preserves_two_turns_offline(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("deerflow")

    # DeerFlow imports MCP internals that require the compatibility shim.
    importlib.import_module("genai_tk.protocols.mcp.compat")
    import deerflow.client as deerflow_client
    import deerflow.config.app_config as app_config
    import deerflow.config.paths as paths
    import deerflow.subagents.executor as subagent_executor
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage

    import genai_tk.agents.deer_flow.embedded_client as embedded
    from genai_tk.agents.deer_flow.config_bridge import setup_deer_flow_config
    from genai_tk.agents.deer_flow.profile import DeerFlowProfile
    from genai_tk.agents.harness.deerflow_harness import DeerFlowHarness
    from genai_tk.agents.harness.registry import HarnessProfileRef
    from genai_tk.protocols.auip.config import AuipServerSettings
    from genai_tk.protocols.auip.server import create_app

    class ToolModel(FakeMessagesListChatModel):
        model_name: str = "offline-fake"

        def bind_tools(self, tools, **kwargs):
            return self

    model = ToolModel(
        responses=[
            AIMessage(content="first answer"),
            AIMessage(content="second answer"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "write_todos",
                        "args": {"todos": [{"content": "Research", "status": "in_progress"}]},
                        "id": "plan-1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="planned answer"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task",
                        "args": {
                            "prompt": "Report a fact",
                            "description": "Find a fact",
                            "subagent_type": "general-purpose",
                        },
                        "id": "delegate-1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "write_todos",
                        "args": {"todos": [{"content": "Research", "status": "completed"}]},
                        "id": "plan-2",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="delegation complete"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "ask_clarification",
                        "args": {"question": "Which year?", "clarification_type": "missing_info"},
                        "id": "clarify-1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Selected 2024"),
        ]
    )
    monkeypatch.setattr(deerflow_client, "create_chat_model", lambda **kwargs: model)
    monkeypatch.setattr(
        subagent_executor,
        "create_chat_model",
        lambda **kwargs: ToolModel(responses=[AIMessage(content="A subagent fact")]),
    )
    monkeypatch.setattr(embedded, "_get_checkpointer_db_path", lambda: tmp_path / "checkpoints.db")
    monkeypatch.setattr(embedded, "_DFStreamEvent", None)
    monkeypatch.setattr(paths, "_paths", paths._paths)
    for key in (
        "_app_config",
        "_app_config_path",
        "_app_config_mtime",
        "_app_config_signature",
        "_app_config_is_custom",
        "_app_config_source",
        "_app_config_extensions_source",
    ):
        monkeypatch.setattr(app_config, key, getattr(app_config, key))
    monkeypatch.setenv("DEER_FLOW_CONFIG_PATH", str(tmp_path / "config.yaml"))
    monkeypatch.setenv("DEER_FLOW_HOME", str(tmp_path))

    skills = tmp_path / "skills"
    (skills / "custom").mkdir(parents=True)
    config_path, _, _ = setup_deer_flow_config(
        config_dir=str(tmp_path), skill_directories=[str(skills)], mcp_server_names=[]
    )
    client = embedded.EmbeddedDeerFlowClient(config_path=config_path, available_skills=set())
    profile = DeerFlowProfile(name="offline", plan_mode=True, subagent_enabled=True)
    harness = DeerFlowHarness(profile)
    harness._client = client
    harness._profile = profile
    monkeypatch.setattr("genai_tk.protocols.auip.server.lookup_profile", lambda _: profile)
    monkeypatch.setattr("genai_tk.protocols.auip.server.create_harness", lambda *args, **kwargs: harness)
    monkeypatch.setattr(
        "genai_tk.protocols.auip.server.list_harness_profiles",
        lambda: [HarnessProfileRef(key="offline", name="offline", harness="deerflow", kind="DeerFlow")],
    )
    app = create_app(AuipServerSettings(thread_history_enabled=True), tasks={})
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api:
            capabilities = (await api.get("/profiles")).json()[0]["capabilities"]
            assert capabilities["thread_history"] and capabilities["subagents"] and capabilities["clarification"]
            response = await api.post(
                "/api/v1/auip/stream",
                json={"thread_id": "offline-test", "profile": "offline", "message": "first question"},
            )
            assert response.status_code == 200 and "turn.error" not in response.text and "first answer" in response.text
            response = await api.post(
                "/agent?profile=offline",
                json={
                    "threadId": "offline-test",
                    "runId": "second",
                    "messages": [{"id": "second-question", "role": "user", "content": "second question"}],
                },
            )
            assert response.status_code == 200 and "RUN_ERROR" not in response.text and "second answer" in response.text

            detail = (await api.get("/api/v1/auip/threads/offline-test")).json()
            assert detail["messages"] == [
                {"role": "user", "content": "first question"},
                {"role": "assistant", "content": "first answer"},
                {"role": "user", "content": "second question"},
                {"role": "assistant", "content": "second answer"},
            ]
            checkpoint = next(client.get_checkpointer().list(None))
            state = client.client._agent.get_state(checkpoint.config)
            messages = [
                (message.type, message.content) for message in state.values["messages"] if message.type != "system"
            ]
            assert messages == [
                ("human", "first question"),
                ("ai", "first answer"),
                ("human", "second question"),
                ("ai", "second answer"),
            ]
            response = await api.post(
                "/agent?profile=offline",
                json={
                    "threadId": "offline-test",
                    "runId": "plan",
                    "messages": [{"id": "plan-question", "role": "user", "content": "Plan the work"}],
                },
            )
            events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
            assert response.status_code == 200 and not any(event.get("type") == "RUN_ERROR" for event in events)
            assert any(event.get("delta") == "planned answer" for event in events)
            assert any(
                event.get("name") == "todos"
                and event["value"] == {"todos": [{"content": "Research", "status": "in_progress"}]}
                for event in events
            )
            subagent_events = [event["value"] for event in events if event.get("name") == "subagent"]
            assert [event["status"] for event in subagent_events] == ["running", "finished"], events
            assert any("A subagent fact" in event.get("content", "") for event in events)
            response = await api.post(
                "/agent?profile=offline",
                json={
                    "threadId": "offline-test",
                    "runId": "clarify",
                    "messages": [{"id": "clarify-question", "role": "user", "content": "Choose a year"}],
                },
            )
            events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
            questions = [event["value"] for event in events if event.get("name") == "clarification"]
            assert len(questions) == 1 and "Which year?" in questions[0]["question"], events
            assert not any(event.get("type") == "RUN_ERROR" for event in events)
            detail = (await api.get("/api/v1/auip/threads/offline-test")).json()
            pending = detail["pending_clarification"]
            assert pending["interrupt_id"] == questions[0]["interrupt_id"]
            rejected_turn = await api.post(
                "/api/v1/auip/stream",
                json={"thread_id": "offline-test", "profile": "offline", "message": "A new question"},
            )
            assert rejected_turn.status_code == 409
            rejected = await api.post(
                "/api/v1/auip/threads/offline-test/resume",
                json={"interrupt_id": "wrong", "response": "2024"},
            )
            assert rejected.status_code == 409
            response = await api.post(
                "/api/v1/auip/threads/offline-test/resume",
                json={"interrupt_id": pending["interrupt_id"], "response": "2024"},
            )
            assert response.status_code == 200 and response.json()["pending_clarification"] is None
            assert response.json()["messages"][-1] == {"role": "assistant", "content": "Selected 2024"}
            repeated = await api.post(
                "/api/v1/auip/threads/offline-test/resume",
                json={"interrupt_id": pending["interrupt_id"], "response": "2024"},
            )
            assert repeated.status_code == 409
