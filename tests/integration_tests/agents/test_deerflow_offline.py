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
        ]
    )
    monkeypatch.setattr(deerflow_client, "create_chat_model", lambda **kwargs: model)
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
    profile = DeerFlowProfile(name="offline", plan_mode=True)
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
            assert (await api.get("/profiles")).json()[0]["capabilities"]["thread_history"]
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
