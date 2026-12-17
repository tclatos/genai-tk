"""Contract test guarding the private upstream ``deerflow-harness`` surface.

``deerflow-harness`` is a third-party package (github.com/bytedance/deer-flow,
pinned in ``pyproject.toml`` under the ``deerflow`` extra) that genai-tk's
harness layer reaches into *beyond its public API* — specifically the private
``DeerFlowClient._agent`` / ``_ensure_agent`` / ``_agent_config_key`` used to
expose the compiled LangGraph graph via ``DeerFlowHarness.get_graph()``.

This test does not exercise behaviour; it asserts the *shape* we depend on
still exists after any bump of the pinned commit. If it fails, the private
surface changed upstream and ``EmbeddedDeerFlowClient``/``DeerFlowHarness``
graph-access code must be re-verified before moving the pin.
"""

from __future__ import annotations

import inspect

import pytest

pytest.importorskip("deerflow", reason="deerflow-harness not installed")


@pytest.mark.unit
def test_deerflow_client_constructor_accepts_checkpointer_and_middlewares() -> None:
    """``EmbeddedDeerFlowClient`` builds its own checkpointer and passes it in —
    this must keep working so genai-tk keeps checkpointer ownership."""
    from deerflow.client import DeerFlowClient

    params = inspect.signature(DeerFlowClient.__init__).parameters
    assert "checkpointer" in params
    assert "middlewares" in params
    assert "available_skills" in params


@pytest.mark.unit
def test_deerflow_client_has_private_agent_surface() -> None:
    """The private surface ``DeerFlowHarness.get_graph()`` depends on.

    ``_ensure_agent(config, ...)`` must exist and accept a ``config`` mapping
    with a ``configurable`` key; the compiled graph is then read back from
    ``_agent``. If this method's name, arity, or the ``_agent`` attribute
    disappears, our graph accessor breaks silently.
    """
    from deerflow.client import DeerFlowClient

    assert hasattr(DeerFlowClient, "_ensure_agent")
    sig = inspect.signature(DeerFlowClient._ensure_agent)
    assert "config" in sig.parameters


@pytest.mark.unit
def test_deerflow_client_init_stores_model_name() -> None:
    """``EmbeddedDeerFlowClient.get_graph()`` reads ``self._client._model_name``
    as a fallback default — must stay the attribute name upstream uses."""
    import inspect as _inspect

    from deerflow.client import DeerFlowClient

    src = _inspect.getsource(DeerFlowClient.__init__)
    assert "self._model_name = model_name" in src


@pytest.mark.unit
def test_deerflow_client_stream_is_a_sync_generator_function() -> None:
    """``stream()`` stays a sync generator — confirms the thread/queue bridge
    in ``EmbeddedDeerFlowClient.stream_message`` is still necessary/correct."""
    from deerflow.client import DeerFlowClient

    assert inspect.isgeneratorfunction(DeerFlowClient.stream)


@pytest.mark.unit
def test_deerflow_stream_event_contract_includes_all_stream_modes() -> None:
    """Keep the embedded stream adapter aligned with DeerFlow's event vocabulary."""
    from typing import get_args

    from deerflow.client import StreamEvent, StreamEventType

    assert set(get_args(StreamEventType)) == {"values", "messages-tuple", "custom", "end"}
    assert {"type", "data"} <= set(StreamEvent.__annotations__)


@pytest.mark.unit
def test_deerflow_client_public_apis_used_by_embedded_adapter_exist() -> None:
    """Guard the DeerFlow APIs delegated by EmbeddedDeerFlowClient."""
    from deerflow.client import DeerFlowClient

    for name in (
        "list_models",
        "list_skills",
        "update_skill",
        "get_memory_status",
        "update_mcp_config",
        "reset_agent",
    ):
        assert callable(getattr(DeerFlowClient, name, None)), f"DeerFlowClient.{name} missing"


@pytest.mark.unit
def test_deerflow_upload_and_artifact_apis_keep_their_call_signatures() -> None:
    """Keep upload and artifact operations available through the exposed client."""
    from deerflow.client import DeerFlowClient

    upload_params = inspect.signature(DeerFlowClient.upload_files).parameters
    assert {"thread_id", "files"} <= set(upload_params)

    list_uploads_params = inspect.signature(DeerFlowClient.list_uploads).parameters
    assert "thread_id" in list_uploads_params

    artifact_params = inspect.signature(DeerFlowClient.get_artifact).parameters
    assert {"thread_id", "path"} <= set(artifact_params)


@pytest.mark.unit
def test_trace_context_helpers_are_public() -> None:
    """Public trace-correlation helpers we must reuse if we ever stream the
    compiled graph directly (bypassing ``DeerFlowClient.stream()``), so
    Langfuse trace correlation is not silently lost."""
    from deerflow import trace_context

    for name in (
        "ensure_trace_id",
        "get_current_trace_id",
        "generate_trace_id",
        "bind_trace_id",
        "reset_trace_id",
    ):
        assert hasattr(trace_context, name), f"deerflow.trace_context.{name} missing"


@pytest.mark.unit
def test_create_deerflow_agent_signature_accepts_checkpointer() -> None:
    """SDK-level factory referenced by the design doc; not used for graph
    exposure (see docs/design), but guarded here in case a future phase adopts it."""
    from deerflow.agents import create_deerflow_agent

    sig = inspect.signature(create_deerflow_agent)
    assert "checkpointer" in sig.parameters
