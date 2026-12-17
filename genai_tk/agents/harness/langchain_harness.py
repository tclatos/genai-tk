"""LangChain harness adapter — wraps ``create_langchain_agent`` (react | deep | custom,
including DeepAgents SDK profiles) behind the shared :class:`BaseHarness` interface.

Uses LangGraph's standard ``astream_events`` API so react, deep (DeepAgents SDK),
and custom agent types are all supported uniformly — they are all compiled
LangGraph graphs under the hood.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any, cast

from loguru import logger

from genai_tk.agents.harness.base import BaseHarness
from genai_tk.agents.harness.events import (
    ClarificationEvent,
    EndEvent,
    ErrorEvent,
    NodeEvent,
    StreamEvent,
    ThinkingEvent,
    TokenEvent,
    ToolCallEvent,
    ToolResultEvent,
    UsageEvent,
)
from genai_tk.agents.harness.profiles import AgentProfile
from genai_tk.core.messages import (
    extract_ai_message_parts,
    extract_text_content,
)
from genai_tk.extra.monitoring.tracing import apply_harness_trace_metadata, get_monitoring_callbacks, setup_monitoring

if TYPE_CHECKING:
    from genai_tk.agents.langchain.config import AgentProfileConfig

# Chain-node names that are internal plumbing of the compiled graph rather than
# meaningful agent phases. These are emitted by ``astream_events`` as
# ``on_chain_start``/``on_chain_end`` but should NOT surface as ``NodeEvent`` —
# they either are the root graph invocation, the langchain react "agent"/"tools"
# step nodes (already covered by tool/token events), or generic wrappers.
_INTERNAL_NODE_NAMES: frozenset[str] = frozenset(
    {
        "LangGraph",
        "LangGraphAPI",
        "Agent",
        "agent",
        "Tools",
        "tools",
        "model",
        "should_continue",
    }
)


class LangChainHarness(BaseHarness):
    """Harness session backed by a LangChain/LangGraph compiled agent.

    Args:
        profile: Resolved agent profile (``type`` may be ``react``, ``deep``, or ``custom``).
        llm_override: LLM identifier that takes precedence over ``profile.llm``.
        force_memory_checkpointer: Use an in-process ``MemorySaver`` even if the
            profile specifies ``checkpointer.type: none`` (useful for interactive/chat use).
        extra_mcp: Additional MCP server names appended to the profile's
            ``mcp_servers`` (duplicates dropped) before the agent is built.
        extra_tools: Additional LangChain tools appended on top of the profile's
            own tools (e.g. tools a hosting MCP server already exposes).
    """

    name = "langchain"

    def __init__(
        self,
        profile: AgentProfile,
        *,
        llm_override: str | None = None,
        force_memory_checkpointer: bool = False,
        extra_mcp: list[str] | None = None,
        extra_tools: list[Any] | None = None,
    ) -> None:
        self._profile = profile
        self._llm_override = llm_override
        self._force_memory_checkpointer = force_memory_checkpointer
        self._extra_mcp = list(extra_mcp or [])
        self._extra_tools = list(extra_tools or [])
        self._agent: Any = None

    async def _ensure_agent(self) -> Any:
        if self._agent is None:
            import os

            from genai_tk.agents.langchain.factory import create_langchain_agent
            from genai_tk.extra.monitoring.tracing import HarnessTraceMetadata

            # Initialise monitoring backends (LangSmith env vars, LangFuse/OTEL
            # auto-instrumentation, local JSONL handler) before the agent runs.
            # Without this LANGSMITH_TRACING stays "false" and no backend
            # receives traces from the LangChain harness.
            setup_monitoring()

            # Append any extra MCP servers (deduped) the caller requested.
            if self._extra_mcp:
                existing = set(self._profile.mcp_servers)
                self._profile.mcp_servers = [
                    *self._profile.mcp_servers,
                    *(m for m in self._extra_mcp if m not in existing),
                ]

            llm_id = self._llm_override or self._profile.llm or "default"
            apply_harness_trace_metadata(
                HarnessTraceMetadata(
                    harness=self.name,
                    profile_name=self._profile.name,
                    model_name=llm_id,
                    environment=os.environ.get("GENAI_TK_ENV"),
                )
            )
            # This is the langchain harness — the profile is always the
            # langchain variant at runtime, despite the union parameter type.
            self._agent = await create_langchain_agent(
                cast("AgentProfileConfig", self._profile),
                llm_override=self._llm_override,
                force_memory_checkpointer=self._force_memory_checkpointer,
                extra_tools=self._extra_tools or None,
            )
        return self._agent

    async def astream(
        self,
        message: str,
        *,
        thread_id: str | None = None,
        context: Any | None = None,
    ) -> AsyncIterator[StreamEvent]:
        async for event in self._astream_input({"messages": message}, thread_id=thread_id, context=context):
            yield event

    async def aresume(
        self,
        interrupt_id: str,
        response: str,
        *,
        thread_id: str,
    ) -> AsyncIterator[StreamEvent]:
        from langgraph.types import Command

        async for event in self._astream_input(Command(resume={interrupt_id: response}), thread_id=thread_id):
            yield event

    async def _astream_input(
        self,
        graph_input: Any,
        *,
        thread_id: str | None = None,
        context: Any | None = None,
    ) -> AsyncIterator[StreamEvent]:
        agent = await self._ensure_agent()
        config: dict[str, Any] = {
            "configurable": {"thread_id": thread_id or self.default_thread_id},
            "recursion_limit": self._profile.recursion_limit,
        }
        if context is not None:
            config["configurable"]["context"] = context

        # Set ContextVar for tool executions in subroutines / external tools
        ctx_token = None
        try:
            from genai_graph.kg.access.context import set_active_user_context

            ctx_token = set_active_user_context(context)
        except ImportError:
            pass

        # Attach monitoring callbacks (local JSONL log, LangFuse CallbackHandler)
        # so agent runs are traced alongside the env-var/OTEL backends.
        callbacks = get_monitoring_callbacks()
        # NeMo Relay callback maps the LangGraph run hierarchy to Relay agent
        # scopes (and HITL marks for Deep Agents) — the trajectory record.
        from genai_tk.extra.monitoring.nemo_relay_setup import get_relay_callback_handler

        relay_handler = get_relay_callback_handler()
        if relay_handler is not None:
            callbacks = [*callbacks, relay_handler]
        if callbacks:
            config["callbacks"] = callbacks
        # Per-run accumulator: maps astream `run_id` → streamed-text buffer.
        # On `on_chat_model_end` we emit any un-streamed remainder of the final
        # AIMessage as a TokenEvent so non-streaming models still surface their
        # answer — and streamed models don't get their text duplicated.
        streamed_per_run: dict[str, str] = {}
        try:
            async for raw_event in agent.astream_events(graph_input, config=config, version="v2"):
                for translated in _translate_langchain_event(raw_event, streamed_per_run):
                    yield translated
        except Exception as exc:
            logger.opt(exception=True).warning(f"LangChainHarness stream error: {exc}")
            yield ErrorEvent(message=str(exc))
        finally:
            if ctx_token is not None:
                try:
                    from genai_graph.kg.access.context import CURRENT_USER_CONTEXT

                    CURRENT_USER_CONTEXT.reset(ctx_token)
                except Exception:
                    pass
        yield EndEvent()

    async def aclose(self) -> None:
        # Flush queued NeMo Relay ATOF events before tearing down the backend.
        from genai_tk.extra.monitoring.nemo_relay_setup import flush_nemo_relay_async

        await flush_nemo_relay_async()
        backend = getattr(self._agent, "_backend", None)
        stop = getattr(backend, "stop", None)
        if callable(stop):
            await stop()

    async def get_graph(self) -> Any:
        """Return the compiled LangGraph graph backing this harness (built lazily)."""
        return await self._ensure_agent()

    async def get_checkpointer(self) -> Any:
        """Return the graph's checkpointer, if one was configured for the profile."""
        agent = await self._ensure_agent()
        return getattr(agent, "checkpointer", None)


def _translate_langchain_event(
    ev: dict[str, Any],
    streamed_per_run: dict[str, str] | None = None,
) -> list[StreamEvent]:
    """Translate one LangGraph ``astream_events`` (v2) event into harness events.

    A single raw event may yield zero, one, or several :class:`StreamEvent`s:

    - ``on_chat_model_stream`` → one :class:`TokenEvent` per non-empty chunk.
    - ``on_chat_model_end``     → a :class:`TokenEvent` for any un-streamed tail
      of the final AIMessage (so non-streaming models still surface their
      answer) followed by a :class:`UsageEvent` when usage metadata is present.
    - ``on_tool_start`` / ``on_tool_end`` → the matching tool events.
    - ``on_chain_start``                   → a :class:`NodeEvent` for non-root,
      meaningful graph phases.

    When ``streamed_per_run`` is provided, the per-``run_id`` streamed-text
    buffer is updated on ``on_chat_model_stream`` and consumed on
    ``on_chat_model_end``, so streamed chunks are not re-emitted as a tail.

    Args:
        ev: Raw event dict from ``Runnable.astream_events``.
        streamed_per_run: Mutable accumulator mapping ``run_id`` → text already
            streamed out via ``on_chat_model_stream`` chunks.  When ``None``,
            tail-flush tracking is skipped (every ``on_chat_model_end`` emits
            its full text as a single TokenEvent).

    Returns:
        Zero or more typed :class:`StreamEvent`s to yield upstream.
    """
    event_type = ev.get("event", "")
    data = ev.get("data", {}) or {}
    run_id = ev.get("run_id", "")

    if event_type in {"on_chat_model_stream", "on_chat_model_end"} and ev.get("metadata", {}).get(
        "lc_subagent_tool_call_id"
    ):
        usage = getattr(data.get("output"), "usage_metadata", None)
        if usage:
            return [UsageEvent(input_tokens=usage.get("input_tokens", 0), output_tokens=usage.get("output_tokens", 0))]
        return []

    if event_type == "on_chain_stream" and not ev.get("parent_ids"):
        from langgraph.types import Interrupt

        chunk = data.get("chunk")
        interrupts = chunk.get("__interrupt__") if isinstance(chunk, dict) else None
        if interrupts:
            if len(interrupts) != 1:
                return [ErrorEvent(message="Multiple simultaneous agent interrupts are not supported")]
            results: list[StreamEvent] = []
            for item in interrupts:
                if not isinstance(item, Interrupt):
                    results.append(ErrorEvent(message="Unsupported agent interrupt"))
                    continue
                value = item.value
                question = value.get("question") if isinstance(value, dict) else value
                if isinstance(question, str) and question.strip():
                    results.append(ClarificationEvent(question=question, interrupt_id=item.id))
                else:
                    results.append(ErrorEvent(message="Agent requires an unsupported interactive response"))
            return results

    if event_type == "on_chat_model_stream":
        chunk = data.get("chunk")
        if chunk is None:
            return []
        parts = extract_ai_message_parts(chunk)
        events: list[StreamEvent] = []
        if parts.thinking:
            if streamed_per_run is not None:
                think_key = f"{run_id}:thinking"
                streamed_per_run[think_key] = streamed_per_run.get(think_key, "") + parts.thinking
            events.append(ThinkingEvent(text=parts.thinking))
        if parts.text:
            if streamed_per_run is not None:
                streamed_per_run[run_id] = streamed_per_run.get(run_id, "") + parts.text
            events.append(TokenEvent(text=parts.text))
        return events

    if event_type == "on_tool_start":
        return [
            ToolCallEvent(
                tool_name=ev.get("name", ""),
                args=data.get("input", {}) or {},
                call_id=run_id,
            )
        ]

    if event_type == "on_tool_end":
        from langchain_core.messages import ToolMessage
        from langgraph.types import Command

        output = data.get("output")
        content = getattr(output, "content", None)
        if ev.get("name") == "write_todos" and isinstance(output, Command) and isinstance(output.update, dict):
            messages = output.update.get("messages")
            if isinstance(messages, list) and len(messages) == 1 and isinstance(messages[0], ToolMessage):
                content = messages[0].content
        if content is None:
            content = str(output) if output is not None else ""
        return [
            ToolResultEvent(
                tool_name=ev.get("name", ""),
                content=str(content),
                call_id=run_id,
            )
        ]

    if event_type == "on_chat_model_end":
        events = []
        output = data.get("output")
        if output is not None:
            parts = extract_ai_message_parts(output)
            full_thinking = parts.thinking
            full_text = parts.text

            # Flush any un-streamed thinking remainder
            if full_thinking:
                think_key = f"{run_id}:thinking"
                streamed_think = streamed_per_run.pop(think_key, "") if streamed_per_run is not None else ""
                if streamed_think and full_thinking.startswith(streamed_think):
                    think_tail = full_thinking[len(streamed_think) :]
                elif streamed_think:
                    think_tail = ""
                else:
                    think_tail = full_thinking
                if think_tail:
                    events.append(ThinkingEvent(text=think_tail))

            # Flush any un-streamed text remainder
            if full_text:
                streamed = streamed_per_run.pop(run_id, "") if streamed_per_run is not None else ""
                if streamed and full_text.startswith(streamed):
                    tail = full_text[len(streamed) :]
                elif streamed:
                    # Chunks were emitted but don't align with the final message;
                    # assume streaming already delivered the content and avoid dupes.
                    tail = ""
                else:
                    tail = full_text
                if tail:
                    events.append(TokenEvent(text=tail))

            usage = getattr(output, "usage_metadata", None)
            if usage:
                events.append(
                    UsageEvent(
                        input_tokens=usage.get("input_tokens", 0),
                        output_tokens=usage.get("output_tokens", 0),
                    )
                )
        return events

    if event_type == "on_chain_start":
        name = ev.get("name", "")
        parent_ids = ev.get("parent_ids") or []
        if name and parent_ids and name not in _INTERNAL_NODE_NAMES:
            return [NodeEvent(node=str(name))]
        return []

    return []


def _ai_message_text(output: Any) -> str:
    """Flatten an ``on_chat_model_end`` output into its visible text content."""
    return extract_text_content(output)
