"""Abstract base class for a running agent harness session.

A :class:`BaseHarness` wraps exactly one agent runtime (LangChain or DeerFlow)
behind a single streaming interface, so callers (CLI, Streamlit) do not need
to special-case the underlying framework.

Subclasses:
    - :class:`~genai_tk.agents.harness.langchain_harness.LangChainHarness`
    - :class:`~genai_tk.agents.harness.deerflow_harness.DeerFlowHarness`
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

from genai_tk.agents.harness.events import (
    ErrorEvent,
    HarnessModel,
    HarnessSkill,
    HarnessThread,
    StreamEvent,
    TokenEvent,
)

if TYPE_CHECKING:
    from langgraph.checkpoint.base import BaseCheckpointSaver
    from langgraph.pregel import Pregel


class BaseHarness(ABC):
    """Abstract base for a single agent harness session.

    Args:
        name: Harness discriminator (``"langchain"`` or ``"deerflow"``).
    """

    name: str

    #: Default thread ID used by :meth:`astream` when the caller passes
    #: ``thread_id=None``. Subclasses may override to a harness-specific
    #: stable value (e.g. for sandbox container reuse); the base default is
    #: a plain ``"default"`` so the magic literal does not leak into adapters.
    default_thread_id: str = "default"

    @abstractmethod
    async def astream(
        self,
        message: str,
        *,
        thread_id: str | None = None,
        context: Any | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Stream one conversation turn as canonical :class:`StreamEvent` objects.

        Args:
            message: User message text.
            thread_id: Conversation thread ID; ``None`` uses a harness-default thread.
            context: Optional user / execution context carrying identity and permissions.

        Yields:
            Typed :class:`StreamEvent` instances, ending with an ``EndEvent``.
        """
        raise NotImplementedError
        yield  # pragma: no cover - makes this an async generator for type checkers

    async def arun(
        self,
        message: str,
        *,
        thread_id: str | None = None,
        context: Any | None = None,
    ) -> str:
        """Consume the stream and return the concatenated response text.

        Args:
            message: User message text.
            thread_id: Conversation thread ID; ``None`` uses a harness-default thread.
            context: Optional user / execution context carrying identity and permissions.

        Returns:
            The concatenated text of all ``TokenEvent`` chunks.
        """
        chunks: list[str] = []
        async for event in self.astream(message, thread_id=thread_id, context=context):
            if isinstance(event, TokenEvent):
                chunks.append(event.text)
            elif isinstance(event, ErrorEvent):
                raise RuntimeError(event.message)
        return "".join(chunks)

    async def aresume(
        self,
        interrupt_id: str,
        response: str,
        *,
        thread_id: str,
    ) -> AsyncIterator[StreamEvent]:
        """Resume a pending interactive interrupt on an existing thread."""
        raise NotImplementedError(f"{type(self).__name__} does not support interrupt resumption")
        yield  # pragma: no cover

    async def astream_auip(
        self,
        message: str,
        *,
        thread_id: str | None = None,
        context: Any | None = None,
        session_id: str | None = None,
    ) -> AsyncIterator[Any]:
        """Stream one conversation turn as normalized Agent-User Interaction Protocol (AUIP) events.

        Args:
            message: User message text.
            thread_id: Conversation thread ID.
            context: Optional user / execution context.
            session_id: Optional session identifier for AUIP event correlation.

        Yields:
            Typed AUIP event instances.
        """
        from genai_tk.protocols.auip.converters import harness_event_to_auip

        async for event in self.astream(message, thread_id=thread_id, context=context):
            yield harness_event_to_auip(event, session_id=session_id, turn_id=thread_id)

    async def list_threads(self) -> list[HarnessThread]:
        """Return persisted conversation threads, if the harness supports it."""
        return []

    async def list_models(self) -> list[HarnessModel]:
        """Return models available to this harness, if it supports enumeration."""
        return []

    async def list_skills(self) -> list[HarnessSkill]:
        """Return discoverable skills available to this harness, if any."""
        return []

    async def aclose(self) -> None:
        """Release any resources held by this harness session (sandboxes, connections)."""
        return None

    async def get_graph(self) -> Pregel | Any:
        """Return the underlying compiled LangGraph graph for this harness session.

        Lazily builds the agent/graph if it has not been constructed yet (same
        laziness as :meth:`astream`). For :class:`~.deerflow_harness.DeerFlowHarness`
        the returned graph reflects the currently resolved configuration
        (model, mode, subagents, ...); it may be rebuilt on the next call if
        that configuration changes.

        Raises:
            NotImplementedError: If the harness does not expose a graph.
        """
        raise NotImplementedError(f"{type(self).__name__} does not expose a compiled graph")

    async def get_checkpointer(self) -> BaseCheckpointSaver | None:
        """Return the checkpointer backing this harness session's graph, if any."""
        raise NotImplementedError(f"{type(self).__name__} does not expose a checkpointer")
