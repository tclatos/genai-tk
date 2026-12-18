"""Middleware that turns operating-system failures raised by tools into error observations.

LangGraph's default tool-error handling re-raises any exception that is not a
tool-invocation error, which aborts the whole agent run. OS-level failures (for
instance ``E2BIG`` when a degenerate model emits a megabyte-long ``grep``
pattern, or ``ENOENT`` for a hallucinated path) are recoverable: the model only
needs to see the error and retry with different arguments.

Example YAML configuration::

    middlewares:
      - class: genai_tk.agents.langchain.middleware.tool_os_error_middleware.ToolOSErrorMiddleware
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.types import Command
from loguru import logger

ToolResult = ToolMessage | Command


class ToolOSErrorMiddleware(AgentMiddleware):
    """Convert ``OSError`` raised during tool execution into an error ``ToolMessage``."""

    def _to_message(self, request: ToolCallRequest, exc: OSError) -> ToolMessage:
        name = request.tool_call.get("name", "<unknown>")
        logger.warning("Tool '{}' failed with OS error, returned to the model: {}", name, exc)
        return ToolMessage(
            content=f"Error: tool '{name}' failed: {exc}. Retry with shorter or different arguments.",
            tool_call_id=request.tool_call.get("id") or "",
            name=name,
            status="error",
        )

    def wrap_tool_call(self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], ToolResult]) -> ToolResult:
        """Run the tool and convert ``OSError`` into an error observation."""
        try:
            return handler(request)
        except OSError as exc:
            return self._to_message(request, exc)

    async def awrap_tool_call(
        self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], Awaitable[ToolResult]]
    ) -> ToolResult:
        """Async variant of :meth:`wrap_tool_call`."""
        try:
            return await handler(request)
        except OSError as exc:
            return self._to_message(request, exc)
