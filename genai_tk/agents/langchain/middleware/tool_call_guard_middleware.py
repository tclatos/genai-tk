"""Middleware that guards tool calls against degenerate loops and infrastructure failures.

Three failure modes observed on long extraction runs motivate it:

- **Oversized arguments.** A model stuck in a repetition loop emits megabyte-long tool
  arguments (e.g. a ``grep`` pattern), which either crash the tool (``E2BIG``) or flood
  the context. Calls whose JSON-serialised arguments exceed ``max_args_chars`` are
  rejected *without executing the tool*, with an error observation asking for shorter
  arguments. Oversized arguments already in the history are also compacted in the
  messages sent to the model, so one runaway call does not bloat every later request.
- **Identical repeated calls.** The same tool called with the same arguments more than
  ``max_identical_calls`` times in a run gets an error observation telling the model to
  change approach. Once any call reaches ``stop_after`` repetitions (or that many
  oversized calls were made) the run is ended gracefully: tools are stripped from the
  next model request together with a final-answer directive, and any tool call still
  emitted is replaced by a closing message before jumping to the end of the graph.
- **Infrastructure failures.** A database lock (``Could not set lock on file``,
  ``database is locked``), a missing database file or a permission error will not be
  fixed by retrying, yet agents retry until the recursion limit. Such failures — raised
  by the tool or returned as an error observation — raise
  :class:`InfrastructureToolError`, which aborts the run immediately with a clear
  message. Ordinary OS errors (``E2BIG``, ``ENOENT`` on a hallucinated path) stay
  recoverable and are left to :class:`ToolOSErrorMiddleware`.

The LangChain agent factory auto-inserts this middleware right after
``ToolOSErrorMiddleware``. Declare it in the profile to tune or disable it.

Example YAML configuration::

    middlewares:
      - class: genai_tk.agents.langchain.middleware.tool_call_guard_middleware.ToolCallGuardMiddleware
        max_args_chars: 20000
        max_identical_calls: 3
        stop_after: 6
        fail_fast_on_infrastructure: true
        # enabled: false   # disables the guard (and prevents its auto-insertion)
"""

from __future__ import annotations

import errno
import json
import re
from collections.abc import Awaitable, Callable, Sequence
from pathlib import PurePath
from typing import Any

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents.middleware.types import ModelRequest, ModelResponse, ToolCallRequest, hook_config
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from langgraph.runtime import Runtime
from langgraph.types import Command
from loguru import logger

ToolResult = ToolMessage | Command

DEFAULT_INFRASTRUCTURE_PATTERNS: tuple[str, ...] = (
    r"could not set lock on file",
    r"database is locked",
    r"permission denied",
    r"\[errno 13\]",
    r"read-only file system",
    r"no space left on device",
    r"(?:database|db)(?: file)? .{0,200}?(?:does not exist|not found|is missing)",
    r"no such file or directory.{0,200}?\.(?:db|sqlite3?|lbug|kuzu|duckdb)\b",
)

_DB_FILE_SUFFIXES = frozenset({".db", ".sqlite", ".sqlite3", ".lbug", ".kuzu", ".duckdb"})
_INFRA_ERRNOS = frozenset({errno.EACCES, errno.EPERM, errno.EROFS, errno.ENOSPC})
_ERROR_TEXT_MAX_CHARS = 4000
_ARGS_PLACEHOLDER = "<{n} characters omitted: oversized tool arguments rejected by ToolCallGuardMiddleware>"


class InfrastructureToolError(RuntimeError):
    """Infrastructure failure (lock, missing database, permission) that aborts the agent run."""

    def __init__(self, tool_name: str, detail: str) -> None:
        self.tool_name = tool_name
        self.detail = detail
        super().__init__(
            f"Agent run aborted: tool '{tool_name}' hit an infrastructure failure that retrying cannot fix "
            f"({detail}). Fix the environment (release the database lock, restore the database file, "
            "check permissions) and rerun."
        )


def serialize_tool_args(args: object) -> str:
    """Return a canonical JSON serialisation of tool-call arguments (sorted keys)."""
    return json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)


def _message_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(parts)
    return str(content)


def _current_run(messages: Sequence[BaseMessage]) -> Sequence[BaseMessage]:
    """Return the messages after the last human message (the current agent run)."""
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], HumanMessage):
            return messages[idx + 1 :]
    return messages


def _state_messages(state: object) -> list[BaseMessage]:
    messages = state.get("messages") if isinstance(state, dict) else getattr(state, "messages", None)
    return [m for m in messages or [] if isinstance(m, BaseMessage)]


class ToolCallGuardMiddleware(AgentMiddleware):
    """Reject oversized and looping tool calls, and abort runs on infrastructure failures.

    Args:
        max_args_chars: Maximum length of the JSON-serialised tool arguments. Larger calls
            are rejected without running the tool. ``0`` disables the check.
        max_identical_calls: Number of identical calls (same tool name and arguments) allowed
            per run; further identical calls are rejected. ``0`` disables loop detection.
        stop_after: Number of identical calls — or of oversized calls — after which the run
            is ended gracefully. Must be greater than ``max_identical_calls``.
        fail_fast_on_infrastructure: Raise :class:`InfrastructureToolError` on infrastructure
            failures instead of returning them to the model.
        infrastructure_patterns: Extra case-insensitive regexes identifying infrastructure
            failures, added to :data:`DEFAULT_INFRASTRUCTURE_PATTERNS`.
        compact_history: Replace oversized arguments already in the history with a short
            placeholder in the messages sent to the model.
        enabled: When False, the middleware is a pass-through. Declaring a disabled instance
            in a profile also prevents the factory from auto-inserting one.
    """

    def __init__(
        self,
        max_args_chars: int = 20_000,
        max_identical_calls: int = 3,
        stop_after: int = 6,
        *,
        fail_fast_on_infrastructure: bool = True,
        infrastructure_patterns: list[str] | None = None,
        compact_history: bool = True,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        if max_identical_calls and stop_after <= max_identical_calls:
            raise ValueError(
                f"stop_after ({stop_after}) must be greater than max_identical_calls ({max_identical_calls})"
            )
        self.max_args_chars = max_args_chars
        self.max_identical_calls = max_identical_calls
        self.stop_after = stop_after
        self.fail_fast_on_infrastructure = fail_fast_on_infrastructure
        self.compact_history = compact_history
        self.enabled = enabled
        patterns = [*DEFAULT_INFRASTRUCTURE_PATTERNS, *(infrastructure_patterns or [])]
        self._infra_re = re.compile("|".join(f"(?:{p})" for p in patterns), re.IGNORECASE | re.DOTALL)

    # ------------------------------------------------------------------ detection

    def is_infrastructure_error(self, exc: BaseException) -> bool:
        """True when ``exc`` is an infrastructure failure that retrying cannot fix."""
        if isinstance(exc, PermissionError):
            return True
        if isinstance(exc, OSError):
            if exc.errno in _INFRA_ERRNOS:
                return True
            filename = exc.filename if isinstance(exc.filename, str) else ""
            if PurePath(filename).suffix.lower() in _DB_FILE_SUFFIXES:
                return True
            if exc.errno is not None:
                # E2BIG, ENOENT, ENOTDIR... on model-chosen arguments: recoverable.
                return False
        return bool(self._infra_re.search(str(exc)))

    def _infrastructure_observation(self, message: ToolMessage) -> str | None:
        """Return the error text when a returned observation reports an infrastructure failure."""
        text = _message_text(message.content).strip()
        if not text or len(text) > _ERROR_TEXT_MAX_CHARS:
            return None
        if message.status != "error" and not text.lower().startswith(("error", "failed", "exception")):
            return None
        return text if self._infra_re.search(text) else None

    def _oversized(self, call: ToolCall) -> int:
        """Return the serialised-arguments length when it exceeds the cap, else 0."""
        if not self.max_args_chars:
            return 0
        size = len(serialize_tool_args(call.get("args")))
        return size if size > self.max_args_chars else 0

    def _run_stats(self, messages: Sequence[BaseMessage]) -> tuple[dict[tuple[str, str], int], int]:
        """Count identical calls and oversized calls made in the current run."""
        counts: dict[tuple[str, str], int] = {}
        oversized = 0
        for msg in _current_run(messages):
            if not isinstance(msg, AIMessage):
                continue
            for call in msg.tool_calls or []:
                if self._oversized(call):
                    oversized += 1
                    continue
                key = (call.get("name", ""), serialize_tool_args(call.get("args")))
                counts[key] = counts.get(key, 0) + 1
        return counts, oversized

    def should_stop(self, messages: Sequence[BaseMessage]) -> bool:
        """True when the current run looped long enough to be ended."""
        if not self.enabled:
            return False
        counts, oversized = self._run_stats(messages)
        identical = self.max_identical_calls and max(counts.values(), default=0) >= self.stop_after
        return bool(identical) or (bool(self.max_args_chars) and oversized >= self.stop_after)

    # ------------------------------------------------------------------ tool boundary

    def _reject(self, request: ToolCallRequest, reason: str) -> ToolMessage:
        name = request.tool_call.get("name", "<unknown>")
        logger.warning("[ToolCallGuard] Rejected call to '{}': {}", name, reason.splitlines()[0])
        return ToolMessage(
            content=f"Error: {reason}",
            tool_call_id=request.tool_call.get("id") or "",
            name=name,
            status="error",
        )

    def _precheck(self, request: ToolCallRequest) -> ToolMessage | None:
        """Return a rejection observation for an oversized or looping call, else None."""
        call = request.tool_call
        name = call.get("name", "<unknown>")
        size = self._oversized(call)
        if size:
            return self._reject(
                request,
                f"arguments for tool '{name}' are {size} characters long (limit {self.max_args_chars}); "
                "the tool was NOT executed. Shorten the arguments drastically: use a short, specific "
                "pattern or query and never repeat text inside an argument.",
            )
        if not self.max_identical_calls:
            return None
        counts, _ = self._run_stats(_state_messages(request.state))
        count = counts.get((name, serialize_tool_args(call.get("args"))), 0)
        if count > self.max_identical_calls:
            return self._reject(
                request,
                f"tool '{name}' was already called {count - 1} times with exactly these arguments in this "
                "run; the call was NOT executed. Repeating it will not produce a different result. Change "
                "approach: use another tool or different arguments, or give your final answer from the "
                "evidence already gathered.",
            )
        return None

    def _check_result(self, request: ToolCallRequest, result: ToolResult) -> ToolResult:
        if self.fail_fast_on_infrastructure and isinstance(result, ToolMessage):
            detail = self._infrastructure_observation(result)
            if detail is not None:
                raise InfrastructureToolError(request.tool_call.get("name", "<unknown>"), detail)
        return result

    def _check_exception(self, request: ToolCallRequest, exc: Exception) -> None:
        if self.fail_fast_on_infrastructure and self.is_infrastructure_error(exc):
            raise InfrastructureToolError(
                request.tool_call.get("name", "<unknown>"), f"{type(exc).__name__}: {exc}"
            ) from exc

    def wrap_tool_call(self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], ToolResult]) -> ToolResult:
        """Reject oversized/looping calls and escalate infrastructure failures."""
        if not self.enabled:
            return handler(request)
        rejection = self._precheck(request)
        if rejection is not None:
            return rejection
        try:
            result = handler(request)
        except InfrastructureToolError:
            raise
        except Exception as exc:
            self._check_exception(request, exc)
            raise
        return self._check_result(request, result)

    async def awrap_tool_call(
        self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], Awaitable[ToolResult]]
    ) -> ToolResult:
        """Async variant of :meth:`wrap_tool_call`."""
        if not self.enabled:
            return await handler(request)
        rejection = self._precheck(request)
        if rejection is not None:
            return rejection
        try:
            result = await handler(request)
        except InfrastructureToolError:
            raise
        except Exception as exc:
            self._check_exception(request, exc)
            raise
        return self._check_result(request, result)

    # ------------------------------------------------------------------ model boundary

    def _compact(self, msg: AnyMessage) -> AnyMessage:
        """Return ``msg`` with oversized tool-call arguments replaced by a placeholder."""
        if not isinstance(msg, AIMessage) or not msg.tool_calls:
            return msg
        oversized: dict[str, int] = {}
        calls: list[ToolCall] = []
        for call in msg.tool_calls:
            size = self._oversized(call)
            if size:
                oversized[call.get("id") or ""] = size
                calls.append({**call, "args": {"_omitted": _ARGS_PLACEHOLDER.format(n=size)}})
            else:
                calls.append(call)
        if not oversized:
            return msg
        content: str | list[str | dict[str, Any]] = msg.content
        if isinstance(content, list):
            content = [
                {**block, "input": {"_omitted": _ARGS_PLACEHOLDER.format(n=oversized[block["id"]])}}
                if isinstance(block, dict) and block.get("type") == "tool_use" and block.get("id") in oversized
                else block
                for block in content
            ]
        extra = {k: v for k, v in msg.additional_kwargs.items() if k not in ("tool_calls", "function_call")}
        return msg.model_copy(update={"tool_calls": calls, "content": content, "additional_kwargs": extra})

    def _prepare(self, request: ModelRequest) -> ModelRequest:
        if not self.enabled:
            return request
        messages: list[AnyMessage] = request.messages
        if self.compact_history and self.max_args_chars:
            messages = [self._compact(m) for m in messages]
        if self.should_stop(messages):
            logger.warning("[ToolCallGuard] Tool-call loop detected — stripping tools and forcing a final answer")
            directive = SystemMessage(
                content=(
                    "MANDATORY: You are repeating the same tool calls (or sending oversized arguments) without "
                    "progress. All tools are now disabled. Based ONLY on the evidence already gathered, deliver "
                    "your final answer in plain text now, and state clearly what could not be determined."
                )
            )
            return request.override(messages=[*messages, directive], tools=[])
        if messages is not request.messages:
            return request.override(messages=messages)
        return request

    def wrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse | AIMessage]
    ) -> ModelResponse | AIMessage:
        """Compact oversized history and strip tools once the run is looping."""
        return handler(self._prepare(request))

    async def awrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[ModelResponse | AIMessage]]
    ) -> ModelResponse | AIMessage:
        """Async variant of :meth:`wrap_model_call`."""
        return await handler(self._prepare(request))

    @hook_config(can_jump_to=["end"])
    def after_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:  # noqa: ARG002
        """End the run when a looping agent still emits tool calls after tools were stripped."""
        messages = _state_messages(state)
        if not messages or not self.should_stop(messages[:-1]):
            return None
        last = messages[-1]
        if not isinstance(last, AIMessage) or not last.tool_calls:
            return None
        logger.warning("[ToolCallGuard] Agent kept calling tools after the loop stop — ending the run")
        text = _message_text(last.content).strip()
        note = "Run stopped by ToolCallGuardMiddleware: the agent kept repeating tool calls without progress."
        closing = AIMessage(content=f"{text}\n\n{note}" if text else note, id=last.id)
        return {"messages": [closing], "jump_to": "end"}

    @hook_config(can_jump_to=["end"])
    async def aafter_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        """Async variant of :meth:`after_model`."""
        return self.after_model(state, runtime)
