"""Embedded Python client for Deer-flow agent system.

Loads DeerFlow in-process — no LangGraph Server or Gateway API processes needed.
Install deerflow-harness as a proper uv dependency (or select the `deerflow` extra in the ai-tk-graph-copier template):

    uv add "deerflow-harness[tui] @ git+https://github.com/bytedance/deer-flow@v2.2.0#subdirectory=backend/packages/harness"

A ``SqliteSaver`` checkpointer at ``data/kv_store/deerflow_checkpoints.db`` keeps
multi-turn state within a session.

Streams the canonical harness event model (:mod:`genai_tk.agents.harness.events`)
directly — ``TokenEvent``, ``NodeEvent``, ``ToolCallEvent``, ``ToolResultEvent``,
``ErrorEvent``, ``ClarificationEvent`` — so callers (CLI, harness, tests) work with
a single event vocabulary shared with the LangChain harness.

Usage:
    ```python
    from genai_tk.agents.deer_flow.embedded_client import EmbeddedDeerFlowClient

    client = EmbeddedDeerFlowClient(config_path="/path/to/config.yaml")
    thread_id = "my-session"
    async for event in client.stream_message(thread_id, "What is RAG?", mode="pro"):
        if isinstance(event, TokenEvent):
            print(event.text, end="", flush=True)

    # Access any upstream DeerFlowClient API directly:
    print(client.client.list_skills())
    print(client.client.get_memory_status())
    ```
"""

from __future__ import annotations

import asyncio
import builtins
import os
import queue
import re
import threading
import warnings
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from loguru import logger

from genai_tk.agents.harness.events import (
    ClarificationEvent,
    ErrorEvent,
    NodeEvent,
    ThinkingEvent,
    TokenEvent,
    ToolCallEvent,
    ToolResultEvent,
    UsageEvent,
)
from genai_tk.utils.singleton import once

# Suppress Pydantic serialization warnings emitted by LangGraph's checkpointer
# when it serialises RunnableConfig.context (which is always a dict, not None).
# NOTE: warnings.filterwarnings uses re.match() (not re.search), so the pattern
# MUST match from the start of the (possibly multi-line) warning text.
warnings.filterwarnings(
    "ignore",
    message="Pydantic serializer warnings",
    category=UserWarning,
)

# Ensure localhost/127.0.0.1 bypass any corporate HTTP proxy (e.g. Zscaler).
# DeerFlow's sandbox health-check uses ``requests.get("http://localhost:<port>/…")``,
# which honours ``HTTP_PROXY`` — a proxy will intercept the request and the
# sandbox appears unreachable even though the container is healthy.
_NO_PROXY_HOSTS = "localhost,127.0.0.1"
for _var in ("no_proxy", "NO_PROXY"):
    existing = os.environ.get(_var, "")
    if _NO_PROXY_HOSTS not in existing:
        os.environ[_var] = f"{existing},{_NO_PROXY_HOSTS}" if existing else _NO_PROXY_HOSTS

# ---------------------------------------------------------------------------
# Typed events yielded by stream_message() — these ARE the canonical harness
# events (genai_tk.agents.harness.events), re-exported here for backward
# compatible import paths. No local translation/dataclass hierarchy: this
# module is the single source of DeerFlow streaming events.
# ---------------------------------------------------------------------------

# Union type alias matching the HTTP client's public API
StreamEvent = (
    TokenEvent
    | ThinkingEvent
    | NodeEvent
    | ToolCallEvent
    | ToolResultEvent
    | ErrorEvent
    | ClarificationEvent
    | UsageEvent
)


# ---------------------------------------------------------------------------
# Mode → flag helpers  (duplicated from cli_commands to avoid circular import)
# ---------------------------------------------------------------------------

_MODE_FLAGS: dict[str, dict[str, bool]] = {
    "flash": {"thinking_enabled": False, "is_plan_mode": False, "subagent_enabled": False},
    "thinking": {"thinking_enabled": True, "is_plan_mode": False, "subagent_enabled": False},
    "pro": {"thinking_enabled": True, "is_plan_mode": True, "subagent_enabled": False},
    "ultra": {"thinking_enabled": True, "is_plan_mode": True, "subagent_enabled": True},
}


def _mode_flags(mode: str) -> dict[str, bool]:
    return _MODE_FLAGS.get(mode.lower(), _MODE_FLAGS["flash"])


# ---------------------------------------------------------------------------
# sys.path injection
# ---------------------------------------------------------------------------


def _ensure_deer_flow_on_path() -> None:
    """No-op: deerflow-harness is installed as a regular package via uv add.

    Kept for compatibility with any callers; remove if no callers remain.
    """
    _patch_deer_flow_print()
    _suppress_deer_flow_logging()
    _patch_deer_flow_config_caching()
    _patch_deer_flow_docker_ulimits()


def _patch_deer_flow_docker_ulimits() -> None:
    """Ensure DeerFlow's LocalContainerBackend launches Docker with --ulimit core=0.

    Prevents massive core dump accumulation in container OverlayFS snapshots.
    """
    try:
        import deerflow.community.aio_sandbox.local_backend as _local_mod  # type: ignore[import]

        _cls = getattr(_local_mod, "LocalContainerBackend", None)
        if _cls is None or getattr(_cls, "_genai_tk_ulimit_patched", False):
            return

        _orig_start_container = _cls._start_container

        def _patched_start_container(self, *args, **kwargs):
            import subprocess

            _orig_sub_run = subprocess.run

            def _intercept_run(cmd, *r_args, **r_kwargs):
                if isinstance(cmd, list) and len(cmd) >= 2 and cmd[0] == "docker" and cmd[1] == "run":
                    if "--ulimit" not in cmd and not any("core=" in str(arg) for arg in cmd):
                        cmd = [cmd[0], cmd[1], "--ulimit", "core=0", *cmd[2:]]
                return _orig_sub_run(cmd, *r_args, **r_kwargs)

            subprocess.run = _intercept_run  # ty: ignore[invalid-assignment]
            try:
                return _orig_start_container(self, *args, **kwargs)
            finally:
                subprocess.run = _orig_sub_run

        _cls._start_container = _patched_start_container
        _cls._genai_tk_ulimit_patched = True
        logger.debug("Patched deer-flow LocalContainerBackend for --ulimit core=0")
    except Exception as exc:
        logger.debug(f"Could not patch deer-flow docker ulimits (non-critical): {exc}")


def _patch_deer_flow_config_caching() -> None:
    """Fix upstream config caching so explicit config_path is honoured.

    When ``reload_app_config(config_path)`` is called with an explicit path,
    the subsequent ``get_app_config()`` call must NOT re-resolve from CWD.
    Upstream sets ``_app_config_is_custom = False`` unconditionally — we
    patch ``_load_and_cache_app_config`` to set it to ``True`` when an
    explicit path is given.

    This is a no-op if the upstream code is already fixed.
    """
    try:
        import deerflow.config.app_config as _cfg_mod  # type: ignore[import]

        _orig = getattr(_cfg_mod, "_load_and_cache_app_config", None)
        if _orig is None or getattr(_cfg_mod, "_genai_tk_patched", False):
            return

        def _patched(config_path: str | None = None):  # type: ignore[override]
            result = _orig(config_path)
            if config_path is not None:
                _cfg_mod._app_config_is_custom = True
            return result

        _cfg_mod._load_and_cache_app_config = _patched  # ty: ignore[invalid-assignment]
        _cfg_mod._genai_tk_patched = True  # ty: ignore[missing-attribute]
        logger.debug("Patched deer-flow _load_and_cache_app_config for explicit config_path support")
    except Exception as exc:
        logger.debug(f"Could not patch deer-flow config caching (non-critical): {exc}")


def _suppress_deer_flow_logging() -> None:
    """Raise DeerFlow's standard-library loggers to CRITICAL.

    DeerFlow modules use ``logging.getLogger(__name__)`` under the ``src``
    or ``deerflow`` namespace. Their INFO/ERROR messages (e.g. sandbox
    file-not-found 404s, agent internals) are not actionable for CLI users
    and clutter the output. Tool errors are already surfaced via
    ``ToolResultEvent``.
    """
    import logging as _std_logging

    _std_logging.getLogger("src").setLevel(_std_logging.CRITICAL)
    _std_logging.getLogger("deerflow").setLevel(_std_logging.CRITICAL)


_DEER_FLOW_SUPPRESS_PREFIXES = (
    "Lazy acquiring sandbox",
    "Acquiring sandbox",
    "Memory update timer",
    "Memory update queued",
    "Generated thread title",
    "Failed to read file",
    "Failed to list directory",
    "[ClarificationMiddleware]",
)


def _patch_deer_flow_print() -> None:
    """Redirect noisy DeerFlow print messages to :func:`logger.trace`.

    Called once; subsequent calls are no-ops (guarded by ``builtins._deer_flow_print_patched``).
    """
    if getattr(builtins, "_deer_flow_print_patched", False):
        return
    _orig_print = builtins.print

    def _filtered_print(*args: object, **kwargs: Any) -> None:
        text = " ".join(str(a) for a in args)
        if any(text.startswith(p) for p in _DEER_FLOW_SUPPRESS_PREFIXES):
            logger.trace(f"[DeerFlow] {text}")
        else:
            _orig_print(*args, **kwargs)

    builtins.print = _filtered_print  # type: ignore[assignment]  # ty: ignore[invalid-assignment]  # paired: mypy ignores this line too
    builtins._deer_flow_print_patched = True  # type: ignore[attr-defined]  # ty: ignore[missing-attribute]  # paired: mypy ignores this line too
    logger.debug("DeerFlow print suppression patch applied")


def _get_checkpointer_db_path() -> Path:
    """Resolve the SQLite checkpointer path using genai-tk's config paths."""
    try:
        from genai_tk.config_mgmt.config_mngr import global_config

        kv_dir = global_config().get_dir_path("paths.data") / "kv_store"
    except Exception:
        kv_dir = Path("data") / "kv_store"
    kv_dir.mkdir(parents=True, exist_ok=True)
    return kv_dir / "deerflow_checkpoints.db"


def _build_checkpointer():
    """Build a DeerFlow checkpointer, preferring SQLite and falling back to memory.

    Returns a ``SqliteSaver`` bound to the genai-tk checkpointer DB path when
    ``langgraph-checkpoint-sqlite`` is installed, otherwise an in-process
    ``MemorySaver`` (with a warning that multi-turn state is ephemeral). Shared
    by :class:`EmbeddedDeerFlowClient` and the TUI launcher so both honour the
    same persistence path.
    """
    try:
        import sqlite3

        from langgraph.checkpoint.sqlite import SqliteSaver  # type: ignore[import]

        db_path = _get_checkpointer_db_path()
        # Create connection directly — from_conn_string() is a context
        # manager whose generator would close the connection on GC.
        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        checkpointer = SqliteSaver(conn)
        logger.debug(f"Using SqliteSaver checkpointer at {db_path}")
    except ImportError:
        from langgraph.checkpoint.memory import MemorySaver  # type: ignore[import]

        checkpointer = MemorySaver()
        logger.warning(
            "langgraph-checkpoint-sqlite not installed — using in-memory checkpointer. "
            "Multi-turn state will be lost when the process exits. "
            "Install with: uv add langgraph-checkpoint-sqlite"
        )
    return checkpointer


# ---------------------------------------------------------------------------
# Compatibility checks
# ---------------------------------------------------------------------------


@once
def _check_deer_flow_compatibility() -> None:
    """Run once to verify deerflow-harness is importable and warn on issues."""
    try:
        import deerflow  # type: ignore[import]  # noqa: F401
    except ImportError:
        logger.warning(
            "deerflow-harness is not installed. "
            "Install with: uv add 'deerflow-harness[tui] @ git+https://github.com/bytedance/deer-flow@v2.2.0"
            "#subdirectory=backend/packages/harness'  "
            "or: uv sync --extra deerflow"
        )


def _prepare_deer_flow_environment() -> None:
    """Apply the DeerFlow in-process patches and run the install-compat check.

    Consolidates the four side-effecting calls needed before constructing a
    ``DeerFlowClient`` — print suppression, stdlib-log suppression, the
    explicit-config caching fix, and the one-shot ``deerflow-harness``
    importability warning. Called by :class:`EmbeddedDeerFlowClient` and the
    TUI launcher so both environments are patched identically.
    """
    _patch_deer_flow_print()
    _suppress_deer_flow_logging()
    _patch_deer_flow_config_caching()
    import genai_tk.protocols.mcp.compat  # noqa: F401

    _check_deer_flow_compatibility()


# ---------------------------------------------------------------------------
# Embedded client
# ---------------------------------------------------------------------------


class EmbeddedDeerFlowClient:
    """In-process adapter over DeerFlow's embedded ``DeerFlowClient``.

    Injects ``DEER_FLOW_PATH/backend`` to ``sys.path``, creates a
    ``SqliteSaver`` checkpointer for session-scoped multi-turn memory, and
    translates DeerFlow ``StreamEvent`` objects into genai-tk typed events.

    No LangGraph Server or Gateway API processes are required.

    The underlying :class:`src.client.DeerFlowClient` instance is
    available via the :attr:`client` property for direct access to all
    upstream APIs (memory, skills, MCP config, file uploads, etc.).
    """

    def __init__(
        self,
        config_path: str | Path,
        *,
        model_name: str | None = None,
        middlewares: list | None = None,
        available_skills: set[str] | None = None,
        extra_tools: list[Any] | None = None,
    ) -> None:
        """Initialize the embedded client.

        Args:
            config_path: Path to the deer-flow ``config.yaml`` written by
                ``setup_deer_flow_config()``.
            model_name: Default model name override passed to DeerFlow.
            middlewares: Optional list of instantiated middleware objects to
                inject into the agent (forwarded to ``DeerFlowClient``).
            available_skills: Optional set of skill names to make available.
                ``None`` means all discovered skills are available (default).
            extra_tools: Optional additional BaseTool instances injected into
                the lead agent.
        """
        _prepare_deer_flow_environment()
        checkpointer = _build_checkpointer()

        try:
            from deerflow.client import DeerFlowClient as _DeerFlowClient  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "deerflow-harness is not installed. "
                "Install with: uv add 'deerflow-harness[tui] @ git+https://github.com/bytedance/deer-flow@v2.2.0"
                "#subdirectory=backend/packages/harness'  "
                "or: uv sync --extra deerflow"
            ) from exc

        self._checkpointer = checkpointer

        cfg_p = Path(config_path).resolve()
        cfg_dir = cfg_p.parent
        os.environ["DEER_FLOW_CONFIG_PATH"] = str(cfg_p)
        os.environ["DEER_FLOW_HOME"] = str(cfg_dir)
        try:
            import deerflow.config.paths as dp

            dp._paths = dp.Paths(cfg_dir)
        except Exception:
            pass

        class _WrappedDeerFlowClient(_DeerFlowClient):
            def __init__(self, *args: Any, extra_tools: list[Any] | None = None, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                self._extra_tools = list(extra_tools or [])

            def _get_tools(
                self,
                *,
                model_name: str | None,
                subagent_enabled: bool,
                mcp_plugins: list[str] | None = None,
            ) -> list[Any]:
                base_tools = super()._get_tools(
                    model_name=model_name,
                    subagent_enabled=subagent_enabled,
                    mcp_plugins=mcp_plugins,
                )
                existing_names = {getattr(t, "name", str(t)) for t in base_tools}
                combined = list(base_tools)
                for t in self._extra_tools:
                    t_name = getattr(t, "name", str(t))
                    if t_name not in existing_names:
                        combined.append(t)
                        existing_names.add(t_name)
                return combined

            def _get_runnable_config(self, thread_id: str, **overrides: Any) -> Any:
                config = super()._get_runnable_config(thread_id, **overrides)
                try:
                    from genai_tk.extra.monitoring.nemo_relay_setup import get_relay_callback_handler

                    relay_handler = get_relay_callback_handler()
                    if relay_handler is not None:
                        existing = list(config.get("callbacks") or [])  # ty: ignore[invalid-argument-type]
                        if relay_handler not in existing:
                            config["callbacks"] = [*existing, relay_handler]
                except Exception as exc:
                    logger.debug(f"Could not attach NeMo Relay callback handler: {exc}")
                return config

        # Build kwargs dynamically — the upstream DeerFlowClient evolves; pass
        # only parameters whose names appear in the constructor signature so
        # this wrapper works with both older and newer deer-flow installs.
        import inspect

        from genai_tk.agents.deer_flow.relay import add_deerflow_nemo_relay_integration

        resolved_middlewares = add_deerflow_nemo_relay_integration(
            middlewares,
            agent_name=model_name,
            skills=list(available_skills or ()) if available_skills is not None else None,
        )

        _supported = set(inspect.signature(_DeerFlowClient.__init__).parameters)
        _upstream_kwargs: dict[str, Any] = {
            "config_path": str(config_path),
            "checkpointer": self._checkpointer,
            "model_name": model_name,
        }
        if "middlewares" in _supported:
            _upstream_kwargs["middlewares"] = resolved_middlewares
        elif middlewares:
            logger.warning(
                "This deer-flow version does not support the 'middlewares' parameter — ignoring. "
                "Update your deer-flow clone to enable middleware injection."
            )
        if "available_skills" in _supported:
            _upstream_kwargs["available_skills"] = available_skills
        elif available_skills is not None:
            logger.warning(
                "This deer-flow version does not support the 'available_skills' parameter — ignoring. "
                "Update your deer-flow clone to enable skill filtering."
            )

        self._client = _WrappedDeerFlowClient(**_upstream_kwargs, extra_tools=extra_tools)
        self._middlewares_kwarg = middlewares  # kept for callers that inspect injected middlewares
        self._middlewares_supported = "middlewares" in _supported
        self._available_skills_supported = "available_skills" in _supported
        logger.debug(f"EmbeddedDeerFlowClient ready — config={config_path}")

    @property
    def client(self):
        """Direct access to the underlying ``DeerFlowClient`` instance.

        Use this to call any upstream API not wrapped by this adapter:
        memory management, skill installation, file uploads, MCP config, etc.
        """
        return self._client

    def clear_thread(self, thread_id: str) -> None:
        """Delete all checkpointer data for a thread so the next run starts fresh.

        Useful in single-shot mode where a stable ``thread_id`` is reused for
        Docker sandbox container reuse, but conversation state should not carry
        over between separate CLI invocations.
        """
        try:
            from langgraph.checkpoint.sqlite import SqliteSaver  # type: ignore[import]

            if isinstance(self._checkpointer, SqliteSaver):
                conn = self._checkpointer.conn
                conn.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,))
                conn.execute("DELETE FROM writes WHERE thread_id = ?", (thread_id,))
                conn.commit()
                logger.debug(f"Cleared checkpointer state for thread {thread_id}")
        except Exception as e:
            logger.debug(f"Could not clear checkpointer thread (non-critical): {e}")

    # ------------------------------------------------------------------
    # Output files
    # ------------------------------------------------------------------

    @staticmethod
    def output_dir(thread_id: str) -> Path:
        """Return the host-side sandbox outputs directory for a thread."""
        return Path(".deer-flow") / "threads" / thread_id / "user-data" / "outputs"

    def snapshot_output_files(self, thread_id: str) -> set[Path]:
        """Return the current set of files in the thread's output directory.

        Call **before** a run and pass the result to :meth:`new_output_files`
        after the run completes to get only files created during that run.
        """
        outputs = self.output_dir(thread_id)
        if not outputs.exists():
            return set()
        return {f for f in outputs.iterdir() if f.is_file()}

    def new_output_files(self, thread_id: str, before: set[Path]) -> list[Path]:
        """Return files created since the *before* snapshot, sorted by name."""
        current = self.snapshot_output_files(thread_id)
        return sorted(current - before)

    # ------------------------------------------------------------------
    # Streaming
    # ------------------------------------------------------------------

    async def stream_message(
        self,
        thread_id: str,
        user_input: str,
        *,
        model_name: str | None = None,
        mode: str = "flash",
        subagent_enabled: bool | None = None,
        plan_mode: bool | None = None,
        recursion_limit: int | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Stream a single conversation turn, yielding typed events.

        Bridges the synchronous ``DeerFlowClient.stream()`` generator to an
        async generator via a background thread + ``queue.Queue``.

        Args:
            thread_id: Conversation thread ID (scopes checkpointer memory).
            user_input: User message text.
            model_name: Override model for this turn.
            mode: Agent mode (flash | thinking | pro | ultra).
            subagent_enabled: Override subagent flag; falls back to mode default.
            plan_mode: Override plan_mode flag; falls back to mode default.
            recursion_limit: Maximum LangGraph graph steps (default: 160).

        Yields:
            Typed event objects: ``TokenEvent``, ``ToolCallEvent``,
            ``ToolResultEvent``, or ``ErrorEvent``.
        """
        flags = _mode_flags(mode)
        kwargs: dict[str, Any] = {
            "thinking_enabled": flags["thinking_enabled"],
            "plan_mode": plan_mode if plan_mode is not None else flags["is_plan_mode"],
            "subagent_enabled": subagent_enabled if subagent_enabled is not None else flags["subagent_enabled"],
        }
        if recursion_limit is not None:
            kwargs["recursion_limit"] = recursion_limit
        if model_name:
            kwargs["model_name"] = model_name
        if model_name:
            kwargs["model_name"] = model_name

        event_queue: queue.Queue = queue.Queue()
        _SENTINEL = object()

        def _run_sync() -> None:
            try:
                for ev in self._client.stream(user_input, thread_id=thread_id, **kwargs):
                    event_queue.put(ev)
            except Exception as exc:
                event_queue.put(exc)
            finally:
                event_queue.put(_SENTINEL)

        threading.Thread(target=_run_sync, daemon=True).start()

        loop = asyncio.get_event_loop()
        while True:
            item = await loop.run_in_executor(None, event_queue.get)
            if item is _SENTINEL:
                break
            if isinstance(item, Exception):
                msg = str(item) or f"{type(item).__name__} (no message)"
                yield ErrorEvent(message=msg)
                break
            for translated in _translate_event(item):
                yield translated

    # ------------------------------------------------------------------
    # Graph / checkpointer introspection (best-effort — NOT the streaming path)
    # ------------------------------------------------------------------

    def get_checkpointer(self) -> Any:
        """Return the checkpointer this client built and passed into ``DeerFlowClient``.

        Unlike the compiled graph, the checkpointer is **not** a private upstream
        detail — ``EmbeddedDeerFlowClient.__init__`` constructs it and hands it to
        ``DeerFlowClient(checkpointer=...)``, so genai-tk already owns it.
        """
        return self._checkpointer

    def get_graph(
        self,
        *,
        model_name: str | None = None,
        thinking_enabled: bool = True,
        is_plan_mode: bool = False,
        subagent_enabled: bool = False,
    ) -> Any:
        """Return the compiled LangGraph graph for introspection (e.g. ``isinstance``
        checks, graph visualisation) — **not** the production streaming path.

        This calls the private ``DeerFlowClient._ensure_agent(config)`` with a
        minimal ``config`` (no tracing/Langfuse/authorization wiring, unlike
        ``DeerFlowClient.stream()``). The returned graph is real and correctly
        built for the given mode flags, but running it directly bypasses the
        trace-correlation and authorization-context setup that
        ``stream_message()`` performs — do not use this for actual turns.

        See ``tests/unit_tests/agents/deer_flow/test_upstream_contract.py`` for
        the contract guarding this private surface.
        """
        config: dict[str, Any] = {
            "configurable": {
                "model_name": model_name or self._client._model_name,  # noqa: SLF001
                "thinking_enabled": thinking_enabled,
                "is_plan_mode": is_plan_mode,
                "subagent_enabled": subagent_enabled,
            }
        }
        self._client._ensure_agent(config)  # noqa: SLF001 — see docstring; guarded by contract test  # ty: ignore[invalid-argument-type]
        return self._client._agent  # noqa: SLF001

    # ------------------------------------------------------------------
    # Skills / memory / MCP delegation
    # ------------------------------------------------------------------

    def list_models(self) -> list[dict]:
        """Return all available models from configuration."""
        return self._client.list_models().get("models", [])

    def list_skills(self) -> list[dict]:
        """Return all skills with their enabled state."""
        return self._client.list_skills().get("skills", [])

    def update_skill(self, skill_name: str, *, enabled: bool) -> None:
        """Enable or disable a named skill."""
        self._client.update_skill(skill_name, enabled=enabled)

    def get_memory_status(self) -> dict:
        """Return memory config and data."""
        return self._client.get_memory_status()

    def update_mcp_config(self, mcp_config: dict) -> None:
        """Replace the MCP server configuration."""
        self._client.update_mcp_config(mcp_config)

    def reset_agent(self) -> None:
        """Force agent recreation on the next ``stream_message`` call."""
        self._client.reset_agent()


# Cached reference to DeerFlow's StreamEvent class (populated on first use).
_DFStreamEvent: type[Any] | None = None


def _translate_event(ev: Any) -> list[StreamEvent]:
    """Translate one DeerFlow ``StreamEvent`` into zero or more genai-tk events.

    Args:
        ev: Raw event from ``DeerFlowClient.stream()``.

    Returns:
        List of typed event objects (may be empty for ``values`` / ``end``).
    """
    global _DFStreamEvent  # noqa: PLW0603
    if _DFStreamEvent is None:
        try:
            from deerflow.client import StreamEvent as _cls  # type: ignore[import]
        except ImportError:
            try:
                from src.client import StreamEvent as _cls  # type: ignore[import]  # ty: ignore[import-not-found]  # optional dep, not installed in dev env
            except ImportError:
                return []

        _DFStreamEvent = _cls

    df_cls = _DFStreamEvent
    if df_cls is None or not isinstance(ev, df_cls):
        return []

    if ev.type == "messages-tuple":
        data = ev.data
        msg_type = data.get("type", "")

        if msg_type == "ai":
            results: list[StreamEvent] = []
            content = data.get("content", "")
            reasoning = data.get("additional_kwargs", {}).get("reasoning_content") or data.get(
                "response_metadata", {}
            ).get("reasoning_content")
            if reasoning:
                results.append(ThinkingEvent(text=reasoning))
            if content:
                results.append(TokenEvent(text=content))
            for tc in data.get("tool_calls", []):
                results.append(
                    ToolCallEvent(
                        tool_name=tc.get("name", "") or "",
                        args=tc.get("args", {}) or {},
                        call_id=str(tc.get("id") or ""),
                    )
                )
            return results

        if msg_type == "tool":
            tool_name = data.get("name", "") or ""
            content = str(data.get("content", ""))
            # ask_clarification is intercepted by ClarificationMiddleware and halts
            # the graph — surface it as a dedicated event so callers can implement HITL.
            if tool_name == "ask_clarification":
                return [ClarificationEvent(question=content)]
            return [
                ToolResultEvent(
                    tool_name=tool_name,
                    content=content,
                    call_id=str(data.get("tool_call_id") or data.get("id") or ""),
                )
            ]

    if ev.type == "end":
        data = ev.data or {}
        usage = data.get("usage") or {}
        if usage:
            return [
                UsageEvent(
                    input_tokens=int(usage.get("input_tokens") or 0),
                    output_tokens=int(usage.get("output_tokens") or 0),
                )
            ]

    # "values" events carry no displayable incremental info
    return []


# ---------------------------------------------------------------------------
# Response text cleanup
# ---------------------------------------------------------------------------

# Regex that matches model-generated reasoning/commentary markers.
# Some models (e.g. gpt-oss-120b) embed chain-of-thought tags like
# ``assistantanalysis``, ``assistantcommentary to=functions.X code{ … }``,
# ``assistantfinal`` directly in their text output.  Only the text after
# the last ``assistantfinal`` marker is the user-facing response.

_FINAL_MARKER_RE = re.compile(r"assistantfinal", re.IGNORECASE)


def strip_reasoning_markers(text: str) -> str:
    """Extract the user-facing response from model output that contains reasoning markers.

    If the text contains ``assistantfinal`` markers, returns only the text that
    follows the *last* such marker.  Otherwise returns the original text unchanged.
    """
    matches = list(_FINAL_MARKER_RE.finditer(text))
    if matches:
        last_match = matches[-1]
        return text[last_match.end() :].strip()
    return text
