"""Tests for ToolCallGuardMiddleware."""

import errno

import pytest
from langchain.agents.middleware.types import ModelRequest, ToolCallRequest
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage

from genai_tk.agents.langchain.middleware.tool_call_guard_middleware import (
    InfrastructureToolError,
    ToolCallGuardMiddleware,
)


def _ai(name: str, args: dict[str, str], call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def _request(args: dict[str, str], history: list[AnyMessage] | None = None) -> ToolCallRequest:
    return ToolCallRequest(
        tool_call={"name": "grep", "args": args, "id": "call_x"},
        tool=None,
        state={"messages": history or []},
        runtime=None,  # ty: ignore[invalid-argument-type]
    )


def _ok(request: ToolCallRequest) -> ToolMessage:
    return ToolMessage(content="ok", tool_call_id=request.tool_call["id"] or "", name="grep")


def _raising(exc: Exception):
    def _handler(_request: ToolCallRequest) -> ToolMessage:
        raise exc

    return _handler


def _repeated(n: int, args: dict[str, str]) -> list[AnyMessage]:
    return [HumanMessage("go"), *(_ai("grep", args, f"c{i}") for i in range(n))]


@pytest.mark.unit
def test_oversized_arguments_rejected_without_running_tool() -> None:
    def _must_not_run(_request: ToolCallRequest) -> ToolMessage:
        raise AssertionError("tool executed")

    result = ToolCallGuardMiddleware(max_args_chars=100).wrap_tool_call(_request({"pattern": "x" * 200}), _must_not_run)
    assert isinstance(result, ToolMessage) and result.status == "error" and "NOT executed" in str(result.content)


@pytest.mark.unit
@pytest.mark.parametrize(("previous", "rejected"), [(3, False), (4, True)])
def test_identical_calls_beyond_threshold_rejected(previous: int, rejected: bool) -> None:
    args = {"pattern": "foo"}
    result = ToolCallGuardMiddleware(max_identical_calls=3).wrap_tool_call(
        _request(args, _repeated(previous, args)), _ok
    )
    assert isinstance(result, ToolMessage)
    assert (result.status == "error") is rejected


@pytest.mark.unit
def test_identical_calls_counted_per_run_only() -> None:
    args = {"pattern": "foo"}
    history: list[AnyMessage] = [*_repeated(5, args), HumanMessage("next turn"), _ai("grep", args, "new")]
    result = ToolCallGuardMiddleware(max_identical_calls=3).wrap_tool_call(_request(args, history), _ok)
    assert isinstance(result, ToolMessage) and result.status != "error"


@pytest.mark.unit
@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError("IO exception: Could not set lock on file : data/kg/rfq_tree.db"),
        PermissionError(errno.EACCES, "Permission denied", "/data/out.json"),
        FileNotFoundError(errno.ENOENT, "No such file or directory", "data/kg/rfq_tree.db"),
    ],
)
def test_infrastructure_exceptions_abort_run(exc: Exception) -> None:
    with pytest.raises(InfrastructureToolError):
        ToolCallGuardMiddleware().wrap_tool_call(_request({"q": "a"}), _raising(exc))


@pytest.mark.unit
@pytest.mark.parametrize(
    "exc",
    [OSError(errno.E2BIG, "Argument list too long"), FileNotFoundError(errno.ENOENT, "No such file", "docs/x.md")],
)
def test_ordinary_os_errors_stay_recoverable(exc: OSError) -> None:
    with pytest.raises(type(exc)):
        ToolCallGuardMiddleware().wrap_tool_call(_request({"q": "a"}), _raising(exc))


@pytest.mark.unit
async def test_infrastructure_error_observation_aborts_run() -> None:
    async def _locked(request: ToolCallRequest) -> ToolMessage:
        return ToolMessage(content="Error: database is locked", tool_call_id="call_x", name="grep")

    with pytest.raises(InfrastructureToolError, match="database is locked"):
        await ToolCallGuardMiddleware().awrap_tool_call(_request({"q": "a"}), _locked)


@pytest.mark.unit
def test_disabled_guard_is_pass_through() -> None:
    result = ToolCallGuardMiddleware(max_args_chars=10, enabled=False).wrap_tool_call(
        _request({"pattern": "x" * 50}), _ok
    )
    assert isinstance(result, ToolMessage) and result.status != "error"


def _model_request(messages: list[AnyMessage]) -> ModelRequest:
    return ModelRequest(model=None, messages=messages, tools=[{"name": "grep"}])  # ty: ignore[invalid-argument-type]


@pytest.mark.unit
def test_looping_run_strips_tools_before_model_call() -> None:
    seen: list[ModelRequest] = []

    def _handler(request: ModelRequest) -> AIMessage:
        seen.append(request)
        return AIMessage(content="final")

    ToolCallGuardMiddleware(max_identical_calls=3, stop_after=6).wrap_model_call(
        _model_request(_repeated(6, {"pattern": "foo"})), _handler
    )
    assert seen[0].tools == [] and isinstance(seen[0].messages[-1], SystemMessage)


@pytest.mark.unit
def test_oversized_history_args_compacted_for_model() -> None:
    seen: list[ModelRequest] = []

    def _handler(request: ModelRequest) -> AIMessage:
        seen.append(request)
        return AIMessage(content="final")

    history: list[AnyMessage] = [HumanMessage("go"), _ai("grep", {"pattern": "x" * 500}, "c0")]
    ToolCallGuardMiddleware(max_args_chars=100).wrap_model_call(_model_request(history), _handler)
    compacted = seen[0].messages[-1]
    assert isinstance(compacted, AIMessage) and "_omitted" in compacted.tool_calls[0]["args"]


@pytest.mark.unit
def test_after_model_ends_run_when_agent_keeps_looping() -> None:
    messages: list[AnyMessage] = [*_repeated(6, {"pattern": "foo"}), _ai("grep", {"pattern": "foo"}, "c_last")]
    update = ToolCallGuardMiddleware().after_model({"messages": messages}, None)  # ty: ignore[invalid-argument-type]
    assert update is not None and update["jump_to"] == "end"
    assert not update["messages"][0].tool_calls
