"""Tests for ToolOSErrorMiddleware."""

import pytest
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage

from genai_tk.agents.langchain.middleware.tool_os_error_middleware import ToolOSErrorMiddleware


def _request() -> ToolCallRequest:
    return ToolCallRequest(
        tool_call={"name": "grep", "args": {"pattern": "x" * 10}, "id": "call_1"},
        tool=None,
        state={},
        runtime=None,  # ty: ignore[invalid-argument-type]
    )


def _raise_e2big(_request: ToolCallRequest) -> ToolMessage:
    raise OSError(7, "Argument list too long")


@pytest.mark.unit
def test_os_error_becomes_error_tool_message() -> None:
    result = ToolOSErrorMiddleware().wrap_tool_call(_request(), _raise_e2big)
    assert isinstance(result, ToolMessage)
    assert (result.status, result.tool_call_id) == ("error", "call_1")


@pytest.mark.unit
async def test_async_non_os_errors_still_propagate() -> None:
    async def _raise_value(_request: ToolCallRequest) -> ToolMessage:
        raise ValueError("bug")

    with pytest.raises(ValueError):
        await ToolOSErrorMiddleware().awrap_tool_call(_request(), _raise_value)
