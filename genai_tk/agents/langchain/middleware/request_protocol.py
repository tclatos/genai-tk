"""Structural types shared by agent middleware implementations.

LangChain's ``AgentMiddleware`` hooks are declared against the concrete
``ModelRequest`` / ``AgentState`` types, but the middleware implementations in
this package deliberately duck-type their inputs (guarded by ``hasattr`` /
``.get`` checks) so they also work with lightweight fakes in unit tests.
These protocols express that structural contract.
"""

from __future__ import annotations

from typing import Any, Protocol


class OverridableModelRequest(Protocol):
    """Structural subset of LangChain's ``ModelRequest`` used by middleware.

    The real ``ModelRequest`` satisfies this protocol, as do the lightweight
    fakes used in unit tests: both expose the conversation ``messages`` and an
    ``override(**kwargs)`` factory returning a new request.
    """

    messages: list[Any]

    def override(self, **kwargs: Any) -> "OverridableModelRequest": ...


class NullableMessagesModelRequest(Protocol):
    """Like :class:`OverridableModelRequest` but ``messages`` may be ``None``."""

    messages: list[Any] | None

    def override(self, **kwargs: Any) -> "NullableMessagesModelRequest": ...
