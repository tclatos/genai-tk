"""Unit tests for genai_tk.utils.ladybug utilities."""

from __future__ import annotations

import pytest

from genai_tk.config_mgmt.features import is_available
from genai_tk.utils.ladybug import (
    SharedKuzuParallel,
    SharedLadybugParallel,
    clear_shared_database_cache,
)


def test_shared_ladybug_parallel_class_properties() -> None:
    assert SharedKuzuParallel is SharedLadybugParallel


def test_clear_shared_database_cache() -> None:
    clear_shared_database_cache()


@pytest.mark.skipif(not is_available("ladybug"), reason="ladybug not installed")
def test_shared_ladybug_parallel_instantiation() -> None:
    parallel = SharedLadybugParallel(
        db_path=":memory:",
        max_workers=2,
        preload_extensions=[],
        worker_factory=lambda db, threads: object(),
    )
    assert parallel.db_path == ":memory:"
    assert parallel.max_workers == 2
    assert parallel.primary is not None


@pytest.mark.skipif(not is_available("ladybug"), reason="ladybug not installed")
def test_shared_ladybug_parallel_invalid_workers() -> None:
    with pytest.raises(ValueError, match="max_workers must be >= 1"):
        SharedLadybugParallel(
            db_path=":memory:",
            max_workers=0,
            preload_extensions=[],
            worker_factory=lambda db, threads: object(),
        )


class _FakeDatabase:
    def __init__(self, path: str, *, read_only: bool, **_: object) -> None:
        if read_only and _FakeLadybug.pending_failures > 0:
            _FakeLadybug.pending_failures -= 1
            raise RuntimeError("Cannot open database in read-only mode while checkpoint recovery is pending.")
        if not read_only:
            _FakeLadybug.pending_failures = 0  # a read-write open replays the WAL
        _FakeLadybug.opens.append(read_only)

    def close(self) -> None:
        pass


class _FakeLadybug:
    Database = _FakeDatabase
    pending_failures = 0
    opens: list[bool] = []


@pytest.mark.unit
@pytest.mark.parametrize(("failures", "expected_opens"), [(2, [True]), (99, [False, True])])
def test_read_only_open_waits_out_pending_checkpoint_recovery(
    monkeypatch: pytest.MonkeyPatch, failures: int, expected_opens: list[bool]
) -> None:
    from genai_tk.utils.ladybug import shared

    monkeypatch.setattr(shared.time, "sleep", lambda _: None)
    monkeypatch.setattr(_FakeLadybug, "pending_failures", failures)
    monkeypatch.setattr(_FakeLadybug, "opens", [])
    shared._open_database(_FakeLadybug, "/tmp/db", 4096, False, True)
    assert _FakeLadybug.opens == expected_opens
