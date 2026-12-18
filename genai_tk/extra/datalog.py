"""Versioned business-rule drafts and read-only predicate queries."""

from __future__ import annotations

import re
import sqlite3
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from functools import cached_property
from pathlib import Path
from time import monotonic
from typing import Literal, Protocol
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter
from sqlalchemy import Connection, Engine, create_engine, event, inspect
from sqlalchemy.engine import URL, make_url
from sqlalchemy.engine.interfaces import DBAPIConnection
from sqlalchemy.pool import ConnectionPoolEntry, NullPool

from genai_tk.config_mgmt.config_mngr import global_config
from genai_tk.config_mgmt.features import require_feature

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}")
_MAX_SOURCE = 32_000
_ANNOTATIONS = {"@OrderBy", "@Limit"}
_READ_ONLY_DIALECTS = ("sqlite", "postgresql", "mysql", "mariadb")

SqlValue = str | bytes | bool | int | float | Decimal | datetime | date | time | timedelta | UUID | None


class DatalogConfig(BaseModel):
    """A named SQLAlchemy data source and its optional, dedicated draft directory."""

    model_config = ConfigDict(extra="forbid")

    backend: Literal["synalog"] = "synalog"
    url: str
    drafts_dir: Path | None = None
    max_rows: int = Field(default=100, ge=1, le=500)
    timeout_seconds: float = Field(default=5, gt=0, le=60)


class CompiledPredicate(BaseModel):
    """Offline compilation of one executable predicate, with its optional session setup statements."""

    sql: str
    setup: list[str] = Field(default_factory=list)
    warnings: list[str]


class PredicateResult(BaseModel):
    """A bounded query result; columns and row positions correspond."""

    model_config = ConfigDict(ser_json_bytes="base64")

    predicate: str
    columns: list[str]
    rows: list[tuple[SqlValue, ...]]
    truncated: bool
    warnings: list[str]


class RuleCompiler(Protocol):
    """Compile a rule-language program to a single read-only statement in a SQLAlchemy dialect."""

    suffix: str

    def compile(self, source: str, predicate: str, limit: int, dialect: str) -> CompiledPredicate: ...


class _SynalogHead(BaseModel):
    predicate_name: str


class _SynalogRule(BaseModel):
    head: _SynalogHead


class _SynalogAst(BaseModel):
    rule: list[_SynalogRule]


class _SynalogStep(BaseModel):
    kind: str
    sql: str


class SynalogCompiler:
    """Compile the self-contained, single-query Synalog subset."""

    suffix = ".l"
    engines = {"sqlite": "sqlite", "postgresql": "psql", "mysql": "mysql", "mariadb": "mysql"}

    def compile(self, source: str, predicate: str, limit: int, dialect: str) -> CompiledPredicate:
        require_feature("datalog", context="SynalogCompiler")
        import synalog  # noqa: PLC0415
        from synalog.runners import split_statements  # noqa: PLC0415

        engine = self.engines.get(dialect)
        if engine is None:
            raise ValueError(f"Synalog does not support the {dialect!r} dialect; use one of {', '.join(self.engines)}.")

        # Reject the keyword before parsing: Synalog resolves imports as part of parsing.
        if re.search(r"\bimport\b", source, re.IGNORECASE):
            raise ValueError("Synalog drafts must be self-contained; the word 'import' is reserved.")
        ast = _SynalogAst.model_validate_json(synalog.parse(source, engine=engine))
        for rule in ast.rule:
            name = rule.head.predicate_name
            if name.startswith("@") and name not in _ANNOTATIONS:
                raise ValueError(f"{name} is not supported in Datalog drafts.")
        errors, warnings = synalog.check(source, engine=engine, assertions=False)
        if errors:
            raise ValueError("\n".join(errors))
        plan = TypeAdapter(list[_SynalogStep]).validate_python(
            synalog.plan(source, predicate, engine=engine, limit=limit)
        )
        setup = [step.sql for step in plan[:-1] if step.kind == "setup"]
        if not plan or plan[-1].kind != "sql" or len(setup) != len(plan) - 1:
            raise ValueError("Only predicates that compile to a single SQL query are supported.")
        return CompiledPredicate(
            sql=plan[-1].sql,
            setup=[statement for script in setup for statement in split_statements(script)],
            warnings=warnings,
        )


def _authorize_sqlite_read(
    action: int, _arg1: str | None, arg2: str | None, database: str | None, _source: str | None
) -> int:
    if action == sqlite3.SQLITE_SELECT or (action == sqlite3.SQLITE_READ and database == "main"):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and arg2 != "load_extension":
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _create_read_only_engine(url: URL, timeout_seconds: float) -> Engine:
    """Create an engine whose fresh connections refuse writes and long statements where the dialect allows it."""
    dialect = url.get_backend_name()
    if dialect == "sqlite":
        if url.database in (None, "", ":memory:"):
            raise ValueError("A SQLite Datalog source must be a database file.")
        database = Path(url.database).resolve()
        return create_engine(
            "sqlite://",
            creator=lambda: sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True, timeout=timeout_seconds),
            poolclass=NullPool,
        )
    engine = create_engine(url, poolclass=NullPool)
    timeout_ms = int(timeout_seconds * 1000)
    session_settings = {
        "postgresql": [
            "SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY",
            f"SET statement_timeout = {timeout_ms}",
        ],
        "mysql": ["SET SESSION TRANSACTION READ ONLY", f"SET SESSION max_execution_time = {timeout_ms}"],
        "mariadb": ["SET SESSION TRANSACTION READ ONLY", f"SET SESSION max_statement_time = {timeout_seconds}"],
    }[dialect]

    @event.listens_for(engine, "connect")
    def _restrict_session(dbapi_connection: DBAPIConnection, _entry: ConnectionPoolEntry) -> None:
        cursor = dbapi_connection.cursor()
        for statement in session_settings:
            cursor.execute(statement)
        cursor.close()
        dbapi_connection.commit()

    return engine


class DatalogWorkspace:
    """Validate, execute and persist separately named rule drafts for one SQLAlchemy data source."""

    def __init__(self, config: DatalogConfig, compiler: RuleCompiler) -> None:
        self.config = config
        self._compiler = compiler
        self._url = make_url(config.url)
        self.dialect = self._url.get_backend_name()
        if self.dialect not in _READ_ONLY_DIALECTS:
            raise ValueError(
                f"Datalog cannot enforce read-only access on {self.dialect!r}; "
                f"supported dialects: {', '.join(_READ_ONLY_DIALECTS)}."
            )
        self._drafts_dir = config.drafts_dir.resolve() if config.drafts_dir is not None else None

    @cached_property
    def _engine(self) -> Engine:
        return _create_read_only_engine(self._url, self.config.timeout_seconds)

    def schema(self) -> dict[str, list[str]]:
        """Return table/view names and columns of the default schema, without reading data rows."""
        inspector = inspect(self._engine)
        names = sorted({*inspector.get_table_names(), *inspector.get_view_names()})
        return {name: [column["name"] for column in inspector.get_columns(name)] for name in names}

    def _guard_sqlite(self, connection: Connection) -> None:
        driver_connection = connection.connection.driver_connection
        assert isinstance(driver_connection, sqlite3.Connection)
        driver_connection.execute("PRAGMA trusted_schema = OFF")
        driver_connection.execute("PRAGMA query_only = ON")
        driver_connection.set_authorizer(_authorize_sqlite_read)
        deadline = monotonic() + self.config.timeout_seconds
        driver_connection.set_progress_handler(lambda: int(monotonic() >= deadline), 1_000)

    def _compile(self, source: str, predicate: str, limit: int) -> CompiledPredicate:
        if not source.strip() or len(source) > _MAX_SOURCE:
            raise ValueError(f"Rule source must contain 1 to {_MAX_SOURCE:,} characters.")
        if not _NAME.fullmatch(predicate):
            raise ValueError("Predicate must start with a letter and contain only letters, digits or underscores.")
        return self._compiler.compile(source, predicate, limit, self.dialect)

    def validate(self, source: str, predicate: str) -> CompiledPredicate:
        """Check structure and compile a predicate without contacting the database."""
        return self._compile(source, predicate, self.config.max_rows)

    def query(self, source: str, predicate: str, *, limit: int = 20) -> PredicateResult:
        """Evaluate a predicate in a read-only, rolled-back transaction on the configured database."""
        if not 1 <= limit <= self.config.max_rows:
            raise ValueError(f"Query limit must be between 1 and {self.config.max_rows}.")
        compiled = self._compile(source, predicate, limit + 1)
        with self._engine.connect() as connection:
            connection = connection.execution_options(no_parameters=True)
            if self.dialect == "sqlite":
                self._guard_sqlite(connection)
            for statement in compiled.setup:
                connection.exec_driver_sql(statement)
            result = connection.exec_driver_sql(compiled.sql)
            columns = list(result.keys())
            rows = [tuple(row) for row in result.fetchmany(limit + 1)]
        return PredicateResult(
            predicate=predicate,
            columns=columns,
            rows=rows[:limit],
            truncated=len(rows) > limit,
            warnings=compiled.warnings,
        )

    def _draft_path(self, name: str) -> Path:
        if self._drafts_dir is None:
            raise ValueError("This Datalog workspace does not have a drafts_dir.")
        if not _NAME.fullmatch(name):
            raise ValueError("Draft names must start with a letter and contain only letters, digits or underscores.")
        return self._drafts_dir / f"{name}{self._compiler.suffix}"

    def save_draft(self, name: str, source: str, predicate: str) -> None:
        """Preview the selected predicate before saving a new, non-overwriting draft."""
        path = self._draft_path(name)
        self.query(source, predicate, limit=1)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as file:
            file.write(source)

    def load_draft(self, name: str) -> str:
        """Read a named source file from the workspace, never from an arbitrary path."""
        path = self._draft_path(name)
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"No regular Datalog draft named {name!r}.")
        with path.open(encoding="utf-8") as file:
            source = file.read(_MAX_SOURCE + 1)
        if len(source) > _MAX_SOURCE:
            raise ValueError(f"Draft {name!r} exceeds {_MAX_SOURCE:,} characters.")
        return source

    def list_drafts(self) -> list[str]:
        """List reusable draft names (empty for a read-only or new workspace)."""
        if self._drafts_dir is None:
            return []
        return sorted(
            path.stem
            for path in self._drafts_dir.glob(f"*{self._compiler.suffix}")
            if _NAME.fullmatch(path.stem) and not path.is_symlink() and path.is_file()
        )


def get_datalog_workspace(name: str) -> DatalogWorkspace:
    """Open a workspace by its key in the selected GenAI Toolkit configuration."""
    configs = global_config().section_dict("datalog", DatalogConfig, inject_name=False)
    if name not in configs:
        raise ValueError(
            f"Unknown Datalog workspace {name!r}; configured workspaces: {', '.join(configs) or '(none)'}."
        )
    config = configs[name]
    compilers: dict[str, RuleCompiler] = {"synalog": SynalogCompiler()}
    return DatalogWorkspace(config, compilers[config.backend])
