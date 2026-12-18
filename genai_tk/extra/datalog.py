"""Versioned business-rule drafts and read-only predicate queries."""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from pathlib import Path
from time import monotonic
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from genai_tk.config_mgmt.config_mngr import global_config
from genai_tk.config_mgmt.features import require_feature

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}")
_MAX_SOURCE = 32_000
_ANNOTATIONS = {"@OrderBy", "@Limit"}


class DatalogConfig(BaseModel):
    """A named SQLite source and its optional, dedicated draft directory."""

    model_config = ConfigDict(extra="forbid")

    backend: Literal["synalog"] = "synalog"
    database: Path
    drafts_dir: Path | None = None
    max_rows: int = Field(default=100, ge=1, le=500)
    timeout_seconds: float = Field(default=5, gt=0, le=60)


class CompiledPredicate(BaseModel):
    """Offline compilation of one executable predicate."""

    sql: str
    warnings: list[str]


class PredicateResult(BaseModel):
    """A bounded query result; columns and row positions correspond."""

    model_config = ConfigDict(ser_json_bytes="base64")

    predicate: str
    columns: list[str]
    rows: list[tuple[str | bytes | int | float | None, ...]]
    truncated: bool
    warnings: list[str]


class RuleCompiler(Protocol):
    """Compile a rule-language program to a single read-only SQLite statement."""

    suffix: str

    def compile(self, source: str, predicate: str, limit: int) -> CompiledPredicate: ...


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

    def compile(self, source: str, predicate: str, limit: int) -> CompiledPredicate:
        require_feature("datalog", context="SynalogCompiler")
        import synalog  # noqa: PLC0415

        # Reject the keyword before parsing: Synalog resolves imports as part of parsing.
        if re.search(r"\bimport\b", source, re.IGNORECASE):
            raise ValueError("Synalog drafts must be self-contained; the word 'import' is reserved.")
        ast = _SynalogAst.model_validate_json(synalog.parse(source, engine="sqlite"))
        for rule in ast.rule:
            name = rule.head.predicate_name
            if name.startswith("@") and name not in _ANNOTATIONS:
                raise ValueError(f"{name} is not supported in SQLite Datalog drafts.")
        errors, warnings = synalog.check(source, engine="sqlite", assertions=False)
        if errors:
            raise ValueError("\n".join(errors))
        plan = TypeAdapter(list[_SynalogStep]).validate_python(
            synalog.plan(source, predicate, engine="sqlite", limit=limit)
        )
        if len(plan) != 1 or plan[0].kind != "sql":
            raise ValueError("Only predicates that compile to a single SQLite query are supported.")
        return CompiledPredicate(sql=plan[0].sql, warnings=warnings)


def _authorize_read(action: int, _arg1: str | None, arg2: str | None, database: str | None, _source: str | None) -> int:
    if action == sqlite3.SQLITE_SELECT or (action == sqlite3.SQLITE_READ and database == "main"):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and arg2 != "load_extension":
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


class DatalogWorkspace:
    """Validate, execute and persist separately named rule drafts for one data source."""

    def __init__(self, config: DatalogConfig, compiler: RuleCompiler) -> None:
        self.config = config
        self._compiler = compiler
        self._database = config.database.resolve()
        self._drafts_dir = config.drafts_dir.resolve() if config.drafts_dir is not None else None

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(f"{self._database.as_uri()}?mode=ro", uri=True, timeout=self.config.timeout_seconds)

    def schema(self) -> dict[str, list[str]]:
        """Return table/view names and columns, without reading data rows."""
        with closing(self._connect()) as connection:
            entries = connection.execute(
                """
                SELECT m.name, c.name
                FROM sqlite_schema AS m JOIN pragma_table_info(m.name) AS c
                WHERE m.type IN ('table', 'view') AND substr(m.name, 1, 7) != 'sqlite_'
                ORDER BY m.name, c.cid
                """
            )
            schema: dict[str, list[str]] = {}
            for table, column in entries:
                schema.setdefault(table, []).append(column)
            return schema

    def _compile(self, source: str, predicate: str, limit: int) -> CompiledPredicate:
        if not source.strip() or len(source) > _MAX_SOURCE:
            raise ValueError(f"Rule source must contain 1 to {_MAX_SOURCE:,} characters.")
        if not _NAME.fullmatch(predicate):
            raise ValueError("Predicate must start with a letter and contain only letters, digits or underscores.")
        return self._compiler.compile(source, predicate, limit)

    def validate(self, source: str, predicate: str) -> CompiledPredicate:
        """Check structure and compile a predicate without contacting the database."""
        return self._compile(source, predicate, self.config.max_rows)

    def query(self, source: str, predicate: str, *, limit: int = 20) -> PredicateResult:
        """Evaluate a predicate against the configured read-only SQLite database."""
        if not 1 <= limit <= self.config.max_rows:
            raise ValueError(f"Query limit must be between 1 and {self.config.max_rows}.")
        compiled = self._compile(source, predicate, limit + 1)
        with closing(self._connect()) as connection:
            connection.execute("PRAGMA trusted_schema = OFF")
            connection.execute("PRAGMA query_only = ON")
            connection.set_authorizer(_authorize_read)
            deadline = monotonic() + self.config.timeout_seconds
            connection.set_progress_handler(lambda: int(monotonic() >= deadline), 1_000)
            cursor = connection.execute(compiled.sql)
            columns = [column[0] for column in cursor.description]
            rows = cursor.fetchmany(limit + 1)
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
