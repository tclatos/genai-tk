"""Exercise the actual Synalog compiler, SQLAlchemy SQLite source, and draft workspace."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from genai_tk.agents.tools.langchain.datalog_tools import create_datalog_tools
from genai_tk.extra.datalog import DatalogConfig, DatalogWorkspace, SynalogCompiler

pytestmark = [pytest.mark.integration, pytest.mark.requires_feature("datalog")]

PROGRAM = """
Order(order_id:, customer_id:) :- purchase(OrderId: order_id, CustomerId: customer_id);
OrderCount(customer_id:, orders? += 1) distinct :- Order(customer_id:);
RepeatBuyer(customer_id:, orders:) :- OrderCount(customer_id:, orders:), orders >= 2;
@OrderBy(RepeatBuyer, "customer_id");
"""


@pytest.fixture
def workspace(tmp_path: Path) -> DatalogWorkspace:
    database = tmp_path / "store #1.sqlite"
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("CREATE TABLE purchase (OrderId INTEGER PRIMARY KEY, CustomerId INTEGER)")
        connection.executemany("INSERT INTO purchase VALUES (?, ?)", [(1, 10), (2, 10), (3, 11), (4, 12), (5, 12)])
    config = DatalogConfig(url=f"sqlite:///{database}", drafts_dir=tmp_path / "drafts")
    return DatalogWorkspace(config, SynalogCompiler())


def test_query_returns_named_columns_and_bounded_rows(workspace: DatalogWorkspace) -> None:
    result = workspace.query(PROGRAM, "RepeatBuyer", limit=1)
    assert (result.columns, result.rows, result.truncated) == (["customer_id", "orders"], [(10, 2)], True)


def test_business_limit_is_not_reported_as_truncation(workspace: DatalogWorkspace) -> None:
    result = workspace.query(PROGRAM + "@Limit(RepeatBuyer, 1);", "RepeatBuyer", limit=1)
    assert (result.rows, result.truncated) == ([(10, 2)], False)


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("Result(x:) :- Missing(x:);", "Undefined predicate"),
        ("import sibling.rules.Result;", "self-contained"),
        ("Result(x: 1); @Ground(Result);", "not supported"),
    ],
)
def test_draft_rejects_invalid_or_unsupported_source(workspace: DatalogWorkspace, source: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        workspace.save_draft("invalid", source, "Result")
    assert workspace.list_drafts() == []


def test_draft_survives_reopen_without_overwriting(workspace: DatalogWorkspace) -> None:
    workspace.save_draft("repeat_v1", PROGRAM, "RepeatBuyer")
    reopened = DatalogWorkspace(workspace.config, SynalogCompiler())
    with pytest.raises(FileExistsError):
        reopened.save_draft("repeat_v1", PROGRAM.replace(">= 2", ">= 3"), "RepeatBuyer")
    result = reopened.query(reopened.load_draft("repeat_v1"), "RepeatBuyer")
    assert result.rows == [(10, 2), (12, 2)]


def test_draft_names_cannot_escape_workspace(workspace: DatalogWorkspace) -> None:
    with pytest.raises(ValueError, match="Draft names"):
        workspace.save_draft("../outside", PROGRAM, "RepeatBuyer")


def test_draft_load_rejects_symlink(workspace: DatalogWorkspace, tmp_path: Path) -> None:
    workspace.save_draft("repeat_v1", PROGRAM, "RepeatBuyer")
    (tmp_path / "drafts" / "alias.l").symlink_to(tmp_path / "drafts" / "repeat_v1.l")
    with pytest.raises(FileNotFoundError, match="No regular Datalog draft"):
        workspace.load_draft("alias")


def test_chinook_tool_uses_selected_config() -> None:
    tools = {tool.name: tool for tool in create_datalog_tools("chinook")}
    assert json.loads(tools["datalog_schema"].invoke({}))["InvoiceLine"] == [
        "InvoiceLineId",
        "InvoiceId",
        "TrackId",
        "UnitPrice",
        "Quantity",
    ]


@pytest.mark.parametrize(
    ("url", "message"), [("oracle://user@host/db", "cannot enforce read-only"), ("sqlite://", "database file")]
)
def test_workspace_rejects_unguarded_sources(url: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        DatalogWorkspace(DatalogConfig(url=url), SynalogCompiler()).schema()
