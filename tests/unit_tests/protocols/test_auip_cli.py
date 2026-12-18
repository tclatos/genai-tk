"""Tests for launching the AUIP web client."""

import subprocess
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from genai_tk.protocols.auip.cli_commands import AuipCommands


@pytest.fixture
def app() -> typer.Typer:
    cli = typer.Typer()
    AuipCommands().register_sub_commands(cli)
    return cli


@pytest.mark.unit
def test_client_discovers_sibling_and_passes_options(app: typer.Typer, tmp_path: Path, monkeypatch) -> None:
    project = tmp_path / "genai-tk"
    project.mkdir()
    client = tmp_path / "auip-client"
    client.mkdir()
    (client / "package.json").write_text('{"name": "auip-client"}', encoding="utf-8")
    monkeypatch.chdir(project)
    monkeypatch.setattr("genai_tk.protocols.auip.cli_commands.shutil.which", lambda _: "/usr/bin/npm")
    calls = []

    def run(args, *, cwd, env, check):
        calls.append((args, cwd, env, check))
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr("genai_tk.protocols.auip.cli_commands.subprocess.run", run)
    result = CliRunner().invoke(app, ["client", "--server-url", "http://localhost:9000", "--port", "5180", "--open"])
    assert result.exit_code == 0
    args, cwd, env, check = calls[0]
    assert cwd == client
    assert args == ["/usr/bin/npm", "run", "dev", "--", "--host", "127.0.0.1", "--port", "5180", "--open"]
    assert env["VITE_AUIP_URL"] == "http://localhost:9000"
    assert check is False


@pytest.mark.unit
def test_client_reports_missing_checkout(app: typer.Typer, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["client"])
    assert result.exit_code == 1
    assert "--client-dir" in result.output


@pytest.mark.unit
def test_client_rejects_unrelated_package(app: typer.Typer, tmp_path: Path) -> None:
    (tmp_path / "package.json").write_text('{"name": "other"}', encoding="utf-8")
    result = CliRunner().invoke(app, ["client", "--client-dir", str(tmp_path)])
    assert result.exit_code == 1
    assert "not an auip-client checkout" in result.output


@pytest.mark.unit
def test_client_reports_missing_npm(app: typer.Typer, tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "package.json").write_text('{"name": "auip-client"}', encoding="utf-8")
    monkeypatch.setattr("genai_tk.protocols.auip.cli_commands.shutil.which", lambda _: None)
    result = CliRunner().invoke(app, ["client", "--client-dir", str(tmp_path)])
    assert result.exit_code == 1
    assert "npm was not found" in result.output


@pytest.mark.unit
def test_client_propagates_npm_failure(app: typer.Typer, tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "package.json").write_text('{"name": "auip-client"}', encoding="utf-8")
    monkeypatch.setattr("genai_tk.protocols.auip.cli_commands.shutil.which", lambda _: "/usr/bin/npm")
    monkeypatch.setattr(
        "genai_tk.protocols.auip.cli_commands.subprocess.run",
        lambda args, **kwargs: subprocess.CompletedProcess(args, 7),
    )
    result = CliRunner().invoke(app, ["client", "--client-dir", str(tmp_path)])
    assert result.exit_code == 7
