"""Unit tests for Python-native WorkflowConfig resolution and execution."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import pytest

from genai_tk.workflow.config import (
    WorkflowConfig,
    WorkflowResolutionError,
    parse_cli_overrides,
    resolve_workflow,
)


def _dummy_flow(*, source_dir: str, batch_size: int = 5, force: bool = False) -> dict[str, Any]:
    return {"source_dir": source_dir, "batch_size": batch_size, "force": force}


class DummyWorkflowConfig(WorkflowConfig):
    config_section: ClassVar[str] = "dummy_wf"
    flow: ClassVar[str] = "tests.unit_tests.workflow.test_workflow_config._dummy_flow"

    source_dir: str = "/tmp/in"
    batch_size: int = 5
    force: bool = False


def test_workflow_config_profile_inheritance_and_execution(tmp_path: Path) -> None:
    cfg_file = tmp_path / "workflows.yaml"
    cfg_file.write_text(
        """
dummy_wf:
  _model: tests.unit_tests.workflow.test_workflow_config.DummyWorkflowConfig
  default:
    description: "Dummy flow"
    source_dir: /data/default
    batch_size: 4
  large:
    batch_size: 32
""",
        encoding="utf-8",
    )

    cfg = DummyWorkflowConfig.from_profile("large", config_path=cfg_file, force=True)
    assert cfg.source_dir == "/data/default"
    assert cfg.batch_size == 32
    assert cfg.force is True
    assert cfg.profile_name == "large"

    result = cfg.execute(ensure_server=False)
    assert result == {"source_dir": "/data/default", "batch_size": 32, "force": True}


def test_parse_cli_overrides_and_builtin_resolution() -> None:
    overrides = parse_cli_overrides(["batch_size=12", "profile=fast", 'pathspecs=["**/*.pdf"]'])
    assert overrides == {"batch_size": 12, "profile": "fast", "pathspecs": ["**/*.pdf"]}

    md_cfg = resolve_workflow("markdownize/fast", cli_overrides={"batch_size": 12}, force=True)
    assert md_cfg.profile == "fast"  # ty: ignore[missing-attribute]
    assert md_cfg.batch_size == 12  # ty: ignore[missing-attribute]
    assert md_cfg.force_stage == "all"  # ty: ignore[missing-attribute]

    with pytest.raises(WorkflowResolutionError):
        resolve_workflow("nonexistent_workflow_xyz")
