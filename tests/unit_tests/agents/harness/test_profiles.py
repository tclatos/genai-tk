"""Tests for the unified agent-profile loader (single ``agents:`` dict).

Covers the directory-based unified loader: every ``*.yaml`` file under
``config/examples/agents/`` is merged into one ``agents:`` dict discriminated
by the ``harness:`` field, with the ``agent_defaults:`` block applied to
``harness: langchain`` profiles. This loader is what :func:`create_harness` and
:func:`list_harness_profiles` use.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_core.language_models.chat_models import BaseChatModel

from genai_tk.agents.deer_flow.profile import DeerFlowProfile
from genai_tk.agents.harness import list_harness_profiles
from genai_tk.agents.harness.langchain_harness import LangChainHarness
from genai_tk.agents.harness.profiles import load_agent_profiles
from genai_tk.agents.langchain.config import AgentProfileConfig
from genai_tk.agents.tools.langchain.shared_config_loader import process_langchain_tools_from_config
from genai_tk.agents.tools.tool_specs import UnifiedToolSpec

_BUNDLED_AGENTS_DIR = Path(__file__).resolve().parents[4] / "config" / "examples" / "agents"


def test_unified_loader_reads_bundled_agents_dir() -> None:
    """The bundled unified agents directory loads with both harness variants."""
    profiles, defaults, default_key = load_agent_profiles(str(_BUNDLED_AGENTS_DIR))
    assert "simple" in profiles
    assert "research" in profiles
    assert "Research Assistant" in profiles
    assert "Web Browser" in profiles

    assert isinstance(profiles["simple"], AgentProfileConfig)
    assert profiles["simple"].harness == "langchain"
    assert profiles["simple"].type == "react"

    assert isinstance(profiles["Research Assistant"], DeerFlowProfile)
    assert profiles["Research Assistant"].harness == "deerflow"
    assert profiles["Research Assistant"].mode == "pro"

    # defaults are read from the agent_defaults block in defaults.yaml
    assert defaults is not None
    assert defaults.default_profile == "simple"
    assert default_key == "simple"


def test_unified_loader_applies_langchain_defaults() -> None:
    """Langchain profiles inherit inheritable fields from agent_defaults."""
    profiles, defaults, _ = load_agent_profiles(str(_BUNDLED_AGENTS_DIR))
    assert defaults is not None
    # `simple` didn't specify middlewares; it inherits the default stack (the
    # profile's entries are parsed into MiddlewareConfig objects, while the
    # defaults hold the raw dict form, so compare by class_path).
    profile_mw = profiles["simple"].middlewares
    assert profile_mw is not None
    assert len(profile_mw) == len(defaults.middlewares)
    # `research` didn't specify backend/checkpointer; should inherit defaults.
    research = profiles["research"]
    assert isinstance(research, AgentProfileConfig)
    assert research.checkpointer is not None
    assert research.checkpointer.type == "none"


def test_default_loader_uses_merged_agent_profiles_and_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """The standard loader consumes the current merged config, with profile values overriding defaults."""
    import genai_tk.agents.harness.profiles as profiles_module

    merged = {
        "agents": {
            "inherited": {"harness": "langchain"},
            "explicit": {"harness": "langchain", "llm": "profile-model"},
        },
        "agent_defaults": {"llm": "merged-default-model", "default_profile": "inherited"},
    }

    class ConfigStub:
        def get_dict(self, key: str) -> dict:
            return merged[key]

    monkeypatch.setattr(profiles_module, "global_config", lambda: ConfigStub())

    profiles, defaults, default_key = load_agent_profiles()

    assert profiles["inherited"].llm == "merged-default-model"
    assert profiles["explicit"].llm == "profile-model"
    assert defaults is not None
    assert default_key == "inherited"


def test_explicit_profile_path_is_authoritative(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit file bypasses the merged global config and bundled fallbacks."""
    import genai_tk.agents.harness.profiles as profiles_module

    source = tmp_path / "agents.yaml"
    source.write_text("agents:\n  supplied:\n    harness: langchain\n    llm: explicit-model\n")
    monkeypatch.setattr(
        profiles_module,
        "global_config",
        lambda: (_ for _ in ()).throw(AssertionError("global config should not be read")),
    )

    profiles, _defaults, _default_key = load_agent_profiles(str(source))

    assert set(profiles) == {"supplied"}
    assert profiles["supplied"].llm == "explicit-model"


def test_unified_loader_exposes_deerflow_profiles_unchanged() -> None:
    """DeerFlow profiles parse without langchain defaults applied."""
    profiles, _defaults, _ = load_agent_profiles(str(_BUNDLED_AGENTS_DIR))
    wb = profiles["Web Browser"]
    assert isinstance(wb, DeerFlowProfile)
    assert wb.mode == "flash"
    assert wb.sandbox == "local"
    assert wb.tool_groups == ["web"]


def test_unified_loader_resolves_inherited_package_skill_sources(tmp_path: Path) -> None:
    source = tmp_path / "agents.yaml"
    source.write_text(
        "agent_defaults:\n  skills:\n    directories:\n      - package:genai_tk/skills/runtime\n"
        "agents:\n  example:\n    harness: langchain\n    type: deep\n",
        encoding="utf-8",
    )

    profiles, _, _ = load_agent_profiles(str(source))
    skills_dir = Path(profiles["example"].skill_directories[0])
    assert (skills_dir / "browser-automation" / "SKILL.md").is_file()


def test_bundled_deep_profile_inherits_package_and_project_skill_sources() -> None:
    profiles, _, _ = load_agent_profiles(str(_BUNDLED_AGENTS_DIR))

    sources = profiles["Privacy-Safe Research"].skill_directories
    assert (Path(sources[0]) / "browser-automation" / "SKILL.md").is_file()
    assert Path(sources[1]) == _BUNDLED_AGENTS_DIR.parents[2] / "skills"


def test_chinook_sql_tool_config_loads_database_tool() -> None:
    """The SQL factory receives its config object and creates the database tool."""
    profiles, _defaults, _ = load_agent_profiles(str(_BUNDLED_AGENTS_DIR))
    profile = profiles["chinook"]
    assert isinstance(profile, AgentProfileConfig)

    tool_spec = profile.tools[0]
    assert isinstance(tool_spec, UnifiedToolSpec)
    assert tool_spec.target == "genai_tk.agents.tools.langchain.sql_tool_factory.create_sql_tool_from_config"
    assert set(tool_spec.extra_params) == {"config"}
    assert tool_spec.extra_params["config"]["top_k"] == 15

    tools = process_langchain_tools_from_config(profile.tools, llm=MagicMock(spec=BaseChatModel))
    assert [tool.name for tool in tools] == ["query_chinook"]


def test_registry_list_harness_profiles_returns_both_harnesses() -> None:
    """`list_harness_profiles()` returns profiles from both harnesses."""
    refs = list_harness_profiles()
    harnesses = {r.harness for r in refs}
    assert "langchain" in harnesses
    assert "deerflow" in harnesses


def test_create_harness_resolves_unified_lookup_case_insensitive(monkeypatch: pytest.MonkeyPatch) -> None:
    """``create_harness`` does one dict lookup against the unified profiles."""
    from genai_tk.agents.harness.registry import create_harness

    profiles, _defaults, _ = load_agent_profiles(str(_BUNDLED_AGENTS_DIR))

    import genai_tk.agents.harness.registry as registry_mod

    monkeypatch.setattr(
        registry_mod,
        "load_agent_profiles",
        lambda *a, **k: (profiles, None, "simple"),
        raising=True,
    )

    # No matching key → ValueError listing the unified profile set, no probing.
    with pytest.raises(ValueError):
        create_harness("nonexistent_profile_xyz")

    # Case-insensitive match for a langchain profile slug → LangChainHarness.
    h = create_harness("SIMPLE")
    assert isinstance(h, LangChainHarness)
    assert h.name == "langchain"
