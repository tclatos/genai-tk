"""Tests for the skills discovery system — categories, listing, bundled skills."""

from __future__ import annotations

import sys
from pathlib import Path
from textwrap import dedent
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    import typer

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_skill(root: Path, name: str, category: str | None = None) -> Path:
    """Create a minimal SKILL.md under <root>/<name>/SKILL.md."""
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    extra = f"\ncategory: {category}" if category else ""
    (d / "SKILL.md").write_text(
        dedent(f"""\
        ---
        name: {name}
        description: A test skill
        tags: [test]{extra}
        version: "1.0"
        author: ""
        ---

        # {name.title()}

        ## When to Use

        Use this skill for testing.
        """)
    )
    return d


# ---------------------------------------------------------------------------
# SkillInfo model
# ---------------------------------------------------------------------------


class TestSkillInfoCategory:
    def test_default_category_is_custom(self):
        from genai_tk.main.models_skills import SkillInfo

        s = SkillInfo(name="x", path=Path("/tmp"), source="custom")
        assert s.category == "custom"

    def test_category_development(self):
        from genai_tk.main.models_skills import SkillInfo

        s = SkillInfo(name="x", path=Path("/tmp"), source="bundled", category="development")
        assert s.category == "development"

    def test_category_runtime(self):
        from genai_tk.main.models_skills import SkillInfo

        s = SkillInfo(name="x", path=Path("/tmp"), source="bundled", category="runtime")
        assert s.category == "runtime"

    def test_category_governance(self):
        from genai_tk.main.models_skills import SkillInfo

        s = SkillInfo(name="x", path=Path("/tmp"), source="bundled", category="governance")
        assert s.category == "governance"

    def test_category_vendor(self):
        from genai_tk.main.models_skills import SkillInfo

        s = SkillInfo(name="x", path=Path("/tmp"), source="vendor", category="vendor")
        assert s.category == "vendor"

    def test_invalid_category_raises(self):
        from pydantic import ValidationError

        from genai_tk.main.models_skills import SkillInfo

        with pytest.raises(ValidationError):
            SkillInfo(name="x", path=Path("/tmp"), source="custom", category="unknown_invalid_category")  # ty: ignore[invalid-argument-type]


# ---------------------------------------------------------------------------
# discover_skills
# ---------------------------------------------------------------------------


class TestDiscoverSkills:
    def test_discovers_skill_in_root(self, tmp_path: Path):
        from genai_tk.main.skills_manager import discover_skills

        _write_skill(tmp_path, "my-skill")
        skills = discover_skills([tmp_path], source="custom", category="custom")
        assert len(skills) == 1
        assert skills[0].name == "my-skill"
        assert skills[0].source == "custom"
        assert skills[0].category == "custom"

    def test_discovers_multiple_skills(self, tmp_path: Path):
        from genai_tk.main.skills_manager import discover_skills

        for name in ("alpha", "beta", "gamma"):
            _write_skill(tmp_path, name)
        skills = discover_skills([tmp_path])
        assert len(skills) == 3

    def test_skips_dirs_without_skill_md(self, tmp_path: Path):
        from genai_tk.main.skills_manager import discover_skills

        (tmp_path / "not-a-skill").mkdir()
        skills = discover_skills([tmp_path])
        assert skills == []

    def test_category_propagated_to_all_skills(self, tmp_path: Path):
        from genai_tk.main.skills_manager import discover_skills

        _write_skill(tmp_path, "s1")
        _write_skill(tmp_path, "s2")
        skills = discover_skills([tmp_path], source="bundled", category="development")
        assert all(s.category == "development" for s in skills)
        assert all(s.source == "bundled" for s in skills)

    def test_empty_root_returns_empty(self, tmp_path: Path):
        from genai_tk.main.skills_manager import discover_skills

        skills = discover_skills([tmp_path])
        assert skills == []

    def test_nonexistent_root_skipped(self, tmp_path: Path):
        from genai_tk.main.skills_manager import discover_skills

        skills = discover_skills([tmp_path / "does-not-exist"])
        assert skills == []


# ---------------------------------------------------------------------------
# DIR_CATEGORY mapping
# ---------------------------------------------------------------------------


class TestDirCategoryMapping:
    def test_development_dir_maps_to_development(self):
        from genai_tk.main.skills_manager import _DIR_CATEGORY

        assert _DIR_CATEGORY["development"] == "development"

    def test_runtime_dir_maps_to_runtime(self):
        from genai_tk.main.skills_manager import _DIR_CATEGORY

        assert _DIR_CATEGORY["runtime"] == "runtime"

    def test_governance_dir_maps_to_governance(self):
        from genai_tk.main.skills_manager import _DIR_CATEGORY

        assert _DIR_CATEGORY["governance"] == "governance"

    def test_vendor_dir_maps_to_vendor(self):
        from genai_tk.main.skills_manager import _DIR_CATEGORY

        assert _DIR_CATEGORY["vendor"] == "vendor"


# ---------------------------------------------------------------------------
# discover_all_skills — bundled category assignment
# ---------------------------------------------------------------------------


class TestDiscoverAllSkillsBundled:
    def test_bundled_development_skills_have_development_category(self):
        from genai_tk.main.skills_manager import discover_all_skills

        skills = discover_all_skills(Path("/tmp/__nonexistent__"))
        dev_skills = [s for s in skills if s.category == "development"]
        assert len(dev_skills) > 0

    def test_bundled_runtime_skills_have_runtime_category(self):
        from genai_tk.main.skills_manager import discover_all_skills

        skills = discover_all_skills(Path("/tmp/__nonexistent__"))
        runtime_skills = [s for s in skills if s.category == "runtime"]
        assert len(runtime_skills) > 0

    def test_bundled_governance_skills_have_governance_category(self):
        from genai_tk.main.skills_manager import discover_all_skills

        skills = discover_all_skills(Path("/tmp/__nonexistent__"))
        gov_skills = [s for s in skills if s.category == "governance"]
        assert len(gov_skills) > 0

    def test_all_bundled_skills_have_source_bundled_or_vendor(self):
        from genai_tk.main.skills_manager import discover_all_skills

        skills = discover_all_skills(Path("/tmp/__nonexistent__"))
        assert len(skills) > 0
        assert all(s.source in ("bundled", "vendor") for s in skills)

    def test_project_custom_skills_discovered(self, tmp_path: Path):
        from genai_tk.main.skills_manager import discover_all_skills

        custom_root = tmp_path / "skills" / "custom"
        _write_skill(custom_root, "my-custom-skill")

        skills = discover_all_skills(tmp_path)
        custom = [s for s in skills if s.source == "custom"]
        assert any(s.name == "my-custom-skill" for s in custom)
        assert all(s.category == "custom" for s in custom)

    def test_community_skills_discovered(self, tmp_path: Path):
        from genai_tk.main.skills_manager import discover_all_skills

        community_root = tmp_path / "skills" / "community"
        _write_skill(community_root, "a-community-skill")

        skills = discover_all_skills(tmp_path)
        community = [s for s in skills if s.source == "skillssh"]
        assert any(s.name == "a-community-skill" for s in community)
        assert all(s.category == "custom" for s in community)

    def test_configured_colocated_skills_are_discovered_and_validated(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        from types import SimpleNamespace

        from genai_tk.main.skills_manager import discover_all_skills, validate_skill

        root = tmp_path / "packages" / "pricing" / "skills"
        skill_dir = _write_skill(root, "pricing-guidance")

        class ConfigStub:
            def get_list(self, key: str, default: list[str], value_type: type) -> list[str]:
                assert key == "skills.directories"
                return ["${paths.project}/packages/pricing/skills"]

            def get_str(self, key: str, default: str | None = None) -> str:
                assert key == "paths.project"
                return str(tmp_path)

        monkeypatch.setattr("genai_tk.config_mgmt.config_mngr.global_config", lambda: ConfigStub())
        monkeypatch.setattr(
            "genai_tk.config_mgmt.config_mngr.paths_config",
            lambda: SimpleNamespace(project=tmp_path),
        )

        skills = discover_all_skills(tmp_path)
        colocated = [skill for skill in skills if skill.name == "pricing-guidance"]

        assert len(colocated) == 1
        assert colocated[0].path == skill_dir
        assert validate_skill(colocated[0].path) == []


# ---------------------------------------------------------------------------
# DeerFlow CLI — importability check replaces DEER_FLOW_PATH
# ---------------------------------------------------------------------------


class TestDeerFlowCLI:
    def test_require_deerflow_installed_succeeds_when_importable(self, monkeypatch):
        """No raise when the deerflow feature reports as available."""
        from genai_tk.agents.deer_flow import runtime
        from genai_tk.config_mgmt import features

        monkeypatch.setattr(features, "is_available", lambda name: True)

        # Should not raise
        runtime.require_deer_flow_installed()

    def test_require_deerflow_installed_exits_when_not_installed(self, monkeypatch):
        """Raises DeerFlowNotInstalledError when the deerflow feature is not available."""
        from genai_tk.agents.deer_flow import runtime
        from genai_tk.agents.deer_flow.runtime import DeerFlowNotInstalledError
        from genai_tk.config_mgmt import features

        # Patch is_available so it reports deerflow as missing
        monkeypatch.setattr(features, "is_available", lambda name: False)

        with pytest.raises(DeerFlowNotInstalledError):
            runtime.require_deer_flow_installed()

    def test_no_deer_flow_path_check_in_require(self):
        """After refactor, require_deer_flow_installed does not check DEER_FLOW_PATH at runtime."""
        import inspect

        from genai_tk.agents.deer_flow import runtime

        src = inspect.getsource(runtime.require_deer_flow_installed)
        # The pure runtime check must not reference DEER_FLOW_PATH side-effects:
        # no os.environ access, no Path resolution, no exists() check.
        assert "os.environ" not in src
        assert "expanduser" not in src
        assert "exists()" not in src


# ---------------------------------------------------------------------------
# Skills CLI Commands (CliRunner)
# ---------------------------------------------------------------------------


class TestSkillsCommandsCliRunner:
    @pytest.fixture
    def skills_app(self) -> typer.Typer:
        import typer

        from genai_tk.cli.commands_skills import SkillsCommands

        app = typer.Typer()
        SkillsCommands().register(app)
        return app

    @pytest.fixture
    def runner(self):
        from typer.testing import CliRunner

        return CliRunner()

    def test_skills_help(self, skills_app, runner):
        result = runner.invoke(skills_app, ["skills", "--help"])
        assert result.exit_code == 0
        assert "list" in result.stdout
        assert "validate" in result.stdout

    def test_skills_list(self, skills_app, runner):
        result = runner.invoke(skills_app, ["skills", "list"])
        assert result.exit_code == 0
        assert len(result.stdout) > 0

    def test_skills_list_with_category_filter(self, skills_app, runner):
        result = runner.invoke(skills_app, ["skills", "list", "--category", "runtime"])
        assert result.exit_code == 0

    def test_skills_info_nonexistent(self, skills_app, runner):
        result = runner.invoke(skills_app, ["skills", "info", "definitely-not-a-real-skill-12345"])
        assert result.exit_code == 1
        assert "not found" in result.stdout.lower()

    def test_skills_search(self, skills_app, runner):
        result = runner.invoke(skills_app, ["skills", "search", "python"])
        assert result.exit_code == 0

    def test_skills_create(self, skills_app, runner, tmp_path, monkeypatch):
        import genai_tk.cli.commands_skills as skills_cmd_mod

        monkeypatch.setattr(skills_cmd_mod, "_project_dir", lambda: tmp_path)
        result = runner.invoke(skills_app, ["skills", "create", "test-new-skill", "--description", "A test skill"])
        assert result.exit_code == 0
        created = tmp_path / "skills" / "custom" / "test-new-skill" / "SKILL.md"
        assert created.exists()
        assert "test-new-skill" in created.read_text()

    def test_prepare_profile_uses_new_check(self):
        """prepare_profile calls require_deer_flow_installed, not _require_deer_flow_path."""
        import inspect

        from genai_tk.agents.deer_flow import runtime

        src = inspect.getsource(runtime.prepare_profile)
        assert "require_deer_flow_installed" in src
        assert "_require_deer_flow_path" not in src


# ---------------------------------------------------------------------------
# aio-sandbox extra
# ---------------------------------------------------------------------------


class TestSandboxExtra:
    def test_aio_sandbox_not_in_core_deps(self):
        """agent-sandbox / opensandbox must NOT appear in [project.dependencies], but deepagents MUST."""
        import tomllib
        from pathlib import Path

        pyproject = Path(__file__).parents[3] / "pyproject.toml"
        data = tomllib.loads(pyproject.read_text())
        core_deps = data.get("project", {}).get("dependencies", [])

        forbidden = ["agent-sandbox", "opensandbox"]
        for dep in core_deps:
            for pkg in forbidden:
                assert not dep.lower().startswith(pkg), (
                    f"{pkg!r} must not be in [project.dependencies] — it belongs in the 'aio-sandbox' optional extra"
                )

        assert any(dep.lower().startswith("deepagents") for dep in core_deps), (
            "'deepagents' must be in [project.dependencies] (installed by default)"
        )


class TestFindShadowedLocalSkills:
    """`find_shadowed_local_skills` warns when a local skill shadows a changed bundled one."""

    def _write_upstream(self, root: Path, body: str) -> Path:
        upstream = root / "decision-navigation"
        upstream.mkdir(parents=True)
        (upstream / "SKILL.md").write_text(
            dedent(
                """\
                ---
                name: decision-navigation
                description: Evidence-pack answering loop for decision-model navigation.
                version: 1.1.0
                ---

                # upstream body
                """
            )
            + body,
            encoding="utf-8",
        )
        return root

    def _write_local(self, project_dir: Path, body: str) -> Path:
        local = project_dir / "skills" / "custom" / "decision-navigation"
        local.mkdir(parents=True)
        (local / "SKILL.md").write_text(
            dedent(
                """\
                ---
                name: decision-navigation
                description: Evidence-pack answering loop for decision-model navigation.
                ---

                # local body
                """
            )
            + body,
            encoding="utf-8",
        )
        return local

    def test_warns_when_local_copy_differs(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from genai_tk.main import skills_manager

        upstream_root = self._write_upstream(tmp_path / "pkg", body="")
        self._write_local(tmp_path / "proj", body="")
        monkeypatch.setattr(skills_manager, "bundled_skill_roots", lambda: {"genai_graph": upstream_root})

        drift = skills_manager.find_shadowed_local_skills(tmp_path / "proj")
        assert len(drift) == 1
        assert "decision-navigation" in drift[0]
        assert "v1.1.0" in drift[0] and "genai_graph" in drift[0]

    def test_in_sync_local_copy_is_not_reported(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from genai_tk.main import skills_manager

        upstream_root = self._write_upstream(tmp_path / "pkg", body="")
        local = self._write_local(tmp_path / "proj", body="")
        (local / "SKILL.md").write_text(
            (upstream_root / "decision-navigation" / "SKILL.md").read_text(encoding="utf-8"), encoding="utf-8"
        )
        monkeypatch.setattr(skills_manager, "bundled_skill_roots", lambda: {"genai_graph": upstream_root})

        assert skills_manager.find_shadowed_local_skills(tmp_path / "proj") == []

    def test_unrelated_local_skills_are_ignored(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from genai_tk.main import skills_manager

        upstream_root = self._write_upstream(tmp_path / "pkg", body="")
        my_skill = tmp_path / "proj" / "skills" / "custom" / "my-own-skill"
        my_skill.mkdir(parents=True)
        (my_skill / "SKILL.md").write_text(
            "---\nname: my-own-skill\ndescription: mine\n---\n\n# mine\n", encoding="utf-8"
        )
        monkeypatch.setattr(skills_manager, "bundled_skill_roots", lambda: {"genai_graph": upstream_root})

        assert skills_manager.find_shadowed_local_skills(tmp_path / "proj") == []


# ---------------------------------------------------------------------------
# cli skills sync — declarative sources in skills.yaml
# ---------------------------------------------------------------------------


class TestSkillsSync:
    @pytest.fixture
    def project(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        pkg = tmp_path / "site" / "fake_skill_pkg"
        (pkg / "skills" / "runtime").mkdir(parents=True)
        (pkg / "__init__.py").write_text("")
        _write_skill(pkg / "skills" / "runtime", "alpha")
        _write_skill(pkg / "skills" / "runtime", "beta")
        monkeypatch.syspath_prepend(str(tmp_path / "site"))
        monkeypatch.delitem(sys.modules, "fake_skill_pkg", raising=False)
        project = tmp_path / "proj"
        project.mkdir()
        (project / "skills.yaml").write_text(
            "sources:\n  - package: fake_skill_pkg\n    tiers: [runtime]\n    exclude: [beta]\n"
        )
        return project

    @staticmethod
    def _upstream(project: Path) -> Path:
        return project.parent / "site" / "fake_skill_pkg" / "skills" / "runtime" / "alpha" / "SKILL.md"

    def test_installs_package_skills_and_locks_them(self, project: Path) -> None:
        from genai_tk.main.skills_manager import load_manifest, sync_skills

        results = sync_skills(project)

        assert [(r.name, r.status) for r in results] == [("alpha", "installed")]
        assert (project / "skills" / "runtime" / "alpha" / "SKILL.md").exists()
        lock = load_manifest(project).skills[0]
        assert (lock.path, lock.repo, bool(lock.content_hash)) == (
            Path("skills/runtime/alpha"),
            "package:fake_skill_pkg",
            True,
        )

    def test_untouched_copy_follows_upstream(self, project: Path) -> None:
        from genai_tk.main.skills_manager import sync_skills

        sync_skills(project)
        self._upstream(project).write_text(self._upstream(project).read_text() + "\nNew upstream line.\n")

        assert [r.status for r in sync_skills(project)] == ["updated"]
        assert "New upstream line." in (project / "skills/runtime/alpha/SKILL.md").read_text()

    @pytest.mark.parametrize(("force", "expected"), [(False, "modified"), (True, "updated")])
    def test_local_edits_are_kept_unless_forced(self, project: Path, force: bool, expected: str) -> None:
        from genai_tk.main.skills_manager import sync_skills

        sync_skills(project)
        (project / "skills/runtime/alpha/SKILL.md").write_text("---\nname: alpha\n---\n\n# Local edit\n")
        self._upstream(project).write_text(self._upstream(project).read_text() + "\nUpstream change.\n")

        assert [r.status for r in sync_skills(project, force=force)] == [expected]
        assert ("Local edit" in (project / "skills/runtime/alpha/SKILL.md").read_text()) is not force

    def test_check_mode_writes_nothing(self, project: Path) -> None:
        from genai_tk.main.skills_manager import sync_skills

        assert [r.status for r in sync_skills(project, check=True)] == ["installed"]
        assert not (project / "skills").exists()

    def test_later_source_wins_on_path_collision(self, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from genai_tk.main.skills_manager import sync_skills

        other = project.parent / "site" / "fake_skill_pkg2"
        (other / "skills" / "runtime").mkdir(parents=True)
        (other / "__init__.py").write_text("")
        _write_skill(other / "skills" / "runtime", "alpha")
        (other / "skills/runtime/alpha/SKILL.md").write_text("---\nname: alpha\n---\n\n# Override\n")
        monkeypatch.delitem(sys.modules, "fake_skill_pkg2", raising=False)
        (project / "skills.yaml").write_text(
            "sources:\n  - package: fake_skill_pkg\n    tiers: [runtime]\n    include: [alpha]\n"
            "  - package: fake_skill_pkg2\n    tiers: [runtime]\n"
        )

        sync_skills(project)

        assert [(r.origin, r.status) for r in sync_skills(project)] == [("package:fake_skill_pkg2", "unchanged")]
        assert "Override" in (project / "skills/runtime/alpha/SKILL.md").read_text()
