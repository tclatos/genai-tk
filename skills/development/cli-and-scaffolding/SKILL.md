---
name: cli-and-scaffolding
description: Add or modify genai-tk Typer CLI commands and dynamic command registration; create or update projects with the ai-tk-graph-copier Copier template and sync their skills with `cli skills sync`.
---

# GenAI Toolkit CLI And Scaffolding

## Read First

- `docs/cli.md`
- `docs/scaffolding.md`
- `genai_tk/main/cli.py`
- `genai_tk/main/skills_manager.py`
- `genai_tk/cli/base.py`
- `config/app_conf.yaml`

## Code Map

| Concern | Paths |
|---|---|
| Entry point | `genai_tk/main/cli.py`, `[project.scripts]` in `pyproject.toml` |
| Command group base | `genai_tk/cli/base.py` |
| Built-in command groups | `genai_tk/cli/`, `genai_tk/agents/**/commands*.py`, `genai_tk/workflow/commands.py`, `genai_tk/mcp/cli_commands.py` |
| Dynamic registration | `config/app_conf.yaml` under `cli.commands` |
| Project skills manifest | `genai_tk/main/skills_manager.py` (`sync_skills`), `genai_tk/main/models_skills.py` (`SkillManifest`, `PackageSkillSource`, `GitSkillSource`), `genai_tk/cli/commands_skills.py` |
| `package:` merge entries | `genai_tk/config_mgmt/config_mngr/loading.py` (`resolve_merge_files`) |
| Project template | external repo https://github.com/tclatos/ai-tk-graph-copier (Copier template + `genai-new` wrapper) |
| Command tree tests | `tests/unit_tests/cli/test_command_tree.py` |

## Add A Command Group

1. Create a class deriving from `genai_tk.cli.base.CliTopCommand`.
2. Implement `get_description()` and `register_sub_commands()`.
3. Register the fully qualified class path in `config/app_conf.yaml`.
4. Add CLI tests under `tests/unit_tests/cli/` or the owning domain test folder.

## Project Scaffolding (Copier template)

genai-tk has no built-in scaffolder. Projects are generated and updated from the
[ai-tk-graph-copier](https://github.com/tclatos/ai-tk-graph-copier) template:

```bash
uvx --from git+https://github.com/tclatos/ai-tk-graph-copier genai-new new my-app   # presets agent|workflow|graph|custom
uvx copier copy --trust gh:tclatos/ai-tk-graph-copier my-app                        # plain Copier
genai-new update -d with_graph=true        # 3-way merge of template updates / changed answers (= copier update --trust)
genai-new doctor                           # tools + `cli info doctor` + `cli skills sync --check`
```

Answers: `project_type=agent|workflow|both`, `with_graph`, `dep_source=git|local`, `extras=[...]`,
`llm_provider`, `skill_tiers`, `ide`, `use_docker`, `use_ci`, `run_setup` (stored in `.copier-answers.yml`).

Generated projects rely on genai-tk features — keep them working when changing these areas:

- `skills.yaml` manifest (`sources:` with `- package: genai_tk` + `tiers:` or `- git: url` + `path:`/`ref:`)
  installed by `uv run cli skills sync [--check] [--force]` (hash-locked; keeps locally edited skills).
- `package:<pkg>/<subpath>` entries in `:merge:` of `config/app_conf.yaml`
  (e.g. `package:genai_tk/default_config/providers`), loaded before project patterns.
- `cli info doctor`, which checks API keys of the providers used by the default models.

## Commands

```bash
uv run cli --help
uv run cli <group> --help
GENAITK_PROFILE=pytest uv run pytest tests/unit_tests/cli -q
```

## Avoid

- Do not import heavy optional dependencies at module import time; lazy-load inside command functions.
- Do not hardcode command groups in `main.cli` when config registration is intended.
- Do not rename or move `genai_tk/default_config/providers`, `cli skills sync` options or the `skills.yaml` schema without updating the ai-tk-graph-copier template and `docs/scaffolding.md`.
