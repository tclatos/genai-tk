---
name: configuration
description: Work on genai-tk OmegaConf configuration, profiles, overrides, env substitution, and config discovery. Use when editing config/*.yaml or genai_tk.config_mgmt.config_mngr.
---

# GenAI Toolkit Configuration

## Read First

- `docs/configuration.md`
- `genai_tk/utils/config_mngr.py`
- `genai_tk/utils/config_exceptions.py`
- `tests/unit_tests/utils/test_config_mngr.py`

## Core Model

Configuration starts from `config/app_conf.yaml`, merges YAML files selected by its `:merge:` patterns, and applies the active inline `:profiles:` overlay last. Patterns scan under the app config directory; an explicitly named `.yaml` file may also be included from outside it. Such external includes are resolved relative to the directory containing `app_conf.yaml` and are never recursively scanned. `:merge:` entries of the form `package:<pkg>/<subpath>` (a file or a directory of `*.yaml` inside an installed package, e.g. `package:genai_tk/default_config/providers`) are loaded first, before project patterns, so projects reuse genai-tk's provider/model registries without copying them (`resolve_merge_files` in `genai_tk/config_mgmt/config_mngr/loading.py`).

The standard agent-profile loader reads `agents:` and `agent_defaults:` from this merged configuration. The CLI also discovers explicitly configured skill roots under top-level `skills.directories`; those roots may use `${paths.*}` or `package:<importable-package>/<subpath>` references.

`resolve_config_path()` expands `${section.key}` references and resolves
`package:<importable-package>/<resource-path>` to an absolute package resource
path. Use package references for CWD-independent schema and prompt assets;
ordinary relative paths are not anchored to the source YAML file.

Use these paths as the source of truth:

| Concern | Path |
|---|---|
| Entry point, profile, paths, CLI command classes | `config/app_conf.yaml` |
| Local/default model settings | `config/profiles/local/genai_def.yaml` |
| Test fake model settings | `config/profiles/pytest/genai_def.yaml` |
| Providers | `config/providers/providers.yaml`, `config/providers/llm.yaml`, `config/providers/embeddings.yaml`, `config/providers/decision_models.yaml` |
| Agents | `config/agents/` |
| RAG | `config/rag.yaml` |
| Workflows | `config/workflows.yaml` |
| Webapp | `config/webapp.yaml` |

## Change Workflow

1. Add config under the domain-specific YAML file rather than hardcoding defaults in Python.
2. Use `${oc.env:VAR,default}` for external values and secrets.
3. Keep profile overlays small and deployment-specific.
4. If introducing a new config schema, model it with Pydantic v2 and validate at load boundaries.
5. Add a unit test that switches to the `pytest` profile or loads a temporary config tree.

## Commands

```bash
GENAITK_PROFILE=pytest uv run pytest tests/unit_tests/utils/test_config_mngr.py -q
uv run cli info config
```

## Avoid

- Do not read environment variables deep inside domain code when the value belongs in config.
- Do not append to list values in profile overlays expecting OmegaConf to merge lists; lists replace.
- Do not add local secrets to versioned config. Use environment variables or ignored overrides.
