# Configuration

The configuration system is based on [OmegaConf](https://omegaconf.readthedocs.io/) with hierarchical YAML files, environment variable substitution, and gitignore-style file discovery.

## How it works

1. On startup, `global_config()` walks up from the current working directory to find `config/app_conf.yaml`.
2. `app_conf.yaml` is loaded first and sets the **profile** name (default: `local`).
3. The optional **`:merge:`** key lists gitignore-style patterns — all matching `*.yaml` files relative to `config/` are deep-merged in sorted order. Explicit YAML paths may also include files outside `config/`. Entries of the form `package:<pkg>/<subpath>` load YAML shipped inside an installed package (loaded first).
4. The optional **`:profiles:`** key contains an inline dict whose keys are profile names. The block matching the active profile is deep-merged last.
5. Both `:merge:` and `:profiles:` pseudo-keys are stripped from the final config.
6. `${oc.env:VAR,default}` expressions are resolved from environment (or `.env` file in project root).

This works correctly whether you run from the project root, a notebook, a subdirectory, or a deployed container.

## File layout

```
config/
├── app_conf.yaml               # Entry point: :merge: patterns, :profiles: block, paths
├── agents.yaml                 # Unified agent profiles (agents: dict + agent_defaults:)
│                               # — or a config/agents/ directory of category files
├── deerflow.yaml               # DeerFlow runtime settings (skills, general, default_profile)
├── providers/
│   ├── llm.yaml                # LLM model declarations
│   └── embeddings.yaml         # Embeddings model declarations
├── rag.yaml                    # RAG, chunkers, embeddings stores, retrievers
├── workflows.yaml              # Workflow definitions
├── mcp_servers.yaml            # MCP server configurations
└── README.md                   # This directory's structure
```

There is no `profiles/` directory or `overrides.yaml` — profile-specific values live in the `:profiles:` block inside `app_conf.yaml`, and local overrides can be added there or via an explicit entry in `:merge:`.

## `app_conf.yaml` — entry point

```yaml
# Profile selects which :profiles: block key is merged.
# Override with GENAITK_PROFILE env var.
profile: ${oc.env:GENAITK_PROFILE,local}

# Gitignore-style patterns relative to this config/ directory.
# All matching *.yaml files (except app_conf.yaml itself) are deep-merged in sorted order.
:merge:
  - "**/*.yaml"    # include everything
  - "!demos/**"    # exclude demos/
  - "!mcp/**"      # exclude mcp/

# Optional: set environment variables at startup (no-op if already set).
:env:
  LOGURU_LEVEL: INFO
  LANGSMITH_TRACING: "false"

paths:
  home: ${oc.env:HOME}
  project: ${oc.env:PWD}
  config: ${paths.project}/config
  data_root: ${paths.project}/data

test:
  unit: tests/unit_tests
  integration: tests/integration_tests

cli:
  commands:
    - genai_tk.cli.commands_core.CoreCommands
    # ... more commands

# Profile-specific overlays — the key matching `profile` is deep-merged last.
:profiles:
  local:
    llm:
      models:
        default: gpt_oss120@openrouter
    llm_cache:
      method: sqlite

  pytest:
    llm:
      models:
        default: parrot_local@fake
    llm_cache:
      method: memory

  prod:
    llm:
      models:
        default: gpt_4o@openai
    monitoring:
      langsmith: true
```

**Key pseudo-keys** (stripped before the final config is exposed):

| Key | Purpose |
|---|---|
| `:merge:` | List of gitignore-style patterns; matching files are deep-merged |
| `:profiles:` | Dict of profile overlays; the key matching `profile` is applied |
| `:env:` | Dict of env vars to set at startup (no-op if already in environment) |

## `:merge:` — file discovery

Patterns are **gitignore-style** (via [pathspec](https://pypi.org/project/pathspec/)), resolved relative to the directory containing `app_conf.yaml`.

```yaml
:merge:
  - "**/*.yaml"      # recursive — all yaml files
  - "!demos/**"      # exclude the demos/ subtree
  - "!mcp/**"        # exclude mcp/ subtree
  - "overrides.yaml" # explicit single file (if you want a local-only override file)
```

Rules:
- `!` prefix **excludes** matching paths (like `.gitignore`)
- Files are processed in **sorted** order
- `app_conf.yaml` itself is always skipped
- `:profiles:` in merged files is ignored (only `app_conf.yaml`'s `:profiles:` block is honoured)
- An explicit relative path is resolved from the directory containing `app_conf.yaml`; an absolute path is also accepted.
- External paths are included only when named explicitly as YAML files; the loader does not recursively scan external directories or expand external globs.
- `package:<importable-package>/<subpath>` entries reference YAML shipped inside an installed package — a single file, or every `*.yaml` under a directory (recursively, sorted). They are loaded **before** the project patterns, in listed order, so project files always override package defaults. Unresolvable entries are skipped with a warning.

`package:` entries let a project reuse the provider/model registries of the installed genai-tk instead of copying them (this is what projects generated from the [ai-tk-graph-copier](https://github.com/tclatos/ai-tk-graph-copier) template do):

```yaml
:merge:
  - package:genai_tk/default_config/providers          # LLM / embeddings registries from genai-tk
  - package:genai_tk/default_config/markdownize.yaml   # single file
  - "**/*.yaml"
  - "!examples/**"
```

For example, a project may explicitly merge profiles and runtime configuration from a sibling checkout:

```yaml
:merge:
  - ../../rfq_analyst/core/config/agents.yaml
  - ../../rfq_analyst/agents/pricing/config/agents.yaml
  - ../../rfq_analyst/agents/pricing/config/runtime.yaml
```

Agent profiles loaded without an explicit `config_path` use the fully merged `agents:` and `agent_defaults:` sections. Passing `config_path` to the profile loader remains authoritative and reads only that file or directory; when no merged project profiles exist, the loader retains its bundled example-profile fallback.

### Configured skill roots

The standard `cli skills list` and `cli skills validate` commands also discover skill roots explicitly listed under top-level `skills.directories`. Entries are additive to bundled and project-local skill roots, and each entry names a directory whose immediate child directories contain `SKILL.md` files. Relative paths resolve from `paths.project`; `${paths.*}` references and `package:<importable-package>/<subpath>` references are supported. Only configured directories are traversed.

The generic `resolve_config_path()` helper also resolves `package:` references to existing package files or directories, so configuration consumers can use them for CWD-independent schema and prompt paths.

```yaml
skills:
  directories:
    - ${paths.project}/../rfq_analyst/agents/pricing/skills
    - package:genai_graph/agent/skills
```

## `:profiles:` — inline profile overlays

Instead of a `profiles/` directory, profile-specific config lives directly in `app_conf.yaml` under `:profiles:`. The key matching the active `profile` value is deep-merged last.

```yaml
profile: ${oc.env:GENAITK_PROFILE,local}

:profiles:
  local:
    llm:
      models:
        default: gpt_oss120@openrouter
    llm_cache:
      method: sqlite

  pytest:
    llm:
      models:
        default: parrot_local@fake
    llm_cache:
      method: memory
    vector_store:
      postgres_url: null

  test_unit:
    # Named contexts for unit test use via use_context()
    test_env:
      llm:
        models:
          default: gpt-3.5-turbo
    prod_env:
      llm:
        models:
          default: gpt-4
```

The `:profiles:` block can also include a nested `:merge:` list to pull in additional files for a specific profile:

```yaml
:profiles:
  prod:
    :merge:
      - "prod_secrets.yaml"   # loaded only when profile=prod
    llm:
      models:
        default: gpt_4o@openai
```

### Switching profiles

```bash
# Load 'local' profile (default)
python myapp.py

# Load 'prod' profile
GENAITK_PROFILE=prod python myapp.py

# Load 'pytest' profile (used by conftest.py automatically)
GENAITK_PROFILE=pytest python myapp.py
```

In Python:
```python
from genai_tk.config_mgmt.config_mngr import switch_profile

switch_profile("prod")  # reloads all config with profile=prod
```

### Two-layer system

| Layer | Mechanism | When to use |
|---|---|---|
| **Profile** | `GENAITK_PROFILE=pytest` → applies `:profiles: pytest:` block | Deployment environment (local, prod, ci, docker, pytest) |
| **Context** | `global_config().use_context("training_local")` | In-session overlay from a named top-level key, no file reload |

`switch_profile()` reloads all config files. `use_context()` merges a named top-level key as an overlay without reloading.

## OmegaConf merge behavior

- **Dicts are deep-merged**: nested keys from later files extend earlier files
- **Lists are replaced**: later file's list replaces earlier file's list entirely
- **Scalars are replaced**: later values win

### Avoiding conflicts

Use **dict-keyed structure** instead of lists to avoid conflicts:

**❌ Wrong** (causes warnings):
```yaml
agents:
  profiles:           # ← List replacement conflict!
    - name: research
```

**✅ Right** (no conflicts):
```yaml
agents:
  research:           # ← Dict key, merged together
    name: research
```

## Agent configuration

Agent profiles live under one unified `agents:` top-level dict, discriminated by
a `harness:` field on each profile (`langchain` or `deerflow`). The **dict key**
is the profile slug used with `--profile`; the `name` field is display name
only. Profiles are stored as **dict-keyed entries**, never lists.

A separate top-level `agent_defaults:` block holds inheritable defaults applied
to `harness: langchain` profiles (DeerFlow profiles are fully self-describing and
do not inherit). Source resolution: a project `config/agents.yaml` (or a
`config/agents/` directory of category files), falling back to the bundled
`config/examples/agents/`.

### LangChain agents

Files: `config/examples/agents/defaults.yaml`, `simple.yaml`, `deep.yaml`, `browser.yaml`, `text2sql.yaml`

```yaml
agent_defaults:                 # optional, langchain-only inheritance
  type: react                   # default agent type
  llm: null                     # null = use default from config
  default_profile: simple       # selected when --profile is omitted

agents:
  simple:                       # ← Profile KEY (used as: -p simple)
    name: "simple"              # Display name only
    type: react
    tools: [...]
  research:                     # ← Another profile key
    name: "Research"            # Display name (different from key)
    harness: langchain          # defaults to langchain when omitted
    type: deep
    skill_directories: [...]
```

**CLI usage:**
```bash
cli agents list                          # List all profiles (both harnesses)
cli agents run simple "Hello"            # Use the 'simple' profile (by KEY)
cli agents run research --chat           # Use the 'research' profile (by KEY)
```

### Deep agents

Deep agents use the `deepagents` library (an optional dependency). There is **no separate deepagent CLI** — all agent interaction goes through `cli agents run <profile>` (set `type: deep` on the profile).

## Workflow configuration

File: `config/workflows.yaml`

Workflows are defined as YAML with step templates and execution profiles that bind values.

See [workflows.md](workflows.md) for complete workflow documentation.

## RAG configuration

File: `config/rag.yaml`

Contains embeddings stores, chunkers, retrievers, and RAG pipeline configuration.

See [rag.md](rag.md) for complete RAG documentation.

## Accessing config in Python

### Typed section access (recommended)

Every top-level YAML key has a corresponding Pydantic model. Use `section()` (Case 1 — single object) or `section_dict()` (Case 2 — dict of objects) to get a fully-validated, typed view:

```python
from genai_tk.config_mgmt.config_mngr import global_config

# Case 1 — single Pydantic model
from genai_tk.utils.prefect_server import PrefectConfig

prefect = global_config().section("prefect", PrefectConfig)
print(prefect.host, prefect.port)  # typed attributes, not .get("host")

# Case 2 — dict of Pydantic models
from genai_tk.core.embeddings_store import EmbeddingsStoreConfig

stores = global_config().section_dict("embeddings_store", EmbeddingsStoreConfig)
store_cfg = stores["default"]  # EmbeddingsStoreConfig instance

# Discriminated union (each entry has a `type` field)
from genai_tk.extra.kv_store_registry import KvStoreConfig

kv_stores = global_config().section_dict("kv_store", KvStoreConfig, inject_name=False)
```

Both methods return an empty model / empty dict when the key is absent — they never raise `ConfigKeyNotFoundError`.

### Key models and their YAML sections

| YAML key | Model class | Location |
|---|---|---|
| `prefect` | `PrefectConfig` | `genai_tk.utils.prefect_server` |
| `cli` | `CliConfig` | `genai_tk.main.cli` |
| `sandbox` | `SandboxConfig` | `genai_tk.agents.sandbox.models` |
| `monitoring` | `MonitoringConfig` | `genai_tk.extra.monitoring.tracing` |
| `auth` | `AuthConfig` | `genai_tk.utils.basic_auth` |
| `kv_store` (dict) | `KvStoreConfig` (union) | `genai_tk.extra.kv_store_registry` |
| `embeddings_store` (dict) | `EmbeddingsStoreConfig` | `genai_tk.core.embeddings_store` |
| `structured` (dict) | `StructuredConfig` | `genai_tk.extra.structured.baml_util` |
| `llm` | `LlmSection` | `genai_tk.core.factories.llm_factory` |
| `embeddings` | `EmbeddingsSection` | `genai_tk.core.factories.embeddings_factory` |
| `paths` | `PathsConfig` | `genai_tk.config_mgmt.config_mngr` |

### Untyped access (for ad-hoc values)

```python
from genai_tk.config_mgmt.config_mngr import global_config, switch_profile, use_active_context

config = global_config()  # singleton, auto-discovered
value = config.get("llm.models.default")  # dot-separated key path

# LLM runtime selection examples
from genai_tk.core.factories.llm_factory import get_llm

# Inline effort on model identifier
llm = get_llm(llm="gpt-oss-120b (high)@openrouter")

# Explicit reasoning payload (preferred for provider-specific options)
llm = get_llm(
    llm="gpt-oss-120b@openrouter",
    reasoning={"effort": "high", "resume": "cursor-token", "max_tokens": 4096},
)

# Provider routing selection (OpenRouter / EdenAI)
llm = get_llm(llm="glm5.3fast(low)@openrouter:speed")  # inline syntax
llm = get_llm(llm="gpt-4o-mini@edenai", routing="cost")  # programmatic parameter

# Switch the active deployment profile (reloads all config files)
switch_profile("prod")  # set GENAITK_PROFILE=prod + reload
switch_profile("pytest")  # use fake models for tests

# Activate a named context overlay (no file reload, lightweight)
config.use_context("training_local")  # merge training_local: sub-dict on top
config.use_context("training_openai")  # switch to openai variant
```

## Debugging configuration

### View loaded config

```bash
cli info config-keys                 # Show top-level keys and their source files
cli info config-keys llm             # Drill down into llm config
cli info config-keys llm.models      # Go deeper
```

### View merged config

```bash
python -c "from genai_tk.config_mgmt.config_mngr import global_config; import yaml; print(yaml.dump(dict(global_config())))" > /tmp/merged_config.yaml
```

## Environment variables (`.env`)

Place a `.env` file in the project root (or any parent directory). It is loaded automatically at startup before any config values are resolved.

```bash
# .env — do not commit
OPENAI_API_KEY=sk-...
GROQ_API_KEY=gsk_...
ANTHROPIC_API_KEY=sk-ant-...
GENAITK_PROFILE=local  # optional: select profile
```

### Proxy bypass (`NO_PROXY`)

Behind a corporate HTTP proxy, declare the hosts that must bypass it in YAML —
`net.proxy_bypass_hosts` (a list of hostnames, on top of built-in defaults:
loopback, models.dev, common LLM gateways, Hugging Face Hub, PyPI, and GitHub). The `NO_PROXY`/`no_proxy` variables
are derived at config-load time by *merging* into the current environment —
never persisted to a project `.env` (which would shadow `~/.env`):

```yaml
# config/app_conf.yaml
net:
  # Optional: completely purge ambient HTTP(S)_PROXY variables if direct egress is active
  disable_proxy: false

  # Optional: project-specific extra host bypasses merged on top of built-in defaults
  proxy_bypass_hosts:
    - internal.registry.corp
    - database-proxy.local
```

`cli info doctor` probes which hosts need a bypass; `--fix` persists the
computed list to `~/.env` (machine-level) and comments out hand-maintained
`no_proxy` exports in `~/.bashrc`.

## Testing profiles

Two built-in profiles serve the test suite (defined inline in `app_conf.yaml`'s `:profiles:` block):

| Profile | Purpose |
|---|---|
| `pytest` | Fake models, memory caches — activated by `conftest.py` via `switch_profile("pytest")` |
| `test_unit` | `test_env:` and `prod_env:` context targets used by config-manager unit tests |

The test suite switches profiles automatically — no manual env var needed.

## Getting a configuration for a new project

New projects get their `config/` tree from the [ai-tk-graph-copier](https://github.com/tclatos/ai-tk-graph-copier) Copier template (see [scaffolding.md](scaffolding.md)):

```bash
uvx --from git+https://github.com/tclatos/ai-tk-graph-copier genai-new new my-app
# or: uvx copier copy --trust gh:tclatos/ai-tk-graph-copier my-app
```

The generated `config/app_conf.yaml` loads provider/model registries through `package:genai_tk/default_config/...` `:merge:` entries and sets the default models of the `local` profile from the `llm_provider` answer. Afterwards copy `.env.example` to `.env`, fill in your API keys and run `uv run cli info doctor` to check them.

## See also

- [agents.md](agents.md) — Agent profiles and configuration
- [rag.md](rag.md) — RAG configuration and retrieval
- [workflows.md](workflows.md) — Workflow engine and orchestration
- [cli.md](cli.md) — CLI commands and `cli info config-keys`

