# Project Scaffolding (Copier template)

New genai-tk projects are created — **and kept up to date** — with the
[ai-tk-graph-copier](https://github.com/tclatos/ai-tk-graph-copier) [Copier](https://copier.readthedocs.io)
template. It generates the `config/` tree, a Python package with agent / workflow infrastructure, a
`skills.yaml` manifest, `AGENTS.md`, IDE instruction files and a `justfile`. Optionally it adds
[genai-graph](https://github.com/tclatos/genai-graph), a Dockerfile and a CI workflow.

> The former built-in `cli init` command has been removed — see
> [Migrating from `cli init`](#migrating-from-cli-init).

---

## Quick start

```bash
# With the genai-new wrapper (presets, environment pre-flight checks, smart defaults)
uvx --from git+https://github.com/tclatos/ai-tk-graph-copier genai-new new my-app

# Or with plain Copier
uvx copier copy --trust gh:tclatos/ai-tk-graph-copier my-app

cd my-app
cp .env.example .env               # fill in the API key of your provider
uv run cli info doctor             # verify install, config and API keys
just agent default "Hello!"        # chat with the default agent profile
```

`--trust` is required because the template runs setup tasks after generation: `uv sync`,
`uv run cli skills sync`, a models.dev cache refresh and `uv run cli info doctor`
(disable with `--skip-setup` or `-d run_setup=false`).

Non-interactive example:

```bash
genai-new new my-app --preset graph --defaults \
  -d llm_provider=openai -d 'extras=[streamlit, docling, linkml]' -d use_docker=true
```

---

## Presets

`genai-new presets` lists them; pass one with `--preset` (or pick interactively):

| Preset | Pre-selected answers |
|---|---|
| `agent` | agent profiles, example tool, getting-started skill (`project_type=agent`) |
| `workflow` | Prefect flow + `WorkflowConfig` with YAML profiles (`project_type=workflow`) |
| `graph` | agents + workflows + genai-graph (docgraph, bench, adapter) (`project_type=both`, `with_graph=true`) |
| `custom` | nothing — answer every question |

---

## Questions

Answer them interactively, or pass `-d key=value` (values are parsed as YAML) to `genai-new` or `copier`:

| Question | Effect |
|---|---|
| `project_name`, `package_name`, `description`, author | Identity (author defaults from `git config`) |
| `project_type` | `agent` / `workflow` / `both` |
| `with_graph` | Adds genai-graph, its CLI commands, `config/docgraph.yaml`, `config/bench.yaml`, benchmark adapter |
| `dep_source` | `git` (pinned `genai_tk_ref` / `genai_graph_ref`) or `local` editable sibling checkouts (`siblings_dir`); the wrapper picks `local` automatically when it finds a `genai-tk` checkout nearby |
| `extras` | genai-tk extras (`streamlit`, `docling`, `deerflow`, `aio-sandbox`, `nlp`, `linkml`, …) — forwarded to genai-graph when relevant |
| `llm_provider` | Default / fast / embeddings models in the `local` profile and the API key in `.env.example` |
| `skill_tiers` | Which bundled skill tiers `cli skills sync` installs |
| `ide` | Instruction files for Copilot, Claude Code, Cursor (`AGENTS.md` is always generated) |
| `use_docker`, `use_ci` | Dockerfile + `just docker-*` recipes, GitHub Actions workflow |
| `run_setup` | Run the post-generation setup tasks |

Common mappings:

| Need | Answer |
|---|---|
| genai-graph / benchmark framework | `-d with_graph=true` (or `--preset graph`) |
| DeerFlow and the AIO sandbox | `-d 'extras=[streamlit, deerflow, aio-sandbox]'` |
| Docker image | `-d use_docker=true` |
| Agent and workflow app | `-d project_type=both` |
| Work on genai-tk / genai-graph checkouts side by side | `-d dep_source=local` |

---

## Generated structure

The exact file set depends on the answers:

```
config/
  app_conf.yaml                   ← profile, paths, :merge: (incl. package:genai_tk/...), CLI command registry
  agents.yaml                     ← agent profiles            (project_type agent | both)
  workflows.yaml                  ← workflow profiles         (project_type workflow | both)
  webapp.yaml                     ← Streamlit pages           (extras: streamlit)
  docgraph.yaml, bench.yaml       ← genai-graph configs       (with_graph)

<package>/
  commands.py                     ← project CLI commands (registered in app_conf.yaml)
  tools/example_tool.py           ← example LangChain tool    (agent | both)
  flows/example_flow.py           ← example Prefect flow      (workflow | both)
  ui/streamlit/pages/demos/       ← demo Streamlit page       (extras: streamlit)
  adapter.py                      ← starter benchmark adapter (with_graph)

skills.yaml                       ← skill sources + lock (see below)
skills/custom/                    ← project skills (getting-started example)
skills/community/                 ← skills installed from git / skills.sh
tests/                            ← smoke tests using the fake LLM (no API key needed)

AGENTS.md, README.md, justfile, pyproject.toml, .env.example, .copier-answers.yml
.github/copilot-instructions.md, CLAUDE.md, .cursor/rules/   (ide)
Dockerfile, .dockerignore                                    (use_docker)
.github/workflows/ci.yml                                     (use_ci)
```

Useful `just` recipes: `install` (uv sync + skills sync), `doctor`, `test`, `check` (lint + test +
`cli skills sync --check`), `skills-sync`, `update-template`, `agent`, `workflow`, `webapp`, `docker-build`.

---

## Keeping a project up to date

Answers are stored in `.copier-answers.yml`. Template improvements are applied with a 3-way merge
(old template render → your project → new template render) that preserves your edits; edited or
deleted example files stay as you left them, and enabling a feature later adds its files.
Copier needs a clean git tree.

```bash
genai-new update                                    # = copier update --trust --defaults
genai-new update -d 'extras=[streamlit, docling]'   # change an answer
genai-new update -d use_docker=true                 # add Docker support later
genai-new update --ask llm_provider                 # re-ask one question

# plain Copier equivalents
uvx copier update --trust
uvx copier update --trust -d with_graph=true
```

Resolve any `*.rej` files or conflict markers, then run `uv sync && uv run cli skills sync && uv run cli info doctor`.

### Doctor

```bash
genai-new doctor          # tools, local checkouts, `cli info doctor`, `cli skills sync --check`
uv run cli info doctor    # packages, config and API keys of the providers used by the default models
```

---

## Skills manifest and `cli skills sync`

Projects declare skill **sources** in `skills.yaml` instead of copying skills at generation time:

```yaml
sources:
  - package: genai_tk                 # <package>/skills/<tier>/<name>/ → skills/<tier>/<name>/
    tiers: [runtime, development, governance]
  - package: genai_graph              # with_graph
    tiers: [runtime, development, governance]
  - git: https://github.com/org/repo  # one skill → skills/community/<name>/
    path: skills/my-skill
    ref: v1.0
```

```bash
uv run cli skills sync            # install / refresh skills from the declared sources
uv run cli skills sync --check    # report drift without writing; exit 1 when out of sync (CI)
uv run cli skills sync --force    # also overwrite locally modified skills
```

`cli skills sync` records a content hash per skill under `skills:` in `skills.yaml` (lock), refreshes
untouched copies when the packages change and keeps locally edited ones (reported as `modified`)
unless `--force` is passed. Package sources also accept `include:` / `exclude:` lists. Project-specific
skills go to `skills/custom/`. See [docs/SKILLS.md](SKILLS.md) for the complete skills guide.

---

## Configuration: `package:` merge entries

The generated `config/app_conf.yaml` does not copy genai-tk's provider/model registries; it loads
them from the installed package, so model definitions follow the genai-tk version you depend on:

```yaml
:merge:
  - package:genai_tk/default_config/providers
  - package:genai_tk/default_config/markdownize.yaml
  - "**/*.yaml"
  - "!examples/**"
```

`package:<pkg>/<subpath>` entries (a file, or a directory of `*.yaml`) are loaded before the project
patterns, so project files override them. See [docs/configuration.md](configuration.md).

---

## Migrating from `cli init`

Projects created with the former `cli init` have no `.copier-answers.yml`, so `copier update` cannot
work on them yet. Two options:

1. **Generate and compare** — render the template with matching answers into a scratch directory
   outside the project, compare it with your project and port what you want (notably
   `.copier-answers.yml`, `skills.yaml`, the `:merge:` block of `config/app_conf.yaml` and the `justfile`):

   ```bash
   uvx copier copy --trust -d run_setup=false gh:tclatos/ai-tk-graph-copier ../my-app-template
   diff -ru ../my-app-template . | less
   cp ../my-app-template/.copier-answers.yml ../my-app-template/skills.yaml .
   ```

2. **Recopy** — once `.copier-answers.yml` exists, `uvx copier recopy --trust` re-applies the template
   over the project (review the result with `git diff`); later updates use `copier update`.

Then replace copied skill folders by running `uv run cli skills sync` (use `--force` to overwrite
stale copies) and remove provider registries copied under `config/` if you switched to
`package:genai_tk/default_config/providers`.
