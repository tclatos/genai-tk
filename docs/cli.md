# CLI Reference

The `cli` entry-point is the primary interface for interacting with GenAI Toolkit from the
terminal.  All commands are implemented with [Typer](https://typer.tiangolo.com/) and organised
into **command groups** that are discovered dynamically from the application configuration.

## Quick Start

`uv run cli` invokes the `cli` script entry point defined in `pyproject.toml` (`[project.scripts]`):

```toml
cli = "genai_tk.main.cli.main"
```

**Optional:** Create a shell alias to avoid typing `uv run` each time:

```bash
alias cli='uv run cli'
```

Then use `cli` directly instead of `uv run cli`:

```bash
# Show all command groups (no arguments)
cli

# Show commands within a group
cli core --help
```

Or with the full `uv run` prefix:

```bash
# Show all command groups (no arguments)
uv run cli

# Show commands within a group
uv run cli core --help
```

---

## Command Groups

### Creating a project (Copier template)

There is no `cli init` command: new projects are generated and updated with the
[ai-tk-graph-copier](https://github.com/tclatos/ai-tk-graph-copier) Copier template.

```bash
uvx --from git+https://github.com/tclatos/ai-tk-graph-copier genai-new new my-app   # presets: agent|workflow|graph|custom
uvx copier copy --trust gh:tclatos/ai-tk-graph-copier my-app                        # plain Copier
genai-new update -d use_docker=true                                                 # 3-way merge of template updates
genai-new doctor                                                                    # tools + cli info doctor + cli skills sync --check
```

Generated projects register their own `CliTopCommand` classes in `config/app_conf.yaml` and declare
their skills in `skills.yaml`, installed with `cli skills sync` (see [`skills`](#skills--skill-management) below).

See [docs/scaffolding.md](scaffolding.md) for presets, questions and the update workflow.

---

### `skills` — Skill Management

```bash
uv run cli skills list                                # discovered skills by tier
uv run cli skills add <bundled-skill>                 # install a bundled skill
uv run cli skills add --git <url> --path <subpath>    # install from git
uv run cli skills add --skillssh <owner/repo>         # install from skills.sh
uv run cli skills create my-skill                     # scaffold a new skill
uv run cli skills validate --all                      # validate frontmatter and structure
uv run cli skills sync                                # install/refresh skills declared in skills.yaml
uv run cli skills sync --check                        # report drift without writing; exit 1 if out of sync (CI)
uv run cli skills sync --force                        # also overwrite locally modified skills
```

`cli skills sync` reads the `sources:` of the project `skills.yaml` (`- package: genai_tk` with `tiers:`,
or `- git: <url>` with `path:` / `ref:`), copies the skills to `skills/<tier>/` (git sources to
`skills/community/`) and records a content hash per skill. Untouched copies are refreshed when the
sources change; locally edited ones are kept unless `--force`. See [docs/SKILLS.md](SKILLS.md).

---

### `core` — AI Model Interactions

Direct access to LLMs and registered chains.

| Sub-command | Description |
|-------------|-------------|
| `core llm`  | Invoke an LLM with a prompt |
| `core run`  | Run a named `ChainRegistry` runnable |

#### `core llm`

```bash
# Basic prompt
uv run cli core llm "Tell me a joke"

# Pipe from stdin
echo "Summarise this text" | uv run cli core llm --input -

# Select model by tag or ID
uv run cli core llm "Explain AI" --llm powerful_model
uv run cli core llm "Explain AI" --llm gpt_4o@openai

# Select provider routing strategy (OpenRouter / EdenAI: speed, cost, latency, exact)
uv run cli core llm "Explain AI" --llm "glm5.3fast(low)@openrouter:speed"
uv run cli core llm "Explain AI" --llm "gpt41mini@edenai:cost"

# Streaming output
uv run cli core llm "Write a poem" --stream

# Adjust temperature
uv run cli core llm "Be creative" --temperature 0.8

# Enable reasoning/thinking mode (o3, claude thinking, etc.)
uv run cli core llm "Solve this maths problem" --reasoning

# Inspect raw LangChain response object
uv run cli core llm "Hello" --raw

# Enable LangChain debug/verbose tracing
uv run cli core llm "Hello" --debug
uv run cli core llm "Hello" --verbose
```

**Key options:**

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--input TEXT` | `-i` | stdin | Input text, or `-` to read from stdin |
| `--llm TEXT` | `-m` | default | LLM tag or ID from config |
| `--temperature` | | 0.0 | Sampling temperature (0–1) |
| `--stream` | `-s` | false | Stream tokens progressively |
| `--reasoning` | | false | Enable thinking mode |
| `--cache` | | memory | Cache strategy (`memory` / `sqlite`) |
| `--raw` | | false | Print raw LLM response object |

#### `core run`

```bash
# Run a registered chain by name
uv run cli core run my_chain "Input for the chain"
```

---

### `info` — System Information

```bash
# Show config, default components, LLM tags, API key status
uv run cli info config

# Inspect a specific LLM profile
uv run cli info llm-profile gpt_4o@openai
```

`info config` prints:
- Active configuration name
- Default LLM / embeddings / vector-store
- All configured LLM tags with their model IDs and providers
- API key availability per provider
- Configured KV stores

#### `info doctor` — Environment Pre-flight

Diagnoses the failure modes that have hit past projects before they occur at runtime:

| Check | What it verifies |
|-------|------------------|
| Features | Optional features (`aio-sandbox`, `deerflow`, `browser`, `nlp`, etc.) present; deep agents are included in core |
| Agent profiles | Every profile's LLM id resolves in llm.yaml, middleware class paths import, skill directories exist |
| Prefect | Managed Prefect server reachable (or auto-start enabled) |
| models.dev cache | Local model catalogue exists, parses, and is populated |
| Proxy | `NO_PROXY` covers loopback; LLM API hosts reachable through the ambient proxy |

```bash
uv run cli info doctor                  # all checks, including network probes
uv run cli info doctor --offline        # static checks only (CI-safe)
uv run cli info doctor --fix            # persist the computed proxy bypass into the project .env
uv run cli info doctor --timeout 5      # per-probe network timeout in seconds
```

`--fix` determines which hosts are blocked by a corporate proxy but reachable directly,
merges them (plus loopback) into `NO_PROXY`/`no_proxy` in the project `.env`, and comments
out hand-maintained `export no_proxy=` lines in `~/.bashrc` so the managed `.env` entry
wins. Restart your shell afterwards so the new values take effect.

The command exits non-zero when any check fails, so it can gate CI jobs or `just` recipes.
The programmatic equivalents live in `genai_tk.utils.net_env` (`ensure_no_proxy_hosts`,
`recommended_bypass_hosts`).

---

### `agents` — Agent Runners

One `run` command works across every harness (LangChain react/deep/custom and
DeerFlow) — it resolves the profile against the unified `agents:` config and
streams the response through the shared harness layer.

```bash
uv run cli agents list                                       # list all profiles (Kind: React/DeepAgent/DeerFlow)
uv run cli agents run research "Research quantum computing"  # any profile, auto-resolves the harness
uv run cli agents run "Research Assistant" "Research AI"     # DeerFlow profile by name
uv run cli agents run research --chat                        # interactive multi-turn REPL
uv run cli agents run "Research Assistant" --mode ultra      # DeerFlow reasoning mode
uv run cli agents run coding --sandbox docker                # DeerFlow sandbox override
uv run cli agents run research "..." --json                 # raw NDJSON event stream
echo "What is RAG?" | uv run cli agents run research        # query via stdin
```

`run` flags: `--llm/-m`, `--chat/-c`, `--mode` (DeerFlow), `--sandbox/-b`
(DeerFlow), `--mcp` (repeatable), `--thread-id/-t`, `--json`, `--trace`,
`--verbose/-v`. Omit the profile to use `agent_defaults.default_profile`.

See [agents.md](agents.md) for full agent configuration reference, including the shared harness layer.

---

### `linkml` — Structured Output with LinkML & Pydantic

The `cli linkml` command group provides structured data extraction, schema management,
code generation, and CI drift detection using LinkML and Pydantic v2.

See [linkml.md](linkml.md) for the complete integration guide and schema authoring.

```bash
# Run extraction on single input text or file
uv run cli linkml run resume -i "John Smith; SW engineer"

# Save single result to JSON
uv run cli linkml run resume -i "John Smith" --out-dir ./output --out-file result.json

# Batch extract from a directory
uv run cli linkml extract ./docs ./output --config resume --pathspec '**/*.md'

# Generate Pydantic v2 models at build time
uv run cli linkml generate schema/resume.yaml --out src/generated/resume.py

# Check CI drift between schema and generated code
uv run cli linkml validate-drift schema/resume.yaml src/generated/resume.py

# View schema documentation and enum glossary
uv run cli linkml show-docs schema/resume.yaml
uv run cli linkml show-glossary schema/enums.yaml
```

Extraction commands delegate to `cli workflow run linkml_run` and `cli workflow run linkml_extract`.

---

### `baml` — Structured Output (BAML)

> **Note**: The BAML CLI commands now delegate to the workflow engine for composability and caching.
> See [workflows.md](workflows.md) for workflow-based composition and [baml.md](baml.md) for full integration details.

```bash
# Run a BAML function on text input
uv run cli baml run ExtractResume -i "John Smith; SW engineer"

# Read from stdin
cat resume.txt | uv run cli baml run ExtractResume

# Save result to a JSON file
uv run cli baml run FakeResume -i "Jane Doe, architect" \
    --out-dir ./output --out-file jane_doe.json

# Batch extract markdown/PDF files
uv run cli baml extract ./docs ./output \
    --function ExtractRainbow

# Batch extraction with file filters and force re-run
uv run cli baml extract ./reports ./output \
    --pathspec '**/*.md' --pathspec '!**/*_draft.md' \
    --force --function ExtractRainbow
```

These commands delegate to `cli workflow run baml_run` and `cli workflow run baml_extract`
respectively.  For programmatic usage or multi-step pipelines, use the workflow commands directly:

```bash
# Workflow-based execution (same as cli baml run, but composable)
uv run cli workflow run baml_run/default --set input_text="..." --set function_name=ExtractResume

# Workflow-based extraction (same as cli baml extract, but composable)
uv run cli workflow run baml_extract/default --base-dir ./docs --to ./output
```

See [baml.md](baml.md) for the full BAML integration guide.

---

### `rag` — Retrieval-Augmented Generation

```bash
# Ingest files into the default vector store
uv run cli rag ingest ./documents

# Semantic search
uv run cli rag query "What are the risk factors?"

# Vector store statistics
uv run cli rag info

# Manage named indexes
uv run cli rag create-index ./data
uv run cli rag add-documents ./more_data
uv run cli rag list-indexes
```

---

### `tools` — Utility Tools

```bash
# Convert PDFs / DOCX / PPTX → Markdown (uses Prefect)
uv run cli tools markdownize ./input_dir ./output_dir --recursive

# Use Mistral OCR for higher-quality PDF extraction
uv run cli tools markdownize ./pdfs ./output --mistral-ocr

# Force re-conversion of already-processed files
uv run cli tools markdownize ./input_dir ./output_dir --force

# Convert PowerPoint files to PDF
uv run cli tools office2pdf ./slides ./pdfs --recursive

# GPT Researcher
uv run cli tools gpt-researcher "Latest AI trends 2025"

# Integration with workflow profiles (see workflows.md for full details)
uv run cli tools markdownize --config marketing_pdfs --dry-run
uv run cli tools markdownize --config marketing_pdfs --set batch_size=20
```

---

### `workflow` — YAML-Driven Task Orchestration

Compose multi-step Prefect workflows using YAML configuration files.  Workflows chain
together steps (document conversion, RAG ingestion, KG creation, etc.) with dependency
tracking, error handling, and composable profiles.

```bash
# List all workflows and profiles
uv run cli workflow list                   # Show everything
uv run cli workflow list workflows         # Show just workflows
uv run cli workflow list profiles          # Show just profiles

# Dry-run: resolve a profile, show the execution plan
uv run cli workflow run marketing_docs --dry-run

# Execute a workflow or profile
uv run cli workflow run marketing_docs

# Use a specific profile for a named workflow
uv run cli workflow run markdownize --profile engineering_docs

# Override values at the command line
uv run cli workflow run marketing_docs --set batch_size=20 --set converter=mistral

# Force re-execution (bypass caches)
uv run cli workflow run marketing_docs --force
```

**Key options:**

| Option | Description |
|--------|-------------|
| `--profile PROFILE` | Explicit profile (for workflows with multiple profiles) |
| `--set KEY=VALUE` | Override a value (repeatable) |
| `--force` | Force re-execution, bypassing caches |
| `--dry-run` | Resolve and show the plan without executing |

**Examples:**

```bash
# See the full execution plan for a 3-step pipeline
uv run cli workflow run full_kg_pipeline --dry-run

# Execute a profile with CLI overrides
uv run cli workflow run rag_ingest_docs --set retriever=hybrid_search --force

# List available workflows and find a good profile to use
uv run cli workflow list
```

See [workflows.md](workflows.md) for the complete guide to defining workflows, creating
profiles, and integrating with existing commands.

---

### `trajectory` — Recorded Agent Trajectories

Inspect agent runs captured by NeMo Relay into the local trajectory store.
See [trajectory.md](trajectory.md) for the full guide.

```bash
uv run cli trajectory list                         # list recorded runs
uv run cli trajectory show <run_id>                # intertwined turn tree (tree/json/messages/dot/tui)
uv run cli trajectory show <run_id> --tui          # interactive TUI trajectory explorer
uv run cli trajectory tui [run_id]                 # interactive TUI trajectory navigator
uv run cli trajectory tail                         # last events of the most recent run
uv run cli trajectory replay <run_id>              # replay events with relative timings
uv run cli trajectory export <run_id> -f messages # export as OpenAI messages
uv run cli trajectory diff <id1> <id2>            # structural diff
uv run cli trajectory skills <run_id>             # skill.load marks
uv run cli trajectory stats                        # aggregate token/tool/skill stats
uv run cli trajectory prune --keep-last 50         # retention
uv run cli trajectory view                         # Harbor ATIF web viewer
```

---

### `sandbox` — Code Execution Sandbox

```bash
uv run cli sandbox start   # start the Docker sandbox container
uv run cli sandbox stop    # stop the container
uv run cli sandbox status  # inspect running status
uv run cli sandbox pull    # pull the latest sandbox image
```

See [sandbox_support.md](sandbox_support.md) for setup and integration details.

---

### `mcpserver` — MCP Server Management

```bash
# List all configured MCP servers
uv run cli mcpserver list

# Start a server (stdio / sse / streamable-http transport)
uv run cli mcpserver start --name math_server
uv run cli mcpserver start --name weather_server --transport sse

# Generate a standalone server script
uv run cli mcpserver generate --name math_server
```

See [mcp-servers.md](mcp-servers.md) for configuration and usage.

---

## Global Flags

These flags apply to every command:

| Flag | Description |
|------|-------------|
| `--logging LEVEL` | Set log level (`DEBUG`, `INFO`, `WARNING`, `ERROR`). Processed before Typer. |
| `--help` | Show help for any command or group. |

---

## Configuration Variables in Arguments

Many options that accept paths support **OmegaConf interpolation**.  Wrap the value in
single quotes to prevent shell expansion:

```bash
uv run cli baml extract '${paths.data_root}/docs' '${paths.data_root}/output' \
    --function ExtractRainbow
```

The following variables are always available:

| Variable | Value |
|----------|-------|
| `${paths.project}` | Current working directory at startup |
| `${paths.config}` | `<project>/config/basic` |
| `${paths.data_root}` | `<project>/data` |
| `${paths.home}` | `$HOME` |

---

## Extending the CLI — Adding New Commands

All command groups inherit from `CliTopCommand` and are auto-loaded from
`cli.commands` in `config/app_conf.yaml`.

### Step 1 — Create the command class

```python
# src/myapp/commands_hello.py
from typing import Annotated

import typer
from genai_tk.cli.base import CliTopCommand


class HelloCommands(CliTopCommand):
    """Greeting commands."""

    description: str = "Friendly greeting commands."

    def get_description(self) -> tuple[str, str]:
        # Returns (CLI group name, help text)
        return "hello", self.description

    def register_sub_commands(self, cli_app: typer.Typer) -> None:
        @cli_app.command()
        def greet(
            name: Annotated[str, typer.Argument(help="Name to greet")],
            shout: Annotated[bool, typer.Option("--shout", help="Use uppercase")] = False,
        ) -> None:
            """Greet someone by name."""
            msg = f"Hello, {name}!"
            print(msg.upper() if shout else msg)

        @cli_app.command()
        def farewell(name: Annotated[str, typer.Argument(help="Name")]) -> None:
            """Say goodbye."""
            print(f"Goodbye, {name}!")
```

### Step 2 — Register in config

```yaml
# config/app_conf.yaml  (or overrides.yaml in your project)
cli:
  commands:
    # … existing entries …
    - src.myapp.commands_hello.HelloCommands
```

### Step 3 — Use it

```bash
uv run cli hello greet Alice
uv run cli hello greet Alice --shout
uv run cli hello farewell Bob
uv run cli hello --help
```

### `CliTopCommand` contract

| Method | Required | Description |
|--------|----------|-------------|
| `get_description()` | Yes | Returns `(group_name, help_text)`. `group_name` becomes the top-level CLI word. |
| `register_sub_commands(app)` | Yes | Define all `@app.command()` functions inside this method. |
| `register(app)` | No (inherited) | Called automatically — creates the sub-Typer and attaches it. Do not override. |

> **Note:** The class is a Pydantic `BaseModel` — you can add configurable fields with defaults
> and they will be available to all sub-commands via `self`.

### Legacy pattern (function-based)

Older modules use a plain function instead of a class:

```python
def register_commands(cli_app: typer.Typer) -> None:
    @cli_app.command()
    def echo(text: str) -> None:
        print(text)
```

```yaml
cli:
  commands:
    - genai_tk.main.cli.register_commands   # function reference (not a class)
```

This pattern is still supported but **not recommended** for new commands — use
`CliTopCommand` instead as it is more structured and testable.

---

## How Command Discovery Works

At startup (`uv run cli`), `load_and_register_commands()` in `genai_tk/main/cli.py`:

1. Reads `cli.commands` from the merged YAML config.
2. For each entry (`module.ClassName`), dynamically imports the symbol.
3. If the symbol is a `CliTopCommand` subclass → instantiates it, calls `.register(cli_app)`.
4. If the symbol is a callable → calls it directly as `fn(cli_app)` (legacy path).
5. If no arguments are provided to `cli`, displays a Rich command tree and exits.

The command tree can always be viewed by running `cli` with no arguments.
