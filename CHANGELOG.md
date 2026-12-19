# Changelog

All notable changes to genai-tk will be documented in this file.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) — [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

- **OpenRouter decision model: question-id aliasing.** In December 2026 the OpenRouter
  Decisions API started rejecting question keys that contain a colon with an opaque
  `422 Invalid request`. DocGraph navigation keys its questions `file_<id>::<n>`, so every
  `navigate_folder` call failed and agents silently fell back to TOC browsing.
  [genai_tk/core/decision_models/openrouter.py](genai_tk/core/decision_models/openrouter.py)
  now sends `q0..qN` aliases whenever an id is outside `[A-Za-z0-9_.-]` and maps the
  answers back, so callers keep their own ids.

- **Tool-call guard against loops and infrastructure failures:** the La Poste extraction
  rerun showed that containing `E2BIG` was not enough — a looping model kept emitting
  megabyte-long arguments and identical calls until its budget was gone, and agents hitting
  a Ladybug lock (`Could not set lock on file`) retried the same tool until the recursion
  limit. The new `ToolCallGuardMiddleware`, auto-inserted by the LangChain agent factory
  right after `ToolOSErrorMiddleware`, rejects calls whose arguments exceed
  `max_args_chars` (20 000) without running the tool, rejects identical calls beyond
  `max_identical_calls` (3) per run, ends the run gracefully after `stop_after` (6) such
  calls (tools stripped, final answer forced), and raises `InfrastructureToolError` to
  abort the run immediately on DB locks, missing DB files and permission errors. Ordinary
  OS errors stay recoverable. Declare it in a profile to tune it or `enabled: false` to
  disable it.
- **Quieter decision-model tracing:** the harmless "Decision-model tracing scope close
  failed" message (NeMo Relay cannot pop scopes across threads / interleaved coroutines)
  is now logged once at DEBUG and then at TRACE instead of flooding DEBUG logs.

- **Tool OS errors no longer abort an agent run:** a model stuck in a repetition loop
  produced a multi-megabyte grep pattern, `rg` failed with `OSError: [Errno 7] Argument
  list too long`, and LangGraph re-raised it, killing the whole extraction stream. The new
  `ToolOSErrorMiddleware` (auto-inserted right after `EmptyResponseRetryMiddleware` by the
  LangChain agent factory) turns any `OSError` raised by a tool into an error
  `ToolMessage`, so the model sees the failure and can recover or stop.
- **Ladybug read-only opens survive checkpoint recovery:** `get_shared_database(..., read_only=True)`
  used to fail outright with "checkpoint recovery is pending" when another process was
  checkpointing or a previous writer died mid-checkpoint, so every read tool of a
  long-running agent failed and the agent looped until its recursion limit. It now
  retries with backoff and, as a last resort when this process holds no read-write
  handle, replays the WAL with a short-lived read-write open before reopening read-only.
- Restore clean toolkit-wide ty checks by accepting read-only schema path sequences,
  handling LinkML enum input forms and nullable transformation collections, and
  checking loaded transformation models before expanding copy directives.
- Preserve frozen LinkML metadata while generating a targeted ty annotation for
  its mutable Pydantic base field. Drift validation tolerates that annotation
  without masking schema changes.

### Added

- **Executable Datalog business rules**: the optional `datalog` extra lets developers and
  agents turn relational data into reusable, named Synalog rules. Workspaces point at a
  SQLAlchemy URL (SQLite, PostgreSQL or MySQL/MariaDB); the URL's dialect selects the
  generated SQL and per-dialect read-only and timeout guards. Configured workspaces
  run read-only previews and keep named draft versions without overwriting prior work.
  The [Chinook notebook](notebooks/chinook_datalog.ipynb) configures the workspace inline
  and teaches the language with labeled results, two generated SQL examples, and three
  reports readers can compare with a linked SQL notebook. It uses rules to check the grain
  and reports native `@Assert` contracts alongside counterexamples. A development skill,
  [synalog-datalog](skills/development/synalog-datalog/SKILL.md), gives coding agents the
  Datalog↔SQL mental model, syntax pitfalls and workspace invariants.
  See the [Datalog guide](docs/datalog.md).
- **AUIP client launcher**: `cli auip client` starts a local auip-client checkout for quick
  testing, with options for its path, port and default gateway URL.
- **AUIP browser entry**: the server root now explains that the chat client runs separately
  and links to the client and API documentation instead of returning 404.
- **AUIP task discovery**: configured tasks map a common activity to available LangChain and
  DeerFlow profiles, so web clients can switch harnesses without embedding profile names.
  Task metadata describes, but does not enable or validate, profile resources.
- **Opt-in AUIP thread history**: local, process-lifetime conversation history and resume
  for LangChain React, DeepAgent and DeerFlow profiles. DeerFlow continuity is tested offline
  with a fake model. The unauthenticated store is intended only for trusted local use.
- **LangChain interrupts**: single question interrupts can be answered and resumed explicitly on
  their checkpointed thread. Unsupported approval and simultaneous interrupts produce errors.
- **DeerFlow clarifications**: answer a completed clarification turn through the same thread
  interface; DeerFlow continues with a new message rather than a LangGraph resume.
- **Opt-in AUIP thread files**: eligible state-backed DeepAgents can receive bounded uploads and
  expose output artifacts through trusted-local thread sessions; other backends remain unsupported.
- **AG-UI planning and delegation**: successful todo updates and delegated task lifecycle events
  now appear in the client without treating a completed task call as proof of success; DeepAgent
  and DeerFlow delegation are covered by offline tests.
- **Copier-based project template replaces `cli init`**: new projects are created and kept up to date with the separate [ai-tk-graph-copier](https://github.com/tclatos/ai-tk-graph-copier) template (`uvx --from git+https://github.com/tclatos/ai-tk-graph-copier genai-new new my-app`, or `copier copy --trust gh:tclatos/ai-tk-graph-copier my-app`). Unlike the old one-shot scaffolder, `copier update` 3-way-merges template improvements and changed answers (project type, genai-graph, extras, Docker, CI, IDE files) into existing projects. See [docs/scaffolding.md](docs/scaffolding.md). genai-tk gained the pieces generated projects rely on:
  - **`cli skills sync [--check] [--force]`**: installs skills declared in a project `skills.yaml` manifest (`package:` sources such as `genai_tk` / `genai_graph` with tier filters, or `git:` sources). Copies are content-hashed, so untouched skills are refreshed when the library changes while locally edited ones are kept; `--check` reports drift for CI. When two package sources ship the same skill, the later source wins.
  - **`package:` entries in `:merge:`**: `package:genai_tk/default_config/providers` loads YAML shipped inside an installed package before the project's own files, so projects no longer copy provider/model registries and follow the library version instead.
  - **`cli info doctor` checks API keys** of the providers used by the configured default models.

- **LinkML-Map Declarative Transformation Adapter & CLI (`linkml-map` extra)**:
  - Added optional `linkml-map` dependency extra and feature gate in [pyproject.toml](pyproject.toml) and [genai_tk/config_mgmt/features.py](genai_tk/config_mgmt/features.py).
  - Added [genai_tk/extra/structured/linkml_map_adapter.py](genai_tk/extra/structured/linkml_map_adapter.py) (`build_object_transformer()`, `validate_map_spec_file()`) centralizing `ObjectTransformer` loading, relative `source_schema` / `target_schema` resolution, runtime `copy_directives` (`copy_all`, `include`, `exclude`) slot expansion, and `ctx` expression function registration.
  - Added `cli linkml map-check` (structural + semantic validation via `validate_map_spec_file`) and `cli linkml map-data` (JSON/YAML single-object and list transformation) in [genai_tk/extra/structured/commands_linkml.py](genai_tk/extra/structured/commands_linkml.py).
- **LinkML Cross-Schema CURIE Alignment Lint (`cli linkml check-alignment`)**:
  - Added [genai_tk/extra/structured/linkml_alignment.py](genai_tk/extra/structured/linkml_alignment.py) with `validate_alignment()`, resolving every ontology CURIE in application schemas (`class_uri`, `slot_uri`, `*_mappings`, permissible-value `meaning`, and `ontology_counterpart` annotations) against a reference ontology `SchemaView`. Detects unknown targets (with fuzzy suggestions), prefixes declared in the reference but missing from the application schema, citations under a sibling namespace (`KG_ALIGN_PREFIX_MISMATCH` warning), `class_uri`↔`slot` / `slot_uri`↔`class` kind mismatches (`KG_ALIGN_KIND_MISMATCH` warning), deprecated reference targets, and malformed CURIEs; well-known vocabulary prefixes and local extension namespaces are skipped.
  - Added the `cli linkml check-alignment` command and an optional `--reference/-r` flag (honouring `--strict`) on `cli linkml check` and `cli linkml validate` in [genai_tk/extra/structured/commands_linkml.py](genai_tk/extra/structured/commands_linkml.py).
- **Excel Binary Workbook (`.xlsb`) & Macro Workbook (`.xlsm`) Markdownize Support**:
  - Added `pyxlsb>=1.0.10` dependency to [pyproject.toml](pyproject.toml) to support fast reading and conversion of complex financial and presales workbooks (such as `GPA Solution *.xlsb`).
  - Updated [config/markdownize.yaml](config/markdownize.yaml) route rules across `fast`, `medium`, and `best` profiles to map `**/*.{xlsx,xls,ods,xlsb,xlsm}` directly to `messy_xls` and `via_pdf` converters.

- **Generic Textual TUI Document Viewer & Universal Quit Bindings**:
  - Added [genai_tk/ui/textual/constants.py](genai_tk/ui/textual/constants.py) introducing `STANDARD_QUIT_BINDINGS` (`ctrl+q` with `priority=True` to quit reliably regardless of focused widgets, plus `q` as fallback).
  - Added [genai_tk/ui/textual/screens/document_modal.py](genai_tk/ui/textual/screens/document_modal.py) implementing `DocumentViewerModal`, a reusable `ModalScreen` displaying Markdown or raw document/section contents with scrollable formatting, close button, and keyboard shortcuts (`Esc`, `Enter`, `q`, `^Q`).
  - Added [genai_tk/ui/textual/screens/document_resolver.py](genai_tk/ui/textual/screens/document_resolver.py) exposing `resolve_document_or_section` and `open_document_modal` to parse `doc://`, `section://`, `file://` URIs and resolve content from Kùzu/Ladybug graphs (`reconstruct_document`, `get_section_content`, `reconstruct_section`) or local files.
  - Updated `TrajectoryTuiApp` in [genai_tk/ui/textual/apps/trajectory_tui.py](genai_tk/ui/textual/apps/trajectory_tui.py) with standard quit bindings.

### Removed

- **Stale graph skills**: removed duplicate genai-graph skills from genai-tk; the authoritative copies are maintained by genai-graph.
- **`cli init` and the built-in scaffolder** (`genai_tk/main/scaffolder.py`, `genai_tk/main/commands_init.py`, `genai_tk/templates/project/`): superseded by the Copier template above. `just new <path>` now calls the template's `genai-new` wrapper.

### Changed

- **DeerFlow 2.2**: pinned the optional embedded harness to the stable 2.2.0 release and
  extended its upstream API contract tests. Missing configured skill directories now produce
  a warning instead of preventing DeerFlow configuration.
- **Package-backed agent skills**: the LangChain defaults and CodeAct example read toolkit runtime skills directly from the installed package. LangChain deep agents can combine package and project skill directories without keeping runtime copies; project skills retain precedence.
- **Workflow documentation** now describes Python Prefect flows and typed configuration profiles rather than the removed YAML workflow engine.
- **Anthropic prompt caching**: LLMs using direct Anthropic or Anthropic models on OpenRouter now request
  five-minute automatic provider-side prompt caching, including agent and fallback calls. Use
  `get_llm(..., prompt_cache=False)` to opt out. Direct Anthropic calls no longer send the unsupported default
  `seed` parameter. See [docs/core.md](docs/core.md#anthropic-provider-prompt-caching) for costs and limitations.
- **Colocated configuration, agent, and skill assets**: `:merge:` now accepts explicitly named YAML files outside `config/` while preserving normal profile overlays and provenance. The default unified agent loader consumes merged `agents:` / `agent_defaults:` sections, and CLI skill discovery/validation includes explicit `skills.directories` roots. `LinkMLProcessor(use_configured_llm_cache=True)` opts into the configured raw LLM response cache without changing global factory defaults; its separate parsed-object cache remains unchanged and is not safe for mutable inputs unless its key includes their content and execution context.
- **CWD-independent package resources**: Extended `resolve_config_path()` to resolve `package:<importable-package>/<resource-path>` using the package resource resolver already used for skill roots. `LinkMLContract`, `resolve_linkml_contract()`, and configured prompts now accept package-local schema and prompt files without relying on the current working directory.
- **Web Fetchers Relocated to `extra.markdownize`**: Moved `genai_tk/web/fetchers.py` to [genai_tk/extra/markdownize/web_fetcher.py](genai_tk/extra/markdownize/web_fetcher.py), collocating web-page-to-markdown extraction engines (`BsFetcher`, `TavilyFetcher`, `get_web_page_fetcher`) directly with the markdownize document conversion toolkit. Removed the empty `genai_tk/web/` directory and updated `web_page_flow` and unit tests.
- **Unified UI Architecture & Directory Structure**: Reorganized UI infrastructure into a standardized `<pkg>/ui/` hierarchy. Created [genai_tk/ui/config/](genai_tk/ui/config/) with typed Pydantic v2 configuration models (`GraphDisplayConfig`, `ChatDisplayConfig`, `TuiDisplayConfig`, `WebappConfig`) subclassing `ConfigModel` to enable declarative YAML resolution (`ui.display.*`) with zero-boilerplate defaults and hard-coded programmatic instantiation. Moved all Streamlit applications, pages, components, and runtime helpers from `genai_tk/webapp/` and `genai_tk/utils/streamlit/` to [genai_tk/ui/streamlit/](genai_tk/ui/streamlit/) (`apps/`, `pages/`, `components/`, `utils/`). Reorganized Terminal User Interfaces (Textual) into [genai_tk/ui/textual/](genai_tk/ui/textual/) (`apps/`, `screens/`, `components/`), relocating `trajectory_tui.py`. Updated project scaffolding (`cli init`), templates, documentation, and skills to reference the new structure.

- **Decision-model limits split into four independent axes**: [config/providers/decision_models.yaml](config/providers/decision_models.yaml) conflated "questions per request" with the per-question caps, so it rejected requests the provider accepts (Jev publishes no question-count limit) and accepted ones it rejects (a `Choice` beyond 255 options, a `Score` beyond 10 levels). The registry now records `context_length`, `max_questions`, `max_options` (per `Choice`) and `max_levels` (per `Score`) separately, plus `recommended_batch_size` as an explicit application batching policy rather than a claimed model limit; a number is a documented hard limit and `null` means no documented limit. Values are sourced from provider documentation: TypeSafe Jev documents no cap on questions per request (context-bounded at 64k tokens, with an opt-in 262k `TypeSafe-Danger-Zone-Long-Context` header) while capping options at 255 and levels at 10, whereas Cloudflare Clef enforces 1–64 questions per call as a hard API constraint. `BaseDecisionModel.validate_question_count` became `validate_request()` in [genai_tk/core/decision_models/base.py](genai_tk/core/decision_models/base.py) and now enforces all three limits; `batch_invoke`/`abatch_invoke` slice on `batch_size or recommended_batch_size or max_questions`.
- **Onboarding and installation guide restructured in README**: Promoted the Installation section in [README.md](README.md) to the upper portion of the page directly beneath Core Domains & Pillars. Added a dedicated first-exploration section covering essential diagnostic and discovery CLI commands (`cli info doctor`, `cli info config`, `cli info models`, `cli info config-keys`, `cli info commands`), and added an onboarding guide inviting developers to explore and customize declarative YAML configuration files in `config/` ([config/app_conf.yaml](config/app_conf.yaml), [config/providers/](config/providers/), [config/agents/](config/agents/), [config/workflows.yaml](config/workflows.yaml)) using OmegaConf interpolations.
- **Native EdenAI support in models.dev and simplified catalog handling**: Since Eden.ai is now officially supported in [models.dev](https://models.dev/providers/edenai/), removed the custom EdenAI `/v3/models` scraping, authenticated downloads, and dedicated cache files (`edenai_models.json`, `edenai_eur_models.json`) in [genai_tk/core/models_db.py](genai_tk/core/models_db.py). `cli info llm-profile --reload` in [genai_tk/cli/commands_info.py](genai_tk/cli/commands_info.py) now performs a single unified download of `models.dev`, and [genai_tk/core/factories/llm_factory.py](genai_tk/core/factories/llm_factory.py) resolves `@edenai` and `@edenai-eur` directly from `models.dev` without special-case branches or API key requirements.
- **Deep-agent artifacts no longer pollute the project root**: filesystem backends are now wrapped in a `CompositeBackend` whose artifacts root is `data/generated/`, so DeepAgents' offloaded `large_tool_results/` land in a gitignored folder instead of the project root.
- **Sub-agent labelling in trajectories**: `cli trajectory show` and `cli trajectory tui` now tag LLM and tool activity performed by a deep-agent sub-agent with its name. The trajectory model records the owning agent per call (`LlmCall.agent`, `ToolCall.agent`), resolved from the ATOF scope hierarchy.

### Fixed

- **Chinook SQL tool registration**: Corrected the bundled `chinook` agent profile so `top_k` is nested in the SQL
  factory's `config` argument, imported `SQLDatabase` at runtime in the factory, and restored the Chinook database
  fixture referenced by the profile. The profile now instantiates its database-query tool instead of leaving the agent
  with zero tools.
- **Text-to-SQL trace warnings**: The bundled SQL toolkit now wraps its query checker as a plain LangChain function
  tool so LangSmith can serialize traces without Pydantic warnings, and the `text2sql` profile points at the existing
  runtime SQL skills. Configuration-directory scans now silently skip files that do not contain the requested
  top-level section, avoiding repetitive debug noise under `--verbose`.
- **Streamlit UI Component Export Consistency**: Exported `llm_selector_widget` alongside backward-compatible alias `render_llm_selector` in [genai_tk/ui/streamlit/components/__init__.py](genai_tk/ui/streamlit/components/__init__.py) and [genai_tk/ui/streamlit/components/llm_selector.py](genai_tk/ui/streamlit/components/llm_selector.py). Added `extract_mermaid_blocks()` in [genai_tk/ui/streamlit/components/message_renderer.py](genai_tk/ui/streamlit/components/message_renderer.py) to resolve missing import references.
- **Corporate Proxy Bypass Expansion & `net.disable_proxy` Support**: In [genai_tk/config_mgmt/config_mngr/proxy_bypass.py](genai_tk/config_mgmt/config_mngr/proxy_bypass.py) and [genai_tk/utils/net_env.py](genai_tk/utils/net_env.py), expanded `DEFAULT_BYPASS_HOSTS` to include Hugging Face Hub (`huggingface.co`, `.hf.co`, `cas-bridge.xethub.hf.co`, `cdn-lfs.huggingface.co`), package indexes (`pypi.org`, `files.pythonhosted.org`), and GitHub assets (`github.com`, `.github.com`). This ensures tools such as Docling model artifact downloads via `huggingface_hub` and HTTP clients bypass non-functioning corporate proxies. Added `net.disable_proxy` boolean configuration support in [genai_tk/config_mgmt/config_mngr/proxy_bypass.py](genai_tk/config_mgmt/config_mngr/proxy_bypass.py) to completely purge ambient proxy environment variables (`HTTP_PROXY`, `HTTPS_PROXY`, `http_proxy`, `https_proxy`, `WSL_PAC_URL`) from `os.environ` when direct network egress is available.
- **Direct Git Requirement for `prefect-yaml` in Core Dependencies**: Declared `prefect-yaml @ git+https://github.com/tclatos/prefect-yaml@main` directly in [pyproject.toml](pyproject.toml) `dependencies` so consuming projects installing `genai-tk` via Git resolve the modern Prefect 3 repository directly instead of attempting to resolve the obsolete `prefect-yaml` package from PyPI.
- **`cli` no longer fails on networks that cannot reach GitHub**: The `nlp` extra pinned the `en_core_web_md` spaCy model to a GitHub release URL, so every `uv run`/`uv sync` had to fetch it and aborted with a tunnel error when GitHub was unreachable. The model is no longer pinned in [pyproject.toml](pyproject.toml); the existing `SpaCyModelManager` downloads it on first use, and [docs/nlp.md](docs/nlp.md) documents the manual `python -m spacy download` alternative.
- **Git repository ingestion no longer drops its clones**: The output-directory exclusion added for markdownize sources (which skips `.cache` content) also swallowed git clones, because [genai_tk/workflow/prefect/flows/git_repo_flow.py](genai_tk/workflow/prefect/flows/git_repo_flow.py) stored them in `<md_output_dir>/.cache`. The `git_repo` flow now keeps its clone cache in a sibling `.cache` directory next to the output, so repositories are ingested again and the `test_git_repo_flow_e2e` CI failure is resolved.
- **Per-document tolerance in markdownize batches**: In [genai_tk/workflow/markdownize/flow.py](genai_tk/workflow/markdownize/flow.py), batch fan-in now collects results per future through `_collect_results`. A failing document is logged and skipped instead of aborting the whole markdownize bucket and discarding its successful outputs.
- **Document Ingestion Output Filtering & Self-Copy Prevention**: In [genai_tk/workflow/markdownize/flow.py](genai_tk/workflow/markdownize/flow.py) and [genai_tk/workflow/routing/dispatcher.py](genai_tk/workflow/routing/dispatcher.py), excluded files residing inside the target Markdown output directory (`md_output_dir`) when resolving input sources, preventing recursive self-processing, `.cache` ingestion, and `SameFileError` when copying Markdown files onto themselves in `_copy_file_task`.- **Fast-Failing Converter Dependency Validation**: Added `check_dependencies()` to `DocumentConverter` and implemented fail-fast dependency verification in `ConverterFactory.validate_converter()` and `markdownize_flow`, raising clean `ImportError` without chaining internal `ModuleNotFoundError` frames or launching dozens of doomed worker tasks with long tracebacks.
- **Environment Variable Fallback**: Added automatic `~/.env` fallback loading in `OmegaConfig.create` and `cli.main` so user-level API credentials (e.g. OpenRouter) are automatically loaded even when invoking CLI commands directly outside of `just`.

### Added

#### Observability, Telemetry & Agent Frontends
- **Official AG-UI Standard Support & FastAPI Gateway**: Extended AUIP in [genai_tk/protocols/auip/](genai_tk/protocols/auip/) with full bidirectional support for the industry-standard [AG-UI protocol](https://github.com/ag-ui-protocol/ag-ui) (`ag-ui-protocol` v1.0.0). Implemented `harness_events_to_ag_ui()` in [genai_tk/protocols/auip/ag_ui_bridge.py](genai_tk/protocols/auip/ag_ui_bridge.py) to translate canonical agent harness streaming events into standard AG-UI events (`RUN_STARTED`, `TEXT_MESSAGE_CONTENT`, `TOOL_CALL_START`, `TOOL_CALL_RESULT`, `REASONING_*`, `RUN_FINISHED`), with full Server-Sent Events encoding.
- **AUIP Server & CLI Commands**: Implemented a standalone FastAPI server in [genai_tk/protocols/auip/server.py](genai_tk/protocols/auip/server.py) and registered `AuipCommands` in [genai_tk/protocols/auip/cli_commands.py](genai_tk/protocols/auip/cli_commands.py) (`cli auip serve`, `cli auip info`), exposing `POST /agent` (AG-UI SSE stream), `POST /api/v1/auip/stream` (AUIP SSE stream), `GET /profiles` (agent profile enumeration), and `GET /health`. Configuration is loaded from `config/auip.yaml` via typed Pydantic v2 settings `AuipServerSettings`.
- **AG-UI errors are visible in the chat**: `harness_events_to_ag_ui()` now also emits run failures (e.g. a missing optional extra) as an assistant message and logs them server-side, since chat UIs usually hide `RUN_ERROR`. `auip-client` shows an "agent is working" indicator during agent start-up.
- **Standalone Web Client (`auip-client`)**: Created a modern React 19 + TypeScript + Vite + Tailwind CSS web interface at [auip-client](/home/tcl/prj/auip-client), integrating `@assistant-ui/react`, `@assistant-ui/react-ag-ui`, and `@ag-ui/client`. Features real-time token streaming, collapsible chain-of-thought/reasoning blocks, tool invocation inspection badges, and an agent profile selector connected dynamically to the `/profiles` API.
- **Agent-User Interaction Protocol (AUIP) & NeMo Relay Bridge**: Implemented the universal, bidirectional Agent-User Interaction Protocol (AUIP) in [genai_tk/protocols/auip/](genai_tk/protocols/auip/) to decouple agent execution from presentation. Lifecycle scopes and marks emitted by NeMo Relay are translated into normalized AUIP events via `RelayAuipBridge` in [genai_tk/protocols/auip/relay_bridge.py](genai_tk/protocols/auip/relay_bridge.py).
- **Multimodal Frontend Adapters**: Updated `cli agents run` in [genai_tk/agents/harness/chat_repl.py](genai_tk/agents/harness/chat_repl.py) to render via `RichAuipRenderer` in [genai_tk/protocols/auip/renderers/rich_console.py](genai_tk/protocols/auip/renderers/rich_console.py), and updated the Streamlit workbench in [genai_tk/webapp/ui_components/harness_workbench.py](genai_tk/webapp/ui_components/harness_workbench.py) to natively consume AUIP events. Documented the remote web application integration pattern (FastAPI SSE / WebSockets) in skill `agent-user-interaction-protocol` and [docs/design/10_agent_user_interaction_protocol.md](docs/design/10_agent_user_interaction_protocol.md).
- **Consolidation of Protocols Package**: Organized interaction and integration protocols under `genai_tk/protocols/`, hosting both `genai_tk/protocols/auip/` and `genai_tk/protocols/mcp/`.
- **Deprecation of `RichToolCallMiddleware`**: Marked `RichToolCallMiddleware` in [genai_tk/agents/langchain/middleware/rich_middleware.py](genai_tk/agents/langchain/middleware/rich_middleware.py) as deprecated. Removed it from agent profile defaults in [config/examples/agents/defaults.yaml](config/examples/agents/defaults.yaml), [config/agents/langchain/browser.yaml](config/agents/langchain/browser.yaml), and sibling project configurations (`wiki`, `genai-graph`, `rfq-analyst`, `ekg-atos`).
- **Architectural Study on NeMo Relay & Agent-User Interaction Protocol (AUIP)**: Published [docs/studies/agent_user_interaction_protocol_and_relay.md](docs/studies/agent_user_interaction_protocol_and_relay.md) evaluating the retirement of `RichToolCallMiddleware` and the unified AUIP design.

#### Skills & Document Authoring
- **Quarto Authoring Community Skill**: Integrated official Posit Quarto authoring skill (`quarto-authoring`) in `skills/community/quarto/`, providing agent guidelines and syntax patterns for `.qmd` authoring, cross-references, callout blocks, table formatting, and multi-format publishing.

#### Agent CLI & Markdown Formatting
- **Automatic Markdown Detection & Formatting in `cli agents run`**: In [genai_tk/agents/harness/chat_repl.py](genai_tk/agents/harness/chat_repl.py) and [genai_tk/agents/harness/commands.py](genai_tk/agents/harness/commands.py), agent responses are now inspected for Markdown formatting via `looks_like_markdown` and rendered as rich Markdown in the terminal. Plain text is preserved, and a new `--raw` CLI option allows bypassing Markdown rendering when raw output is needed for scripts or pipes.
- **Enhanced Markdown Heuristics**: Added Markdown table detection (`| ... |`) and bold text matching to [genai_tk/utils/markdown.py](genai_tk/utils/markdown.py), weighting headings and structural syntax to reliably detect LLM-generated Markdown without false positives on plain text.

#### Core Architecture & Universal Inversion of Control (IoC)
- **Universal Inversion of Control (IoC) Dynamic Registry**: Elevated IoC to a foundational design principle across the framework. Configuration files declare fully qualified Python class names and callables (`module.path.ClassName`), dynamically resolved via `ImportResolver` without modifying core library code:
  - **Model & Decision Providers**: `config/providers/providers.yaml` uses role-based class fields (`chat_class`, `embeddings_class`, `decision_class`), completely eliminating hardcoded `if/elif` branching.
  - **CLI Command Groups**: `config/app_conf.yaml` (`cli.commands`) mounts subclasses of `CliTopCommand` or registration callables dynamically into the root Typer CLI.
  - **Streamlit Webapp Navigation**: `config/app_conf.yaml` (`ui.navigation`) resolves local page paths and cross-package library resources (`genai_tk://demos/agent.py`) without file duplication.
  - **Workflow Orchestration Tasks**: Declarative YAML workflows (`uses:`) resolve flow and task functions dynamically in `prefect-yaml`.
  - **Document Converters**: `config/markdownize.yaml` maps named converters (`docling`, `mistral_ocr`, `markitdown`) to target Python classes via `ConverterFactory`.
- **Modular Provider Mixins**: Decomposed model behavior handling into composable mixins (`ReasoningMixin` for effort normalization across OpenAI, Anthropic, and Gemini; `RoutingMixin` for OpenRouter/EdenAI gateway routing; `SeedMixin` for deterministic seed placement).
- **Dynamic Downstream Extension**: Enabled downstream projects (`genai-graph`, `wiki`, `officeqa`, `rfq_pricing`, `ekg-atos`) to register on-prem servers (e.g. vLLM, Ollama), custom CLI suites, and workflow steps purely in YAML via `global_config()`.

#### Fast System 1 Decision Models
- **Sub-100ms Decision Engine** (`genai_tk/core/decision_models/`): Introduced non-autoregressive decision models for high-throughput, low-cost classification, routing, and scoring.
- **Mathematical Primitives**: Typed calibrated primitives: `Noul` ($p \in [0, 1]$ binary probability), `Choice` (categorical distribution over criteria), and `Score` (expected value over an ordered rubric).
- **Typed Class Hierarchy**: Standardized on strict Pydantic v2 models (`BaseQuestion`, `BaseAnswer`, `_RawDecisionItem`), eliminating `Any`.
- **Multi-Backend Drivers**: Added drivers for OpenRouter (Clef Flash, Clef, Jev, Solar Decide), EdenAI Decisions API, Laya (`ModernBERT/mmBERT` in-process router or HTTP daemon), OpenAI (`OpenAIDecisions`), and deterministic offline fake.
- **Batch Processing & Auto-Chunking**: Added `batch_invoke` with automatic chunking based on the model's documented question, option and level limits (see the decision-model limits entry under *Changed*) and CLI classifier commands (`cli core decision`).

#### Observability & Trajectory Tooling
- **NeMo Relay OTLP Telemetry**: Integrated NVIDIA NeMo Relay to stream OpenTelemetry (OTLP) traces directly to Langfuse and LangSmith.
- **Agent Trajectory Observability Format (ATOF)**: File-backed `TrajectoryStore` (`genai_tk/extra/monitoring/trajectory_store.py`) capturing complete cognitive trajectories (thoughts, tool calls, tool outputs, tokens, latencies).
- **Interactive Terminal TUI**: Launched `cli trajectory tui` for interactive step-by-step cognitive replay in the terminal with mouse selection and detailed timing breakdowns.
- **Decision Model Evaluators**: Retired brittle legacy `openevals` and `agentevals` in favor of calibrated Decision Model rubrics and deterministic tool sequence matching.

#### Model Context Protocol (MCP) 2.0
- **MCP 2.0 Standard**: Updated the server and client implementation to official MCP 2.0 with snake_case wire models.
- **Multi-Transport Support**: Native support for `stdio`, `sse`, and `streamable-http` transports with stdio stream isolation protecting JSON-RPC from rogue C/Rust output.
- **Backward Compatibility Shims**: Added shims in `genai_tk.mcp.compat` for seamless interoperability with legacy MCP 1.x and `langchain-mcp-adapters`.

#### Workflow Orchestration & Ingestion Routing
- **Delegation to `prefect-yaml`**: Delegated core workflow DSL compilation and execution to the standalone `prefect-yaml` engine, supporting YAML DAG dependencies (`needs:`), parameter interpolation, and retries.
- **Rule-Selected Ingestion Workflows**: Implemented orthogonal document ingestion via `config/ingest_routes.yaml`. Ordered pathspec rules dispatch specialized sub-workflows (PDF OCR, Office conversion, Web page fetchers, Git repository ingestion) in parallel with single-writer fan-in into graph databases.
- **Self-Healing Prefect Daemon**: Automated recovery of stale locks and SQLite database state during startup.

#### Document Processing & Conversion
- **Docling Converter Integration**: Added IBM Docling converter with layout-aware table extraction and multi-column reading order reconstruction.
- **Config-Driven `ConverterFactory`**: Declarative conversion profiles (`fast`, `medium`, `best`) in `config/markdownize.yaml`.
- **Table Preservation & Splitting**: Automated HTML table sanitization and oversized table chunk splitting with preserved headers for RAG.
- **Linguistic Processing**: Standardized spaCy pipelines on `en_core_web_md` and `fr_core_news_md`, with Snowball stemming for full-text search.

#### Sandbox & Concurrency Hardening
- **`ulimit core=0` Isolation**: Configured Docker sandbox containers with `ulimit core=0` to strictly prevent massive core dumps from exhausting host disk space.
- **LibreOffice Concurrency Isolation**: Injected isolated temporary user profiles (`-env:UserInstallation`) for every concurrent LibreOffice conversion, completely eliminating silent lock-file race condition failures.
- **User Context Propagation**: Unified identity and tenant context propagation through LangChain and DeerFlow harnesses for downstream access control.

#### Documentation Architecture
- **Didactic Numbered Curriculum**: Reorganized architectural documentation in `docs/design/` into a 9-part numbered curriculum starting with configuration and IoC, through core models, harness, sandbox, workflows, and observability.
- **Strict Studies Policy**: Cleaned `docs/studies/` to strictly contain unimplemented research and exploratory surveys, promoting implemented features to design specifications.

### Fixed
- **OpenAI & OpenRouter Chat Model Parameter Sanitization**: Cleaned internal metadata (`provider`, `special_env_vars`, OmegaConf `ListConfig` objects, and `default_quantization`) before passing payloads to `ChatOpenAI`, preventing `TypeError: Completions.create() got an unexpected keyword argument 'provider'` and serialization errors with OpenAI-compatible chat endpoints.

---

### Previous Changes

## [0.1.0] — 2025-09-30

Initial standalone release, extracted from genai-blueprint.

- LLM Factory, Embeddings Factory, Vector Store Factory (Chroma, Weaviate, PGVector)
- ReAct Agent, SQL Agent, custom LangGraph graphs
- MCP Client, Chain Registry, Structured Output
- LangChain tools: web search, SQL, RAG, config loader
- SmolAgents tools: browser, DataFrame, SQL, YFinance
- RAG pipeline: BM25, ensemble retriever, Mistral OCR loader
- Knowledge Graph utilities (Cognee, Kuzu)
- Hierarchical YAML configuration with OmegaConf, env var substitution
- Unified CLI (`cli`) with framework-specific shells
- Python 3.12+, uv, ruff, pytest with asyncio support
