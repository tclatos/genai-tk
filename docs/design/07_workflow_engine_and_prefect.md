# Design 07: Python Workflows and Prefect

## Architecture

Workflows are implemented as Python Prefect `@flow` functions. Each CLI-facing
flow has a `WorkflowConfig` subclass specifying its qualified callable path and
typed parameters. Configuration YAML supplies model metadata and profile
values; it does not describe task dependencies. Use normal Python and Prefect
tasks for composition and concurrency.

```mermaid
flowchart LR
    YAML["YAML: _model, default and named profiles"] --> DISCOVER["Discover WorkflowConfig"]
    CLI["CLI or Python caller"] --> RESOLVE["Resolve profile and overrides"]
    DISCOVER --> RESOLVE
    RESOLVE --> FLOW["Import and execute Python Prefect flow"]
    FLOW --> TASKS["Prefect tasks and subflows"]
```

`discover_workflows()` combines built-in configuration models with models
named by `_model` in the merged project configuration. `resolve_workflow()`
validates the selected profile and overrides. `WorkflowConfig.execute()` imports
and invokes the flow; server startup depends on the Prefect configuration.

## Ingest routing

`IngestRouteTable` associates ordered pathspec rules with workflow names or
dotted callables. The dispatcher groups sources by target and parameters,
submits one Prefect task per group and merges their results. Matching is
first-match-wins; the shared flow contract and exact behavior are documented in
[dispatcher.py](../../genai_tk/workflow/routing/dispatcher.py).
Routes and workflow profiles are configuration, not a workflow-definition DSL.

## Execution and references

`cli workflow list`, `show`, `run`, `validate`, and `serve` expose discovered
workflows; `--dry-run` shows effective configuration without executing it.
See [workflows.md](../workflows.md), [prefect.md](../prefect.md), and
[workflow-engine skill](../../skills/development/workflow-engine/SKILL.md).
