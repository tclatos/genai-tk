# Python Prefect Workflows

Workflows are Python Prefect flows paired with a Pydantic `WorkflowConfig`.
YAML config supplies a `default` profile and optional overrides; it does not
define a task graph. Compose tasks and flows in Python instead of the removed
YAML workflow DSL.

## Run a workflow

```bash
uv run cli workflow list
uv run cli workflow show markdownize/docs
uv run cli workflow run markdownize/docs --dry-run
uv run cli workflow run markdownize/docs
uv run cli workflow run markdownize --set sources=/data/pdfs --set md_output_dir=/data/md
uv run cli workflow run markdownize/docs --force
uv run cli workflow validate
```

`--set KEY=VALUE` accepts YAML values and can be repeated. `--base-dir`,
`--to`, and `--pathspec` are conveniences for supported model fields.
`--dry-run` resolves and displays the configuration without executing the flow.
Use `cli workflow serve NAME[/PROFILE]` to serve a Prefect deployment.

Built-in models include `markdownize`, `merge_markdown`, `office2pdf`,
`rag_ingest`, `anonymize`, `anonymize_and_ingest`, `json_to_table`, and
LinkML workflows when the optional dependency is available. See
[workflows.yaml](../config/examples/workflows.yaml) for example profiles and
`cli workflow list` for the available workflows.

## Define a workflow

Define a flow and a matching configuration model. Its fields are passed to
the flow as keyword arguments; alternatively, a flow whose first parameter is
named `cfg` receives the configuration model itself.

```python
from typing import ClassVar

from prefect import flow

from genai_tk.workflow.config import WorkflowConfig


class ReportConfig(WorkflowConfig):
    config_section: ClassVar[str] = "report"
    config_file: ClassVar[str] = "workflows.yaml"
    flow: ClassVar[str] = "myproject.report.report_flow"

    source: str = "data/input.txt"
    output: str = "data/report.txt"


@flow(name="report")
def report_flow(source: str, output: str) -> None:
    # Implement the application-specific work here.
    ...
```

Register the model in a YAML file selected by the project's `:merge:` patterns:

```yaml
report:
  _model: myproject.report.ReportConfig
  default:
    source: data/input.txt
    output: data/report.txt
  staging:
    source: data/staging.txt
```

`cli workflow run report/staging` merges the `default` and `staging` profiles,
then applies CLI overrides. The `_model` entry enables discovery and validation.
From Python, `ReportConfig.run_profile("staging")` resolves and executes the
profile. See [configuration.md](configuration.md) for configuration loading.

## Routing ingestion

The ingestion dispatcher groups source items by the first matching rule in a
named `ingest_routes` table, then runs the target workflows in parallel.
Rules can refer to discovered workflow names or dotted callable paths. Routed
flows must accept `sources` and `md_output_dir`; see
[dispatcher.py](../genai_tk/workflow/routing/dispatcher.py) and the bundled
[ingest_routes.yaml](../config/ingest_routes.yaml) for the contract and examples.

## Further reading

- [prefect.md](prefect.md): Prefect server, built-in flows and deployments.
- [Design 07](design/07_workflow_engine_and_prefect.md): architecture and routing.
- [workflow-engine skill](../skills/development/workflow-engine/SKILL.md): development guide.
