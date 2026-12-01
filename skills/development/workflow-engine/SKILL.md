---
name: workflow-engine
description: Build and configure Python Prefect workflows using WorkflowConfig, ProfiledConfig, ManifestCache, and CLI workflow commands.
---

# GenAI Toolkit Python Prefect Workflows

## Overview

Workflows in `genai-tk` are standard Python Prefect `@flow` and `@task` functions paired
with Pydantic `WorkflowConfig` models (`genai_tk.workflow.config.WorkflowConfig`) and
profiled YAML configurations (`default` + named profile overrides, declaring `_model`
for documentation and early validation).

## Code Map

| Concern | Paths |
|---|---|
| `ConfigModel` / `ProfiledConfig` / `validate_config_models` | `genai_tk/config_mgmt/config_model.py` |
| `WorkflowConfig` + discovery + built-in workflow configs | `genai_tk/workflow/config.py` |
| CLI commands (`cli workflow`) | `genai_tk/workflow/commands.py` |
| CLI commands (`cli prefect`) | `genai_tk/workflow/prefect_commands.py` |
| Prefect server singleton | `genai_tk/utils/prefect_server.py` |
| Built-in Prefect flows | `genai_tk/workflow/prefect/flows/` & `genai_tk/workflow/markdownize/` |
| JSON fingerprint manifest cache | `genai_tk/workflow/flow_cache/manifest.py` |
| Rule-based ingest router | `genai_tk/workflow/routing/` |

## Authoring a Workflow & Config

```python
from typing import ClassVar
from prefect import flow
from genai_tk.workflow.config import WorkflowConfig


class MyWorkflowConfig(WorkflowConfig):
    config_section: ClassVar[str] = "my_pipeline"
    config_file: ClassVar[str] = "workflows.yaml"
    flow: ClassVar[str] = "myapp.workflows.my_flow.my_pipeline_flow"

    sources: str = "${paths.data_root}/raw"
    out_dir: str = "${paths.data_root}/out"
    force: bool = False


@flow(name="my_pipeline")
def my_pipeline_flow(sources: str, out_dir: str, force: bool = False) -> dict:
    return {"sources": sources, "out_dir": out_dir, "force": force}
```

And in `config/workflows.yaml`:

```yaml
my_pipeline:
  _model: myapp.workflows.my_flow.MyWorkflowConfig
  default:
    description: "Run my custom pipeline"
    sources: "${paths.data_root}/raw"
    out_dir: "${paths.data_root}/out"
    force: false
  staging:
    sources: "/mnt/staging/raw"
```

## Commands

```bash
uv run cli workflow list
uv run cli workflow show <name>[/<profile>]
uv run cli workflow run <name>[/<profile>] --dry-run
uv run cli workflow run <name>[/<profile>] --set force=true
uv run cli workflow serve <name>[/<profile>]
uv run cli workflow validate
```
