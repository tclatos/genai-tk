# Prefect Workflow Orchestration

GenAI Toolkit integrates [Prefect](https://docs.prefect.io/) as its execution engine for
long-running, multi-step tasks — document conversion, RAG ingestion, structured extraction.
Every Prefect flow benefits from observability, retries, and optional parallelism.

**Two complementary ways to run Prefect flows:**

| Approach | When to use |
|----------|-------------|
| **`@flow`-decorated function** (standard Prefect) | Existing flows, custom logic, one-off scripts |
| **`WorkflowConfig` profile** | Typed configuration for a Python flow, CLI execution and deployments |

Both approaches share the same **local Prefect server** managed by `cli prefect`.

> **See also:** [workflows.md](workflows.md) — Python flows and YAML configuration profiles.

---

## Quick Overview

| Flow | CLI trigger | Description |
|------|-------------|-------------|
| `markdownize_flow` | `cli tools markdownize` | Convert PDF / DOCX / PPTX → Markdown |
| `office2pdf_flow` | `cli tools office2pdf` | Convert PPT / PPTX / ODP / XLSX / XLS → PDF via LibreOffice |
| `rag_file_ingestion_flow` | `cli rag add-files` | Chunk, embed, and upsert documents into vector store |
| `baml_extraction_flow` | `cli baml extract` | Run BAML structured extraction on Markdown files |

---

## Managing the Prefect Server

GenAI Toolkit manages the Prefect server as an explicit background daemon.  Use the
`cli prefect` command group to control it:

```bash
# Start as a background daemon (auto-starts when workflows run if auto_start: true)
cli prefect start

# Start in foreground — useful for debugging; Ctrl-C to stop
cli prefect start --foreground

# Check running state + URLs
cli prefect status

# Stop the background daemon
cli prefect stop

# Open the Prefect UI in a browser
cli prefect ui
```

When `prefect.auto_start: true`, workflow execution starts the server automatically.
For deployments, start the server before running `cli workflow serve`.

### Configuration

```yaml
# config/app_conf.yaml (or any auto-scanned YAML)
prefect:
  host: "127.0.0.1"
  port: 4200
  auto_start: true   # start automatically before workflow runs
```

The PID file is stored at `<paths.data_root>/.prefect/prefect.pid` (or
`~/.cache/genai_tk/.prefect/prefect.pid` if `paths.data_root` is not configured).  The
`PREFECT_API_URL` environment variable is set automatically when the server is started.

---

## Available Flows

### Document-to-Markdown (`markdownize_flow`)

Converts a directory of mixed documents (PDF, Word, PowerPoint, Excel, images) to
Markdown in a single call. Callers pick a **profile** (`fast` / `medium` / `best`)
rather than individual converter flags.

```bash
uv run cli workflow run markdownize --set sources=./docs --set md_output_dir=./md
uv run cli workflow run markdownize/fast --set sources=./docs --set md_output_dir=./md
```

```python
from genai_tk.workflow.markdownize import markdownize_flow

markdownize_flow(sources="./docs", md_output_dir="./md", profile="medium")
```

A `manifest.json` in the output directory tracks content hashes for incremental
processing. See **[markdownize.md](markdownize.md)** for the full profile reference,
requirements (LibreOffice / `MISTRAL_API_KEY`), and customisation.

---

### Office documents → PDF (`office2pdf_flow`)

Converts PowerPoint/Impress and Excel files to PDF via LibreOffice headless. Reused
internally by the markdownize `via_pdf` path, but also runnable standalone.

```bash
uv run cli workflow run office2pdf --set sources=./slides --set pdf_output_dir=./pdfs
```

Requires LibreOffice: `sudo apt-get install libreoffice` or equivalent. Uses a
`ThreadPoolTaskRunner` to convert multiple files in parallel.

---

### RAG Ingestion (`rag_file_ingestion_flow`)

Processes documents into the configured vector store: load → chunk → embed → upsert.

```bash
uv run cli rag add-files ./documents
uv run cli rag add-files ./documents --retriever persistent --force
```

**Deduplication:** each file is hashed before ingestion; unchanged files are skipped on
re-runs unless `--force` is provided.

**Chunking:** markdown-aware splitting that respects heading hierarchy (configurable chunk
size and overlap).

See [core.md](core.md) for vector store configuration.

---

### BAML Structured Extraction (`baml_extraction_flow`)

Runs a BAML function over a directory of Markdown files and writes JSON results.

```bash
uv run cli baml extract ./docs ./output \
    --recursive --function ExtractRainbow

uv run cli baml extract ./reports ./output \
    --function ExtractSummary --batch-size 10 --force
```

See [baml.md](baml.md) for BAML setup and configuration.

**Manifest tracking:** a per-function manifest records processed files (source hash,
output path, schema fingerprint).  The schema fingerprint changes when the BAML function
definition changes, triggering automatic re-extraction.

---

## Running Any `@flow` Function

The toolkit's Prefect server can execute **any** Prefect `@flow` — your own flows, third-party
flows, or the built-in ones. Use the server singleton to start the server and set `PREFECT_API_URL`:

```python
from genai_tk.utils.prefect_server import prefect_server
from prefect import flow, task

# Ensure server is up (no-op if already running, auto-starts if auto_start: true)
server = prefect_server()
server.ensure_running()
server.configure_api_url()  # sets PREFECT_API_URL in the current process


@task
def process_item(item: str) -> str:
    return item.upper()


@flow(name="my-custom-flow")
def my_flow(items: list[str]) -> list[str]:
    futures = [process_item.submit(item) for item in items]
    return [f.result() for f in futures]


# Execute — run is visible in the Prefect UI (http://localhost:4200)
results = my_flow(items=["hello", "world"])
```

### Calling Built-in Flows Directly

```python
from genai_tk.utils.prefect_server import prefect_server
from genai_tk.workflow.markdownize import markdownize_flow
from genai_tk.workflow.prefect.flows.rag_flow import rag_file_ingestion_flow

server = prefect_server()
server.ensure_running()
server.configure_api_url()

markdownize_flow(source_dir="./docs", output_dir="./output", recursive=True)
rag_file_ingestion_flow(source_dir="./output", force=False)
```

### Serving a `@flow` as a Deployment

Register any `@flow` as a long-running deployment that polls for scheduled or manually
triggered runs from the UI or API:

```python
server = prefect_server()
server.ensure_running()
server.configure_api_url()

# Blocks the process; Ctrl-C to stop
my_flow.serve(name="my-flow-daily", cron="0 9 * * 1-5")  # Weekdays at 9 AM
```

### Stale Database Self-Heal

A stale or corrupt local SQLite database (e.g. left over from an older Prefect
version) aborts schema migration at startup with alembic errors like
`ResolutionError: No such revision or branch '...'`. When the managed server
fails to start and its log shows a database error, `PrefectServer.start()`:

1. Copies the database aside (`prefect.db.bak-YYYYMMDD_HHMMSS`),
2. Deletes it and its `-wal`/`-shm` sidecar files,
3. Logs an info message and retries startup once.

The DB path honours `PREFECT_SQLITE_DB` / `PREFECT_HOME`. Non-DB startup failures
(e.g. port already in use) raise immediately without touching the database.

---

## Running Configured Python Workflows

### Via CLI (recommended)

```bash
# List all configured workflows
uv run cli workflow list

# Dry-run: see the execution plan without running
uv run cli workflow run markdownize/docs --dry-run

# Execute a workflow with a named profile
uv run cli workflow run markdownize/docs

# Pass ad-hoc overrides
uv run cli workflow run markdownize --base-dir /data/pdfs --to /data/md

# Force recomputation (bypass caches)
uv run cli workflow run markdownize/docs --force
```

### From Python

```python
from genai_tk.workflow import resolve_workflow

cfg = resolve_workflow("markdownize/docs", cli_overrides={"batch_size": 10})
result = cfg.execute()
```

YAML configures Python flow parameters; it does not define a workflow graph.
See [workflows.md](workflows.md) for authoring and profile discovery.

---

## Writing a New `@flow`

A minimal flow integrated with the toolkit:

```python
# myapp/my_flow.py
from pathlib import Path
from prefect import flow, task
from genai_tk.utils.prefect_server import prefect_server


@task
def convert_file(src: Path, dest: Path) -> str:
    dest.write_text(src.read_text().upper())
    return str(dest)


@flow(name="uppercase-files")
def uppercase_flow(input_dir: str, output_dir: str) -> list[str]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    futures = [convert_file.submit(src, out / src.name) for src in Path(input_dir).glob("*.txt")]
    return [f.result() for f in futures]


if __name__ == "__main__":
    server = prefect_server()
    server.ensure_running()
    server.configure_api_url()
    uppercase_flow(input_dir="./in", output_dir="./out")
```

### Manifest-Based Incremental Processing

For flows that process files, use a manifest to skip unchanged inputs:

```python
from pathlib import Path
from pydantic import BaseModel, Field
from genai_tk.utils.hashing import buffer_digest


class ManifestEntry(BaseModel):
    source_hash: str
    output_path: str


class Manifest(BaseModel):
    entries: dict[str, ManifestEntry] = Field(default_factory=dict)


def load_manifest(path: Path) -> Manifest:
    return Manifest.model_validate_json(path.read_text()) if path.exists() else Manifest()


def save_manifest(manifest: Manifest, path: Path) -> None:
    path.write_text(manifest.model_dump_json(indent=2))


@flow
def my_file_flow(input_dir: str, output_dir: str, force: bool = False) -> None:
    out = Path(output_dir)
    manifest_path = out / "manifest.json"
    manifest = load_manifest(manifest_path)

    for src in Path(input_dir).glob("**/*.md"):
        file_hash = buffer_digest(src.read_bytes())
        key = str(src)
        entry = manifest.entries.get(key)
        if not force and entry and entry.source_hash == file_hash:
            continue  # skip unchanged

        dest = out / src.name.replace(".md", ".json")
        # … process src → dest …
        manifest.entries[key] = ManifestEntry(source_hash=file_hash, output_path=str(dest))

    save_manifest(manifest, manifest_path)
```

---

## Exposing a `@flow` to the Workflow CLI

Create a `WorkflowConfig` subclass pointing to the flow, then register its
`_model` and profile values in the project configuration. Compose multiple
steps in Python. See [workflows.md](workflows.md) for an example.

---

## Key Classes and Functions

| Symbol | Module | Purpose |
|--------|--------|---------|
| `prefect_server()` | `genai_tk.utils.prefect_server` | Singleton — start / stop / configure the local server |
| `WorkflowConfig` | `genai_tk.workflow` | Typed profile and Python flow association |
| `resolve_workflow()` | `genai_tk.workflow` | Resolve a workflow profile and overrides |
| `discover_workflows()` | `genai_tk.workflow` | Find built-in and configured workflows |


