# Structured Output with LinkML & Pydantic

[LinkML](https://linkml.io/) (Linked Open Data Modeling Language) is the authoritative schema language
in `genai-tk` for defining structured domain models, extraction targets, permissible values, and graph mappings.

GenAI Toolkit integrates LinkML for **structured extraction** — executing an LLM prompt that returns
a typed, validated Pydantic v2 model instance with schema recovery and manifest-based caching.

---

## Overview: CLI Commands & Workflows

The `cli linkml` command group provides end-to-end tooling for schema inspection, code generation,
CI drift detection, and workflow execution.

| CLI Command | Workflow | Purpose |
|---|---|---|
| `cli linkml run` | `linkml_run` | Extract structured data from a single text input or file |
| `cli linkml extract` | `linkml_extract` | Batch-process a directory of Markdown/PDF files |
| `cli linkml check` | — | Preflight-check a LinkML schema for Pydantic v2 + LLM structured-output pitfalls |
| `cli linkml generate` | — | Generate Pydantic v2 models at build time |
| `cli linkml validate-drift` | — | CI drift check between LinkML schema and generated Python |
| `cli linkml show-docs` | — | Display neutral schema documentation (classes, fields, enums) |
| `cli linkml show-glossary` | — | Display formatted Markdown glossary of enum permissible values (optional `--root-class`) |
| `cli linkml show-prompt` | — | Preview OntoGPT prompt guidance + root-scoped enum glossary injected into extraction prompts |

---

## Quickstart

### 1. Install LinkML Extra

```bash
uv sync --extra linkml
# Or in consuming projects:
# uv add "genai-tk[linkml]"
```

### 2. Define a LinkML Schema

```yaml
# schema/resume.yaml
id: https://example.org/tests/resume
name: resume
imports:
  - linkml:types
default_range: string

classes:
  Resume:
    tree_root: true
    description: Candidate resume containing contact and background details.
    attributes:
      name:
        range: string
        required: true
        description: Full name of the candidate
      email:
        range: string
        required: true
        description: Email address
      experience:
        range: string
        multivalued: true
        description: Professional experiences
      skills:
        range: string
        multivalued: true
        description: Technical skills
```

### 3. Generate Pydantic Models & Check Drift

```bash
# Generate models
uv run cli linkml generate schema/resume.yaml --out src/generated/resume.py

# Validate drift in CI
uv run cli linkml validate-drift schema/resume.yaml src/generated/resume.py
# Or with just:
just linkml-validate-drift schema/resume.yaml src/generated/resume.py
```

### 4. Configure in `app_conf.yaml`

```yaml
linkml:
  resume:
    schema: schema/resume.yaml
    root_class: Resume
    generated_module: src.generated.resume
    prompt: prompts/resume.md
    llm: default
```

### 5. Run Extraction

```bash
# Extract from command line input
uv run cli linkml run resume -i "John Smith; Senior Python Engineer; john@example.com"

# Extract from file and save result
uv run cli linkml run resume --file candidate.md --out-dir ./output --out-file john.json

# Batch process directory
uv run cli linkml extract ./resumes ./output --config resume --pathspec '**/*.md'
```

---

## Robust Extraction Architecture

`LinkMLProcessor` implements a three-tier execution strategy:

```text
Document / Prompt
       │
       ▼
LangChain Chat Model (with_structured_output(include_raw=True))
       │
       ├─► Fast Path: parsed is valid Pydantic model ──► Return model
       │
       ├─► Recovery Path: json_repair in schema mode on raw output
       │     └─► Repaired JSON matches model_json_schema() ──► Return validated model
       │
       └─► Fallback Path: JSON Schema prompt appended for models lacking native structured output
```

### Model Capabilities via `models.dev`

Before invoking multimodal or document features, the processor validates the model's capabilities
against the local `models.dev` database (`models_dev.json`):
- If a document is a PDF and the model does not declare PDF modality, a clear [ModelCapabilityError](../genai_tk/extra/structured/exceptions.py) is raised.
- If vision input is required and unsupported, execution halts early with actionable guidance.

---

## Python API

> **Interactive Notebook**: For a self-contained, runnable walkthrough of every programmatic LinkML API — schema authoring, preflight validation, `LinkMLContract` introspection and drift checks, OntoGPT prompt guidance, hierarchical `is_a` enum glossaries, 3-tier `linkml_extract` recovery, `LinkMLProcessor` KV caching, and Prefect manifest flows — open [notebooks/linkml_structured_extraction_demo.ipynb](../notebooks/linkml_structured_extraction_demo.ipynb).

```python
from genai_tk.extra.structured.linkml_contract import LinkMLContract
from genai_tk.extra.structured.linkml_processor import LinkMLProcessor
from my_project.generated.resume import Resume

# 1. Load contract
contract = LinkMLContract(
    schema_path="schema/resume.yaml",
    root_class="Resume",
    generated_module="my_project.generated.resume",
)

# 2. Initialize processor
processor = LinkMLProcessor(
    model_cls=Resume,
    prompt="prompts/resume.md",
    llm="default",
    contract=contract,
)

# 3. Extract
resume = processor.extract("doc_1", "John Smith; SW engineer; john@example.com")
print(resume.name, resume.skills)
```

---

## OntoGPT-Style Prompt Guidance & Scoped Enum Glossaries

`LinkMLContract` enriches extraction prompts automatically from the LinkML schema without duplicating instructions in external Markdown files:

### OntoGPT Prompt Annotations

Both **classes** and **slots** (traversed recursively across all nested classes reachable from the root class) support OntoGPT-compatible annotations:

| Key | Scope | Effect |
|---|---|---|
| `prompt` | Class / Slot | Extraction or normalization instruction injected under `### Field Extraction Guidance` |
| `prompt.examples` | Slot | Concrete formatted examples (falls back to native LinkML `examples:` if omitted) |
| `prompt.note` | Class / Slot | Disambiguation or exclusion note |
| `prompt.skip` | Class / Slot | Set `true` to omit an internal class or slot from prompt guidance |

Preview the exact injected text with:

```bash
uv run cli linkml show-prompt schema/my_schema.yaml --root-class MyRoot
```

### Enumerations & Hierarchical Taxonomies

Standard JSON Schema `enum: [...]` strips permissible-value descriptions, aliases, ontology `meaning` CURIEs, and `is_a` taxonomy hierarchy. `LinkMLProcessor` automatically appends `contract.get_enum_glossary(root_class=model_cls.__name__)`, which:

- Scopes the glossary to **only the enums reachable** from the target root class (avoiding prompt bloat in multi-view schemas).
- Preserves **all** permissible values, including undescribed ones.
- Renders permissible values linked via `is_a` as an **indented taxonomy tree**, annotated with `(aliases: ...; meaning: ...)`.

### Schema Preflight Validation

Run `cli linkml check` (or `contract.validate_schema()`) before generating models to catch known LinkML `PydanticGenerator` and LLM structured-output pitfalls (such as `inlined: true` dict-inlining, enum-level `is_a`/`inherits` silent value drops, dynamic enums degrading to unconstrained `str`, missing permissible-value descriptions, and recursive `$ref` schemas):

```bash
uv run cli linkml check schema/my_schema.yaml --strict
```

For a full technical audit, generator compatibility matrix, and recommendations, see [docs/linkml_extraction_report.md](linkml_extraction_report.md), the interactive demo [notebooks/linkml_structured_extraction_demo.ipynb](../notebooks/linkml_structured_extraction_demo.ipynb), and the authoring skill [skills/development/linkml-schema-authoring/SKILL.md](../skills/development/linkml-schema-authoring/SKILL.md).

