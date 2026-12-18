# Structured Output & Ontology-Grounded Modeling with LinkML

[LinkML](https://linkml.io/) (Linked Data Modeling Language) is the authoritative schema and semantic modeling language across `genai-tk` and `genai-graph` for defining structured extraction contracts, controlled vocabularies, domain models, and Knowledge Graph projections.

As formalized by Moxon et al. (*"LinkML: an open data modeling framework"*, **GigaScience**, 2026;15:giaf152, [doi:10.1093/gigascience/giaf152](https://doi.org/10.1093/gigascience/giaf152)), LinkML bridges the gap between pragmatic developer data structures (JSON, YAML, Python, SQL, spreadsheets) and formal semantic standards (RDF, OWL, SHACL, SKOS). In GenAI Toolkit, LinkML serves as a **single declarative source of truth** that drives LLM structured output, Pydantic v2 validation, prompt enrichment, and downstream Property Graph construction without proprietary DSL lock-in.

---

## Why LinkML? Key Architectural Benefits

Choosing LinkML over raw Pydantic classes, bare JSON Schema, proprietary prompt DSLs (such as BAML), or heavyweight OWL/RDF ontologies delivers six concrete engineering advantages:

1. **Polyglot Single Source of Truth (Write Once, Project Everywhere):**
   A LinkML schema is authored once in clean, human-readable YAML built around four core metamodel primitives—`classes`, `slots` (attributes), `enums`, and `types` (Moxon et al., 2026). From that single contract, standard generators and compilers derive:
   - **Pydantic v2 models** (`cli linkml generate`) for Python type safety and runtime validation,
   - **Clean JSON Schemas** for LLM constrained decoding and schema-guided JSON repair,
   - **Prompt instructions & scoped enum glossaries** (`LinkMLContract`) for extraction accuracy,
   - **Property Graph DDL & PyArrow batch ingestion plans** (`LinkMLSchemaCompiler` in `genai-graph`), and
   - **Interoperable W3C/FAIR artifacts** (JSON-LD, RDF/Turtle, OWL, SHACL, SQL DDL, Markdown/HTML docs).

2. **Semantic Precision & FAIR Interoperability Without RDF Complexity:**
   Spreadsheets and plain JSON Schemas lack formal meaning, while raw OWL/SHACL models are too complex for domain experts to maintain and too verbose for LLM constrained decoding. LinkML occupies the architectural "sweet spot" (Moxon et al., 2026):
   - Every schema element supports persistent identifiers (`identifier: true`), prefix management, and CURIE-to-URI expansion (`class_uri`, `slot_uri`).
   - Classes and slots carry graded SKOS alignments (`exact_mappings`, `close_mappings`, `narrow_mappings`, `broad_mappings`, `related_mappings`) to external industry standards (e.g., ISO, IEC, HL7 FHIR, Schema.org, FIBO).
   - Enumeration values bind directly to ontology concepts via `meaning:` CURIEs, enabling **FAIR** (*Findable, Accessible, Interoperable, Reusable*) data by design while keeping day-to-day Python code purely idiomatic.

3. **Zero-Token Semantic & Graph Metadata During LLM Decoding:**
   When LinkML compiles a schema to Pydantic v2, ontological URIs, SKOS mappings, provenance layers, and Knowledge Graph projection rules (`kg_*` annotations) are stored in `linkml_meta` rather than altering field shapes. Before calling an LLM, `LinkMLProcessor.clean_json_schema()` strips `linkml_meta` automatically. As a result:
   - Adding rich ontology alignments and graph DDL annotations costs **zero extra prompt tokens**.
   - Constrained-decoding grammars remain minimal and never trigger strict-schema HTTP 400 rejections on Anthropic, AWS Bedrock, Google Vertex AI, Azure, or OpenAI.

4. **Built-In Prompt Colocation & Rich Controlled Vocabularies:**
   Standard JSON Schema compiles Python `Enum` classes to bare string arrays (`{"enum": ["CODE_A", "CODE_B"]}`), stripping all definitions, synonyms, and hierarchy. LinkML preserves `description`, `aliases`, ontology `meaning`, and `is_a` parent-child taxonomies on every `permissible_value`, alongside OntoGPT `prompt.*` annotations on classes and slots—allowing `LinkMLProcessor` to synthesize root-scoped Markdown glossaries automatically.

5. **Multi-View Modularity & Content-Addressed Caching:**
   Complex pipelines rarely extract an entire enterprise ontology in a single LLM call. LinkML allows multiple document-specific extraction views (`tree_root: true`) to coexist and share canonical entity definitions via modular `imports:`. `LinkMLContract.closure_hash` computes a deterministic digest across the transitive import closure so `ManifestCache` invalidates cached extractions automatically whenever any upstream schema or prompt changes.

6. **Open Ecosystem, Static Guardrails & Zero Toolchain Lock-In:**
   Unlike proprietary extraction DSLs that require custom Rust compilers and duplicate model definitions, LinkML is an open Python/W3C standard (`linkml`, `linkml-runtime`, `linkml-map`, SSSOM) backed by static CI gates: `cli linkml check` (LLM/Pydantic preflight), `cli linkml validate` (including `genai-graph` `kg_*` graph-annotation linting), and `cli linkml validate-drift` (zero-drift codegen verification).

### Comparison with Alternative Schema Paradigms

| Capability | Raw Pydantic / JSON Schema | Proprietary DSL (e.g. BAML) | Raw OWL / SHACL | **LinkML + Pydantic v2 (`genai-tk`)** |
|---|---|---|---|---|
| **Authoring ergonomics** | Python code only | Custom DSL + Rust codegen | High logic barrier (Manchester/RDF) | **Declarative YAML readable by domain & AI engineers** |
| **LLM constrained decoding** | Native, but loses enum semantics | Prompt-injected custom parser | Fails (open-world, graph-cyclic, huge) | **Native `with_structured_output` + `json_repair` fallback** |
| **Enum descriptions, aliases & `is_a` trees** | Stripped in JSON Schema | Basic comments only | Verbose SKOS/OWL classes | **Auto-rendered as root-scoped prompt glossaries** |
| **Ontology URIs & SKOS mappings** | None | None | Native | **Native (`class_uri`, `*_mappings`, `meaning`) at 0 token cost** |
| **Declarative Property Graph compilation** | Manual mapping code | Manual Python factories | RDF triple stores only | **Direct compilation via `LinkMLSchemaCompiler` (`kg_*`)** |
| **Model-to-model transformation** | Custom Python glue | None | SPARQL CONSTRUCT | **Declarative YAML specs via `linkml-map`** |

> **Reference:** Moxon SAT, Solbrig H, Unni DR, et al. *"LinkML: an open data modeling framework."* **GigaScience**. 2026;15:giaf152. [https://doi.org/10.1093/gigascience/giaf152](https://doi.org/10.1093/gigascience/giaf152)

---

## Overview: CLI Commands & Workflows

The `cli linkml` command group provides end-to-end tooling for schema inspection, static validation, code generation, CI drift detection, and workflow execution.

| CLI Command | Workflow | Purpose |
|---|---|---|
| `cli linkml run` | `linkml_run` | Extract structured data from a single text input or file |
| `cli linkml extract` | `linkml_extract` | Batch-process a directory of Markdown/PDF/image files with manifest caching |
| `cli linkml check` | — | Preflight-check a LinkML schema for Pydantic v2 + LLM structured-output pitfalls (optional `--reference`) |
| `cli linkml validate` | — | Validate 1..N LinkML schemas **plus** static `kg_*` Knowledge Graph annotations (`--external-node`, `--reference`) |
| `cli linkml check-alignment` | — | Verify every ontology CURIE (`class_uri`, `slot_uri`, `*_mappings`, `meaning`) resolves in a `--reference` ontology |
| `cli linkml map-check` | — | Statically validate a `linkml-map` YAML transformation specification against source & target schemas |
| `cli linkml map-data` | — | Transform JSON/YAML payloads from a source class to a target class via a `linkml-map` specification |
| `cli linkml generate` | — | Generate Pydantic v2 models at build time |
| `cli linkml validate-drift` | — | CI drift check between LinkML YAML schema and generated Python module |
| `cli linkml show-docs` | — | Display neutral schema documentation (`SchemaDocumentation`: classes, fields, enums) |
| `cli linkml show-glossary` | — | Display formatted Markdown glossary of enum permissible values (optional `--root-class`) |
| `cli linkml show-prompt` | — | Preview OntoGPT prompt guidance + root-scoped enum glossary injected into extraction prompts |

The Python `validate_alignment()` API accepts a single schema path or a
read-only sequence of string/`Path` paths. Enum alignment handles both keyed
and list-form permissible values, preserving meanings and deprecation metadata.
Copy-directive expansion requires loaded transformation models and schema views;
nullable class/slot derivation collections are treated as empty collections.

Generated `LinkMLMeta` keeps LinkML's frozen metadata contract. The generator
adds a single-rule inline ty annotation to its `root` field because the upstream
Pydantic `RootModel` field is mutable. Drift checks normalize only this known
annotation, so older generated modules remain valid while real schema changes
still fail validation.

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

For schemas and prompts shipped inside an installed Python package, use
`package:<importable-package>/<resource-path>` instead of a CWD-relative path:

```yaml
linkml:
  resume:
    schema: package:rfq_analyst/core/schemas/resume.yaml
    root_class: Resume
    generated_module: rfq_analyst.core.generated.resume
    prompt: package:rfq_analyst/core/prompts/resume.md
```

`resolve_config_path()` resolves package resources to absolute filesystem
paths. `LinkMLContract` accepts the same schema reference directly, and
`resolve_linkml_contract()` resolves package references for both configured
schema and prompt paths. This keeps package assets independent of the process
working directory.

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

To opt a processor into the configured raw LLM response cache, set
`use_configured_llm_cache=True`. This reads the merged `llm.cache` setting
(for example, `sqlite`) and passes it explicitly to `LlmFactory`; when omitted,
the processor preserves the factory's existing global-cache behavior.

`kvstore_id` enables a separate parsed-object cache. Its key currently includes
the document ID and template variables, but not content, rendered prompt, model,
or schema. Keep this cache disabled for mutable documents or graph sections;
configured LLM response caching is the safe reuse path for those inputs.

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

#### Annotated Schema Example

```yaml
# schema/purchase_order.yaml
id: https://example.org/purchase_order
name: purchase_order
imports:
  - linkml:types
default_range: string

classes:
  PurchaseOrder:
    tree_root: true
    annotations:
      prompt: "Extract customer purchase order header and all line items."
      prompt.note: "Exclude preliminary quotes or canceled orders."
    attributes:
      order_id:
        required: true
        annotations:
          prompt: "Alphanumeric order identifier from header."
          prompt.note: "Strip leading # or PO: prefixes."
          prompt.examples: "PO-2024-001, ORD-9812"
      order_date:
        range: date
        annotations:
          prompt: "ISO-8601 order date (YYYY-MM-DD)."
      internal_routing_id:
        annotations:
          prompt.skip: true
      items:
        range: OrderItem
        multivalued: true
        inlined_as_list: true
        required: true

  OrderItem:
    annotations:
      prompt: "Extract one entry per distinct physical line item, ignoring subtotals."
    attributes:
      sku:
        required: true
        annotations:
          prompt: "Stock keeping unit or product part number."
          prompt.examples: "WIDGET-A, BOLT-M8-30"
      quantity:
        range: integer
        required: true
        annotations:
          prompt: "Quantity ordered as a positive integer."
      unit:
        examples:
          - value: "ea"
            description: "each"
          - value: "box"
            description: "box of 10"
```

Preview the exact injected text with:

```bash
uv run cli linkml show-prompt schema/purchase_order.yaml --root-class PurchaseOrder
```

#### Generated Injected Prompt Guidance

`LinkMLContract.get_slot_prompt_guidance()` recursively inspects reachable classes from the root class and renders:

```markdown
### Field Extraction Guidance

#### PurchaseOrder
Class guidance: Extract customer purchase order header and all line items.
Note: Exclude preliminary quotes or canceled orders.
- **order_id**:
  Guidance: Alphanumeric order identifier from header.
  Note: Strip leading # or PO: prefixes.
  Examples: PO-2024-001, ORD-9812
- **order_date**:
  Guidance: ISO-8601 order date (YYYY-MM-DD).

#### OrderItem
Class guidance: Extract one entry per distinct physical line item, ignoring subtotals.
- **sku**:
  Guidance: Stock keeping unit or product part number.
  Examples: WIDGET-A, BOLT-M8-30
- **quantity**:
  Guidance: Quantity ordered as a positive integer.
- **unit**:
  Examples: ea (each), box (box of 10)
```

### Enumerations & Hierarchical Taxonomies

Standard JSON Schema `enum: [...]` strips permissible-value descriptions, aliases, ontology `meaning` CURIEs, and `is_a` taxonomy hierarchy. `LinkMLProcessor` automatically appends `contract.get_enum_glossary(root_class=model_cls.__name__)`, which:

- Scopes the glossary to **only the enums reachable** from the target root class (avoiding prompt bloat in multi-view schemas).
- Preserves **all** permissible values, including undescribed ones.
- Renders permissible values linked via `is_a` as an **indented taxonomy tree**, annotated with `(aliases: ...; meaning: ...)`.

### Schema Preflight & Knowledge Graph Annotation Validation

Run `cli linkml check` (or `contract.validate_schema()`) before generating models to catch known LinkML `PydanticGenerator` and LLM structured-output pitfalls (such as `inlined: true` dict-inlining, enum-level `is_a`/`inherits` silent value drops, dynamic enums degrading to unconstrained `str`, missing permissible-value descriptions, and recursive `$ref` schemas):

```bash
uv run cli linkml check schema/my_schema.yaml --strict
```

When LinkML schemas also declare `kg_*` annotations for Property Graph projection via `genai-graph` (`LinkMLSchemaCompiler` / `LinkMLGraphFactory`), run `cli linkml validate` across all co-compiled schemas. It pre-checks raw YAML `annotations:` blocks (catching non-scalar nested dicts/lists before LinkML's `yaml_loader` raises `TypeError`) and verifies every `kg_role`, `kg_target`, `kg_dispatch_targets`, and `kg_context_links` target against `SchemaView` or declared external node tables:

```bash
uv run cli linkml validate schema/domain.yaml schema/catalog.yaml \
  --external-node Document --external-node MarkdownSection --strict
```

---

## Further Reading & References

- **Peer-Reviewed LinkML Paper:** Moxon SAT, Solbrig H, Unni DR, et al. *"LinkML: an open data modeling framework."* **GigaScience**. 2026;15:giaf152. [https://doi.org/10.1093/gigascience/giaf152](https://doi.org/10.1093/gigascience/giaf152)
- **Technical Extraction Audit:** [docs/linkml_extraction_report.md](linkml_extraction_report.md) — Empirical generator compatibility matrix, `clean_json_schema()` details, and live LLM taxonomy benchmarks.
- **Interactive Notebook:** [notebooks/linkml_structured_extraction_demo.ipynb](../notebooks/linkml_structured_extraction_demo.ipynb) — End-to-end runnable walkthrough of `LinkMLContract`, `LinkMLProcessor`, and Prefect flows.
- **Schema Authoring Skill:** [skills/development/linkml-schema-authoring/SKILL.md](../skills/development/linkml-schema-authoring/SKILL.md) — Step-by-step rules and anti-patterns for authoring LinkML contracts.
- **Knowledge Graph Compilation & Ontology Alignment (`genai-graph`):** See `genai-graph/docs/design/08_linkml_metamodels_and_kg_factory.md` for `kg_annotations.yaml`, `LinkMLSchemaCompiler`, `LinkMLGraphFactory`, the Meet-in-the-Middle ("Diamond") Architecture, and `linkml-map` integration.

