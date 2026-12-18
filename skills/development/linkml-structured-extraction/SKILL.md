---
name: linkml-structured-extraction
description: Work on LinkML structured extraction, Pydantic v2 code generation, SchemaView metadata, CLI commands (cli linkml), and Prefect workflow integration in genai-tk.
---

# GenAI Toolkit LinkML Structured Extraction

## Read First

- `docs/linkml.md`
- `notebooks/linkml_structured_extraction_demo.ipynb` (interactive programmatic walkthrough)
- `docs/linkml_extraction_report.md` (critical audit, dashboard matrix, enum/taxonomy findings)
- `skills/development/linkml-schema-authoring/SKILL.md` (how to write LLM-safe LinkML schemas)
- `genai_tk/extra/structured/linkml_contract.py`
- `genai_tk/extra/structured/linkml_validator.py`
- `genai_tk/extra/structured/linkml_alignment.py`
- `genai_tk/extra/structured/linkml_map_adapter.py`
- `genai_tk/extra/structured/linkml_processor.py`
- `genai_tk/extra/structured/commands_linkml.py`
- `genai_tk/workflow/prefect/flows/linkml_flow.py`

## Code Map

| Concern | Paths |
|---|---|
| Contract & SchemaView | `genai_tk/extra/structured/linkml_contract.py` |
| Static Validator | `genai_tk/extra/structured/linkml_validator.py` |
| Cross-Schema CURIE Alignment | `genai_tk/extra/structured/linkml_alignment.py` |
| `linkml-map` Adapter & Validator | `genai_tk/extra/structured/linkml_map_adapter.py` |
| Processor & Recovery | `genai_tk/extra/structured/linkml_processor.py` |
| Configuration Model | `genai_tk/extra/structured/config.py` |
| CLI Commands (`cli linkml`) | `genai_tk/extra/structured/commands_linkml.py` |
| Workflow Flow | `genai_tk/workflow/prefect/flows/linkml_flow.py` |
| Unit Tests | `tests/unit_tests/extra/test_linkml_contract.py`, `tests/unit_tests/extra/test_linkml_alignment.py`, `tests/unit_tests/extra/test_linkml_map_commands.py`, `tests/unit_tests/extra/test_pydantic_processor.py`, `tests/unit_tests/workflow/prefect/flows/test_structured_flow.py` |
| Integration Tests | `tests/integration_tests/test_commands_structured.py` |

## Key Patterns

1. **LinkML as Schema Authority**:
   LinkML YAML files define classes, slots, ranges, and enums with permissible-value descriptions.
2. **Build-Time Pydantic Generation**:
   Generate Pydantic v2 code with `cli linkml generate <schema.yaml> --out <target.py>`. Never hand-edit generated models.
   Generated frozen `LinkMLMeta.root` carries a targeted ty annotation for its
   upstream mutable base field; drift checks normalize that annotation only.
3. **CI Drift Detection**:
   Verify generated code matches schema via `cli linkml validate-drift <schema.yaml> <target.py>` or `just linkml-validate-drift`.
4. **LinkML Processor**:
   - `LinkMLProcessor` invokes LangChain chat models via `llm.with_structured_output(model, include_raw=True)`.
   - Configure package-local schemas and prompts as `package:<importable-package>/<resource-path>`; `resolve_linkml_contract()` and `LinkMLContract` resolve these independently of CWD.
   - Set `use_configured_llm_cache=True` to pass the merged `llm.cache` method explicitly to `LlmFactory`; default behavior continues to use the global cache.
   - Leave `kvstore_id` disabled for mutable document/section inputs unless its cache key is extended to fingerprint content, prompt, model, and schema.
   - Fast path returns validated parsed model.
   - Recovery path uses `json_repair` in schema mode on malformed or truncated raw JSON.
   - Strict fallback prompts with JSON Schema for models without native structured output.
   - Model capability checks query `models.dev` (via `LlmFactory.info.profile`) for PDF/vision input modalities.
5. **Neutral Documentation & Glossaries**:
   `LinkMLContract` extracts `SchemaDocumentation` and formats compact enum glossaries (`get_enum_glossary()`) for prompts so permissible-value descriptions are never lost.
6. **Manifest Caching**:
   `ManifestCache` checks source file content hash, schema/import closure hash, prompt template hash, model ID, and pipeline version.
7. **Cross-Schema CURIE Alignment (`linkml_alignment.py`)**:
   `validate_alignment(app_schemas, reference_schema)` verifies `class_uri`, `slot_uri`, `*_mappings`, enum `meaning`, and `ontology_counterpart` against a compiled reference ontology (`cli linkml check-alignment` or `--reference/-r` on `check` / `validate`).
   Pass a single path or a read-only sequence of string/`Path` paths. Keyed and list-form enum values preserve meanings and deprecation metadata during alignment.
8. **Declarative Transformations (`linkml_map_adapter.py`)**:
   `build_object_transformer()` and `validate_map_spec_file()` wrap `linkml-map`'s `ObjectTransformer`, resolving relative `source_schema`/`target_schema` paths, materializing `copy_directives` (`copy_all`, `include`, `exclude`), and registering `ctx` as a safe expression function (`cli linkml map-check` / `map-data`).
   Expand directives only on loaded `TransformationSpecification`/`SchemaView` instances; nullable derivation collections are initialized as empty collections before adding pass-through fields.

## Commands

```bash
# Run extraction on a single input
uv run cli linkml run resume -i "John Smith; SW engineer"

# Batch extract from files
uv run cli linkml extract ./docs ./output --config resume

# Code generation, preflight, alignment & drift check
uv run cli linkml check schema.yaml --reference standard.yaml --strict
uv run cli linkml check-alignment schema.yaml --reference standard.yaml --strict
uv run cli linkml generate schema.yaml --out generated.py
uv run cli linkml validate-drift schema.yaml generated.py

# Validate & test linkml-map specs
uv run cli linkml map-check transform.map.yaml --strict
uv run cli linkml map-data transform.map.yaml data.json -s Source -t Target --out out.json

# Inspect schema documentation, glossary & prompt guidance
uv run cli linkml show-docs schema.yaml
uv run cli linkml show-glossary schema.yaml
uv run cli linkml show-prompt schema.yaml

# Run tests
uv run pytest tests/unit_tests/extra/test_linkml_contract.py tests/unit_tests/extra/test_linkml_alignment.py tests/unit_tests/extra/test_linkml_map_commands.py tests/unit_tests/extra/test_pydantic_processor.py
```

## Avoid

- Never import `genai-graph` inside `genai-tk`.
- Do not generate Python dynamically at runtime; use build-time generation.
- Do not let LLM hallucinate enums without providing the LinkML enum glossary in the prompt.
- Do not assume all providers accept raw PDF files; rely on `models.dev` capability checks.
