# LinkML-Based LLM Structured Extraction: Technical Audit, Verification & Recommendations

**Scope**: Critical code analysis of the LinkML extraction stack in `genai-tk` (`linkml` 1.12.1, `pydantic` 2.14.3, `json-repair` 0.64.9, `langchain-openai` 1.7.4) and its pilot deployment in `scnf-mistral` (`railway.yaml`).  
**Test Model**: `linkml_test` alias (`glm5.6flash@openrouter` → `z-ai/glm-5.3-flash@openrouter`).

---

## 1. Executive Summary

Migrating structured extraction from BAML to **LinkML + Pydantic v2 + LangChain `with_structured_output`** replaces a proprietary DSL/runtime with an open semantic modeling standard that directly unifies extraction schemas, Knowledge Graph contracts, and documentation.

However, our critical audit revealed **two distinct classes of risk**:

1. **LinkML → Pydantic → JSON Schema impedance mismatches** (confirmed against the [LinkML Generator Feature Dashboard](https://linkml.io/linkml/generators/dashboard.html), where the Pydantic generator scores **47% full / 52% partial** across the 66 compliance suites):
   - Multivalued identified classes without `inlined_as_list: true` silently emit `dict[str, Union[str, Child]]`, causing LLMs to return **plain strings instead of objects** with zero validation error.
   - Enum-level `is_a:` / `inherits:` **silently drops parent permissible values** in LinkML 1.12 `PydanticGenerator` and `SchemaView.induced_enum()`.
   - Dynamic enums (`reachable_from`, `matches`, `concepts`) **silently degrade to unconstrained `class X(str): pass`**.
   - JSON Schema `enum: [...]` strips all permissible-value descriptions, aliases, ontology `meaning` CURIEs, and `is_a` taxonomy hierarchy.
2. **Implementation gaps in the initial `genai-tk` LinkML pipeline** — **8 concrete bugs/gaps** were identified and fixed during this audit, backed by a new preflight validator (`cli linkml check`), a new authoring skill (`linkml-schema-authoring/SKILL.md`), 58 deterministic unit/CLI tests, and 10 live LLM tests passing against `linkml_test` (`glm5.6flash@openrouter`).

---

## 2. Pipeline Architecture & Where Things Can Break

```text
LinkML YAML (.yaml)
   │
   ├──► [1] cli linkml check (linkml_validator.py)   ← NEW preflight gate
   │
   ├──► [2] PydanticGenerator ──► Generated Pydantic v2 (.py)
   │          └─ Risk: dict-inlining, dropped enum inheritance, dynamic enum → str,
   │                   linkml_meta JSON Schema bloat, Optional[list] = None
   │
   ├──► [3] LinkMLContract ──► Prompt Enrichment
   │          ├─ get_slot_prompt_guidance()  (OntoGPT class/slot annotations, recursive)
   │          └─ get_enum_glossary(root_class=...)  (root-scoped taxonomy tree + aliases)
   │
   └──► [4] LinkMLProcessor / linkml_extract()
              ├─ Fast path: llm.with_structured_output(model, include_raw=True)
              ├─ Recovery path: <think> strip → json_repair(schema=model_json_schema())
              ├─ Runtime fallback: provider 400/rejection → prompt JSON Schema + json_repair
              └─ Retry loop: validation error feedback appended on attempt > 0
```

---

## 3. Critical Code Audit: Issues Found & Fixed

| # | Location | Issue Found | Impact | Fix Applied |
|---|---|---|---|---|
| 1 | `linkml_contract.py` (`get_schema_documentation`) | Permissible values without `description`/`title` were silently dropped (`if pv_desc:`). | Undescribed enum values vanished from docs and glossaries. | Preserve all PVs (`""` when undescribed); capture `hierarchy` (`is_a`), `aliases`, `meanings`, and `is_dynamic`. |
| 2 | `linkml_contract.py` (`get_enum_glossary`) + `linkml_processor.py` | Glossary dumped **all** enums in the entire schema regardless of target `root_class`, and ignored `is_a` taxonomy hierarchy / `aliases` / `meaning`. | Multi-view schemas (e.g. `railway.yaml`: `VueW8Pose` only uses 3 of 10+ enums) wasted tokens and confused the LLM. | Added `get_reachable_classes()` / `get_reachable_enums()`, `root_class` scoping, indented taxonomy tree rendering, and alias/meaning formatting. |
| 3 | `linkml_contract.py` (`get_slot_prompt_guidance`) | Only inspected slots of the root class; ignored nested classes, class-level `prompt` / `prompt.skip` / `prompt.note`, and native LinkML `examples:`. | OntoGPT annotations on child classes (e.g. `DeliveryNoteLine`) were completely lost. | Recursive BFS traversal across reachable classes with cycle guard; full class & slot OntoGPT support + native `examples:` fallback. |
| 4 | `linkml_contract.py` (`closure_hash`) | Only hashed 1-level direct local imports. | Editing a 2nd-level imported schema (`A → B → C`) did not invalidate `ManifestCache`. | Recursive transitive import walk with visited guard. |
| 5 | `linkml_flow.py` (`compute_code_version`) | Hashed `prompt.encode("utf-8")` (the **file path string**) instead of the prompt file's content. | Editing `prompts/vue_w8_pose.md` never invalidated `ManifestCache`! | Resolve file path via `_safe_resolve_file()` and hash file bytes when a file exists. |
| 6 | `linkml_processor.py` (`extract_json_from_raw`) | Did not strip `<think>...</think>` reasoning blocks emitted by reasoning models (GLM-5, DeepSeek-R1, Qwen). | `json_repair` could choke on braces inside `<think>` blocks. | Added `_strip_think_blocks()` before JSON extraction/repair. |
| 7 | `linkml_processor.py` (`linkml_extract`) | (a) Runtime provider rejection of `with_structured_output` (e.g. HTTP 400 `response_format`) retried the same failing call instead of falling back; (b) fallback path silently dropped `schema_instruction` for multimodal (`list[dict]`) PDF/vision messages; (c) retries sent identical prompt with no validation error feedback. | Unnecessary failures on strict providers, broken fallback for PDFs, and blind retries. | Added runtime rejection detection → automatic fallback to JSON schema prompt; multimodal-safe `_append_instruction_to_messages()`; concise validation error feedback on retries. |
| 8 | `linkml_contract.py` (`check_drift`) | Did not expose `empty_list_for_multivalued_slots` parameter. | Drift checks couldn't match models generated with `empty_list_for_multivalued_slots=True`. | Threaded `empty_list_for_multivalued_slots` through `check_drift()` and `validate_drift()`. |

---

## 4. Deep Dive: Enumerations, Taxonomies & Structured Output

Enumerations and taxonomies are the single highest-leverage — and most error-prone — aspect of LinkML-driven LLM extraction:

### 4.1 JSON Schema Strips Permissible-Value Semantics (Empirically Verified)
When Pydantic generates JSON Schema for `class IncidentCode(str, Enum)`, it emits only:
```json
{"enum": ["INC_A1", "INC_B2", "INC_C3", "INC_D4"], "type": "string"}
```
All `description`, `aliases`, `meaning`, and `is_a` metadata are **completely absent**. In our live experiment with `glm5.6flash@openrouter` on a switch-jamming incident:
- **Without LinkML enum glossary**: LLM guessed `INC_A1` (first value — wrong).
- **With LinkML enum glossary**: LLM selected `INC_C3` (*"Switch / turnout mechanical jamming"* — exact match).

### 4.2 Silent LinkML 1.12 Enum Footguns (Now Blocked by `cli linkml check`)
1. **Enum-level `is_a:` / `inherits:`** (`ENUM_INHERITANCE_DROPPED`): Both `PydanticGenerator` and `SchemaView.induced_enum()` in LinkML 1.12.1 silently drop parent permissible values. Always declare all permissible values explicitly in each static enum.
2. **Dynamic enums (`reachable_from`, `matches`, `concepts`)** (`DYNAMIC_ENUM_UNCONSTRAINED`): `PydanticGenerator` emits `class DynamicEnum(str): pass` — zero validation and empty glossary. Materialize static `permissible_values` for LLM extraction.
3. **Permissible-value `is_a` taxonomies**: `PydanticGenerator` flattens them into a flat `str, Enum`, which is fine for JSON Schema constraint enforcement, **provided** `LinkMLContract.get_enum_glossary()` renders the indented parent → child tree plus `aliases` and `meaning` in the prompt (now implemented and verified live!).
4. **Non-standard value strings** (spaces, hyphens, leading digits): `PydanticGenerator` sanitizes Python member names (`in_progress`, `non_compliant`, `number_1st_priority`) while keeping exact JSON strings (`"in progress"`, `"non-compliant"`, `"1st_priority"`). Works cleanly with `glm5.6flash@openrouter`, though `UPPER_SNAKE_CASE` keys remain cleaner.
5. **Large taxonomies (> 50 values)**: Tested cleanly up to 32 values with `glm5.6flash@openrouter`, but above ~50–100 values:
   - Prompt token cost grows linearly with glossary size.
   - Constrained-decoding providers (OpenAI, Gemini, Anthropic) can hit grammar compilation state limits.
   - **Recommended scaling pattern**: two-stage extraction (coarse top-level enum first, then leaf enum scoped to the chosen branch) or hybrid RAG-assisted candidate retrieval + constrained selection over top-K candidates.

---

## 5. OntoGPT-Style Prompt Guidance

`genai-tk` adopts OntoGPT's convention of colocating extraction instructions inside LinkML `annotations` rather than duplicating field rules in separate prompt files:

- **Supported keys**: `prompt`, `prompt.examples`, `prompt.note`, `prompt.skip` (on both **classes** and **slots**), plus native LinkML `slot.examples`.
- **Recursive resolution**: `LinkMLContract.get_slot_prompt_guidance(root_class)` now walks all reachable nested classes in BFS order, emitting `#### ClassName` sections when child classes also carry annotations.
- **Preview tool**: `uv run cli linkml show-prompt <schema.yaml> [--root-class ...]` prints the exact `### Field Extraction Guidance` and root-scoped `### Allowed Values and Descriptions` blocks that `LinkMLProcessor` appends to the prompt.
- **Typo detection**: `cli linkml check` warns on common mistyped keys (`prompt_examples`, `prompt_skip`, `prompts`, `prompt_note`).

---

## 6. Verification & Live Test Results (`linkml_test` = `glm5.6flash@openrouter`)

All tests were executed against the new configurable `linkml_test` alias in `config/app_conf.yaml` (resolving to `z-ai/glm-5.3-flash@openrouter`, overridable via `LINKML_TEST_LLM` env var):

- **Unit & CLI tests (`genai-tk`)**: **58 / 58 passed** (`test_linkml_validator.py`, `test_linkml_contract.py`, `test_pydantic_processor.py`, `test_structured_flow.py`, `test_commands_structured.py`).
- **Live LLM integration suite (`test_linkml_llm_extraction.py`)**: **10 / 10 passed**:
  1. Flat model (`Resume`)
  2. Nested multilingual model (French `DeliveryNote` + `DeliveryNoteLine`)
  3. Opaque enum code disambiguation via glossary (`INC_C3`)
  4. Hierarchical taxonomy (`is_a` tree + `aliases` + `meaning` → exact leaf `CATENARY_WIRE` & `AUTH_SERVICE`)
  5. Non-standard enum values (`non-compliant`)
  6. Multivalued enum list + nullable optional enum (`{SCHEDULE, BUDGET}`, `escalation=None`)
  7. Large 32-class taxonomy (`CAT_30`)
  8. OntoGPT class + nested slot prompt annotations (hardware-only filtering + uppercase-hyphen normalization)
  9. Polymorphic `abstract` + `designates_type: true` union (`CommandStep | WaitStep`)
  10. Typed slots & constraints (`date`, `Decimal`, `minimum_value`/`maximum_value`, `pattern`)
- **Downstream `scnf-mistral` validation**:
  - `cli linkml check scnf_mistral/schema/railway.yaml --root-class VueDiagrammePCD` → **0 errors, 0 warnings** (11 classes, 7 enums).
  - `cli linkml check scnf_mistral/schema/railway.yaml --root-class VueW8Pose` → **0 errors, 0 warnings** (5 classes, 3 enums).
  - Existing `scnf-mistral` LinkML & parity tests: **12 / 12 passed**.
- **Downstream `rfq-analyst` migration & Alko validation**:
  - Migrated `requirement_extraction` (`RequirementExtractionBatch`) and `contract_ru_extraction` (`RUExtractionBatch`, unifying overlapping country enums into `DeliveryCountry` and adding missing two-stage `OffshoreLocationAssessment` attributes) to LinkML (`0 errors, 0 warnings, 0 infos`, zero drift, **272 / 272** unit tests passing).
  - Uncovered and fixed a critical provider rejection where Anthropic, Bedrock, Azure, and Vertex AI rejected LinkML's `json_schema_extra={"linkml_meta": ...}` inside `Optional` (`anyOf`) fields with HTTP 400 (`output_config.format.schema: For 'anyOf', 'linkml_meta' is not supported`). Fixed via `clean_json_schema()` + `_get_clean_schema_model()` in `linkml_processor.py`.
  - Added `template_vars` (`{{ key }}` substitution + cache-key hashing + `cli linkml run --var KEY=VALUE`) to `LinkMLProcessor` for multi-parameter extraction prompts.
  - **Live Alko comparison (LinkML vs BAML on 70 candidate sections / 19,702 chars)**:
    - `glm5.6flash@openrouter` (`linkml_test`): **51 discrete requirements**, **125 quantitative domain facts** (vs 100 in BAML), **64/64 (100%)** exact Document Graph `[hash::seq]` section IDs and valid filenames cited, **93% Jaccard section overlap** with BAML.
    - `claude-haiku@openrouter` (`cheap_model`, SLA focus): **65 discrete requirements**, **66/66 (100%)** exact Document Graph section IDs and valid filenames cited, **100% Jaccard section overlap** with BAML.

---

## 7. Recommendations & Points of Attention

### High Priority (Short Term)
1. *(Implemented)* **`linkml_meta` stripped from JSON Schemas sent to LLMs**: `clean_json_schema()` and `_get_clean_schema_model()` in `linkml_processor.py` now strip `linkml_meta` across native `with_structured_output()`, `json_repair` schema mode, and JSON Schema prompt fallback, preventing Anthropic/Bedrock/Azure/Vertex HTTP 400 rejections and saving schema tokens.
2. **Add `cli linkml check --strict` to CI** (`genai-tk`, `scnf-mistral`, and `rfq-analyst` `justfile` / GitHub Actions) alongside `cli linkml validate-drift` (already wired in `rfq-analyst` `justfile`).
3. **Standardize post-extraction referential integrity**: Because Pydantic does not validate `inlined: false` foreign-key IDs or `unique_keys`, generalize `scnf_mistral/schema/compare.py:validate_referential_integrity` into a reusable `LinkMLContract.validate_references(instance)` helper in `genai-tk` using `SchemaView` `identifier` metadata!
4. **Update `scnf-mistral/scnf_mistral/schema/railway.yaml` prompts**: Now that `LinkMLProcessor` automatically scopes `get_enum_glossary(root_class=...)` and supports recursive OntoGPT annotations, review `scnf_mistral/schema/prompts/*.md` to remove any duplicated enum lists and keep prompts DRY.

### Medium Priority (Scaling & BAML Retirement)
5. **Two-stage / retrieval-backed taxonomy grounding**: When migrating schemas with >50 enum values or external ontologies (SKOS/OWL/OBO), implement an optional `DynamicEnumGrounder` that retrieves top-K candidate concepts and constrains the LLM via a dynamically created `Literal[...]` or validates post-extraction.
6. **Provider capability matrix for structured output**: `models_dev.json` tracks `structured_output` and `tool_call`. Extend `LinkMLProcessor` to inspect `LlmFactory.info.profile.structured_output` and choose `method="json_schema"` vs `method="function_calling"` vs prompt fallback proactively instead of waiting for a runtime 400 error.
7. **Complete BAML deprecation**: Once `ekg-atos` and `scnf-mistral` workflows default exclusively to LinkML (`railway_flow.py` still defaults to BAML routes), remove `baml-py` from core/optional extras and archive `docs/baml.md`.
