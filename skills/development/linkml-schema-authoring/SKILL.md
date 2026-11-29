---
name: linkml-schema-authoring
description: Author LinkML YAML schemas optimized for Pydantic v2 code generation and LLM structured extraction in genai-tk, including OntoGPT prompt annotations, static enums, hierarchical taxonomies, and preflight validation.
---

# Authoring LinkML Schemas for LLM Structured Extraction

Use this skill whenever creating or modifying a LinkML `.yaml` schema that will be compiled to Pydantic v2 via `cli linkml generate` and extracted by an LLM via `LinkMLProcessor`.

> Grounded in the [LinkML Generator Feature Dashboard](https://linkml.io/linkml/generators/dashboard.html) (Pydantic generator coverage: 47% full / 52% partial) and empirical LLM structured-output testing in `genai-tk`.

---

## 1. Mandatory Boilerplate

Every extraction schema must declare `id`, `name`, `imports: [linkml:types]`, `default_range: string`, and mark the primary extraction class with `tree_root: true`:

```yaml
id: https://example.org/my_domain/my_schema
name: my_schema
description: Concise domain description.
imports:
  - linkml:types
prefixes:
  my_dom: https://example.org/my_domain/
  linkml: https://w3id.org/linkml/
default_prefix: my_dom
default_range: string
```

---

## 2. Feature Compatibility Matrix (Pydantic v2 + LLM Structured Output)

| Status | LinkML Feature | Guidance |
|---|---|---|
| ✅ Safe | `classes`, `attributes`, `required`, `description`, `title` | Always add clear `description` on every class, slot, and enum value. |
| ✅ Safe | `multivalued: true` + `inlined_as_list: true` | **Mandatory** for embedded lists of objects (generates `list[Child]`). |
| ✅ Safe | `inlined: false` on class with `identifier: true` | Generates `str` / `list[str]` foreign-key ID references (great for graphs). Validate referential integrity post-extraction. |
| ✅ Safe | Static `enums` with `permissible_values` | Always describe every value; `LinkMLContract` injects a scoped Markdown glossary into the prompt because JSON Schema strips value descriptions. |
| ✅ Safe | Permissible-value taxonomy (`is_a`, `aliases`, `meaning`) | Preserved by `LinkMLContract.get_enum_glossary()` as an indented tree with aliases and ontology CURIEs. |
| ✅ Safe | OntoGPT annotations (`prompt`, `prompt.examples`, `prompt.note`, `prompt.skip`) | Extracted recursively across root + nested classes into `### Field Extraction Guidance`. |
| ✅ Safe | Primitive ranges (`string`, `integer`, `float`, `boolean`, `date`, `datetime`) | Standard JSON Schema types. |
| ⚠️ Caveat | `decimal` | Generates `anyOf: [number, string]`; prefer `float` or `string` if a strict provider rejects it. |
| ⚠️ Caveat | `pattern`, `minimum_value`, `maximum_value` | Enforced by Pydantic at validation time, but often ignored by LLM strict-mode grammars. Always pair with `annotations: { prompt: ..., prompt.examples: ... }`. |
| ⚠️ Caveat | `abstract: true` + `is_a` polymorphism | Generates `Union[SubA, SubB]`. Always add a `designates_type: true` discriminator slot on the abstract base class. |
| ⚠️ Caveat | Recursive classes (`Node.children -> Node`) | Generates recursive `$ref`; some strict-mode providers reject it. Test with your target model or flatten with `inlined: false` IDs. |
| ⚠️ Caveat | Optional `multivalued: true` (without `required: true`) | Generates `Optional[list[T]] = None` by default. Set `required: true` if an empty list `[]` is always expected. |
| ⚠️ Caveat | Large enums (> 50 permissible values) | Bloats prompt tokens and risks grammar limits. Split into two-stage hierarchical classification or retrieval-assisted grounding. |
| ❌ Avoid | `multivalued: true` + `inlined: true` (WITHOUT `inlined_as_list: true`) on a class with `identifier: true` | **CRITICAL BUG TRAP**: PydanticGenerator emits `dict[str, Union[str, Child]]`. LLMs silently return plain strings instead of objects AND strict JSON Schema rejects `additionalProperties`. Always use `inlined_as_list: true` or `inlined: false`. |
| ❌ Avoid | Dynamic enums (`reachable_from`, `matches`, `concepts`, `minus`) | PydanticGenerator silently emits an unconstrained `class X(str): pass`. Materialize static `permissible_values` instead. |
| ❌ Avoid | Enum-level `is_a:` or `inherits:` | LinkML 1.12 `PydanticGenerator` and `SchemaView.induced_enum()` **silently drop** all parent permissible values! Declare all permissible values explicitly in each enum. |
| ❌ Avoid | `all_of`, `none_of`, `exactly_one_of`, `rules`, `classification_rules`, `unique_keys` | Ignored or only partially implemented by PydanticGenerator. Enforce cross-field and uniqueness constraints in post-extraction Python validation. |

---

## 3. Enumerations & Taxonomies Pattern

Because JSON Schema `enum: [...]` strips all permissible-value descriptions, aliases, and hierarchy, `LinkMLProcessor` automatically appends a **root-scoped enum glossary** built by `LinkMLContract.get_enum_glossary(root_class=...)`.

Write enums with rich `description`, optional `is_a` hierarchy, `aliases`, and ontology `meaning`:

```yaml
enums:
  FaultTaxonomy:
    description: Hierarchical fault category. Always pick the most specific applicable leaf value.
    permissible_values:
      INFRASTRUCTURE:
        description: Physical track or civil infrastructure defect.
        meaning: my_dom:INFRA
      POWER_SUPPLY:
        is_a: INFRASTRUCTURE
        description: Electrical power distribution failure.
      CATENARY_WIRE:
        is_a: POWER_SUPPLY
        description: Overhead contact wire breakage or tension loss.
        aliases:
          - overhead line
          - OCL
      UNKNOWN:
        description: Fault category not stated in the source document.
```

Rules for enums:
1. Prefer `UPPER_SNAKE_CASE` keys unless exact external strings (with spaces/hyphens) are mandated.
2. Always include a fallback value (`UNKNOWN` / `OTHER` / `NON_PRECISE`) when the source document may omit the attribute and the slot is `required: true`.
3. Every permissible value **must** have a concise `description` — especially opaque codes (`INC_A1`, `CAT_30`).
4. Never use enum-level `is_a:` / `inherits:` or dynamic `reachable_from:` in extraction schemas.

---

## 4. OntoGPT-Style Prompt Annotations

Guide LLM extraction directly inside the schema using OntoGPT-compatible `annotations` (extracted recursively across root and nested classes by `LinkMLContract.get_slot_prompt_guidance()`):

| Annotation Key | Scope | Purpose |
|---|---|---|
| `prompt` | Class or Slot | Explicit extraction or normalization rule for the LLM. |
| `prompt.examples` | Slot | Concrete formatted examples (e.g. `"INV-0042, INV-1099"`). |
| `prompt.note` | Class or Slot | Edge-case disambiguation or exclusion note. |
| `prompt.skip` | Class or Slot | Set to `true` to exclude an internal/computed field or class from prompt guidance. |

Native LinkML `examples:` (`- value: ... / description: ...`) are also surfaced automatically when `prompt.examples` is not set.

```yaml
classes:
  LineItem:
    annotations:
      prompt: "Extract one entry per physical hardware item; ignore subtotals, tax, and shipping rows."
    attributes:
      sku:
        required: true
        pattern: "^[A-Z]{2,4}-[0-9]{2,4}$"
        annotations:
          prompt: "Normalize product code to UPPERCASE with hyphen."
          prompt.examples: "ART-001, SKU-99"
      internal_seq:
        annotations:
          prompt.skip: true

  DeliveryNote:
    tree_root: true
    annotations:
      prompt: "Extract header metadata and all physical line items from the delivery note."
    attributes:
      delivery_note_number:
        required: true
        annotations:
          prompt: "Unique delivery note number from the document header."
          prompt.note: "Strip leading '#' or 'N°' prefixes."
      lines:
        range: LineItem
        multivalued: true
        inlined_as_list: true
        required: true
```

---

## 5. Mandatory Verification Workflow

After writing or editing a LinkML schema, always run all four steps:

```bash
# 1. Preflight-check for PydanticGenerator & LLM structured-output pitfalls (fails on errors)
uv run cli linkml check schema/my_schema.yaml --strict

# 2. Preview the exact OntoGPT guidance + scoped enum glossary sent to the LLM
uv run cli linkml show-prompt schema/my_schema.yaml

# 3. Generate Pydantic v2 models at build time (never hand-edit generated files)
uv run cli linkml generate schema/my_schema.yaml --out my_pkg/generated/my_schema.py

# 4. Verify zero drift between YAML schema and generated Python
uv run cli linkml validate-drift schema/my_schema.yaml my_pkg/generated/my_schema.py
```
