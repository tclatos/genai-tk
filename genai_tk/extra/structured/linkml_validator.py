"""Preflight validator for LinkML schemas used with Pydantic v2 and LLM structured output.

Inspects a LinkML schema against known limitations of LinkML's ``PydanticGenerator``
(see https://linkml.io/linkml/generators/dashboard.html) and LLM structured-output
backends (OpenAI/OpenRouter strict JSON Schema, tool calling, enum glossaries).
"""

from __future__ import annotations

import re
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from genai_tk.config_mgmt.features import require_feature
from genai_tk.extra.structured.exceptions import LinkMLSchemaNotFoundError

require_feature("linkml", context="genai_tk.extra.structured.linkml_validator")

from linkml.generators.pydanticgen import PydanticGenerator  # noqa: E402
from linkml_runtime.utils.schemaview import SchemaView  # noqa: E402

_PYTHON_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_KNOWN_PROMPT_ANNOTATION_KEYS = {"prompt", "prompt.examples", "prompt.skip", "prompt.note"}
_SUSPECT_PROMPT_KEYS = {"prompts", "prompt_examples", "prompt_skip", "prompt_note", "prompt.example"}


class ValidationSeverity(str, Enum):
    """Severity of a LinkML preflight validation finding."""

    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


class ValidationIssue(BaseModel):
    """A single preflight finding on a LinkML schema."""

    code: str = Field(..., description="Machine-readable rule code (e.g. INLINED_AS_DICT)")
    severity: ValidationSeverity
    element: str = Field(..., description="Schema element path (e.g. 'Container.items' or 'enum:Status')")
    message: str
    suggestion: str | None = None


class LinkMLValidationReport(BaseModel):
    """Result of validating a LinkML schema for Pydantic + LLM structured extraction."""

    schema_path: str
    root_class: str | None = None
    checked_classes: list[str] = Field(default_factory=list)
    checked_enums: list[str] = Field(default_factory=list)
    issues: list[ValidationIssue] = Field(default_factory=list)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == ValidationSeverity.ERROR]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == ValidationSeverity.WARNING]

    @property
    def infos(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == ValidationSeverity.INFO]

    @property
    def is_valid(self) -> bool:
        """True if no ERROR-severity issues were found."""
        return len(self.errors) == 0

    @property
    def is_strict_valid(self) -> bool:
        """True if neither ERROR nor WARNING issues were found."""
        return len(self.errors) == 0 and len(self.warnings) == 0

    def format_text(self) -> str:
        """Render a human-readable summary of all findings."""
        header = f"LinkML Preflight Check: {self.schema_path}"
        if self.root_class:
            header += f" (root: {self.root_class})"
        lines = [
            header,
            f"Checked {len(self.checked_classes)} class(es), {len(self.checked_enums)} enum(s) — "
            f"{len(self.errors)} error(s), {len(self.warnings)} warning(s), {len(self.infos)} info(s)",
        ]
        for issue in self.issues:
            tag = issue.severity.value.upper()
            lines.append(f"  [{tag}] {issue.code} ({issue.element}): {issue.message}")
            if issue.suggestion:
                lines.append(f"    -> Suggestion: {issue.suggestion}")
        return "\n".join(lines)


def _get_annotation_keys(annotations: Any) -> list[str]:
    if not annotations:
        return []
    if hasattr(annotations, "keys"):
        return [str(k) for k in annotations.keys()]
    if hasattr(annotations, "_as_dict"):
        return [str(k) for k in annotations._as_dict.keys()]
    return []


def _class_has_identifier_or_key(sv: SchemaView, class_name: str) -> bool:
    for slot in sv.class_induced_slots(class_name):
        if getattr(slot, "identifier", False) or getattr(slot, "key", False):
            return True
    return False


def _collect_reachable(
    sv: SchemaView,
    root_class: str | None,
) -> tuple[list[str], list[str], list[tuple[str, str]]]:
    """Collect classes, enums, and recursive cycles reachable from root_class (or all if None)."""
    all_classes = sv.all_classes()
    all_enums = sv.all_enums()

    if not root_class or root_class not in all_classes:
        return sorted(all_classes.keys()), sorted(all_enums.keys()), []

    visited_classes: list[str] = []
    visited_set: set[str] = set()
    reachable_enums: set[str] = set()
    cycles: list[tuple[str, str]] = []

    def _visit(cls_name: str, stack: set[str]) -> None:
        if cls_name in visited_set:
            return
        visited_set.add(cls_name)
        visited_classes.append(cls_name)
        stack.add(cls_name)

        # Also include concrete subclasses if this class is referenced polymorphically
        for desc in sv.class_descendants(cls_name):
            if desc != cls_name and desc not in visited_set:
                _visit(desc, set(stack))

        for slot in sv.class_induced_slots(cls_name):
            ranges_to_check: list[str] = []
            if slot.range:
                ranges_to_check.append(str(slot.range))
            for expr in getattr(slot, "any_of", None) or []:
                if getattr(expr, "range", None):
                    ranges_to_check.append(str(expr.range))

            for r in ranges_to_check:
                if r in all_enums:
                    reachable_enums.add(r)
                elif r in all_classes:
                    if r in stack:
                        cycles.append((f"{cls_name}.{slot.name}", r))
                    elif r not in visited_set:
                        _visit(r, set(stack))

        stack.discard(cls_name)

    _visit(root_class, set())
    return visited_classes, sorted(reachable_enums), cycles


def _find_json_schema_dict_additional_properties(
    node: Any,
    path: str = "",
) -> list[str]:
    """Find JSON Schema paths with object-typed additionalProperties (non-boolean)."""
    found: list[str] = []
    if isinstance(node, dict):
        add_props = node.get("additionalProperties")
        if isinstance(add_props, dict):
            found.append(path or "<root>")
        for k, v in node.items():
            if k == "additionalProperties":
                continue
            child_path = f"{path}.{k}" if path else str(k)
            found.extend(_find_json_schema_dict_additional_properties(v, child_path))
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            found.extend(_find_json_schema_dict_additional_properties(item, f"{path}[{idx}]"))
    return found


def validate_linkml_for_extraction(
    schema_path: Path | str,
    root_class: str | None = None,
    *,
    check_pydantic_generation: bool = True,
    max_enum_values_warning: int = 50,
    extra_fields: str = "forbid",
    empty_list_for_multivalued_slots: bool = False,
) -> LinkMLValidationReport:
    """Validate a LinkML schema for compatibility with Pydantic v2 + LLM structured output.

    Args:
        schema_path: Path to the LinkML YAML file.
        root_class: Optional target root class name. Auto-detected from ``tree_root: true`` if omitted.
        check_pydantic_generation: If True, compile generated Pydantic code and inspect ``model_json_schema()``.
        max_enum_values_warning: Warn when a static enum exceeds this many permissible values.
        extra_fields: Pydantic ``extra`` mode used when checking code generation.
        empty_list_for_multivalued_slots: Whether generated multivalued optional slots default to ``[]``.

    Returns:
        A ``LinkMLValidationReport`` with categorized errors, warnings, and informational findings.
    """
    resolved_path = Path(schema_path).resolve()
    if not resolved_path.exists():
        raise LinkMLSchemaNotFoundError(str(resolved_path))

    issues: list[ValidationIssue] = []

    try:
        sv = SchemaView(str(resolved_path))
    except Exception as exc:
        issues.append(
            ValidationIssue(
                code="SCHEMA_LOAD_ERROR",
                severity=ValidationSeverity.ERROR,
                element=str(resolved_path.name),
                message=f"Failed to load LinkML schema: {exc}",
                suggestion="Verify YAML syntax and LinkML metamodel keywords.",
            )
        )
        return LinkMLValidationReport(schema_path=str(resolved_path), root_class=root_class, issues=issues)

    all_classes = sv.all_classes()
    all_enums = sv.all_enums()

    # 1. Root class checks
    effective_root = root_class
    if effective_root is None:
        tree_roots = [name for name, c in all_classes.items() if getattr(c, "tree_root", False)]
        if not tree_roots:
            issues.append(
                ValidationIssue(
                    code="NO_TREE_ROOT",
                    severity=ValidationSeverity.WARNING,
                    element="schema",
                    message="No class is marked with 'tree_root: true' and no root_class was specified.",
                    suggestion="Mark the primary extraction class with 'tree_root: true' or pass root_class explicitly.",
                )
            )
        else:
            effective_root = tree_roots[0]
            if len(tree_roots) > 1:
                issues.append(
                    ValidationIssue(
                        code="MULTIPLE_TREE_ROOTS",
                        severity=ValidationSeverity.INFO,
                        element="schema",
                        message=f"Multiple classes have 'tree_root: true': {tree_roots}. Using '{effective_root}'.",
                        suggestion="Specify root_class explicitly in config when a schema defines multiple extraction views.",
                    )
                )
    elif effective_root not in all_classes:
        issues.append(
            ValidationIssue(
                code="MISSING_ROOT_CLASS",
                severity=ValidationSeverity.ERROR,
                element=effective_root,
                message=f"Specified root class '{effective_root}' does not exist in schema.",
                suggestion=f"Available classes: {sorted(all_classes.keys())}",
            )
        )
        return LinkMLValidationReport(schema_path=str(resolved_path), root_class=effective_root, issues=issues)

    if effective_root and getattr(all_classes[effective_root], "abstract", False):  # ty: ignore[invalid-argument-type]
        issues.append(
            ValidationIssue(
                code="ABSTRACT_ROOT_CLASS",
                severity=ValidationSeverity.ERROR,
                element=effective_root,
                message=f"Root class '{effective_root}' is marked 'abstract: true'.",
                suggestion="Use a concrete class as the extraction root.",
            )
        )

    checked_classes, checked_enums, cycles = _collect_reachable(sv, effective_root)

    # Report recursive cycles
    for cycle_slot, target_cls in cycles:
        issues.append(
            ValidationIssue(
                code="RECURSIVE_CLASS_DETECTED",
                severity=ValidationSeverity.WARNING,
                element=cycle_slot,
                message=f"Recursive reference to '{target_cls}' generates recursive JSON Schema $ref.",
                suggestion=(
                    "Some strict structured-output providers reject recursive $ref schemas. "
                    "Test with your target LLM or flatten using ID references (inlined: false) if unsupported."
                ),
            )
        )

    # 2. Class & slot checks
    for cls_name in checked_classes:
        cls_def = all_classes[cls_name]  # ty: ignore[invalid-argument-type]

        # Check suspect annotation keys on class
        for akey in _get_annotation_keys(getattr(cls_def, "annotations", None)):
            if akey in _SUSPECT_PROMPT_KEYS:
                issues.append(
                    ValidationIssue(
                        code="PROMPT_ANNOTATION_TYPO",
                        severity=ValidationSeverity.WARNING,
                        element=cls_name,
                        message=f"Suspicious prompt annotation key '{akey}'.",
                        suggestion=f"Use OntoGPT-compatible keys: {sorted(_KNOWN_PROMPT_ANNOTATION_KEYS)}.",
                    )
                )

        # Class-level boolean expressions
        for bool_kw in ("any_of", "all_of", "none_of", "exactly_one_of"):
            if getattr(cls_def, bool_kw, None):
                issues.append(
                    ValidationIssue(
                        code="UNSUPPORTED_BOOLEAN_EXPR",
                        severity=ValidationSeverity.WARNING,
                        element=cls_name,
                        message=f"Class uses '{bool_kw}', which PydanticGenerator only partially supports.",
                        suggestion="Express constraints via concrete subclasses or post-extraction validation.",
                    )
                )

        # Classification rules / rules
        if getattr(cls_def, "rules", None) or getattr(cls_def, "classification_rules", None):
            issues.append(
                ValidationIssue(
                    code="UNSUPPORTED_CLASS_RULES",
                    severity=ValidationSeverity.WARNING,
                    element=cls_name,
                    message="Class defines LinkML 'rules' or 'classification_rules', which PydanticGenerator ignores.",
                    suggestion="Enforce cross-field rules in a post-extraction validator or prompt guidance.",
                )
            )

        # Unique keys
        if getattr(cls_def, "unique_keys", None):
            issues.append(
                ValidationIssue(
                    code="UNENFORCED_UNIQUE_KEYS",
                    severity=ValidationSeverity.INFO,
                    element=cls_name,
                    message="Class defines 'unique_keys', which PydanticGenerator does not enforce at runtime.",
                    suggestion="Validate uniqueness in a post-extraction check if required.",
                )
            )

        for slot in sv.class_induced_slots(cls_name):
            slot_path = f"{cls_name}.{slot.name}"
            slot_range = str(slot.range) if slot.range else "string"

            # Check suspect annotation keys on slot
            for akey in _get_annotation_keys(getattr(slot, "annotations", None)):
                if akey in _SUSPECT_PROMPT_KEYS:
                    issues.append(
                        ValidationIssue(
                            code="PROMPT_ANNOTATION_TYPO",
                            severity=ValidationSeverity.WARNING,
                            element=slot_path,
                            message=f"Suspicious prompt annotation key '{akey}'.",
                            suggestion=f"Use OntoGPT-compatible keys: {sorted(_KNOWN_PROMPT_ANNOTATION_KEYS)}.",
                        )
                    )

            # Slot-level unsupported boolean expressions (any_of is supported as Union)
            for bool_kw in ("all_of", "none_of", "exactly_one_of"):
                if getattr(slot, bool_kw, None):
                    issues.append(
                        ValidationIssue(
                            code="UNSUPPORTED_BOOLEAN_EXPR",
                            severity=ValidationSeverity.WARNING,
                            element=slot_path,
                            message=f"Slot uses '{bool_kw}', which PydanticGenerator does not enforce.",
                            suggestion="Use 'any_of' for simple unions or enforce constraints post-extraction.",
                        )
                    )

            # Class-range checks
            if slot_range in all_classes:
                target_cls = all_classes[slot_range]  # ty: ignore[invalid-argument-type]
                has_id = _class_has_identifier_or_key(sv, slot_range)

                if slot.multivalued and has_id:
                    is_explicit_ref = slot.inlined is False
                    is_inlined_list = bool(slot.inlined_as_list)
                    if not is_explicit_ref and not is_inlined_list:
                        issues.append(
                            ValidationIssue(
                                code="INLINED_AS_DICT",
                                severity=ValidationSeverity.ERROR,
                                element=slot_path,
                                message=(
                                    f"Multivalued slot referencing identified class '{slot_range}' lacks "
                                    "'inlined_as_list: true' (and is not 'inlined: false'). "
                                    "PydanticGenerator emits dict[str, Union[str, ...]], which causes silent "
                                    "string-instead-of-object LLM output and breaks strict JSON Schema."
                                ),
                                suggestion=(
                                    "Add 'inlined_as_list: true' for embedded objects, or 'inlined: false' "
                                    "if you only want ID references."
                                ),
                            )
                        )

                if has_id and slot.inlined is False:
                    issues.append(
                        ValidationIssue(
                            code="FOREIGN_KEY_REF_UNENFORCED",
                            severity=ValidationSeverity.INFO,
                            element=slot_path,
                            message=(
                                f"Slot references identified class '{slot_range}' with 'inlined: false' "
                                "(emitted as str ID reference); referential integrity is not enforced by Pydantic."
                            ),
                            suggestion="Run a post-extraction referential-integrity check on extracted IDs.",
                        )
                    )

                if getattr(target_cls, "abstract", False):
                    has_type_designator = any(
                        getattr(s, "designates_type", False) for s in sv.class_induced_slots(slot_range)
                    )
                    issues.append(
                        ValidationIssue(
                            code="POLYMORPHIC_ABSTRACT_RANGE",
                            severity=ValidationSeverity.WARNING,
                            element=slot_path,
                            message=(
                                f"Slot range '{slot_range}' is abstract, generating a Pydantic Union of subclasses."
                                + ("" if has_type_designator else " No 'designates_type: true' slot found.")
                            ),
                            suggestion=(
                                "Add a 'designates_type: true' discriminator slot on the abstract base class "
                                "and verify your target LLM supports anyOf unions."
                            ),
                        )
                    )

            # Optional multivalued slot nullable caveat
            if slot.multivalued and not slot.required and not empty_list_for_multivalued_slots:
                issues.append(
                    ValidationIssue(
                        code="OPTIONAL_MULTIVALUED_NULLABLE",
                        severity=ValidationSeverity.INFO,
                        element=slot_path,
                        message=(
                            "Optional multivalued slot generates 'Optional[list[...]] = None' "
                            "with default generator settings."
                        ),
                        suggestion=(
                            "Set 'required: true' (if always present, even when empty) or generate with "
                            "empty_list_for_multivalued_slots=True."
                        ),
                    )
                )

            # Decimal union type caveat
            if slot_range == "decimal":
                issues.append(
                    ValidationIssue(
                        code="DECIMAL_UNION_TYPE",
                        severity=ValidationSeverity.INFO,
                        element=slot_path,
                        message="Slot range 'decimal' generates JSON Schema anyOf[number, string].",
                        suggestion="Prefer 'float' or 'string' if your LLM provider rejects anyOf in strict mode.",
                    )
                )

            # Regex pattern caveat
            if getattr(slot, "pattern", None):
                issues.append(
                    ValidationIssue(
                        code="REGEX_PATTERN_CAVEAT",
                        severity=ValidationSeverity.INFO,
                        element=slot_path,
                        message=f"Slot defines regex pattern '{slot.pattern}'; many LLM structured-output backends ignore JSON Schema 'pattern'.",
                        suggestion="Add 'annotations: { prompt: ..., prompt.examples: ... }' so the LLM formats values correctly on the first try.",
                    )
                )

    # 3. Enum & taxonomy checks
    for enum_name in checked_enums:
        enum_def = all_enums[enum_name]  # ty: ignore[invalid-argument-type]
        elem = f"enum:{enum_name}"

        # Dynamic enum check
        is_dynamic = any(
            getattr(enum_def, attr, None) for attr in ("reachable_from", "matches", "concepts", "minus", "include")
        )
        pvs = enum_def.permissible_values or {}

        if is_dynamic and not pvs:
            issues.append(
                ValidationIssue(
                    code="DYNAMIC_ENUM_UNCONSTRAINED",
                    severity=ValidationSeverity.ERROR,
                    element=elem,
                    message=(
                        "Dynamic enum (reachable_from/matches/concepts/include) has no static permissible_values. "
                        "PydanticGenerator emits an unconstrained 'class X(str): pass'."
                    ),
                    suggestion="Materialize static 'permissible_values' for LLM extraction or validate against the ontology post-extraction.",
                )
            )
            continue

        # Enum inheritance silent drop in LinkML 1.12
        if getattr(enum_def, "is_a", None) or getattr(enum_def, "inherits", None):
            issues.append(
                ValidationIssue(
                    code="ENUM_INHERITANCE_DROPPED",
                    severity=ValidationSeverity.ERROR,
                    element=elem,
                    message=(
                        "Enum uses 'is_a' or 'inherits'. LinkML PydanticGenerator and SchemaView.induced_enum() "
                        "silently drop parent permissible_values, producing an incomplete Python Enum."
                    ),
                    suggestion="Declare all permissible_values explicitly in the enum instead of using enum-level is_a/inherits.",
                )
            )

        if not pvs:
            issues.append(
                ValidationIssue(
                    code="EMPTY_ENUM",
                    severity=ValidationSeverity.ERROR,
                    element=elem,
                    message="Enum has no permissible_values.",
                    suggestion="Add permissible_values or use range: string if values are open-ended.",
                )
            )
            continue

        # Missing PV descriptions
        missing_desc = [pv_name for pv_name, pv in pvs.items() if not (pv.description or pv.title)]  # ty: ignore[missing-union-attribute]
        if missing_desc:
            sample = ", ".join(missing_desc[:5])
            suffix = f" (+{len(missing_desc) - 5} more)" if len(missing_desc) > 5 else ""
            issues.append(
                ValidationIssue(
                    code="ENUM_PV_MISSING_DESCRIPTION",
                    severity=ValidationSeverity.WARNING,
                    element=elem,
                    message=f"{len(missing_desc)}/{len(pvs)} permissible value(s) lack a description: {sample}{suffix}.",
                    suggestion="Add a concise 'description' to each permissible value so the LinkML enum glossary can disambiguate them for the LLM.",
                )
            )

        # Large enum warning
        if len(pvs) > max_enum_values_warning:
            issues.append(
                ValidationIssue(
                    code="LARGE_ENUM_TAXONOMY",
                    severity=ValidationSeverity.WARNING,
                    element=elem,
                    message=f"Enum defines {len(pvs)} permissible values (threshold: {max_enum_values_warning}).",
                    suggestion=(
                        "Very large enums increase prompt token cost and may hit provider structured-output "
                        "grammar limits. Consider two-stage hierarchical classification or retrieval grounding."
                    ),
                )
            )

        # Non-standard enum value names
        non_std = [pv_name for pv_name in pvs if not _PYTHON_IDENT_RE.match(str(pv_name))]
        if non_std:
            sample = ", ".join(repr(x) for x in non_std[:5])
            issues.append(
                ValidationIssue(
                    code="NON_STANDARD_ENUM_VALUE",
                    severity=ValidationSeverity.INFO,
                    element=elem,
                    message=f"Enum contains non-identifier permissible values ({sample}); PydanticGenerator sanitizes Python member names while preserving string values.",
                    suggestion="Prefer UPPER_SNAKE_CASE keys with human-readable descriptions unless exact external strings are required.",
                )
            )

    # 4. Pydantic generation & JSON Schema round-trip check
    if check_pydantic_generation:
        try:
            gen = PydanticGenerator(
                str(resolved_path),
                extra_fields=extra_fields,  # ty: ignore[invalid-argument-type]
                empty_list_for_multivalued_slots=empty_list_for_multivalued_slots,
            )
            code = gen.serialize()
            ns: dict[str, Any] = {}
            exec(compile(code, f"<linkml:{resolved_path.name}>", "exec"), ns)  # noqa: S102

            target_cls_name = effective_root or (checked_classes[0] if checked_classes else None)
            if target_cls_name and target_cls_name in ns:
                model_cls = ns[target_cls_name]
                if isinstance(model_cls, type) and issubclass(model_cls, BaseModel):
                    json_schema = model_cls.model_json_schema()
                    dict_add_props = _find_json_schema_dict_additional_properties(json_schema)
                    already_flagged_dict = any(i.code == "INLINED_AS_DICT" for i in issues)
                    if dict_add_props and not already_flagged_dict:
                        issues.append(
                            ValidationIssue(
                                code="JSON_SCHEMA_ADDITIONAL_PROPERTIES",
                                severity=ValidationSeverity.WARNING,
                                element=target_cls_name,
                                message=(
                                    f"Generated JSON Schema contains object-typed 'additionalProperties' at: "
                                    f"{dict_add_props[:5]}. Strict structured-output providers may reject this."
                                ),
                                suggestion="Replace dict/mapping fields with lists of key-value objects (inlined_as_list: true).",
                            )
                        )
        except Exception as exc:
            issues.append(
                ValidationIssue(
                    code="PYDANTIC_GEN_FAILED",
                    severity=ValidationSeverity.ERROR,
                    element=str(resolved_path.name),
                    message=f"PydanticGenerator compilation or JSON Schema generation failed: {exc}",
                    suggestion="Fix the LinkML schema error reported above before running extraction.",
                )
            )

    return LinkMLValidationReport(
        schema_path=str(resolved_path),
        root_class=effective_root,
        checked_classes=checked_classes,
        checked_enums=checked_enums,
        issues=issues,
    )
