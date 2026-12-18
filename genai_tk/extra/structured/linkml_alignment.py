"""Cross-schema CURIE alignment validation for LinkML schemas.

Verifies that every ontology CURIE declared in one or more application LinkML schemas
(``class_uri``, ``slot_uri``, ``exact_mappings`` and friends, enum permissible-value
``meaning``, and ``ontology_counterpart`` annotations) actually resolves in a compiled
reference ontology LinkML schema. This catches typos, renamed or deprecated standard
classes, and undeclared prefixes in CI before grounding metadata reaches the KG
compiler or Text-to-Cypher agents.

CURIEs whose prefix belongs to a well-known vocabulary namespace (``skos:``, ``prov:``,
``linkml:``, ...) or to the application's own local extension namespace (a prefix that
the reference schema does not declare) are intentionally skipped: the reference
ontology cannot validate them. Only prefixes declared by the reference schema are
verified against it.

```bash
uv run cli linkml check-alignment app_schema.yaml --reference standard.yaml
```
"""

from __future__ import annotations

import difflib
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, Field

from genai_tk.config_mgmt.features import require_feature
from genai_tk.extra.structured.linkml_validator import ValidationSeverity

require_feature("linkml", context="genai_tk.extra.structured.linkml_alignment")

from linkml_runtime.linkml_model.meta import ClassDefinition, EnumDefinition, PermissibleValue, SlotDefinition  # noqa: E402
from linkml_runtime.utils.schemaview import SchemaView  # noqa: E402

MAPPING_FIELDS: tuple[str, ...] = (
    "exact_mappings",
    "close_mappings",
    "narrow_mappings",
    "broad_mappings",
    "related_mappings",
)

CURIE_ANNOTATION_KEYS: frozenset[str] = frozenset({"ontology_counterpart"})

VOCABULARY_PREFIXES: frozenset[str] = frozenset(
    {
        "linkml",
        "skos",
        "prov",
        "pav",
        "dcterms",
        "dc",
        "xsd",
        "sh",
        "rdfs",
        "rdf",
        "owl",
        "foaf",
        "schema",
        "biolink",
    }
)


class AlignmentIssue(BaseModel):
    """A single CURIE alignment finding on an application schema element."""

    code: str
    severity: ValidationSeverity
    schema_path: str
    element: str
    message: str
    suggestion: str | None = None


class LinkMLAlignmentReport(BaseModel):
    """Aggregated result of validating CURIE alignments against a reference ontology."""

    schema_paths: list[str] = Field(default_factory=list)
    reference_path: str = ""
    checked_elements: int = 0
    checked_curies: int = 0
    skipped_curies: int = 0
    issues: list[AlignmentIssue] = Field(default_factory=list)

    @property
    def errors(self) -> list[AlignmentIssue]:
        return [i for i in self.issues if i.severity == ValidationSeverity.ERROR]

    @property
    def warnings(self) -> list[AlignmentIssue]:
        return [i for i in self.issues if i.severity == ValidationSeverity.WARNING]

    @property
    def infos(self) -> list[AlignmentIssue]:
        return [i for i in self.issues if i.severity == ValidationSeverity.INFO]

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0

    @property
    def is_strict_valid(self) -> bool:
        return len(self.errors) == 0 and len(self.warnings) == 0

    def format_text(self) -> str:
        """Render a human-readable summary of all alignment findings."""
        paths_label = ", ".join(Path(p).name for p in self.schema_paths)
        ref_label = Path(self.reference_path).name if self.reference_path else "?"
        lines = [
            f"LinkML Alignment Check: {paths_label} -> {ref_label}",
            f"Checked {self.checked_elements} element(s), {self.checked_curies} CURIE(s) "
            f"({self.skipped_curies} external/local skipped) — "
            f"{len(self.errors)} error(s), {len(self.warnings)} warning(s)",
        ]
        for issue in self.issues:
            tag = issue.severity.value.upper()
            lines.append(f"  [{tag}] {issue.code} ({issue.element}): {issue.message}")
            if issue.suggestion:
                lines.append(f"    -> Suggestion: {issue.suggestion}")
        return "\n".join(lines)


class RefTarget(BaseModel):
    """A reference-ontology element that CURIEs can resolve to."""

    kind: Literal["class", "slot", "enum", "permissible_value"]
    name: str
    deprecated: str = ""
    kinds: set[str] = Field(default_factory=set)


def _annotation_value(annotations: Any, key: str) -> Any:
    """Read one annotation value from a LinkML element's annotations mapping."""
    if not annotations:
        return None
    container = annotations
    if hasattr(container, "_as_dict"):
        container = container._as_dict
    if hasattr(container, "get"):
        ann = container.get(key)
    else:
        ann = None
    if ann is None:
        return None
    return getattr(ann, "value", ann)


def _split_curie(curie: str) -> tuple[str, str] | None:
    if ":" not in curie:
        return None
    prefix, _, local = curie.partition(":")
    if not prefix or not local:
        return None
    return prefix, local


def _expand_curie(curie: str, prefix_map: dict[str, str]) -> str | None:
    parts = _split_curie(curie)
    if parts is None:
        return None
    prefix, local = parts
    base = prefix_map.get(prefix)
    if not base:
        return None
    return f"{base}{local}"


def _prefix_map_of(sv: SchemaView) -> dict[str, str]:
    schema = sv.schema
    if schema is None:
        raise ValueError("CURIE alignment requires a loaded LinkML schema")
    out: dict[str, str] = {}
    try:
        namespaces = sv.namespaces()
        for key in namespaces:
            value = namespaces[key]
            if value:
                out[str(key)] = str(value)
    except Exception:
        pass
    default_prefix = str(schema.default_prefix or "")
    if default_prefix and default_prefix not in out:
        schema_id = str(schema.id or "")
        if schema_id:
            out[default_prefix] = schema_id
    return out


def _permissible_values(enum_def: EnumDefinition) -> Iterator[tuple[str, PermissibleValue]]:
    """Iterate keyed or list-form LinkML enum values as typed definitions."""
    normalized = EnumDefinition(name=enum_def.name, permissible_values=enum_def.permissible_values)
    # LinkML's constructor normalizes lists and JsonObj mappings to this keyed form.
    values = cast(dict[str, PermissibleValue], normalized.permissible_values or {})
    yield from values.items()


class _ReferenceIndex:
    """URI/CURIE indexes over a reference ontology SchemaView."""

    def __init__(self, sv: SchemaView) -> None:
        schema = sv.schema
        if schema is None:
            raise ValueError("The reference ontology must contain a loaded LinkML schema")
        self.prefix_map = _prefix_map_of(sv)
        self.default_prefix = str(schema.default_prefix or "")
        self.namespaces: set[str] = set(self.prefix_map) | ({self.default_prefix} if self.default_prefix else set())
        self.namespaces -= VOCABULARY_PREFIXES
        self.by_uri: dict[str, RefTarget] = {}
        self.by_curie: dict[str, RefTarget] = {}
        self.local_names: dict[str, list[str]] = {}
        self._build(sv)

    def _register(self, target: RefTarget, curie: str | None, uri: str | None) -> None:
        if uri:
            existing_uri = self.by_uri.setdefault(uri, target)
            existing_uri.kinds.add(target.kind)
        if curie:
            existing_curie = self.by_curie.setdefault(curie, target)
            existing_curie.kinds.add(target.kind)
            parts = _split_curie(curie)
            if parts and parts[0] in self.namespaces:
                self.local_names.setdefault(parts[0], []).append(parts[1])

    def _element_forms(
        self,
        sv: SchemaView,
        name: str,
        element: ClassDefinition | SlotDefinition | EnumDefinition,
        uri_field: str,
    ) -> tuple[list[str], list[str]]:
        """Collect all CURIE and URI forms under which one reference element can be cited."""
        curies: list[str] = []
        uris: list[str] = []
        explicit = str(getattr(element, uri_field, "") or "")
        if explicit:
            curies.append(explicit)
            expanded = _expand_curie(explicit, self.prefix_map)
            uris.append(expanded or explicit)
        try:
            curies.append(sv.get_uri(element))
            uris.append(sv.get_uri(element, expand=True))
        except Exception:
            pass
        if self.default_prefix:
            raw_curie = f"{self.default_prefix}:{name}"
            curies.append(raw_curie)
            base = self.prefix_map.get(self.default_prefix)
            if base:
                uris.append(f"{base}{name}")
        return list(dict.fromkeys(c for c in curies if c)), list(dict.fromkeys(u for u in uris if u))

    def _register_element(
        self,
        sv: SchemaView,
        name: str,
        kind: Literal["class", "slot", "enum"],
        element: ClassDefinition | SlotDefinition | EnumDefinition,
        uri_field: str,
    ) -> RefTarget:
        deprecated = str(getattr(element, "deprecated", "") or "")
        target = RefTarget(kind=kind, name=name, deprecated=deprecated, kinds={kind})
        curies, uris = self._element_forms(sv, name, element, uri_field)
        for curie in curies:
            self._register(target, curie, None)
        for uri in uris:
            self._register(target, None, uri)
        return target

    def _build(self, sv: SchemaView) -> None:
        for cls_name, cls_def in sv.all_classes().items():
            self._register_element(sv, cls_name, "class", cls_def, "class_uri")
        seen_slots: set[str] = set()
        for slot_name, slot_def in sv.all_slots().items():
            if slot_name not in seen_slots:
                seen_slots.add(slot_name)
                self._register_element(sv, slot_name, "slot", slot_def, "slot_uri")
        for cls_name in sv.all_classes():
            try:
                induced = sv.class_induced_slots(cls_name)
            except Exception:
                continue
            for slot_def in induced:
                if slot_def.name not in seen_slots:
                    seen_slots.add(slot_def.name)
                    self._register_element(sv, slot_def.name, "slot", slot_def, "slot_uri")
        for enum_name, enum_def in sv.all_enums().items():
            self._register_element(sv, enum_name, "enum", enum_def, "enum_uri")
            enum_curies, enum_uris = self._element_forms(sv, enum_name, enum_def, "enum_uri")
            for pv_text, pv_def in _permissible_values(enum_def):
                pv_deprecated = str(getattr(pv_def, "deprecated", "") or "")
                pv_target = RefTarget(
                    kind="permissible_value",
                    name=f"{enum_name}:{pv_text}",
                    deprecated=pv_deprecated,
                    kinds={"permissible_value"},
                )
                meaning = str(getattr(pv_def, "meaning", "") or "")
                pv_curies: list[str] = []
                pv_uris: list[str] = []
                if meaning:
                    pv_curies.append(meaning)
                    expanded = _expand_curie(meaning, self.prefix_map)
                    if expanded:
                        pv_uris.append(expanded)
                for enum_curie in enum_curies:
                    pv_curies.append(f"{enum_curie}.{pv_text}")
                for enum_uri in enum_uris:
                    pv_uris.append(f"{enum_uri}.{pv_text}")
                for curie in dict.fromkeys(pv_curies):
                    self._register(pv_target, curie, None)
                for uri in dict.fromkeys(pv_uris):
                    self._register(pv_target, None, uri)

    def lookup(self, curie: str, app_prefix_map: dict[str, str]) -> RefTarget | None:
        """Resolve an application CURIE against the reference indexes."""
        if curie in self.by_curie:
            return self.by_curie[curie]
        if "://" in curie:
            return self.by_uri.get(curie)
        for pmap in (app_prefix_map, self.prefix_map):
            expanded = _expand_curie(curie, pmap)
            if expanded and expanded in self.by_uri:
                return self.by_uri[expanded]
        return None

    def suggest(self, curie: str) -> str | None:
        parts = _split_curie(curie)
        if parts is None:
            return None
        prefix, local = parts
        candidates = self.local_names.get(prefix, [])
        close = difflib.get_close_matches(local, candidates, n=1, cutoff=0.6)
        return f"{prefix}:{close[0]}" if close else None

    def find_alt_prefix(self, curie: str) -> tuple[str, RefTarget] | None:
        """Look for the same local name declared under another reference namespace."""
        parts = _split_curie(curie)
        if parts is None:
            return None
        _, local = parts
        for prefix in sorted(self.namespaces):
            candidate = f"{prefix}:{local}"
            target = self.by_curie.get(candidate)
            if target is not None:
                return candidate, target
        return None


def _iter_curie_refs(sv: SchemaView) -> Iterator[tuple[str, str, str]]:
    """Yield (element_path, field_name, curie) for every CURIE-bearing declaration in a schema."""
    seen: set[tuple[str, str, str]] = set()

    def _yield(element_path: str, field: str, value: Any) -> Iterator[tuple[str, str, str]]:
        if value is None:
            return
        values = value if isinstance(value, (list, tuple, set)) else [value]
        for raw in values:
            curie = str(getattr(raw, "value", raw) if hasattr(raw, "_as_dict") else raw).strip()
            if not curie:
                continue
            entry = (element_path, field, curie)
            if entry not in seen:
                seen.add(entry)
                yield entry

    def _slot_refs(path: str, slot_def: Any) -> Iterator[tuple[str, str, str]]:
        yield from _yield(path, "slot_uri", getattr(slot_def, "slot_uri", None))
        for field in MAPPING_FIELDS:
            yield from _yield(path, field, getattr(slot_def, field, None))
        for key in CURIE_ANNOTATION_KEYS:
            yield from _yield(path, key, _annotation_value(getattr(slot_def, "annotations", None), key))

    for cls_name, cls_def in sv.all_classes().items():
        path = f"class {cls_name}"
        yield from _yield(path, "class_uri", getattr(cls_def, "class_uri", None))
        for field in MAPPING_FIELDS:
            yield from _yield(path, field, getattr(cls_def, field, None))
        for key in CURIE_ANNOTATION_KEYS:
            yield from _yield(path, key, _annotation_value(getattr(cls_def, "annotations", None), key))

    for slot_name, slot_def in sv.all_slots().items():
        yield from _slot_refs(f"slot {slot_name}", slot_def)
    for cls_name in sv.all_classes():
        try:
            induced = sv.class_induced_slots(cls_name)
        except Exception:
            continue
        for slot_def in induced:
            yield from _slot_refs(f"slot {cls_name}.{slot_def.name}", slot_def)

    for enum_name, enum_def in sv.all_enums().items():
        path = f"enum {enum_name}"
        for field in MAPPING_FIELDS:
            yield from _yield(path, field, getattr(enum_def, field, None))
        for pv_text, pv_def in _permissible_values(enum_def):
            pv_path = f"enum {enum_name}:{pv_text}"
            yield from _yield(pv_path, "meaning", getattr(pv_def, "meaning", None))
            for key in CURIE_ANNOTATION_KEYS:
                yield from _yield(pv_path, key, _annotation_value(getattr(pv_def, "annotations", None), key))


def validate_alignment(
    schema_paths: Sequence[str | Path] | str | Path,
    reference_path: str | Path,
) -> LinkMLAlignmentReport:
    """Validate every ontology CURIE in application schemas against a reference ontology.

    Args:
        schema_paths: One or more application LinkML YAML schemas carrying mappings.
        reference_path: Compiled reference ontology LinkML schema (e.g. a railML or CIM
            normalization) used as the resolution authority.

    Returns:
        A report listing unknown, malformed, undeclared-prefix, and deprecated CURIE
        targets, with fuzzy suggestions for likely typos.
    """
    paths = [Path(schema_paths)] if isinstance(schema_paths, (str, Path)) else [Path(p) for p in schema_paths]
    report = LinkMLAlignmentReport(schema_paths=[str(p) for p in paths], reference_path=str(reference_path))

    ref_path = Path(reference_path)
    if not ref_path.exists():
        report.issues.append(
            AlignmentIssue(
                code="KG_ALIGN_REFERENCE_NOT_FOUND",
                severity=ValidationSeverity.ERROR,
                schema_path=str(ref_path),
                element=ref_path.name,
                message=f"Reference ontology schema not found: {ref_path}",
            )
        )
        return report
    try:
        ref_sv = SchemaView(str(ref_path))
        index = _ReferenceIndex(ref_sv)
    except Exception as exc:
        report.issues.append(
            AlignmentIssue(
                code="KG_ALIGN_REFERENCE_LOAD_ERROR",
                severity=ValidationSeverity.ERROR,
                schema_path=str(ref_path),
                element=ref_path.name,
                message=f"Failed to load reference SchemaView: {exc}",
            )
        )
        return report

    for app_path in paths:
        sp_str = str(app_path)
        if not app_path.exists():
            report.issues.append(
                AlignmentIssue(
                    code="KG_ALIGN_SCHEMA_NOT_FOUND",
                    severity=ValidationSeverity.ERROR,
                    schema_path=sp_str,
                    element=app_path.name,
                    message=f"Schema file not found: {app_path}",
                )
            )
            continue
        try:
            app_sv = SchemaView(sp_str)
        except Exception as exc:
            report.issues.append(
                AlignmentIssue(
                    code="KG_ALIGN_SCHEMA_LOAD_ERROR",
                    severity=ValidationSeverity.ERROR,
                    schema_path=sp_str,
                    element=app_path.name,
                    message=f"SchemaView failed to load schema: {exc}",
                )
            )
            continue

        app_prefix_map = _prefix_map_of(app_sv)

        # Shared prefixes must expand identically in both schemas
        for prefix, app_uri in app_prefix_map.items():
            ref_uri = index.prefix_map.get(prefix)
            if ref_uri and ref_uri != app_uri:
                report.issues.append(
                    AlignmentIssue(
                        code="KG_ALIGN_PREFIX_MISMATCH",
                        severity=ValidationSeverity.WARNING,
                        schema_path=sp_str,
                        element=f"prefixes:{prefix}",
                        message=f"Prefix '{prefix}' expands to '{app_uri}' here but '{ref_uri}' in the reference.",
                    )
                )

        for element_path, field, curie in _iter_curie_refs(app_sv):
            report.checked_elements += 1
            if "://" in curie:
                # Full URI reference: resolvable directly, or unverifiable outside reference namespaces
                target = index.by_uri.get(curie)
                if target is not None:
                    report.checked_curies += 1
                    _record_target_checks(report, sp_str, element_path, field, curie, target)
                elif any(curie.startswith(exp) for exp in index.prefix_map.values() if exp):
                    report.checked_curies += 1
                    report.issues.append(
                        AlignmentIssue(
                            code="KG_ALIGN_UNKNOWN_CURIE",
                            severity=ValidationSeverity.ERROR,
                            schema_path=sp_str,
                            element=element_path,
                            message=f"{field} references '{curie}', which does not resolve in the reference ontology.",
                        )
                    )
                else:
                    report.skipped_curies += 1
                continue
            parts = _split_curie(curie)
            if parts is None:
                report.issues.append(
                    AlignmentIssue(
                        code="KG_ALIGN_MALFORMED_CURIE",
                        severity=ValidationSeverity.WARNING,
                        schema_path=sp_str,
                        element=element_path,
                        message=f"{field} value '{curie}' is not a CURIE (missing 'prefix:local' form).",
                    )
                )
                report.checked_curies += 1
                continue
            prefix = parts[0]
            if prefix in VOCABULARY_PREFIXES or prefix not in index.namespaces:
                # Local extension namespace or well-known vocabulary: the reference cannot validate it.
                report.skipped_curies += 1
                continue
            if prefix not in app_prefix_map:
                report.issues.append(
                    AlignmentIssue(
                        code="KG_ALIGN_UNDECLARED_PREFIX",
                        severity=ValidationSeverity.ERROR,
                        schema_path=sp_str,
                        element=element_path,
                        message=(
                            f"{field} references '{curie}' but prefix '{prefix}' is not declared "
                            "in the application schema's 'prefixes' (the reference ontology declares it)."
                        ),
                        suggestion=f"Declare '{prefix}' under top-level 'prefixes:' in {app_path.name}.",
                    )
                )
                report.checked_curies += 1
                continue
            target = index.lookup(curie, app_prefix_map)
            report.checked_curies += 1
            if target is None:
                alt = index.find_alt_prefix(curie)
                if alt is not None:
                    alt_curie, alt_target = alt
                    report.issues.append(
                        AlignmentIssue(
                            code="KG_ALIGN_PREFIX_MISMATCH",
                            severity=ValidationSeverity.WARNING,
                            schema_path=sp_str,
                            element=element_path,
                            message=(
                                f"{field} references '{curie}', but the reference ontology declares "
                                f"this element as '{alt_curie}'."
                            ),
                            suggestion=f"Use '{alt_curie}' instead of '{curie}'.",
                        )
                    )
                    _record_target_checks(report, sp_str, element_path, field, alt_curie, alt_target)
                    continue
                report.issues.append(
                    AlignmentIssue(
                        code="KG_ALIGN_UNKNOWN_CURIE",
                        severity=ValidationSeverity.ERROR,
                        schema_path=sp_str,
                        element=element_path,
                        message=f"{field} references '{curie}', which does not resolve in the reference ontology.",
                        suggestion=index.suggest(curie),
                    )
                )
                continue
            _record_target_checks(report, sp_str, element_path, field, curie, target)

    return report


def _record_target_checks(
    report: LinkMLAlignmentReport,
    schema_path: str,
    element_path: str,
    field: str,
    curie: str,
    target: RefTarget,
) -> None:
    kinds = target.kinds or {target.kind}
    if field == "class_uri" and "class" not in kinds:
        report.issues.append(
            AlignmentIssue(
                code="KG_ALIGN_KIND_MISMATCH",
                severity=ValidationSeverity.WARNING,
                schema_path=schema_path,
                element=element_path,
                message=(
                    f"class_uri references '{curie}', which resolves to {target.kind} "
                    f"'{target.name}' rather than a class in the reference ontology."
                ),
            )
        )
    elif field == "slot_uri" and "slot" not in kinds:
        report.issues.append(
            AlignmentIssue(
                code="KG_ALIGN_KIND_MISMATCH",
                severity=ValidationSeverity.WARNING,
                schema_path=schema_path,
                element=element_path,
                message=(
                    f"slot_uri references '{curie}', which resolves to {target.kind} "
                    f"'{target.name}' rather than a slot in the reference ontology."
                ),
            )
        )
    if target.deprecated:
        report.issues.append(
            AlignmentIssue(
                code="KG_ALIGN_DEPRECATED_TARGET",
                severity=ValidationSeverity.WARNING,
                schema_path=schema_path,
                element=element_path,
                message=(
                    f"{field} references '{curie}' ({target.kind} {target.name}), "
                    f"which is deprecated in the reference ontology: {target.deprecated}"
                ),
            )
        )
