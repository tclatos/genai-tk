"""LinkML contract management, SchemaView introspection, and neutral documentation.

This module provides the LinkMLContract class for genai-tk, which owns:
- LinkML schema loading and SchemaView caching
- Schema and import closure hashing
- Generated Pydantic root class resolution
- Neutral schema documentation (classes, fields, enums, permissible values)
- Compact enum glossary generation for prompts
- OntoGPT-compatible prompt annotation extraction (prompt, prompt.examples, prompt.skip)
- Pydantic code generation and CI drift detection

Important architecture invariant:
This module must NOT import genai-graph.
"""

from __future__ import annotations

import difflib
import importlib
from pathlib import Path
from types import ModuleType
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from genai_tk.config_mgmt.features import require_feature
from genai_tk.config_mgmt.file_patterns import resolve_config_path
from genai_tk.extra.structured.exceptions import (
    LinkMLDriftError,
    LinkMLSchemaNotFoundError,
)
from genai_tk.utils.hashing import buffer_digest

require_feature("linkml", context="genai_tk.extra.structured.linkml_contract")

from linkml.generators.pydanticgen import PydanticGenerator  # noqa: E402
from linkml_runtime.utils.schemaview import SchemaView  # noqa: E402

# ---------------------------------------------------------------------------
# Neutral Schema Documentation Models
# ---------------------------------------------------------------------------


class EnumDocumentation(BaseModel):
    """Documentation for an enumeration and its permissible values."""

    description: str | None = None
    values: dict[str, str] = Field(default_factory=dict)
    """Mapping of permissible_value_name -> description (empty string if undescribed)."""
    hierarchy: dict[str, str] = Field(default_factory=dict)
    """Mapping of child_pv_name -> parent_pv_name from permissible value ``is_a`` links."""
    aliases: dict[str, list[str]] = Field(default_factory=dict)
    """Mapping of permissible_value_name -> list of synonym aliases."""
    meanings: dict[str, str] = Field(default_factory=dict)
    """Mapping of permissible_value_name -> ontology CURIE/URI from ``meaning``."""
    is_dynamic: bool = False
    """True when the enum uses dynamic expressions (reachable_from/matches/concepts/include)."""

    model_config = ConfigDict(extra="ignore")


class SchemaDocumentation(BaseModel):
    """Framework-neutral schema documentation extracted from LinkML/SchemaView.

    Carried alongside GraphSchema through the registry to feed Text-to-Cypher,
    Markdown, JSON, and HTML exports without parsing BAML.
    """

    classes: dict[str, str] = Field(default_factory=dict)
    """Mapping of class_name -> class description."""

    fields: dict[str, dict[str, str]] = Field(default_factory=dict)
    """Mapping of class_name -> {field_name -> field description}."""

    enums: dict[str, EnumDocumentation] = Field(default_factory=dict)
    """Mapping of enum_name -> EnumDocumentation."""

    model_config = ConfigDict(extra="ignore")


# ---------------------------------------------------------------------------
# Annotation and Metadata Helpers
# ---------------------------------------------------------------------------


def _normalize_source_file_metadata(code: str) -> str:
    """Normalize 'source_file' metadata line to avoid false drift across relative/absolute paths."""
    import re

    code = re.sub(
        r"(?m)^(\s+root: dict\[str, Any\] = \{\})  # ty: ignore\[incompatible-mutable-override\]$",
        r"\1",
        code,
    )
    return re.sub(r"['\"]source_file['\"]\s*:\s*['\"][^'\"]+['\"]", "'source_file': '<normalized>'", code)


def get_annotation_value(annotations: Any, key: str) -> Any:
    """Extract an annotation value from a LinkML element's annotations container."""
    if not annotations:
        return None
    try:
        val = annotations[key]
        return getattr(val, "value", val)
    except (KeyError, TypeError, AttributeError, IndexError):
        pass
    if hasattr(annotations, "_as_dict"):
        d = annotations._as_dict
        if key in d:
            val = d[key]
            return val.get("value", val) if isinstance(val, dict) else getattr(val, "value", val)
    return None


# ---------------------------------------------------------------------------
# LinkML Contract
# ---------------------------------------------------------------------------


class LinkMLContract:
    """Manages LinkML schema metadata, generated Pydantic models, and documentation."""

    def __init__(
        self,
        schema_path: Path | str,
        root_class: str | None = None,
        generated_module: str | ModuleType | None = None,
    ) -> None:
        self.schema_path = Path(resolve_config_path(str(schema_path))).expanduser().resolve()
        if not self.schema_path.exists():
            raise LinkMLSchemaNotFoundError(str(self.schema_path))

        self.root_class_name = root_class
        self.generated_module = generated_module

        self._schemaview: SchemaView | None = None
        self._schema_hash: str | None = None
        self._closure_hash: str | None = None
        self._resolved_root_class: type[BaseModel] | None = None
        self._schema_docs: SchemaDocumentation | None = None

    @property
    def schemaview(self) -> SchemaView:
        """Cached SchemaView instance for the schema."""
        if self._schemaview is None:
            self._schemaview = SchemaView(str(self.schema_path))
        return self._schemaview

    @property
    def schema_hash(self) -> str:
        """Fingerprint hash of the primary schema file content."""
        if self._schema_hash is None:
            self._schema_hash = buffer_digest(self.schema_path.read_bytes())
        return self._schema_hash

    @property
    def closure_hash(self) -> str:
        """Stable combined hash of the schema file and all transitively resolvable local imports."""
        if self._closure_hash is None:
            combined = bytearray()
            visited: set[Path] = set()

            def _collect(path: Path) -> None:
                resolved = path.resolve()
                if resolved in visited or not resolved.is_file():
                    return
                visited.add(resolved)
                combined.extend(resolved.read_bytes())

                try:
                    local_sv = self.schemaview if resolved == self.schema_path else SchemaView(str(resolved))
                    schema_obj = local_sv.schema
                except Exception:
                    return

                if hasattr(schema_obj, "imports") and schema_obj.imports:
                    for imp in sorted(str(x) for x in schema_obj.imports):
                        if imp.startswith("linkml:"):
                            continue
                        candidate = resolved.parent / imp
                        if not candidate.suffix and not candidate.exists():
                            candidate_yaml = candidate.with_suffix(".yaml")
                            if candidate_yaml.exists():
                                candidate = candidate_yaml
                        if candidate.is_file():
                            _collect(candidate)

            _collect(self.schema_path)
            self._closure_hash = buffer_digest(bytes(combined))
        return self._closure_hash

    def resolve_root_class(self) -> type[BaseModel]:
        """Resolve and return the Pydantic root class from the generated module."""
        if self._resolved_root_class is not None:
            return self._resolved_root_class

        target_name = self.root_class_name
        if not target_name:
            # Find class with tree_root: true
            roots = [name for name, c in self.schemaview.all_classes().items() if c.tree_root]
            if not roots:
                raise ValueError(
                    f"No root class specified and no class marked with 'tree_root: true' in {self.schema_path}"
                )
            target_name = roots[0]
            self.root_class_name = target_name

        if self.generated_module is None:
            raise ValueError(
                f"Cannot resolve root class '{target_name}': 'generated_module' was not provided to LinkMLContract"
            )

        if isinstance(self.generated_module, str):
            mod = importlib.import_module(self.generated_module)
        else:
            mod = self.generated_module

        if not hasattr(mod, target_name):
            raise AttributeError(
                f"Generated module '{getattr(mod, '__name__', str(mod))}' has no class named '{target_name}'"
            )

        cls = getattr(mod, target_name)
        if not (isinstance(cls, type) and issubclass(cls, BaseModel)):
            raise TypeError(f"Resolved root '{target_name}' must be a Pydantic BaseModel subclass, got {cls}")

        self._resolved_root_class = cls
        return cls

    def get_schema_documentation(self) -> SchemaDocumentation:
        """Extract neutral schema documentation from the schema."""
        if self._schema_docs is not None:
            return self._schema_docs

        sv = self.schemaview
        classes_doc: dict[str, str] = {}
        fields_doc: dict[str, dict[str, str]] = {}
        enums_doc: dict[str, EnumDocumentation] = {}

        for cls_name, cls_def in sv.all_classes().items():
            classes_doc[cls_name] = cls_def.description or cls_def.title or ""
            fields_for_cls: dict[str, str] = {}
            for slot in sv.class_induced_slots(cls_name):
                desc = slot.description or slot.title or ""
                if desc:
                    fields_for_cls[slot.name] = desc
            if fields_for_cls:
                fields_doc[cls_name] = fields_for_cls

        for enum_name, enum_def in sv.all_enums().items():
            enum_desc = enum_def.description or enum_def.title or ""
            values_map: dict[str, str] = {}
            hierarchy_map: dict[str, str] = {}
            aliases_map: dict[str, list[str]] = {}
            meanings_map: dict[str, str] = {}
            is_dynamic = any(
                getattr(enum_def, attr, None) for attr in ("reachable_from", "matches", "concepts", "minus", "include")
            )
            if hasattr(enum_def, "permissible_values") and enum_def.permissible_values:
                for pv_name, pv in enum_def.permissible_values.items():  # ty: ignore[missing-union-attribute]
                    pv_key = str(pv_name)
                    pv_desc = pv.description or pv.title or ""  # ty: ignore[missing-union-attribute]
                    # Preserve every permissible value even when undescribed
                    values_map[pv_key] = pv_desc
                    if getattr(pv, "is_a", None):
                        hierarchy_map[pv_key] = str(pv.is_a)  # ty: ignore[missing-union-attribute]
                    pv_aliases = getattr(pv, "aliases", None)
                    if pv_aliases:
                        aliases_map[pv_key] = [str(a) for a in pv_aliases]
                    if getattr(pv, "meaning", None):
                        meanings_map[pv_key] = str(pv.meaning)  # ty: ignore[missing-union-attribute]
            enums_doc[enum_name] = EnumDocumentation(
                description=enum_desc,
                values=values_map,
                hierarchy=hierarchy_map,
                aliases=aliases_map,
                meanings=meanings_map,
                is_dynamic=is_dynamic,
            )

        self._schema_docs = SchemaDocumentation(
            classes=classes_doc,
            fields=fields_doc,
            enums=enums_doc,
        )
        return self._schema_docs

    def _effective_root_class_name(self, class_name: str | None = None) -> str | None:
        cls_name = class_name or self.root_class_name
        if not cls_name:
            roots = [name for name, c in self.schemaview.all_classes().items() if c.tree_root]
            if roots:
                cls_name = roots[0]
        return cls_name

    def get_reachable_classes(self, root_class: str | None = None) -> list[str]:
        """Return classes transitively reachable from root_class in breadth-first order."""
        sv = self.schemaview
        all_classes = sv.all_classes()
        start = self._effective_root_class_name(root_class)
        if not start or start not in all_classes:
            return sorted(all_classes.keys())

        visited: list[str] = []
        seen: set[str] = set()
        queue: list[str] = [start]

        while queue:
            current = queue.pop(0)
            if current in seen or current not in all_classes:
                continue
            seen.add(current)
            visited.append(current)

            for desc in sv.class_descendants(current):
                if desc not in seen:
                    queue.append(desc)

            for slot in sv.class_induced_slots(current):
                ranges = [str(slot.range)] if slot.range else []
                for expr in getattr(slot, "any_of", None) or []:
                    if getattr(expr, "range", None):
                        ranges.append(str(expr.range))
                for r in ranges:
                    if r in all_classes and r not in seen:
                        queue.append(r)

        return visited

    def get_reachable_enums(self, root_class: str | None = None) -> list[str]:
        """Return sorted enum names referenced by classes reachable from root_class."""
        sv = self.schemaview
        all_enums = sv.all_enums()
        classes = self.get_reachable_classes(root_class)
        found: set[str] = set()
        for cls_name in classes:
            for slot in sv.class_induced_slots(cls_name):
                ranges = [str(slot.range)] if slot.range else []
                for expr in getattr(slot, "any_of", None) or []:
                    if getattr(expr, "range", None):
                        ranges.append(str(expr.range))
                for r in ranges:
                    if r in all_enums:
                        found.add(r)
        return sorted(found)

    @staticmethod
    def _format_enum_pv_line(val: str, enum_info: EnumDocumentation, indent: int = 0) -> str:
        prefix = "  " * indent + f"- `{val}`"
        desc = enum_info.values.get(val, "")
        extras: list[str] = []
        if val in enum_info.aliases:
            extras.append(f"aliases: {', '.join(enum_info.aliases[val])}")
        if val in enum_info.meanings:
            extras.append(f"meaning: {enum_info.meanings[val]}")
        suffix = f" ({'; '.join(extras)})" if extras else ""
        if desc:
            return f"{prefix}: {desc}{suffix}"
        return f"{prefix}{suffix}"

    def get_enum_glossary(
        self,
        enum_names: list[str] | None = None,
        root_class: str | None = None,
    ) -> str:
        """Generate a compact Markdown glossary of enums and permissible value descriptions.

        Useful for appending to extraction prompts so the LLM receives complete permissible-value
        definitions, taxonomy hierarchy (``is_a``), aliases, and ontology meanings even when
        JSON Schema omits them.

        Args:
            enum_names: Explicit list of enum names to include. Takes precedence over ``root_class``.
            root_class: If provided (and ``enum_names`` is None), scope the glossary to enums
                transitively reachable from this class.
        """
        docs = self.get_schema_documentation()
        if not docs.enums:
            return ""

        if enum_names is not None:
            target_enums = enum_names
        elif root_class is not None:
            target_enums = self.get_reachable_enums(root_class)
        else:
            target_enums = sorted(docs.enums.keys())

        if not target_enums:
            return ""

        lines: list[str] = ["### Allowed Values and Descriptions\n"]

        for enum_name in target_enums:
            enum_info = docs.enums.get(enum_name)
            if not enum_info:
                continue
            lines.append(f"#### {enum_name}")
            if enum_info.description:
                lines.append(f"{enum_info.description}\n")
            if enum_info.values:
                if enum_info.hierarchy:
                    lines.append(
                        "*(Note: Indented entries are specific subcategories (`is_a`). "
                        "Always select the most specific leaf category that matches rather than a broader parent category.)*\n"
                    )
                    # Render hierarchical taxonomy tree (is_a parent -> indented children)
                    children_map: dict[str, list[str]] = {}
                    roots: list[str] = []
                    for pv_name in enum_info.values:
                        parent = enum_info.hierarchy.get(pv_name)
                        if parent and parent in enum_info.values and parent != pv_name:
                            children_map.setdefault(parent, []).append(pv_name)
                        else:
                            roots.append(pv_name)

                    emitted: set[str] = set()

                    def _emit_tree(
                        node: str,
                        depth: int,
                        _emitted: set[str] = emitted,
                        _enum_info: EnumDocumentation = enum_info,
                        _children_map: dict[str, list[str]] = children_map,
                    ) -> None:
                        if node in _emitted:
                            return
                        _emitted.add(node)
                        lines.append(self._format_enum_pv_line(node, _enum_info, indent=depth))
                        for child in _children_map.get(node, []):
                            _emit_tree(child, depth + 1, _emitted, _enum_info, _children_map)

                    for root_pv in roots:
                        _emit_tree(root_pv, 0)
                    # Emit any remaining nodes (e.g. if hierarchy contained a cycle)
                    for pv_name in enum_info.values:
                        if pv_name not in emitted:
                            _emit_tree(pv_name, 0)
                else:
                    for val in enum_info.values:
                        lines.append(self._format_enum_pv_line(val, enum_info, indent=0))
            elif enum_info.is_dynamic:
                lines.append("- *(dynamic ontology enum — no static permissible values materialized)*")
            lines.append("")

        return "\n".join(lines).strip()

    @staticmethod
    def _is_truthy_annotation(val: Any) -> bool:
        return val in (True, "true", "True", "1", 1)

    def get_slot_prompt_guidance(
        self,
        class_name: str | None = None,
        *,
        recursive: bool = True,
    ) -> str:
        """Extract OntoGPT-style prompt annotations from classes and slots for prompt formatting.

        Supports:
        - Class-level ``prompt``, ``prompt.note``, and ``prompt.skip`` annotations
        - Slot-level ``prompt``, ``prompt.examples``, ``prompt.note``, and ``prompt.skip`` annotations
        - Native LinkML slot ``examples`` (``Example(value=..., description=...)``)
        - Recursive traversal across reachable nested classes (when ``recursive=True``)
        """
        sv = self.schemaview
        cls_name = self._effective_root_class_name(class_name)
        if not cls_name:
            return ""

        target_classes = self.get_reachable_classes(cls_name) if recursive else [cls_name]
        per_class_blocks: list[tuple[str, list[str]]] = []

        for current_cls in target_classes:
            cls_def = sv.get_class(current_cls)
            if not cls_def:
                continue

            cls_annotations = getattr(cls_def, "annotations", None)
            if cls_annotations and self._is_truthy_annotation(get_annotation_value(cls_annotations, "prompt.skip")):
                continue

            block_lines: list[str] = []
            if cls_annotations:
                cls_prompt = get_annotation_value(cls_annotations, "prompt")
                cls_note = get_annotation_value(cls_annotations, "prompt.note")
                if cls_prompt:
                    block_lines.append(f"Class guidance: {cls_prompt}")
                if cls_note:
                    block_lines.append(f"Note: {cls_note}")

            for slot in sv.class_induced_slots(current_cls):
                annotations = getattr(slot, "annotations", None)
                if annotations and self._is_truthy_annotation(get_annotation_value(annotations, "prompt.skip")):
                    continue

                prompt_text = get_annotation_value(annotations, "prompt") if annotations else None
                examples = get_annotation_value(annotations, "prompt.examples") if annotations else None
                note = get_annotation_value(annotations, "prompt.note") if annotations else None

                # Also collect native LinkML slot.examples when prompt.examples is absent
                native_examples: list[str] = []
                if not examples and getattr(slot, "examples", None):
                    for ex in slot.examples:  # ty: ignore[not-iterable]
                        ex_val = getattr(ex, "value", None)
                        ex_desc = getattr(ex, "description", None)
                        if ex_val is not None:
                            native_examples.append(f"{ex_val} ({ex_desc})" if ex_desc else str(ex_val))

                if prompt_text or examples or note or native_examples:
                    block_lines.append(f"- **{slot.name}**:")
                    if prompt_text:
                        block_lines.append(f"  Guidance: {prompt_text}")
                    if note:
                        block_lines.append(f"  Note: {note}")
                    if examples:
                        block_lines.append(f"  Examples: {examples}")
                    elif native_examples:
                        block_lines.append(f"  Examples: {', '.join(native_examples)}")

            if block_lines:
                per_class_blocks.append((current_cls, block_lines))

        if not per_class_blocks:
            return ""

        # Compact flat format when only the root class has guidance
        if len(per_class_blocks) == 1 and per_class_blocks[0][0] == cls_name:
            return "### Field Extraction Guidance\n" + "\n".join(per_class_blocks[0][1])

        sections: list[str] = ["### Field Extraction Guidance"]
        for c_name, lines in per_class_blocks:
            sections.append(f"#### {c_name}\n" + "\n".join(lines))
        return "\n\n".join(sections)

    def validate_schema(
        self,
        root_class: str | None = None,
        *,
        check_pydantic_generation: bool = True,
        max_enum_values_warning: int = 50,
        extra_fields: str = "forbid",
        empty_list_for_multivalued_slots: bool = False,
    ) -> Any:
        """Run preflight compatibility checks for Pydantic + LLM structured extraction."""
        from genai_tk.extra.structured.linkml_validator import validate_linkml_for_extraction

        return validate_linkml_for_extraction(
            self.schema_path,
            root_class=root_class or self.root_class_name,
            check_pydantic_generation=check_pydantic_generation,
            max_enum_values_warning=max_enum_values_warning,
            extra_fields=extra_fields,
            empty_list_for_multivalued_slots=empty_list_for_multivalued_slots,
        )

    def generate_pydantic_code(
        self,
        extra_fields: str = "forbid",
        format_with_ruff: bool = True,
        empty_list_for_multivalued_slots: bool = False,
    ) -> str:
        """Generate Pydantic v2 code from this LinkML schema."""
        import subprocess

        gen = PydanticGenerator(
            str(self.schema_path),
            extra_fields=extra_fields,  # ty: ignore[invalid-argument-type]
            empty_list_for_multivalued_slots=empty_list_for_multivalued_slots,
        )
        code = gen.serialize()
        # LinkML intentionally freezes metadata while Pydantic's RootModel base remains mutable.
        code = code.replace(
            "class LinkMLMeta(RootModel):\n    root: dict[str, Any] = {}",
            "class LinkMLMeta(RootModel):\n    root: dict[str, Any] = {}  # ty: ignore[incompatible-mutable-override]",
        )
        if format_with_ruff:
            try:
                res = subprocess.run(
                    ["ruff", "format", "-"],
                    input=code,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                if res.returncode == 0 and res.stdout:
                    code = res.stdout
            except Exception:
                pass
        return code

    def check_drift(
        self,
        target_file: Path | str,
        extra_fields: str = "forbid",
        empty_list_for_multivalued_slots: bool = False,
    ) -> tuple[bool, str]:
        """Compare generated Pydantic code against target file.

        Returns:
            (has_drift, diff_text)
        """
        target = Path(target_file)
        if not target.exists():
            return True, f"Target file '{target}' does not exist."

        current_code = target.read_text(encoding="utf-8")
        generated_code = self.generate_pydantic_code(
            extra_fields=extra_fields,
            empty_list_for_multivalued_slots=empty_list_for_multivalued_slots,
        )

        current_norm = _normalize_source_file_metadata(current_code).strip()
        generated_norm = _normalize_source_file_metadata(generated_code).strip()

        if current_norm == generated_norm:
            return False, ""

        diff = difflib.unified_diff(
            current_code.splitlines(keepends=True),
            generated_code.splitlines(keepends=True),
            fromfile=str(target),
            tofile="<generated-from-linkml>",
        )
        return True, "".join(diff)

    def validate_drift(
        self,
        target_file: Path | str,
        extra_fields: str = "forbid",
        empty_list_for_multivalued_slots: bool = False,
    ) -> None:
        """Raise LinkMLDriftError if generated code differs from target_file."""
        has_drift, diff = self.check_drift(
            target_file,
            extra_fields=extra_fields,
            empty_list_for_multivalued_slots=empty_list_for_multivalued_slots,
        )
        if has_drift:
            raise LinkMLDriftError(str(self.schema_path), str(target_file), diff)
