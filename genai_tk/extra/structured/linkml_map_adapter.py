"""Adapter helpers for linkml-map spec-driven transformations.

Centralizes linkml-map API details (spec loading, schema reference resolution)
so CLI commands and downstream factories share one code path.

Example:
    ```python
    from genai_tk.extra.structured.linkml_map_adapter import build_object_transformer

    transformer = build_object_transformer("transform/my.transform.yaml")
    result = transformer.map_object(data, source_type="Source", target_type="Target")
    ```
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from genai_tk.config_mgmt.features import require_feature

if TYPE_CHECKING:
    from linkml_map.transformer.object_transformer import ObjectTransformer


def _resolve_spec_schema(ref: Any, spec_path: Path) -> str | None:
    """Resolve a spec's source_schema/target_schema reference to a loadable locator.

    Mirrors linkml-map's own auto-detection: ``source_file`` is preferred over
    ``name``, local paths resolve relative to the spec file directory, and URLs
    are passed through for SchemaView to fetch.

    Args:
        ref: The SchemaReference (model or dict) from the loaded specification.
        spec_path: Path of the specification file used as resolution base.

    Returns:
        A path or URL string loadable by SchemaView, or None when unresolvable.
    """
    if ref is None:
        return None
    if isinstance(ref, dict):
        locator = ref.get("source_file") or ref.get("name")
    else:
        locator = getattr(ref, "source_file", None) or getattr(ref, "name", None)
    if not locator:
        return None
    locator = str(locator)
    if "://" in locator:
        return locator
    candidate = spec_path.parent / locator
    if candidate.exists():
        return str(candidate)
    if Path(locator).exists():
        return locator
    return None


def _effective_copy_directive(spec_dirs: Any, cd_dirs: Any) -> tuple[bool, set[str], set[str]]:
    """Resolve effective `(copy_all, include, exclude)` slot copy rules from `copy_directives`."""
    copy_all = False
    exclude_all = False
    includes: set[str] = set()
    excludes: set[str] = set()

    for container in (spec_dirs, cd_dirs):
        if not container:
            continue
        items = container.values() if isinstance(container, dict) else container
        for key, directive in container.items() if isinstance(container, dict) else [("*", d) for d in items]:
            if key not in ("*", "slots", "attributes"):
                continue
            d_copy = directive.get("copy_all") if isinstance(directive, dict) else getattr(directive, "copy_all", None)
            d_excl_all = (
                directive.get("exclude_all") if isinstance(directive, dict) else getattr(directive, "exclude_all", None)
            )
            d_incl = directive.get("include") if isinstance(directive, dict) else getattr(directive, "include", None)
            d_excl = directive.get("exclude") if isinstance(directive, dict) else getattr(directive, "exclude", None)
            if d_copy:
                copy_all = True
                exclude_all = False
            if d_excl_all:
                exclude_all = True
                copy_all = False
            if d_incl:
                includes.update(str(x) for x in d_incl)
            if d_excl:
                excludes.update(str(x) for x in d_excl)

    return (copy_all and not exclude_all), includes, excludes


def _expand_copy_directives_on_transformer(transformer: ObjectTransformer) -> None:
    """Materialize `copy_directives` (`copy_all`, `include`, `exclude`) for `ObjectTransformer`.

    Upstream `linkml-map` 0.6 evaluates `copy_directives` in `SchemaMapper` (`derive-schema`)
    but leaves unmentioned slots out of `ObjectTransformer`. Expanding shared source/target
    slots (and transitively referenced inlined classes when top-level `copy_all` is set)
    allows same-schema and profile transformations to declare only modified slots.
    """
    from linkml_map.datamodel.transformer_model import ClassDerivation, SlotDerivation, TransformationSpecification
    from linkml_runtime.utils.schemaview import SchemaView

    spec = transformer.specification
    src_sv = transformer.source_schemaview
    tgt_sv = transformer.target_schemaview
    if spec is None or src_sv is None or tgt_sv is None:
        return
    if not isinstance(spec, TransformationSpecification):
        raise TypeError("ObjectTransformer must load its transformation specification before expanding copy directives")
    if not isinstance(src_sv, SchemaView) or not isinstance(tgt_sv, SchemaView):
        raise TypeError(
            "ObjectTransformer must load its source and target SchemaViews before expanding copy directives"
        )

    class_derivations = spec.class_derivations
    if class_derivations is None:
        spec.class_derivations = []
        class_derivations = spec.class_derivations

    src_classes = set(src_sv.all_classes())
    tgt_classes = set(tgt_sv.all_classes())
    spec_copy_all, _, _ = _effective_copy_directive(spec.copy_directives, None)

    # Auto-add identity ClassDerivations for shared inlined child classes when top-level copy_all is set
    if spec_copy_all:
        existing_sources = {str(cd.populated_from or cd.name) for cd in class_derivations}
        queue = list(class_derivations)
        while queue:
            cd = queue.pop(0)
            src_cls = str(cd.populated_from or cd.name)
            if src_cls not in src_classes:
                continue
            for slot in src_sv.class_induced_slots(src_cls):
                rng = str(slot.range or "")
                if rng in src_classes and rng in tgt_classes and rng not in existing_sources:
                    new_cd = ClassDerivation(name=rng, populated_from=rng)
                    class_derivations.append(new_cd)
                    existing_sources.add(rng)
                    queue.append(new_cd)

    for cd in class_derivations:
        copy_all, includes, excludes = _effective_copy_directive(spec.copy_directives, cd.copy_directives)
        if not copy_all and not includes:
            continue
        src_cls = str(cd.populated_from or cd.name)
        tgt_cls = str(cd.name)
        if src_cls not in src_classes or tgt_cls not in tgt_classes:
            continue
        src_slots = {s.name for s in src_sv.class_induced_slots(src_cls)}
        tgt_slots = [s.name for s in tgt_sv.class_induced_slots(tgt_cls)]
        slot_derivations = cd.slot_derivations
        if slot_derivations is None:
            cd.slot_derivations = {}
            slot_derivations = cd.slot_derivations
        for s_name in tgt_slots:
            if s_name in slot_derivations or s_name in excludes or s_name not in src_slots:
                continue
            if copy_all or s_name in includes:
                slot_derivations[s_name] = SlotDerivation(name=s_name, populated_from=s_name)

    # linkml-map's cache is nullable at runtime, despite its non-optional annotation.
    transformer._derived_specification = None  # ty: ignore[invalid-assignment]


def _expand_copy_directives_in_dict(
    data: dict[str, Any],
    src_sv: Any,
    tgt_sv: Any,
) -> None:
    """Expand `copy_directives` on a normalized spec dict prior to semantic validation."""
    if src_sv is None or tgt_sv is None:
        return
    src_classes = set(src_sv.all_classes())
    tgt_classes = set(tgt_sv.all_classes())
    spec_dirs = data.get("copy_directives")
    spec_copy_all, _, _ = _effective_copy_directive(spec_dirs, None)

    cds: list[dict[str, Any]] = list(data.get("class_derivations") or [])
    if spec_copy_all:
        existing_sources = {str(cd.get("populated_from") or cd.get("name")) for cd in cds if isinstance(cd, dict)}
        queue = [cd for cd in cds if isinstance(cd, dict)]
        while queue:
            cd = queue.pop(0)
            src_cls = str(cd.get("populated_from") or cd.get("name") or "")
            if src_cls not in src_classes:
                continue
            for slot in src_sv.class_induced_slots(src_cls):
                rng = str(slot.range or "")
                if rng in src_classes and rng in tgt_classes and rng not in existing_sources:
                    new_cd: dict[str, Any] = {"name": rng, "populated_from": rng, "slot_derivations": {}}
                    cds.append(new_cd)
                    existing_sources.add(rng)
                    queue.append(new_cd)
        data["class_derivations"] = cds

    for cd in cds:
        if not isinstance(cd, dict):
            continue
        copy_all, includes, excludes = _effective_copy_directive(spec_dirs, cd.get("copy_directives"))
        if not copy_all and not includes:
            continue
        src_cls = str(cd.get("populated_from") or cd.get("name") or "")
        tgt_cls = str(cd.get("name") or "")
        if src_cls not in src_classes or tgt_cls not in tgt_classes:
            continue
        src_slots = {s.name for s in src_sv.class_induced_slots(src_cls)}
        tgt_slots = [s.name for s in tgt_sv.class_induced_slots(tgt_cls)]
        sds = cd.get("slot_derivations")
        if isinstance(sds, list):
            derived_names = {str(sd.get("name")) for sd in sds if isinstance(sd, dict)}
            for s_name in tgt_slots:
                if s_name in derived_names or s_name in excludes or s_name not in src_slots:
                    continue
                if copy_all or s_name in includes:
                    sds.append({"name": s_name, "populated_from": s_name})
        else:
            sd_map: dict[str, Any] = dict(sds or {})
            for s_name in tgt_slots:
                if s_name in sd_map or s_name in excludes or s_name not in src_slots:
                    continue
                if copy_all or s_name in includes:
                    sd_map[s_name] = {"name": s_name, "populated_from": s_name}
            cd["slot_derivations"] = sd_map


def validate_map_spec_file(
    spec_path: Path | str,
    *,
    source_schema: Path | str | None = None,
    target_schema: Path | str | None = None,
    strict: bool = False,
) -> list[Any]:
    """Validate a `linkml-map` specification file (structural + semantic + `copy_directives` + `ctx`)."""
    require_feature("linkml-map", context="validate_map_spec_file")

    import yaml
    from linkml_map import validator as lm_validator
    from linkml_runtime.utils.schemaview import SchemaView

    # Register framework `ctx` extension function in linkml-map's expression safe-names set
    if "ctx" not in lm_validator._EXPR_SAFE_NAMES:
        lm_validator._EXPR_SAFE_NAMES = frozenset({*lm_validator._EXPR_SAFE_NAMES, "ctx"})

    spec_p = Path(spec_path)
    raw = yaml.safe_load(spec_p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return lm_validator.validate_spec_file(
            spec_p,
            source_schema=source_schema,
            target_schema=target_schema,
            strict=strict,
        )

    normalized, pre_msgs = lm_validator._normalize_and_collect_messages(raw)
    struct_msgs = lm_validator._validate_structural(normalized)
    if struct_msgs:
        return [*pre_msgs, *struct_msgs]

    src_loc = str(source_schema) if source_schema else _resolve_spec_schema(normalized.get("source_schema"), spec_p)
    tgt_loc = str(target_schema) if target_schema else _resolve_spec_schema(normalized.get("target_schema"), spec_p)
    src_sv = SchemaView(src_loc) if src_loc and ("://" in src_loc or Path(src_loc).exists()) else None
    tgt_sv = SchemaView(tgt_loc) if tgt_loc and ("://" in tgt_loc or Path(tgt_loc).exists()) else None

    _expand_copy_directives_in_dict(normalized, src_sv, tgt_sv)
    sem_msgs = lm_validator.validate_spec_semantics(
        normalized,
        source_schema=source_schema,
        target_schema=target_schema,
        source_schemaview=src_sv,
        target_schemaview=tgt_sv,
        strict=strict,
        spec_base_path=spec_p.parent,
    )
    return [*pre_msgs, *sem_msgs]


def build_object_transformer(
    spec_path: Path | str,
    source_schema: Path | str | None = None,
    target_schema: Path | str | None = None,
    strict: bool = False,
) -> ObjectTransformer:
    """Build an ObjectTransformer from a spec file, resolving schema references.

    The specification's ``source_schema``/``target_schema`` references are
    resolved relative to the spec file when not overridden explicitly, and
    ``copy_directives`` (`copy_all`, `include`, `exclude`) are materialized
    into pass-through slot derivations.

    Args:
        spec_path: Transformation specification YAML file.
        source_schema: Explicit source schema path override.
        target_schema: Explicit target schema path override.
        strict: Raise on unresolved expression references and enum mismatches.

    Returns:
        A ready-to-use ObjectTransformer.
    """
    require_feature("linkml-map", context="build_object_transformer")

    from linkml_map.transformer.object_transformer import ObjectTransformer
    from linkml_runtime.utils.schemaview import SchemaView

    spec_path = Path(spec_path)
    transformer = ObjectTransformer(
        specification=spec_path,
        source_schemaview=source_schema,
        target_schemaview=target_schema,
        strict=strict,
    )
    spec = transformer.specification
    if transformer.source_schemaview is None:
        locator = _resolve_spec_schema(getattr(spec, "source_schema", None), spec_path)
        if locator:
            transformer.load_source_schema(locator)
    if transformer.target_schemaview is None:
        locator = _resolve_spec_schema(getattr(spec, "target_schema", None), spec_path)
        if locator:
            transformer.target_schemaview = SchemaView(locator)
    _expand_copy_directives_on_transformer(transformer)
    return transformer
