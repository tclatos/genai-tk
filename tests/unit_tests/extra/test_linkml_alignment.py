"""Unit tests for the cross-schema CURIE alignment validator (linkml_alignment.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

try:
    from genai_tk.extra.structured.linkml_alignment import (
        ValidationSeverity,
        _iter_curie_refs,
        _ReferenceIndex,
        validate_alignment,
    )
except ImportError:
    pytest.skip("linkml feature not installed", allow_module_level=True)

REFERENCE_YAML = """
id: https://example.org/ref
name: ref_ontology
default_prefix: ex
default_range: string
prefixes:
  ex: http://example.org/ref#
  rtm: http://example.org/rtm#
imports:
  - linkml:types

slots:
  located_at:
    slot_uri: ex:isLocatedBy
    range: string

enums:
  tTrackType:
    permissible_values:
      mainTrack:
        title: main track
      sidingTrack:
        title: siding track
      obsoleteTrack:
        deprecated: Use mainTrack or sidingTrack

classes:
  Signal:
    attributes:
      id:
        identifier: true
      located_at:
        range: string
  SwitchIS:
    class_uri: ex:SwitchIS
    attributes:
      id:
        identifier: true
  OldGantry:
    deprecated: Replaced by NewGantry
    attributes:
      id:
        identifier: true
  RtmPlace:
    class_uri: rtm:TopologicalPlace
    attributes:
      id:
        identifier: true
"""


def _write(tmp_path: Path, name: str, content: str) -> Path:
    p = tmp_path / name
    p.write_text(content.strip() + "\n", encoding="utf-8")
    return p


def _reference(tmp_path: Path) -> Path:
    return _write(tmp_path, "ref.yaml", REFERENCE_YAML)


@pytest.mark.parametrize("list_form", [False, True], ids=["keyed", "list"])
def test_raw_enum_values_preserve_deprecated_reference_targets(tmp_path: Path, list_form: bool) -> None:
    from linkml_runtime.utils.schemaview import SchemaView

    view = SchemaView(str(_reference(tmp_path)))
    enum = view.get_enum("tTrackType")
    assert enum is not None
    value = {"text": "retiredTrack", "deprecated": "Use mainTrack"}
    enum.permissible_values = [value] if list_form else {"retiredTrack": value}

    target = _ReferenceIndex(view).lookup("ex:tTrackType.retiredTrack", {})
    assert target is not None
    assert target.deprecated == "Use mainTrack"


@pytest.mark.parametrize("list_form", [False, True], ids=["keyed", "list"])
def test_raw_enum_values_include_meaning_in_alignment_checks(tmp_path: Path, list_form: bool) -> None:
    from linkml_runtime.utils.schemaview import SchemaView

    view = SchemaView(str(_reference(tmp_path)))
    enum = view.get_enum("tTrackType")
    assert enum is not None
    value = {"text": "MAIN", "meaning": "ex:tTrackType.mainTrack"}
    enum.permissible_values = [value] if list_form else {"MAIN": value}

    assert ("enum tTrackType:MAIN", "meaning", "ex:tTrackType.mainTrack") in list(_iter_curie_refs(view))


def test_valid_alignments_pass_strict(tmp_path: Path) -> None:
    ref = _reference(tmp_path)
    app = _write(
        tmp_path,
        "app.yaml",
        """
id: https://example.org/app
name: app
default_prefix: app
default_range: string
prefixes:
  app: http://example.org/app#
  ex: http://example.org/ref#
  rtm: http://example.org/rtm#
imports:
  - linkml:types

enums:
  TrackKind:
    permissible_values:
      MAIN:
        meaning: ex:tTrackType.mainTrack
      SIDING:
        meaning: ex:tTrackType.sidingTrack

classes:
  AppSignal:
    class_uri: app:AppSignal
    exact_mappings:
      - ex:Signal
    attributes:
      id:
        identifier: true
      place:
        close_mappings:
          - rtm:TopologicalPlace
""",
    )
    report = validate_alignment(app, ref)
    assert report.is_valid, report.format_text()
    assert report.is_strict_valid, report.format_text()
    assert report.checked_curies >= 4
    # app: is a local extension prefix not declared by the reference -> skipped
    assert report.skipped_curies >= 1


def test_typo_unknown_curie_with_suggestion(tmp_path: Path) -> None:
    ref = _reference(tmp_path)
    app = _write(
        tmp_path,
        "app_typo.yaml",
        """
id: https://example.org/app_typo
name: app_typo
default_prefix: ex
default_range: string
prefixes:
  ex: http://example.org/ref#
imports:
  - linkml:types

classes:
  AlmostSwitch:
    exact_mappings:
      - ex:SwitchISS
    attributes:
      id:
        identifier: true
""",
    )
    report = validate_alignment(app, ref)
    assert not report.is_valid
    errs = [i for i in report.errors if i.code == "KG_ALIGN_UNKNOWN_CURIE"]
    assert len(errs) == 1
    assert errs[0].element == "class AlmostSwitch"
    assert errs[0].suggestion == "ex:SwitchIS"


def test_deprecated_target_warns(tmp_path: Path) -> None:
    ref = _reference(tmp_path)
    app = _write(
        tmp_path,
        "app_dep.yaml",
        """
id: https://example.org/app_dep
name: app_dep
default_prefix: ex
default_range: string
prefixes:
  ex: http://example.org/ref#
imports:
  - linkml:types

enums:
  TrackKind:
    permissible_values:
      LEGACY:
        meaning: ex:tTrackType.obsoleteTrack

classes:
  LegacyGantry:
    exact_mappings:
      - ex:OldGantry
    attributes:
      id:
        identifier: true
""",
    )
    report = validate_alignment(app, ref)
    assert report.is_valid
    assert not report.is_strict_valid
    codes = {i.code for i in report.warnings}
    assert codes == {"KG_ALIGN_DEPRECATED_TARGET"}


def test_cross_prefix_citation_warns_mismatch(tmp_path: Path) -> None:
    ref = _reference(tmp_path)
    app = _write(
        tmp_path,
        "app_xpfx.yaml",
        """
id: https://example.org/app_xpfx
name: app_xpfx
default_prefix: app
default_range: string
prefixes:
  app: http://example.org/app#
  ex: http://example.org/ref#
  rtm: http://example.org/rtm#
imports:
  - linkml:types

classes:
  ZoneRef:
    broad_mappings:
      - rtm:Signal
    attributes:
      id:
        identifier: true
""",
    )
    report = validate_alignment(app, ref)
    # Resolvable concept cited under a sibling namespace: warning, not error
    assert report.is_valid
    assert not report.is_strict_valid
    mismatches = [i for i in report.warnings if i.code == "KG_ALIGN_PREFIX_MISMATCH"]
    assert len(mismatches) == 1
    assert "ex:Signal" in mismatches[0].message
    assert mismatches[0].suggestion == "Use 'ex:Signal' instead of 'rtm:Signal'."


def test_undeclared_prefix_errors(tmp_path: Path) -> None:
    ref = _reference(tmp_path)
    app = _write(
        tmp_path,
        "app_pfx.yaml",
        """
id: https://example.org/app_pfx
name: app_pfx
default_prefix: ex
default_range: string
prefixes:
  ex: http://example.org/ref#
  zz: http://example.org/zz#
imports:
  - linkml:types

classes:
  Mapped:
    exact_mappings:
      - zz:Something
    attributes:
      id:
        identifier: true
""",
    )
    report = validate_alignment(app, ref)
    # zz: is declared in the app but not in the reference -> unverifiable, skipped (no error)
    assert report.is_valid
    assert report.skipped_curies >= 1

    app2 = _write(
        tmp_path,
        "app_pfx2.yaml",
        """
id: https://example.org/app_pfx2
name: app_pfx2
default_prefix: ex
default_range: string
prefixes:
  ex: http://example.org/ref#
imports:
  - linkml:types

classes:
  Mapped:
    exact_mappings:
      - rtm:TopologicalPlace
    attributes:
      id:
        identifier: true
""",
    )
    report2 = validate_alignment(app2, ref)
    # rtm: is a reference namespace but not declared in the app schema
    assert not report2.is_valid
    codes = {i.code for i in report2.errors}
    assert "KG_ALIGN_UNDECLARED_PREFIX" in codes


def test_prefix_expansion_mismatch_warns(tmp_path: Path) -> None:
    ref = _reference(tmp_path)
    app = _write(
        tmp_path,
        "app_mismatch.yaml",
        """
id: https://example.org/app_mismatch
name: app_mismatch
default_prefix: ex
default_range: string
prefixes:
  ex: http://example.org/WRONG#
imports:
  - linkml:types

classes:
  Mapped:
    exact_mappings:
      - ex:Signal
    attributes:
      id:
        identifier: true
""",
    )
    report = validate_alignment(app, ref)
    warn_codes = {i.code for i in report.warnings}
    assert "KG_ALIGN_PREFIX_MISMATCH" in warn_codes
    assert not report.is_strict_valid


def test_malformed_meaning_warns(tmp_path: Path) -> None:
    ref = _reference(tmp_path)
    app = _write(
        tmp_path,
        "app_bare.yaml",
        """
id: https://example.org/app_bare
name: app_bare
default_prefix: ex
default_range: string
prefixes:
  ex: http://example.org/ref#
imports:
  - linkml:types

enums:
  Kind:
    permissible_values:
      BARE:
        meaning: NotACurie

classes:
  C:
    attributes:
      id:
        identifier: true
      kind:
        range: Kind
""",
    )
    report = validate_alignment(app, ref)
    assert report.is_valid
    codes = {i.code for i in report.warnings}
    assert "KG_ALIGN_MALFORMED_CURIE" in codes


def test_slot_uri_and_counterpart_annotation_checked(tmp_path: Path) -> None:
    ref = _reference(tmp_path)
    app = _write(
        tmp_path,
        "app_slots.yaml",
        """
id: https://example.org/app_slots
name: app_slots
default_prefix: ex
default_range: string
prefixes:
  ex: http://example.org/ref#
imports:
  - linkml:types

classes:
  Device:
    attributes:
      id:
        identifier: true
      location:
        slot_uri: ex:isLocatedBy
      other:
        annotations:
          ontology_counterpart: ex:isLocatedByy
""",
    )
    report = validate_alignment(app, ref)
    errs = {i.code: i for i in report.errors}
    assert "KG_ALIGN_UNKNOWN_CURIE" in errs
    assert errs["KG_ALIGN_UNKNOWN_CURIE"].element.endswith("other")
    # ex:isLocatedBy on Device.location resolves fine
    assert not any(i.element == "slot Device.location" for i in report.issues)


def test_missing_reference_reports_error(tmp_path: Path) -> None:
    app = _write(
        tmp_path,
        "app_any.yaml",
        """
id: https://example.org/app_any
name: app_any
prefixes:
  ex: http://example.org/ref#
classes:
  C:
    attributes:
      id:
        identifier: true
""",
    )
    report = validate_alignment(app, tmp_path / "does_not_exist.yaml")
    assert not report.is_valid
    assert report.errors[0].code == "KG_ALIGN_REFERENCE_NOT_FOUND"
    text = report.format_text()
    assert "KG_ALIGN_REFERENCE_NOT_FOUND" in text


def test_severity_enum_reexported(tmp_path: Path) -> None:
    assert ValidationSeverity.ERROR.value == "error"


def test_kind_mismatch_on_class_uri_and_slot_uri_warns(tmp_path: Path) -> None:
    ref = _reference(tmp_path)
    app = _write(
        tmp_path,
        "app_kind.yaml",
        """
id: https://example.org/app_kind
name: app_kind
default_prefix: app
default_range: string
prefixes:
  app: http://example.org/app#
  ex: http://example.org/ref#
imports:
  - linkml:types

classes:
  WrongClass:
    class_uri: ex:isLocatedBy
    attributes:
      id:
        identifier: true
      wrong_slot:
        slot_uri: ex:SwitchIS
""",
    )
    report = validate_alignment(app, ref)
    assert report.is_valid
    assert not report.is_strict_valid
    kind_warns = [i for i in report.warnings if i.code == "KG_ALIGN_KIND_MISMATCH"]
    elements = {i.element for i in kind_warns}
    assert {"class WrongClass", "slot WrongClass.wrong_slot"} <= elements
