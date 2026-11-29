"""Unit tests for the LinkML preflight validator (linkml_validator.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

try:
    from genai_tk.extra.structured.linkml_contract import LinkMLContract
    from genai_tk.extra.structured.linkml_validator import (
        ValidationSeverity,
        validate_linkml_for_extraction,
    )
except ImportError:
    pytest.skip("linkml feature not installed", allow_module_level=True)


def _write_schema(tmp_path: Path, name: str, content: str) -> Path:
    p = tmp_path / name
    p.write_text(content, encoding="utf-8")
    return p


def test_clean_schema_passes_strict(tmp_path: Path) -> None:
    schema = _write_schema(
        tmp_path,
        "clean.yaml",
        """
id: https://example.org/clean
name: clean
imports:
  - linkml:types
default_range: string

enums:
  Severity:
    description: Issue severity
    permissible_values:
      LOW:
        description: Minor issue
      HIGH:
        description: Critical issue

classes:
  Item:
    attributes:
      id:
        identifier: true
        required: true
      label:
        required: true
  Report:
    tree_root: true
    attributes:
      title:
        required: true
      severity:
        range: Severity
        required: true
      items:
        range: Item
        multivalued: true
        inlined_as_list: true
        required: true
""",
    )
    report = validate_linkml_for_extraction(schema)
    assert report.is_valid
    assert report.is_strict_valid
    assert report.root_class == "Report"
    assert "Report" in report.checked_classes
    assert "Item" in report.checked_classes
    assert "Severity" in report.checked_enums


def test_inlined_as_dict_error_detected(tmp_path: Path) -> None:
    schema = _write_schema(
        tmp_path,
        "dict_inlined.yaml",
        """
id: https://example.org/dict_inlined
name: dict_inlined
imports:
  - linkml:types
default_range: string

classes:
  Child:
    attributes:
      id:
        identifier: true
        required: true
      name:
        required: true
  Parent:
    tree_root: true
    attributes:
      children:
        range: Child
        multivalued: true
        inlined: true
""",
    )
    report = validate_linkml_for_extraction(schema)
    assert not report.is_valid
    codes = {i.code for i in report.errors}
    assert "INLINED_AS_DICT" in codes


def test_inlined_false_is_allowed_with_info(tmp_path: Path) -> None:
    schema = _write_schema(
        tmp_path,
        "ref_only.yaml",
        """
id: https://example.org/ref_only
name: ref_only
imports:
  - linkml:types
default_range: string

classes:
  Child:
    attributes:
      id:
        identifier: true
        required: true
  Parent:
    tree_root: true
    attributes:
      child_ids:
        range: Child
        multivalued: true
        inlined: false
        required: true
""",
    )
    report = validate_linkml_for_extraction(schema)
    assert report.is_valid
    assert any(i.code == "FOREIGN_KEY_REF_UNENFORCED" and i.severity == ValidationSeverity.INFO for i in report.issues)


def test_dynamic_enum_and_enum_inheritance_errors(tmp_path: Path) -> None:
    schema = _write_schema(
        tmp_path,
        "bad_enums.yaml",
        """
id: https://example.org/bad_enums
name: bad_enums
imports:
  - linkml:types
default_range: string

enums:
  BaseStatus:
    permissible_values:
      OPEN:
        description: Open
  ChildStatus:
    is_a: BaseStatus
    permissible_values:
      PAUSED:
        description: Paused
  DynamicOntoEnum:
    reachable_from:
      source_ontology: obo:hp
      source_nodes:
        - HP:0000118

classes:
  Doc:
    tree_root: true
    attributes:
      status:
        range: ChildStatus
      term:
        range: DynamicOntoEnum
""",
    )
    report = validate_linkml_for_extraction(schema)
    assert not report.is_valid
    error_codes = {i.code for i in report.errors}
    assert "ENUM_INHERITANCE_DROPPED" in error_codes
    assert "DYNAMIC_ENUM_UNCONSTRAINED" in error_codes


def test_missing_pv_descriptions_and_large_enum_warnings(tmp_path: Path) -> None:
    pvs = "\n".join(f"      VAL_{i}: {{}}" for i in range(15))
    schema = _write_schema(
        tmp_path,
        "large_undescribed.yaml",
        f"""
id: https://example.org/large
name: large
imports:
  - linkml:types
default_range: string

enums:
  BigCode:
    permissible_values:
{pvs}

classes:
  Doc:
    tree_root: true
    attributes:
      code:
        range: BigCode
""",
    )
    report = validate_linkml_for_extraction(schema, max_enum_values_warning=10)
    assert report.is_valid  # warnings only
    assert not report.is_strict_valid
    warning_codes = {i.code for i in report.warnings}
    assert "ENUM_PV_MISSING_DESCRIPTION" in warning_codes
    assert "LARGE_ENUM_TAXONOMY" in warning_codes


def test_non_standard_enum_values_and_recursive_and_abstract_checks(tmp_path: Path) -> None:
    schema = _write_schema(
        tmp_path,
        "complex.yaml",
        """
id: https://example.org/complex
name: complex
imports:
  - linkml:types
default_range: string

enums:
  NonStd:
    permissible_values:
      in progress:
        description: Active
      1st-tier:
        description: Priority

classes:
  AbstractBase:
    abstract: true
    attributes:
      name:
        required: true
  SubA:
    is_a: AbstractBase
    attributes:
      val:
        range: decimal
  TreeNode:
    tree_root: true
    annotations:
      prompt_skip: true
    attributes:
      label:
        required: true
        pattern: "^[A-Z]+$"
      status:
        range: NonStd
      children:
        range: TreeNode
        multivalued: true
        inlined_as_list: true
        required: true
      poly:
        range: AbstractBase
""",
    )
    report = validate_linkml_for_extraction(schema)
    assert report.is_valid
    all_codes = {i.code for i in report.issues}
    assert "NON_STANDARD_ENUM_VALUE" in all_codes
    assert "RECURSIVE_CLASS_DETECTED" in all_codes
    assert "POLYMORPHIC_ABSTRACT_RANGE" in all_codes
    assert "REGEX_PATTERN_CAVEAT" in all_codes
    assert "DECIMAL_UNION_TYPE" in all_codes
    assert "PROMPT_ANNOTATION_TYPO" in all_codes


def test_missing_and_abstract_root_class(tmp_path: Path) -> None:
    schema = _write_schema(
        tmp_path,
        "roots.yaml",
        """
id: https://example.org/roots
name: roots
imports:
  - linkml:types
default_range: string

classes:
  AbsRoot:
    abstract: true
    attributes:
      name:
        required: true
""",
    )
    rep_missing = validate_linkml_for_extraction(schema, root_class="DoesNotExist")
    assert not rep_missing.is_valid
    assert any(i.code == "MISSING_ROOT_CLASS" for i in rep_missing.errors)

    rep_abstract = validate_linkml_for_extraction(schema, root_class="AbsRoot")
    assert not rep_abstract.is_valid
    assert any(i.code == "ABSTRACT_ROOT_CLASS" for i in rep_abstract.errors)

    rep_no_tree_root = validate_linkml_for_extraction(schema)
    assert any(i.code == "NO_TREE_ROOT" for i in rep_no_tree_root.warnings)


def test_contract_validate_schema_delegation(tmp_path: Path) -> None:
    schema = _write_schema(
        tmp_path,
        "via_contract.yaml",
        """
id: https://example.org/via_contract
name: via_contract
imports:
  - linkml:types
default_range: string

classes:
  Simple:
    tree_root: true
    attributes:
      name:
        required: true
""",
    )
    contract = LinkMLContract(schema)
    report = contract.validate_schema()
    assert report.is_valid
    assert "LinkML Preflight Check" in report.format_text()
