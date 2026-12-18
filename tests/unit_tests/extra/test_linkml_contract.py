"""Unit tests for LinkMLContract, SchemaView introspection, and neutral documentation."""

import runpy
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

try:
    from genai_tk.extra.structured.exceptions import LinkMLDriftError, LinkMLSchemaNotFoundError
    from genai_tk.extra.structured.linkml_contract import (
        EnumDocumentation,
        LinkMLContract,
        SchemaDocumentation,
    )
except ImportError:
    pytest.skip("linkml feature not installed", allow_module_level=True)

RESUME_SCHEMA = Path(__file__).parent.parent.parent / "linkml_src" / "resume.yaml"
DELIVERY_NOTE_SCHEMA = Path(__file__).parent.parent.parent / "linkml_src" / "delivery_note.yaml"
ENUMS_SCHEMA = Path(__file__).parent.parent.parent / "linkml_src" / "enums_fixture.yaml"
GENERATED_RESUME = Path(__file__).parent.parent.parent / "generated" / "resume.py"


def test_schema_not_found_raises() -> None:
    with pytest.raises(LinkMLSchemaNotFoundError):
        LinkMLContract("non_existent_file_123.yaml")


def test_contract_schema_and_closure_hash() -> None:
    contract = LinkMLContract(RESUME_SCHEMA)
    h1 = contract.schema_hash
    h2 = contract.closure_hash
    assert isinstance(h1, str) and len(h1) > 0
    assert isinstance(h2, str) and len(h2) > 0
    # Deterministic
    assert contract.schema_hash == h1
    assert contract.closure_hash == h2


def test_contract_resolve_root_class() -> None:
    contract = LinkMLContract(
        RESUME_SCHEMA,
        root_class="Resume",
        generated_module="tests.generated.resume",
    )
    cls = contract.resolve_root_class()
    assert issubclass(cls, BaseModel)
    assert cls.__name__ == "Resume"


def test_contract_resolve_root_class_tree_root_detection() -> None:
    # If root_class is None, it should detect tree_root: true from schema
    contract = LinkMLContract(
        RESUME_SCHEMA,
        root_class=None,
        generated_module="tests.generated.resume",
    )
    cls = contract.resolve_root_class()
    assert cls.__name__ == "Resume"


def test_contract_schema_documentation() -> None:
    contract = LinkMLContract(ENUMS_SCHEMA)
    docs = contract.get_schema_documentation()
    assert isinstance(docs, SchemaDocumentation)
    assert "EnumItem" in docs.classes
    assert "item_id" in docs.fields["EnumItem"]
    assert "ProcessingStatus" in docs.enums

    enum_doc = docs.enums["ProcessingStatus"]
    assert isinstance(enum_doc, EnumDocumentation)
    assert enum_doc.description == "Lifecycle processing status of an item."
    assert "PENDING" in enum_doc.values
    assert enum_doc.values["PENDING"] == "Awaiting initial review or ingestion."
    assert enum_doc.values["COMPLETED"] == "Successfully analyzed and validated."


def test_contract_enum_glossary_generation() -> None:
    contract = LinkMLContract(ENUMS_SCHEMA)
    glossary = contract.get_enum_glossary()
    assert "### Allowed Values and Descriptions" in glossary
    assert "#### ProcessingStatus" in glossary
    assert "PENDING" in glossary
    assert "Awaiting initial review or ingestion." in glossary
    assert "COMPLETED" in glossary


def test_contract_slot_prompt_guidance() -> None:
    contract = LinkMLContract(RESUME_SCHEMA)
    guidance = contract.get_slot_prompt_guidance("Resume")
    assert "### Field Extraction Guidance" in guidance
    assert "name" in guidance
    assert "Full name of the candidate" in guidance


def test_contract_drift_check_matches_generated_file() -> None:
    contract = LinkMLContract(RESUME_SCHEMA)
    has_drift, diff = contract.check_drift(GENERATED_RESUME)
    assert not has_drift, f"Expected no drift, got: {diff}"
    assert diff == ""


def test_generated_metadata_remains_frozen_and_drift_free(tmp_path: Path) -> None:
    contract = LinkMLContract(RESUME_SCHEMA)
    target = tmp_path / "generated_resume.py"
    target.write_text(contract.generate_pydantic_code(), encoding="utf-8")
    namespace = runpy.run_path(str(target))
    metadata = namespace["LinkMLMeta"]({"key": "value"})
    with pytest.raises(ValidationError, match="frozen"):
        metadata.root = {}
    assert contract.check_drift(target) == (False, "")


def test_metadata_annotation_does_not_hide_schema_drift(tmp_path: Path) -> None:
    contract = LinkMLContract(RESUME_SCHEMA)
    target = tmp_path / "generated_resume.py"
    code = contract.generate_pydantic_code()
    target.write_text(code.replace("root: dict[str, Any] = {}", 'root: dict[str, Any] = {"changed": True}'))
    assert contract.check_drift(target)[0]


def test_contract_drift_check_detects_modification(tmp_path: Path) -> None:
    contract = LinkMLContract(RESUME_SCHEMA)
    modified_target = tmp_path / "resume_modified.py"
    modified_target.write_text("# modified code", encoding="utf-8")

    has_drift, diff = contract.check_drift(modified_target)
    assert has_drift
    assert len(diff) > 0

    with pytest.raises(LinkMLDriftError):
        contract.validate_drift(modified_target)


def test_closure_hash_tracks_transitive_local_imports(tmp_path: Path) -> None:
    c_file = tmp_path / "base_c.yaml"
    b_file = tmp_path / "mid_b.yaml"
    a_file = tmp_path / "top_a.yaml"

    c_file.write_text(
        """
id: https://example.org/base_c
name: base_c
imports:
  - linkml:types
enums:
  Color:
    permissible_values:
      RED:
        description: Red color
""",
        encoding="utf-8",
    )
    b_file.write_text(
        """
id: https://example.org/mid_b
name: mid_b
imports:
  - base_c
classes:
  BaseItem:
    attributes:
      color:
        range: Color
""",
        encoding="utf-8",
    )
    a_file.write_text(
        """
id: https://example.org/top_a
name: top_a
imports:
  - mid_b
classes:
  TopItem:
    tree_root: true
    is_a: BaseItem
""",
        encoding="utf-8",
    )

    h_before = LinkMLContract(a_file).closure_hash
    # Modify 2nd-level transitive import C
    c_file.write_text(
        c_file.read_text(encoding="utf-8") + "      BLUE:\n        description: Blue color\n", encoding="utf-8"
    )
    h_after = LinkMLContract(a_file).closure_hash
    assert h_before != h_after


def test_enum_glossary_taxonomy_aliases_meaning_and_undescribed_pvs(tmp_path: Path) -> None:
    schema = tmp_path / "taxonomy.yaml"
    schema.write_text(
        """
id: https://example.org/taxonomy
name: taxonomy
imports:
  - linkml:types
prefixes:
  ex: https://example.org/ex/
default_range: string

enums:
  IssueTaxonomy:
    description: Hierarchical issue taxonomy
    permissible_values:
      HARDWARE:
        description: Physical equipment fault
        meaning: ex:HW
      NETWORK:
        is_a: HARDWARE
        description: Network interface or cabling fault
        aliases:
          - net_issue
          - connectivity
      OTHER: {}
  UnrelatedEnum:
    description: Should not appear when scoped to Ticket
    permissible_values:
      FOO:
        description: Foo value

classes:
  Ticket:
    tree_root: true
    attributes:
      category:
        range: IssueTaxonomy
        required: true
""",
        encoding="utf-8",
    )
    contract = LinkMLContract(schema, root_class="Ticket")
    docs = contract.get_schema_documentation()
    tax = docs.enums["IssueTaxonomy"]
    assert "OTHER" in tax.values  # undescribed PV preserved
    assert tax.hierarchy == {"NETWORK": "HARDWARE"}
    assert tax.aliases == {"NETWORK": ["net_issue", "connectivity"]}
    assert tax.meanings == {"HARDWARE": "ex:HW"}

    scoped_glossary = contract.get_enum_glossary(root_class="Ticket")
    assert "IssueTaxonomy" in scoped_glossary
    assert "UnrelatedEnum" not in scoped_glossary
    assert "- `HARDWARE`: Physical equipment fault (meaning: ex:HW)" in scoped_glossary
    assert "  - `NETWORK`: Network interface or cabling fault (aliases: net_issue, connectivity)" in scoped_glossary
    assert "- `OTHER`" in scoped_glossary


def test_recursive_ontogpt_prompt_guidance_across_nested_classes(tmp_path: Path) -> None:
    schema = tmp_path / "ontogpt_nested.yaml"
    schema.write_text(
        """
id: https://example.org/ontogpt_nested
name: ontogpt_nested
imports:
  - linkml:types
default_range: string

classes:
  LineItem:
    annotations:
      prompt: "Extract one entry per physical line item, ignoring subtotals."
    attributes:
      sku:
        required: true
        annotations:
          prompt: "Uppercase product code."
          prompt.examples: "ART-001, SKU-99"
      internal_seq:
        annotations:
          prompt: "Should be skipped"
          prompt.skip: true
      unit:
        examples:
          - value: "kg"
            description: "kilograms"
  Order:
    tree_root: true
    annotations:
      prompt: "Extract order header and all line items."
    attributes:
      order_id:
        required: true
        annotations:
          prompt: "Order identifier from top-right box."
          prompt.note: "Strip leading # sign."
      lines:
        range: LineItem
        multivalued: true
        inlined_as_list: true
        required: true
""",
        encoding="utf-8",
    )
    contract = LinkMLContract(schema, root_class="Order")
    guidance = contract.get_slot_prompt_guidance("Order")
    assert "#### Order" in guidance
    assert "Class guidance: Extract order header and all line items." in guidance
    assert "Note: Strip leading # sign." in guidance
    assert "#### LineItem" in guidance
    assert "Class guidance: Extract one entry per physical line item, ignoring subtotals." in guidance
    assert "Examples: ART-001, SKU-99" in guidance
    assert "Examples: kg (kilograms)" in guidance
    assert "internal_seq" not in guidance
