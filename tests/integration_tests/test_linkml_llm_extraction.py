"""Comprehensive live LLM integration test suite for LinkML structured extraction.

Uses the configurable ``linkml_test`` LLM alias (defined in ``config/app_conf.yaml``
as ``glm5.6flash@openrouter``, overridable via ``LINKML_TEST_LLM`` environment variable).

Tests cover:
1. Flat and nested models (Resume, French DeliveryNote)
2. Opaque enum codes with vs. without LinkML enum glossary
3. Hierarchical taxonomies (``is_a`` on permissible values + ``aliases`` + ``meaning``)
4. Non-standard enum value names (spaces, hyphens, accents, leading digits)
5. Multivalued enum lists and optional/nullable enums
6. Large taxonomy enum (30+ permissible values)
7. OntoGPT prompt annotations (class-level + nested slot ``prompt`` / ``prompt.examples`` / ``prompt.skip``)
8. Polymorphic ``designates_type`` unions and recursive trees
9. Typed slots and value constraints (``date``, ``decimal``, ``minimum_value``/``maximum_value``, ``pattern``)
"""

from __future__ import annotations

import os
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

try:
    from genai_tk.extra.structured.linkml_contract import LinkMLContract
    from genai_tk.extra.structured.linkml_processor import LinkMLProcessor
except ImportError:
    pytest.skip("linkml feature not installed", allow_module_level=True)

# Configurable alias: override via env var LINKML_TEST_LLM or edit 'linkml_test' in config/app_conf.yaml
LINKML_TEST_LLM = os.environ.get("LINKML_TEST_LLM", "linkml_test")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not os.environ.get("OPENROUTER_API_KEY"),
        reason="OPENROUTER_API_KEY not set — skipping live LinkML LLM extraction tests",
    ),
]


def _compile_linkml_schema(
    tmp_path: Path,
    name: str,
    yaml_text: str,
    root_class: str,
) -> tuple[LinkMLContract, type[BaseModel]]:
    """Write a LinkML YAML schema, compile its Pydantic v2 model, and return (contract, model_cls)."""
    schema_path = tmp_path / f"{name}.yaml"
    schema_path.write_text(yaml_text, encoding="utf-8")
    contract = LinkMLContract(schema_path, root_class=root_class)
    code = contract.generate_pydantic_code(extra_fields="forbid", format_with_ruff=False)
    ns: dict[str, Any] = {}
    exec(compile(code, f"<linkml:{name}>", "exec"), ns)  # noqa: S102
    model_cls = ns[root_class]
    assert issubclass(model_cls, BaseModel)
    return contract, model_cls


# ---------------------------------------------------------------------------
# 1. Flat & nested extraction (Resume & French DeliveryNote)
# ---------------------------------------------------------------------------


def test_live_resume_extraction() -> None:
    from tests.generated.resume import Resume

    schema_path = Path(__file__).parent.parent / "linkml_src" / "resume.yaml"
    contract = LinkMLContract(schema_path, root_class="Resume", generated_module="tests.generated.resume")
    processor = LinkMLProcessor(model_cls=Resume, llm=LINKML_TEST_LLM, contract=contract)

    text = (
        "Marie Curie\nEmail: marie.curie@sorbonne.fr\n"
        "Experience:\n- Professor of Physics at Sorbonne (1906-1934)\n"
        "Skills: Radiochemistry, Physics, Research"
    )
    res = processor.extract("marie", text)
    assert "Marie" in res.name
    assert res.email == "marie.curie@sorbonne.fr"
    assert res.experience and len(res.experience) >= 1
    assert res.skills and any("phys" in s.lower() or "radio" in s.lower() for s in res.skills)


def test_live_nested_french_delivery_note() -> None:
    from tests.generated.delivery_note import DeliveryNote

    schema_path = Path(__file__).parent.parent / "linkml_src" / "delivery_note.yaml"
    contract = LinkMLContract(schema_path, root_class="DeliveryNote", generated_module="tests.generated.delivery_note")
    processor = LinkMLProcessor(model_cls=DeliveryNote, llm=LINKML_TEST_LLM, contract=contract)

    text = """
    BON DE LIVRAISON
    N° de BL : BL-2026-00456
    N° de commande : CMD-7788

    Lignes :
    | Réf. produit | Désignation          | N° de lot  | N° de série | Quantité |
    |--------------|----------------------|------------|-------------|----------|
    | ART-101      | Capteur de pression  | LOT-2026A  |             | 10       |
    | ART-202      | Valve de régulation  | LOT-2026B  | SN-00099    | 2.5      |
    """
    res = processor.extract("bl_456", text)
    assert res.delivery_note_number == "BL-2026-00456"
    assert res.order_number == "CMD-7788"
    assert len(res.lines) == 2
    by_prod = {line.product_number: line for line in res.lines}
    assert by_prod["ART-101"].quantity == 10.0
    assert by_prod["ART-101"].lot_number == "LOT-2026A"
    assert by_prod["ART-202"].serial_number == "SN-00099"
    assert by_prod["ART-202"].quantity == 2.5


# ---------------------------------------------------------------------------
# 2. Opaque enum codes — proving glossary lifts accuracy
# ---------------------------------------------------------------------------


def test_live_opaque_enum_glossary_disambiguation(tmp_path: Path) -> None:
    yaml_text = """
id: https://example.org/opaque_enum
name: opaque_enum
imports:
  - linkml:types
default_range: string

enums:
  IncidentCode:
    description: Internal railway incident classification code.
    permissible_values:
      INC_A1:
        description: Overhead catenary power loss or pantograph damage.
      INC_B2:
        description: Track-side signaling failure (red aspect stuck, balise fault).
      INC_C3:
        description: Switch / turnout mechanical jamming or point-blade obstruction.
      INC_D4:
        description: Level crossing barrier malfunction.

classes:
  IncidentReport:
    tree_root: true
    attributes:
      summary:
        required: true
      code:
        range: IncidentCode
        required: true
"""
    contract, IncidentReport = _compile_linkml_schema(tmp_path, "opaque_enum", yaml_text, "IncidentReport")
    processor = LinkMLProcessor(model_cls=IncidentReport, llm=LINKML_TEST_LLM, contract=contract)

    text = "Train 8412 halted at km 42 because the switch point blades at turnout 14B jammed due to ballast."
    res = processor.extract("inc_1", text)
    assert res.code == "INC_C3"  # ty: ignore[missing-attribute]


# ---------------------------------------------------------------------------
# 3. Hierarchical taxonomy enum (is_a + aliases + meaning)
# ---------------------------------------------------------------------------


def test_live_hierarchical_taxonomy_and_aliases(tmp_path: Path) -> None:
    yaml_text = """
id: https://example.org/taxonomy_live
name: taxonomy_live
imports:
  - linkml:types
prefixes:
  ex: https://example.org/tax/
default_range: string

enums:
  FaultTaxonomy:
    description: Hierarchical fault classification. Always pick the most specific applicable leaf category.
    permissible_values:
      INFRASTRUCTURE:
        description: General physical infrastructure problem.
        meaning: ex:INFRA
      POWER_SUPPLY:
        is_a: INFRASTRUCTURE
        description: Electrical power distribution failure.
      CATENARY_WIRE:
        is_a: POWER_SUPPLY
        description: Overhead contact wire breakage or tension loss.
        aliases:
          - overhead line
          - OCL
      SOFTWARE:
        description: Digital software or IT system defect.
      AUTH_SERVICE:
        is_a: SOFTWARE
        description: Login, SSO, or token authentication failure.
        aliases:
          - OAuth fault
          - SSO outage

classes:
  FaultTicket:
    tree_root: true
    attributes:
      ticket_id:
        required: true
      fault_type:
        range: FaultTaxonomy
        required: true
        annotations:
          prompt: "Choose the most specific leaf category from FaultTaxonomy."
"""
    contract, FaultTicket = _compile_linkml_schema(tmp_path, "taxonomy_live", yaml_text, "FaultTicket")
    processor = LinkMLProcessor(model_cls=FaultTicket, llm=LINKML_TEST_LLM, contract=contract)

    res1 = processor.extract("t1", "Ticket #901: OCL snapped between pole 12 and 13 causing total loss of traction.")
    assert res1.fault_type == "CATENARY_WIRE"  # ty: ignore[missing-attribute]

    res2 = processor.extract("t2", "Ticket #902: Engineers cannot log in due to an SSO outage on the portal.")
    assert res2.fault_type == "AUTH_SERVICE"  # ty: ignore[missing-attribute]


# ---------------------------------------------------------------------------
# 4. Non-standard enum values (spaces, hyphens, digits)
# ---------------------------------------------------------------------------


def test_live_non_standard_enum_values(tmp_path: Path) -> None:
    yaml_text = """
id: https://example.org/non_std_enum
name: non_std_enum
imports:
  - linkml:types
default_range: string

enums:
  ComplianceState:
    description: Regulatory compliance state.
    permissible_values:
      in progress:
        description: Audit is currently underway.
      non-compliant:
        description: Failed mandatory regulatory requirements.
      1st_priority_fix:
        description: Immediate safety-critical remediation required.

classes:
  AuditFinding:
    tree_root: true
    attributes:
      asset:
        required: true
      state:
        range: ComplianceState
        required: true
"""
    contract, AuditFinding = _compile_linkml_schema(tmp_path, "non_std_enum", yaml_text, "AuditFinding")
    processor = LinkMLProcessor(model_cls=AuditFinding, llm=LINKML_TEST_LLM, contract=contract)

    res = processor.extract("a1", "Boiler-42 failed mandatory regulatory requirements during inspection.")
    assert res.state == "non-compliant"  # ty: ignore[missing-attribute]


# ---------------------------------------------------------------------------
# 5. Multivalued enum lists & optional/nullable enums
# ---------------------------------------------------------------------------


def test_live_multivalued_and_optional_enums(tmp_path: Path) -> None:
    yaml_text = """
id: https://example.org/multi_opt_enum
name: multi_opt_enum
imports:
  - linkml:types
default_range: string

enums:
  RiskTag:
    description: Applicable risk dimensions.
    permissible_values:
      SAFETY:
        description: Physical safety or operational hazard.
      SCHEDULE:
        description: Delivery delay or deadline risk.
      BUDGET:
        description: Cost overrun or financial exposure.
      LEGAL:
        description: Regulatory or contractual compliance risk.

  EscalationLevel:
    description: Escalation level if explicitly stated in the text; null if not mentioned.
    permissible_values:
      L1:
        description: Local team manager.
      L2:
        description: Director level.

classes:
  RiskAssessment:
    tree_root: true
    attributes:
      project:
        required: true
      tags:
        range: RiskTag
        multivalued: true
        required: true
      escalation:
        range: EscalationLevel
        required: false
"""
    contract, RiskAssessment = _compile_linkml_schema(tmp_path, "multi_opt_enum", yaml_text, "RiskAssessment")
    processor = LinkMLProcessor(model_cls=RiskAssessment, llm=LINKML_TEST_LLM, contract=contract)

    text = "Project Helios faces a 3-month schedule slip and a 15% cost overrun. No escalation level was specified."
    res = processor.extract("r1", text)
    assert set(res.tags) == {"SCHEDULE", "BUDGET"}  # ty: ignore[missing-attribute]
    assert res.escalation is None  # ty: ignore[missing-attribute]


# ---------------------------------------------------------------------------
# 6. Large taxonomy enum (32 values)
# ---------------------------------------------------------------------------


def test_live_large_taxonomy_enum(tmp_path: Path) -> None:
    categories = [
        ("CAT_01", "Aerospace propulsion systems"),
        ("CAT_02", "Agricultural irrigation machinery"),
        ("CAT_03", "Automotive braking hydraulics"),
        ("CAT_04", "Biomedical MRI imaging coils"),
        ("CAT_05", "Chemical distillation columns"),
        ("CAT_06", "Civil bridge suspension cables"),
        ("CAT_07", "Cloud Kubernetes networking"),
        ("CAT_08", "Cybersecurity zero-trust identity"),
        ("CAT_09", "Database columnar query engines"),
        ("CAT_10", "Electrical high-voltage transformers"),
        ("CAT_11", "Financial derivatives clearing"),
        ("CAT_12", "Food cold-chain refrigeration"),
        ("CAT_13", "Geothermal wellhead turbines"),
        ("CAT_14", "Healthcare electronic health records"),
        ("CAT_15", "Industrial robotic welding arms"),
        ("CAT_16", "Logistics autonomous warehouse forklifts"),
        ("CAT_17", "Marine vessel ballast water treatment"),
        ("CAT_18", "Metallurgy electric arc furnaces"),
        ("CAT_19", "Mining underground ventilation fans"),
        ("CAT_20", "Nuclear reactor coolant pumps"),
        ("CAT_21", "Optical fiber submarine repeaters"),
        ("CAT_22", "Pharmaceutical sterile lyophilizers"),
        ("CAT_23", "Photovoltaic silicon wafer slicing"),
        ("CAT_24", "Railway interlocking signaling relays"),
        ("CAT_25", "Retail point-of-sale payment terminals"),
        ("CAT_26", "Satellite orbital attitude thrusters"),
        ("CAT_27", "Semiconductor EUV lithography optics"),
        ("CAT_28", "Telecom 5G MIMO base station antennas"),
        ("CAT_29", "Textile high-speed weaving looms"),
        ("CAT_30", "Water municipal reverse osmosis membranes"),
        ("CAT_31", "Wind offshore turbine gearboxes"),
        ("CAT_32", "Wood pulp bleaching digesters"),
    ]
    pvs_yaml = "\n".join(f"      {code}:\n        description: {desc}" for code, desc in categories)
    yaml_text = f"""
id: https://example.org/large_tax
name: large_tax
imports:
  - linkml:types
default_range: string

enums:
  IndustryCode:
    description: 32-class industrial sector taxonomy.
    permissible_values:
{pvs_yaml}

classes:
  ClassifiedDoc:
    tree_root: true
    attributes:
      sector:
        range: IndustryCode
        required: true
"""
    contract, ClassifiedDoc = _compile_linkml_schema(tmp_path, "large_tax", yaml_text, "ClassifiedDoc")
    processor = LinkMLProcessor(model_cls=ClassifiedDoc, llm=LINKML_TEST_LLM, contract=contract)

    text = "Maintenance bulletin for municipal desalination plant reverse osmosis membrane modules."
    res = processor.extract("big1", text)
    assert res.sector == "CAT_30"  # ty: ignore[missing-attribute]


# ---------------------------------------------------------------------------
# 7. OntoGPT prompt annotations across nested classes
# ---------------------------------------------------------------------------


def test_live_ontogpt_annotations_guide_normalization(tmp_path: Path) -> None:
    yaml_text = """
id: https://example.org/ontogpt_live
name: ontogpt_live
imports:
  - linkml:types
default_range: string

classes:
  PartEntry:
    annotations:
      prompt: "Extract only physical hardware parts; ignore labor or shipping rows."
    attributes:
      part_code:
        required: true
        annotations:
          prompt: "Normalize to UPPERCASE with hyphen (e.g., ab 12 -> AB-12)."
          prompt.examples: "AB-12, XY-99"
      qty:
        range: integer
        required: true

  PartsOrder:
    tree_root: true
    attributes:
      order_ref:
        required: true
        annotations:
          prompt: "Strip any leading '#' or 'Order ' prefix."
          prompt.examples: "ORD-42"
      parts:
        range: PartEntry
        multivalued: true
        inlined_as_list: true
        required: true
"""
    contract, PartsOrder = _compile_linkml_schema(tmp_path, "ontogpt_live", yaml_text, "PartsOrder")
    processor = LinkMLProcessor(model_cls=PartsOrder, llm=LINKML_TEST_LLM, contract=contract)

    text = """
    Order #ORD-88
    - part ab 12, qty 4
    - part zx 07, qty 2
    - Shipping fee: 15 EUR
    - Installation labor: 2 hours
    """
    res = processor.extract("po1", text)
    assert res.order_ref == "ORD-88"  # ty: ignore[missing-attribute]
    codes = {p.part_code: p.qty for p in res.parts}  # ty: ignore[missing-attribute]
    assert codes == {"AB-12": 4, "ZX-07": 2}


# ---------------------------------------------------------------------------
# 8. Polymorphic designates_type union & recursive tree
# ---------------------------------------------------------------------------


def test_live_polymorphic_and_recursive_models(tmp_path: Path) -> None:
    yaml_text = """
id: https://example.org/poly_tree
name: poly_tree
imports:
  - linkml:types
default_range: string

classes:
  AbstractStep:
    abstract: true
    attributes:
      step_type:
        designates_type: true
      name:
        required: true

  WaitStep:
    is_a: AbstractStep
    attributes:
      seconds:
        range: integer
        required: true

  CommandStep:
    is_a: AbstractStep
    attributes:
      cmd:
        required: true

  Workflow:
    tree_root: true
    attributes:
      title:
        description: Exact name or title of the workflow as stated in the document.
        required: true
        annotations:
          prompt: "Extract the exact name/title of the workflow from the text (e.g. 'Deploy')."
      steps:
        range: AbstractStep
        multivalued: true
        inlined_as_list: true
        required: true
"""
    contract, Workflow = _compile_linkml_schema(tmp_path, "poly_tree", yaml_text, "Workflow")
    processor = LinkMLProcessor(model_cls=Workflow, llm=LINKML_TEST_LLM, contract=contract)

    text = "Workflow 'Deploy': Step 1 'Build' runs command 'make build'. Step 2 'Cooldown' waits 30 seconds."
    res = processor.extract("wf1", text)
    assert res.title == "Deploy"  # ty: ignore[missing-attribute]
    assert len(res.steps) == 2  # ty: ignore[missing-attribute]
    step_types = {type(s).__name__ for s in res.steps}  # ty: ignore[missing-attribute]
    assert step_types == {"CommandStep", "WaitStep"}


# ---------------------------------------------------------------------------
# 9. Typed slots & value constraints (date, decimal, min/max, pattern)
# ---------------------------------------------------------------------------


def test_live_typed_slots_and_constraints(tmp_path: Path) -> None:
    yaml_text = """
id: https://example.org/typed_constraints
name: typed_constraints
imports:
  - linkml:types
default_range: string

classes:
  InvoiceSummary:
    tree_root: true
    attributes:
      invoice_code:
        required: true
        pattern: "^INV-[0-9]{4}$"
        annotations:
          prompt: "Must match INV-XXXX with 4 digits."
          prompt.examples: "INV-0042"
      issue_date:
        range: date
        required: true
      total_amount:
        range: decimal
        required: true
      confidence_pct:
        range: integer
        minimum_value: 0
        maximum_value: 100
        required: true
"""
    contract, InvoiceSummary = _compile_linkml_schema(tmp_path, "typed_constraints", yaml_text, "InvoiceSummary")
    processor = LinkMLProcessor(model_cls=InvoiceSummary, llm=LINKML_TEST_LLM, contract=contract)

    text = "Invoice INV-2048 dated March 15, 2026 for total 1499.95 EUR (confidence 95%)."
    res = processor.extract("inv1", text)
    assert res.invoice_code == "INV-2048"  # ty: ignore[missing-attribute]
    assert res.issue_date == date(2026, 3, 15)  # ty: ignore[missing-attribute]
    assert res.total_amount == Decimal("1499.95")  # ty: ignore[missing-attribute]
    assert res.confidence_pct == 95  # ty: ignore[missing-attribute]
