"""Unit tests for the linkml-map CLI wrappers and adapter (Phase 4A)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

pytest.importorskip("linkml_map")

try:
    from genai_tk.extra.structured.commands_linkml import LinkMLCommands
    from genai_tk.extra.structured.linkml_map_adapter import (
        _expand_copy_directives_on_transformer,
        build_object_transformer,
    )
except ImportError:
    pytest.skip("linkml feature not installed", allow_module_level=True)

SOURCE_YAML = """
id: https://example.org/legacy
name: legacy_signals
default_range: string
prefixes:
  ex: http://example.org/legacy#
imports:
  - linkml:types

enums:
  LegacyTrackType:
    permissible_values:
      VOIE_PRINCIPALE:
      VOIE_DE_SERVICE:

classes:
  LegacySignal:
    attributes:
      signal_name:
        required: true
      longueur_m:
        range: float
      type_enum:
        range: LegacyTrackType
"""

TARGET_YAML = """
id: https://example.org/canonical
name: canonical_assets
default_range: string
prefixes:
  ex: http://example.org/canonical#
imports:
  - linkml:types

enums:
  CanonicalTrackType:
    permissible_values:
      MAIN_TRACK:
      SERVICE_TRACK:

classes:
  CanonicalAsset:
    attributes:
      id:
        identifier: true
      name:
      km_post:
        range: float
      track_type:
        range: CanonicalTrackType
"""

SPEC_YAML = """
source_schema:
  name: legacy_signals
  source_file: source.yaml
target_schema:
  name: canonical_assets
  source_file: target.yaml

class_derivations:
  CanonicalAsset:
    populated_from: LegacySignal
    slot_derivations:
      id:
        expr: "upper(slugify({signal_name}))"
      name:
        populated_from: signal_name
      km_post:
        populated_from: longueur_m
        unit_conversion:
          source_unit: m
          target_unit: km
      track_type:
        populated_from: type_enum

enum_derivations:
  CanonicalTrackType:
    populated_from: LegacyTrackType
    permissible_value_derivations:
      MAIN_TRACK:
        populated_from: VOIE_PRINCIPALE
      SERVICE_TRACK:
        populated_from: VOIE_DE_SERVICE
"""

RECORD = {"signal_name": "Signal 68/07", "longueur_m": 81200.0, "type_enum": "VOIE_PRINCIPALE"}


def _write(tmp_path: Path, name: str, content: str) -> Path:
    p = tmp_path / name
    p.write_text(content.strip() + "\n", encoding="utf-8")
    return p


@pytest.fixture
def spec_dir(tmp_path: Path) -> Path:
    _write(tmp_path, "source.yaml", SOURCE_YAML)
    _write(tmp_path, "target.yaml", TARGET_YAML)
    return _write(tmp_path, "transform.yaml", SPEC_YAML).parent


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


class TestMapCheck:
    def test_valid_spec_passes(self, runner: CliRunner, spec_dir: Path) -> None:
        result = runner.invoke(_app(), ["map-check", str(spec_dir / "transform.yaml")])
        assert result.exit_code == 0, result.output
        assert "spec OK" in result.output

    def test_bad_source_slot_fails(self, runner: CliRunner, spec_dir: Path) -> None:
        spec = spec_dir / "transform.yaml"
        spec.write_text(
            spec.read_text(encoding="utf-8").replace("populated_from: signal_name", "populated_from: signal_nam"),
            encoding="utf-8",
        )
        result = runner.invoke(_app(), ["map-check", str(spec)])
        assert result.exit_code == 1
        assert "ERROR" in result.output
        assert "FAILED" in result.output

    def test_strict_upgrades_expression_warning(self, runner: CliRunner, spec_dir: Path) -> None:
        spec = spec_dir / "transform.yaml"
        spec.write_text(
            spec.read_text(encoding="utf-8").replace("upper(slugify({signal_name}))", "upper(slugify({signal_namee}))"),
            encoding="utf-8",
        )
        relaxed = runner.invoke(_app(), ["map-check", str(spec)])
        assert relaxed.exit_code == 0, relaxed.output
        assert "WARN" in relaxed.output

        strict = runner.invoke(_app(), ["map-check", str(spec), "--strict"])
        assert strict.exit_code == 1
        assert "ERROR" in strict.output

    def test_missing_spec_file(self, runner: CliRunner, tmp_path: Path) -> None:
        result = runner.invoke(_app(), ["map-check", str(tmp_path / "nope.yaml")])
        assert result.exit_code == 1
        assert "not found" in result.output


class TestMapData:
    def test_transforms_record(self, runner: CliRunner, spec_dir: Path, tmp_path: Path) -> None:
        data = _write(tmp_path, "data.json", json.dumps(RECORD))
        out = tmp_path / "out.json"
        result = runner.invoke(
            _app(),
            [
                "map-data",
                str(spec_dir / "transform.yaml"),
                str(data),
                "-s",
                "LegacySignal",
                "-t",
                "CanonicalAsset",
                "--out",
                str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        mapped = json.loads(out.read_text(encoding="utf-8"))
        assert mapped["name"] == "Signal 68/07"
        assert mapped["km_post"] == pytest.approx(81.2)
        assert mapped["track_type"] == "MAIN_TRACK"
        assert mapped["id"] == mapped["id"].upper()
        assert mapped["id"]

    def test_transforms_list_of_records(self, runner: CliRunner, spec_dir: Path, tmp_path: Path) -> None:
        second = dict(RECORD, signal_name="Signal 12", type_enum="VOIE_DE_SERVICE")
        data = _write(tmp_path, "data.json", json.dumps([RECORD, second]))
        out = tmp_path / "out.json"
        result = runner.invoke(
            _app(),
            [
                "map-data",
                str(spec_dir / "transform.yaml"),
                str(data),
                "-s",
                "LegacySignal",
                "-t",
                "CanonicalAsset",
                "--out",
                str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        mapped = json.loads(out.read_text(encoding="utf-8"))
        assert len(mapped) == 2
        assert mapped[1]["track_type"] == "SERVICE_TRACK"

    def test_invalid_record_exits_1(self, runner: CliRunner, spec_dir: Path, tmp_path: Path) -> None:
        # A non-numeric magnitude fails unit conversion even in non-strict mode.
        data = _write(tmp_path, "data.json", json.dumps({"signal_name": "X", "longueur_m": "abc"}))
        result = runner.invoke(
            _app(),
            ["map-data", str(spec_dir / "transform.yaml"), str(data), "-s", "LegacySignal", "-t", "CanonicalAsset"],
        )
        assert result.exit_code == 1
        assert "FAILED" in result.output

    def test_missing_input_file(self, runner: CliRunner, spec_dir: Path, tmp_path: Path) -> None:
        result = runner.invoke(
            _app(),
            [
                "map-data",
                str(spec_dir / "transform.yaml"),
                str(tmp_path / "nope.json"),
                "-s",
                "LegacySignal",
                "-t",
                "CanonicalAsset",
            ],
        )
        assert result.exit_code == 1
        assert "not found" in result.output


class TestAdapter:
    def test_resolves_schemas_from_spec_references(self, spec_dir: Path) -> None:
        transformer = build_object_transformer(spec_dir / "transform.yaml")
        assert transformer.source_schemaview is not None
        assert transformer.target_schemaview is not None
        assert "LegacySignal" in transformer.source_schemaview.all_classes()
        assert "CanonicalAsset" in transformer.target_schemaview.all_classes()

    def test_map_object_after_auto_resolution(self, spec_dir: Path) -> None:
        transformer = build_object_transformer(spec_dir / "transform.yaml")
        mapped = transformer.map_object(dict(RECORD), source_type="LegacySignal", target_type="CanonicalAsset")
        assert mapped["km_post"] == pytest.approx(81.2)
        assert mapped["track_type"] == "MAIN_TRACK"

    def test_explicit_schema_overrides(self, spec_dir: Path) -> None:
        transformer = build_object_transformer(
            spec_dir / "transform.yaml",
            source_schema=spec_dir / "source.yaml",
            target_schema=spec_dir / "target.yaml",
        )
        assert transformer.source_schemaview is not None
        assert transformer.target_schemaview is not None

    def test_copy_all_accepts_nullable_slot_derivations(self, tmp_path: Path) -> None:
        from linkml_map.datamodel.transformer_model import ClassDerivation, CopyDirective, TransformationSpecification
        from linkml_map.transformer.object_transformer import ObjectTransformer

        schema = _write(tmp_path, "same.yaml", TARGET_YAML)
        spec = TransformationSpecification(
            copy_directives={"*": CopyDirective(element_name="*", copy_all=True)},
            class_derivations=[
                ClassDerivation(name="CanonicalAsset", populated_from="CanonicalAsset", slot_derivations=None)
            ],
        )
        transformer = ObjectTransformer(specification=spec, source_schemaview=schema, target_schemaview=schema)
        _expand_copy_directives_on_transformer(transformer)

        record = {"id": "asset1", "name": "signal1", "km_post": 12.5, "track_type": "MAIN_TRACK"}
        assert transformer.map_object(record, source_type="CanonicalAsset", target_type="CanonicalAsset") == record

    def test_copy_directives_and_ctx_pass_strict_map_check_and_runtime(self, runner: CliRunner, tmp_path: Path) -> None:
        schema = _write(tmp_path, "same.yaml", TARGET_YAML)
        spec = _write(
            tmp_path,
            "same_id.yaml",
            """
source_schema:
  name: canonical_assets
  source_file: same.yaml
target_schema:
  name: canonical_assets
  source_file: same.yaml
copy_directives:
  "*":
    copy_all: true

class_derivations:
  CanonicalAsset:
    populated_from: CanonicalAsset
    slot_derivations:
      id:
        expr: "'ASSET_' + ctx('site') + '_' + upper(coalesce(name, id))"
""",
        )
        check_res = runner.invoke(_app(), ["map-check", str(spec), "--strict"])
        assert check_res.exit_code == 0, check_res.output

        transformer = build_object_transformer(spec, source_schema=schema, target_schema=schema)
        transformer.extension_functions = {"ctx": lambda _k: "DREUX"}
        out = transformer.map_object(
            {"id": "raw1", "name": "6807", "km_post": 12.5, "track_type": "MAIN_TRACK"},
            source_type="CanonicalAsset",
            target_type="CanonicalAsset",
        )
        assert out == {
            "id": "ASSET_DREUX_6807",
            "name": "6807",
            "km_post": 12.5,
            "track_type": "MAIN_TRACK",
        }


def _app() -> typer.Typer:
    app = typer.Typer()
    LinkMLCommands().register_sub_commands(app)
    return app
