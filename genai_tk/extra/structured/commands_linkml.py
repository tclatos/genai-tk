"""LinkML schema, code generation, and structured extraction CLI commands.

Usage:
    uv run cli linkml run resume -i "John Smith; SW engineer"
    uv run cli linkml run delivery_note --file note.md --out-dir ./output
    uv run cli linkml extract ./docs ./output --config delivery_note --pathspec '**/*.md'
    uv run cli linkml generate schema.yaml --out generated.py
    uv run cli linkml validate-drift schema.yaml generated.py
    uv run cli linkml validate schema.yaml --external-node Opportunity --external-node MarkdownSection
    uv run cli linkml check-alignment app.yaml --reference railml.enriched.yaml
    uv run cli linkml check-alignment app.yaml --reference railml.enriched.yaml --strict
    uv run cli linkml map-check transform/my.transform.yaml
    uv run cli linkml map-data transform/my.transform.yaml data.json -s Source -t Target --out out.json
    uv run cli linkml show-docs schema.yaml
    uv run cli linkml show-glossary schema.yaml
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger
from rich.console import Console
from rich.panel import Panel

from genai_tk.cli.base import CliTopCommand
from genai_tk.config_mgmt.features import require_feature

require_feature("linkml", context="cli linkml")

from genai_tk.extra.structured.linkml_contract import LinkMLContract  # noqa: E402
from genai_tk.workflow.prefect.flows.linkml_flow import (  # noqa: E402
    linkml_extraction_flow,
    linkml_single_input_flow,
)


class LinkMLCommands(CliTopCommand):
    def get_description(self) -> tuple[str, str]:
        return "linkml", "LinkML extraction, schema generation, and drift detection commands."

    def register_sub_commands(self, cli_app: typer.Typer) -> None:
        @cli_app.command("run")
        def run(
            config_name: Annotated[
                str,
                typer.Argument(help="Name of the LinkML extraction config from YAML (e.g. resume, delivery_note)"),
            ] = "default",
            input_text: Annotated[
                str | None,
                typer.Option("--input", "-i", help="Input text or file path to process (reads stdin if omitted)"),
            ] = None,
            file_path: Annotated[
                str | None,
                typer.Option("--file", "-f", help="Input file path (PDF, text, Markdown) to process"),
            ] = None,
            schema_path: Annotated[
                str | None,
                typer.Option("--schema", help="Override path to LinkML YAML schema file"),
            ] = None,
            root_class: Annotated[
                str | None,
                typer.Option("--root-class", help="Override root class name"),
            ] = None,
            generated_module: Annotated[
                str | None,
                typer.Option("--module", help="Override Python generated module import path"),
            ] = None,
            prompt: Annotated[
                str | None,
                typer.Option("--prompt", help="Override prompt template or prompt file path"),
            ] = None,
            llm: Annotated[
                str | None,
                typer.Option(help="LLM model identifier or tag override"),
            ] = None,
            output_dir: Annotated[
                str | None,
                typer.Option("--out-dir", help="Output directory for result"),
            ] = None,
            output_file: Annotated[
                str | None,
                typer.Option("--out-file", help="Output filename (.json)"),
            ] = None,
            var: Annotated[
                list[str] | None,
                typer.Option("--var", "-v", help="Template variable KEY=VALUE (repeatable)"),
            ] = None,
            force: bool = typer.Option(False, "--force", help="Force reprocessing even if cached"),
        ) -> None:
            """Execute LinkML structured extraction on a single input text or file."""
            console = Console()

            parsed_vars: dict[str, str] = {}
            for item in var or []:
                if "=" not in item:
                    console.print(f"[red]Error: --var must use KEY=VALUE format, got '{item}'[/red]")
                    raise typer.Exit(1)
                k, v = item.split("=", 1)
                parsed_vars[k.strip()] = v

            if file_path:
                input_text = file_path

            if output_dir and not output_file:
                cand_name = file_path or input_text or config_name
                if cand_name and Path(os.path.expandvars(cand_name)).is_file():
                    output_file = f"{Path(os.path.expandvars(cand_name)).stem}.json"
                else:
                    output_file = f"{config_name or 'result'}.json"
            elif output_file and not output_dir:
                output_dir = "."

            if output_file and not output_file.endswith(".json"):
                console.print("[red]Error: Output filename must have .json extension[/red]")
                raise typer.Exit(1)

            # Read from stdin if no input provided
            if not input_text:
                if not sys.stdin.isatty():
                    input_text = sys.stdin.read().strip()
                elif parsed_vars:
                    input_text = ""
                else:
                    console.print("[red]Error: No input provided via --input, --file, --var, or stdin[/red]")
                    raise typer.Exit(1)

            try:
                result, model_name, out_path = linkml_single_input_flow(
                    input_text=input_text,
                    config_name=config_name,
                    schema_path=schema_path,
                    root_class=root_class,
                    generated_module=generated_module,
                    prompt=prompt,
                    llm=llm or "default",
                    output_dir=output_dir,
                    output_file=output_file,
                    force=force,
                    template_vars=parsed_vars or None,
                )
            except Exception as exc:
                console.print(f"[red]Error executing LinkML extraction: {exc}[/red]")
                logger.exception("LinkML run error")
                raise typer.Exit(1) from exc

            if output_dir and output_file:
                console.print(
                    f"[green]Saved {model_name} result to:[/green] {Path(output_dir) / (out_path or output_file)}"
                )
            else:
                json_text = result.model_dump_json(indent=2)
                console.print(Panel(json_text, title=f"[bold]{model_name}[/bold]", expand=False))

        @cli_app.command("extract")
        def extract(
            sources: Annotated[
                str,
                typer.Argument(help="Root directory or file to extract structured data from"),
            ],
            output_dir: Annotated[
                str,
                typer.Argument(help="Output directory for structured JSON files and manifest.json"),
            ],
            config_name: Annotated[
                str,
                typer.Option("--config", "-c", help="Name of structured config from YAML"),
            ] = "default",
            schema_path: Annotated[
                str | None,
                typer.Option("--schema", help="Override path to LinkML YAML schema file"),
            ] = None,
            root_class: Annotated[
                str | None,
                typer.Option("--root-class", help="Override root class name"),
            ] = None,
            generated_module: Annotated[
                str | None,
                typer.Option("--module", help="Override Python generated module import path"),
            ] = None,
            prompt: Annotated[
                str | None,
                typer.Option("--prompt", help="Override prompt template or prompt file path"),
            ] = None,
            llm: Annotated[
                str | None,
                typer.Option(help="LLM model identifier or tag override"),
            ] = None,
            pathspec: Annotated[
                list[str] | None,
                typer.Option("--pathspec", "-p", help="Glob pattern(s) to match files (e.g. '**/*.md')"),
            ] = None,
            batch_size: Annotated[
                int,
                typer.Option(help="Concurrent batch size"),
            ] = 5,
            force: bool = typer.Option(False, "--force", help="Reprocess files even if unchanged"),
        ) -> None:
            """Batch extract structured data from files into an output directory using LinkML schemas."""
            console = Console()
            try:
                manifest = linkml_extraction_flow(
                    base_dir=sources,
                    output_dir=output_dir,
                    config_name=config_name,
                    schema_path=schema_path,
                    root_class=root_class,
                    generated_module=generated_module,
                    prompt=prompt,
                    llm=llm or "default",
                    pathspecs=pathspec,
                    batch_size=batch_size,
                    force=force,
                )
                console.print(
                    f"[green]Extraction complete:[/green] {len(manifest.entries)} files processed for model '{manifest.model_name}'"
                )
            except Exception as exc:
                console.print(f"[red]Extraction failed: {exc}[/red]")
                logger.exception("LinkML extract error")
                raise typer.Exit(1) from exc

        @cli_app.command("generate")
        def generate(
            schema_path: Annotated[
                str,
                typer.Argument(help="Path to the LinkML YAML schema file"),
            ],
            output_file: Annotated[
                str | None,
                typer.Option("--out", "-o", help="Output Python file path (prints to stdout if not set)"),
            ] = None,
            extra_fields: Annotated[
                str,
                typer.Option("--extra-fields", help="Pydantic extra fields behavior (forbid, allow, ignore)"),
            ] = "forbid",
        ) -> None:
            """Generate Pydantic v2 models from a LinkML schema."""
            console = Console()
            contract = LinkMLContract(schema_path)
            code = contract.generate_pydantic_code(extra_fields=extra_fields)

            if output_file:
                out_p = Path(output_file)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(code, encoding="utf-8")
                console.print(f"[green]Successfully generated Pydantic models at:[/green] {out_p}")
            else:
                sys.stdout.write(code)

        @cli_app.command("validate-drift")
        def validate_drift(
            schema_path: Annotated[
                str,
                typer.Argument(help="Path to the LinkML YAML schema file"),
            ],
            target_file: Annotated[
                str,
                typer.Argument(help="Path to the generated Python file to compare against"),
            ],
            extra_fields: Annotated[
                str,
                typer.Option("--extra-fields", help="Pydantic extra fields behavior (forbid, allow, ignore)"),
            ] = "forbid",
        ) -> None:
            """Validate that generated Pydantic code matches target_file (fails on drift)."""
            console = Console()
            contract = LinkMLContract(schema_path)
            has_drift, diff = contract.check_drift(target_file, extra_fields=extra_fields)

            if has_drift:
                console.print(f"[red]Error: Drift detected between {schema_path} and {target_file}:[/red]")
                console.print(diff)
                raise typer.Exit(1)
            else:
                console.print(f"[green]No drift detected for {target_file}.[/green]")

        @cli_app.command("show-docs")
        def show_docs(
            schema_path: Annotated[
                str,
                typer.Argument(help="Path to the LinkML YAML schema file"),
            ],
        ) -> None:
            """Display neutral schema documentation (classes, fields, enums)."""
            console = Console()
            contract = LinkMLContract(schema_path)
            docs = contract.get_schema_documentation()

            console.print(f"[bold cyan]Classes ({len(docs.classes)}):[/bold cyan]")
            for cls_name, cls_desc in docs.classes.items():
                console.print(f"  [bold]{cls_name}[/bold]: {cls_desc or '(no description)'}")
                fields = docs.fields.get(cls_name, {})
                for f_name, f_desc in fields.items():
                    console.print(f"    - [italic]{f_name}[/italic]: {f_desc}")

            console.print(f"\n[bold cyan]Enums ({len(docs.enums)}):[/bold cyan]")
            for e_name, e_doc in docs.enums.items():
                console.print(f"  [bold]{e_name}[/bold]: {e_doc.description or '(no description)'}")
                for v_name, v_desc in e_doc.values.items():
                    console.print(f"    - {v_name}: {v_desc}")

        @cli_app.command("show-glossary")
        def show_glossary(
            schema_path: Annotated[
                str,
                typer.Argument(help="Path to the LinkML YAML schema file"),
            ],
            root_class: Annotated[
                str | None,
                typer.Option("--root-class", help="Scope glossary to enums reachable from this class"),
            ] = None,
        ) -> None:
            """Display the formatted enum glossary generated for extraction prompts."""
            console = Console()
            contract = LinkMLContract(schema_path, root_class=root_class)
            glossary = contract.get_enum_glossary(root_class=root_class)
            if glossary:
                console.print(glossary)
            else:
                console.print("[dim]No enums defined in this schema.[/dim]")

        @cli_app.command("show-prompt")
        def show_prompt(
            schema_path: Annotated[
                str,
                typer.Argument(help="Path to the LinkML YAML schema file"),
            ],
            root_class: Annotated[
                str | None,
                typer.Option("--root-class", help="Target root class (defaults to tree_root)"),
            ] = None,
        ) -> None:
            """Display the OntoGPT prompt guidance and scoped enum glossary injected into extraction prompts."""
            console = Console()
            contract = LinkMLContract(schema_path, root_class=root_class)
            parts: list[str] = []
            guidance = contract.get_slot_prompt_guidance(root_class)
            if guidance:
                parts.append(guidance)
            glossary = contract.get_enum_glossary(root_class=root_class or contract._effective_root_class_name())
            if glossary:
                parts.append(glossary)
            if parts:
                console.print("\n\n".join(parts))
            else:
                console.print("[dim]No prompt guidance or enums defined for this root class.[/dim]")

        @cli_app.command("check")
        def check(
            schema_path: Annotated[
                str,
                typer.Argument(help="Path to the LinkML YAML schema file"),
            ],
            root_class: Annotated[
                str | None,
                typer.Option("--root-class", help="Target root class (defaults to tree_root)"),
            ] = None,
            external_node: Annotated[
                list[str] | None,
                typer.Option("--external-node", "-e", help="External KG node table/class label (repeatable)"),
            ] = None,
            strict: Annotated[
                bool,
                typer.Option("--strict", help="Fail on warnings as well as errors"),
            ] = False,
            no_pydantic: Annotated[
                bool,
                typer.Option("--no-pydantic", help="Skip in-memory Pydantic compilation and JSON Schema check"),
            ] = False,
            max_enum_values: Annotated[
                int,
                typer.Option("--max-enum-values", help="Warn when a static enum exceeds this many values"),
            ] = 50,
            reference: Annotated[
                str | None,
                typer.Option("--reference", "-r", help="Reference ontology schema for CURIE alignment checking"),
            ] = None,
        ) -> None:
            """Preflight-check a LinkML schema for Pydantic v2, LLM structured output, and kg_* annotations."""
            console = Console()
            kg_failed = False

            if reference:
                from genai_tk.extra.structured.linkml_alignment import validate_alignment

                align_report = validate_alignment(schema_path, reference)
                console.print(align_report.format_text())
                if (strict and not align_report.is_strict_valid) or (not align_report.is_valid):
                    kg_failed = True

            try:
                from genai_graph.kg.schema.kg_annotations_lint import (
                    schema_has_kg_annotations,
                    validate_kg_annotations,
                )

                if schema_has_kg_annotations(schema_path) or external_node:
                    kg_report = validate_kg_annotations(
                        schema_path,
                        external_nodes=list(external_node or []),
                        verify_targets=external_node is not None,
                    )
                    if not kg_report.is_valid or external_node or (strict and not kg_report.is_strict_valid):
                        console.print(kg_report.format_text())
                    if (strict and not kg_report.is_strict_valid) or (not kg_report.is_valid):
                        kg_failed = True
            except ImportError:
                pass

            try:
                contract = LinkMLContract(schema_path, root_class=root_class)
                report = contract.validate_schema(
                    root_class=root_class,
                    check_pydantic_generation=not no_pydantic,
                    max_enum_values_warning=max_enum_values,
                )
                console.print(report.format_text())
                failed = ((not report.is_strict_valid) if strict else (not report.is_valid)) or kg_failed
            except Exception as exc:
                if not kg_failed:
                    console.print(f"[red]Failed to load LinkML contract: {exc}[/red]")
                failed = True

            if failed:
                raise typer.Exit(1)

        @cli_app.command("validate")
        def validate(
            schema_paths: Annotated[
                list[str],
                typer.Argument(help="One or more LinkML YAML schema files to validate"),
            ],
            external_node: Annotated[
                list[str] | None,
                typer.Option("--external-node", "-e", help="External KG node table/class label (repeatable)"),
            ] = None,
            root_class: Annotated[
                str | None,
                typer.Option("--root-class", help="Optional target root class for single-schema preflight check"),
            ] = None,
            strict: Annotated[
                bool,
                typer.Option("--strict", help="Fail on warnings as well as errors"),
            ] = False,
            no_pydantic: Annotated[
                bool,
                typer.Option("--no-pydantic", help="Skip in-memory Pydantic compilation and JSON Schema check"),
            ] = False,
            reference: Annotated[
                str | None,
                typer.Option("--reference", "-r", help="Reference ontology schema for CURIE alignment checking"),
            ] = None,
        ) -> None:
            """Validate LinkML schema(s) and static `kg_*` Knowledge Graph annotations (`kg_annotations_lint`)."""
            console = Console()
            any_failed = False

            if reference:
                from genai_tk.extra.structured.linkml_alignment import validate_alignment

                align_report = validate_alignment(schema_paths, reference)
                console.print(align_report.format_text())
                if (strict and not align_report.is_strict_valid) or (not align_report.is_valid):
                    any_failed = True

            try:
                from genai_graph.kg.schema.kg_annotations_lint import validate_kg_annotations

                kg_report = validate_kg_annotations(schema_paths, external_nodes=list(external_node or []))  # ty: ignore[invalid-argument-type]
                console.print(kg_report.format_text())
                if (strict and not kg_report.is_strict_valid) or (not kg_report.is_valid):
                    any_failed = True
            except ImportError:
                console.print("[yellow]Warning: genai_graph not installed; skipping kg_* annotations lint.[/yellow]")

            for sp in schema_paths:
                try:
                    eff_root = root_class if len(schema_paths) == 1 else None
                    contract = LinkMLContract(sp, root_class=eff_root)
                    report = contract.validate_schema(
                        root_class=eff_root,
                        check_pydantic_generation=not no_pydantic,
                    )
                    console.print(report.format_text())
                    if (strict and not report.is_strict_valid) or (not report.is_valid):
                        any_failed = True
                except Exception as exc:
                    if not any_failed:
                        console.print(f"[red]LinkML validation failed for {sp}: {exc}[/red]")
                    any_failed = True

            if any_failed:
                raise typer.Exit(1)

        @cli_app.command("check-alignment")
        def check_alignment(
            schema_paths: Annotated[
                list[str],
                typer.Argument(help="One or more application LinkML YAML schemas carrying ontology CURIEs"),
            ],
            reference: Annotated[
                str,
                typer.Option("--reference", "-r", help="Reference ontology LinkML schema used as resolution authority"),
            ],
            strict: Annotated[
                bool,
                typer.Option("--strict", help="Fail on warnings as well as errors"),
            ] = False,
        ) -> None:
            """Check that every ontology CURIE in application schemas resolves in a reference ontology."""
            from genai_tk.extra.structured.linkml_alignment import validate_alignment

            console = Console()
            try:
                report = validate_alignment(schema_paths, reference)
            except Exception as exc:
                console.print(f"[red]Alignment check failed: {exc}[/red]")
                raise typer.Exit(1) from exc
            console.print(report.format_text())
            failed = (not report.is_strict_valid) if strict else (not report.is_valid)
            if failed:
                raise typer.Exit(1)

        @cli_app.command("map-check")
        def map_check(
            spec_path: Annotated[
                str,
                typer.Argument(help="LinkML-Map transformation specification YAML file"),
            ],
            source_schema: Annotated[
                str | None,
                typer.Option("--source-schema", help="Override source LinkML schema path"),
            ] = None,
            target_schema: Annotated[
                str | None,
                typer.Option("--target-schema", help="Override target LinkML schema path"),
            ] = None,
            strict: Annotated[
                bool,
                typer.Option("--strict", help="Fail on warnings as well as errors"),
            ] = False,
        ) -> None:
            """Validate a linkml-map transformation specification (structural + semantic).

            Cross-references class/slot derivations against the source and target
            schemas declared in the spec (resolved relative to the spec file).
            """
            require_feature("linkml-map", context="cli linkml map-check")

            from genai_tk.extra.structured.linkml_map_adapter import validate_map_spec_file

            console = Console()
            if not Path(spec_path).exists():
                console.print(f"[red]specification file not found: {spec_path}[/red]")
                raise typer.Exit(1)

            try:
                messages = validate_map_spec_file(
                    spec_path,
                    source_schema=source_schema,
                    target_schema=target_schema,
                    strict=strict,
                )
            except Exception as exc:
                console.print(f"[red]spec validation crashed: {exc}[/red]")
                logger.exception("linkml-map spec validation error")
                raise typer.Exit(1) from exc

            errors = [m for m in messages if m.severity == "error"]
            warnings = [m for m in messages if m.severity == "warning"]
            infos = [m for m in messages if m.severity == "info"]
            for m in errors:
                console.print(f"[red]ERROR  {m}[/red]")
            for m in warnings:
                console.print(f"[yellow]WARN   {m}[/yellow]")
            for m in infos:
                console.print(f"[dim]INFO   {m}[/dim]")

            if errors or (strict and warnings):
                console.print(f"[red]spec FAILED: {len(errors)} error(s), {len(warnings)} warning(s)[/red]")
                raise typer.Exit(1)
            console.print(f"[green]spec OK:[/green] {spec_path} ({len(warnings)} warning(s), {len(infos)} info)")

        @cli_app.command("map-data")
        def map_data(
            spec_path: Annotated[
                str,
                typer.Argument(help="LinkML-Map transformation specification YAML file"),
            ],
            input_file: Annotated[
                str,
                typer.Argument(help="Input data file (JSON or YAML); a single object or a list of objects"),
            ],
            source_type: Annotated[
                str,
                typer.Option("--source-type", "-s", help="Source class name"),
            ],
            target_type: Annotated[
                str,
                typer.Option("--target-type", "-t", help="Target class name"),
            ],
            output_file: Annotated[
                str | None,
                typer.Option("--out", "-o", help="Output JSON file (default: stdout)"),
            ] = None,
            strict: Annotated[
                bool,
                typer.Option("--strict", help="Raise on unresolved expression references and enum mismatches"),
            ] = False,
        ) -> None:
            """Transform a JSON/YAML data object (or list) according to a mapping specification."""
            require_feature("linkml-map", context="cli linkml map-data")

            import json

            import yaml
            from linkml_map.transformer.errors import TransformationError

            from genai_tk.extra.structured.linkml_map_adapter import build_object_transformer

            console = Console()
            in_p = Path(input_file)
            if not in_p.exists():
                console.print(f"[red]input file not found: {input_file}[/red]")
                raise typer.Exit(1)

            raw = in_p.read_text(encoding="utf-8")
            data = json.loads(raw) if in_p.suffix == ".json" else yaml.safe_load(raw)

            try:
                transformer = build_object_transformer(spec_path, strict=strict)
                if isinstance(data, list):
                    result: object = [
                        transformer.map_object(item, source_type=source_type, target_type=target_type) for item in data
                    ]
                else:
                    result = transformer.map_object(data, source_type=source_type, target_type=target_type)
            except TransformationError as exc:
                console.print(f"[red]transformation FAILED: {exc}[/red]")
                raise typer.Exit(1) from exc
            except Exception as exc:
                console.print(f"[red]transformation FAILED: {exc}[/red]")
                logger.exception("linkml-map transformation error")
                raise typer.Exit(1) from exc

            payload = json.dumps(result, indent=2, ensure_ascii=False, default=str)
            if output_file:
                out_p = Path(output_file)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(payload, encoding="utf-8")
                console.print(f"[green]Transformed data written to:[/green] {out_p}")
            else:
                typer.echo(payload)
