"""CLI commands for running and inspecting Python Prefect workflows."""

from __future__ import annotations

from typing import Annotated, Any, cast

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from genai_tk.cli.base import CliTopCommand
from genai_tk.workflow.config import (
    WorkflowConfig,
    WorkflowExecutionError,
    WorkflowResolutionError,
    discover_workflows,
    format_workflow_config_json,
    list_workflow_profiles,
    parse_cli_overrides,
    resolve_workflow,
)


def _render_workflow_summary(requested: str, cfg: WorkflowConfig) -> None:
    console = Console()
    summary = Table(title="Workflow Configuration", show_header=True, header_style="bold cyan")
    summary.add_column("Property", style="cyan", no_wrap=True)
    summary.add_column("Value", style="white")
    summary.add_row("Requested", requested)
    summary.add_row("Section", cfg.config_section or type(cfg).__name__)
    summary.add_row("Profile", cfg.profile_name)
    summary.add_row("Model", f"{type(cfg).__module__}.{type(cfg).__qualname__}")
    summary.add_row("Flow", cfg.flow)
    if cfg.description:
        summary.add_row("Description", cfg.description)
    console.print(summary)
    console.print(Panel(format_workflow_config_json(cfg), title="Effective Parameters"))


class WorkflowCommands(CliTopCommand):
    """Workflow-related CLI commands."""

    description: str = "Python Prefect workflow execution and inspection"

    def get_description(self) -> tuple[str, str]:
        return "workflow", self.description

    def register_sub_commands(self, cli_app: typer.Typer) -> None:
        @cli_app.command("run")
        def run(
            workflow_name: Annotated[
                str,
                typer.Argument(help="Workflow name, or 'workflow_name/profile' to select a named profile."),
            ],
            set_values: Annotated[
                list[str] | None,
                typer.Option("--set", help="Override config values using KEY=VALUE syntax", metavar="KEY=VALUE"),
            ] = None,
            pathspec: Annotated[
                list[str] | None,
                typer.Option(
                    "--pathspec",
                    "-p",
                    help="Gitwildmatch pattern; maps to pathspecs (repeatable, prefix ! to exclude)",
                ),
            ] = None,
            to: Annotated[
                str | None,
                typer.Option("--to", help="Output directory; maps to output_dir / md_output_dir / pdf_output_dir"),
            ] = None,
            base_dir: Annotated[
                str | None,
                typer.Option("--base-dir", help="Base directory; maps to base_dir / sources"),
            ] = None,
            force: Annotated[
                bool, typer.Option("--force", help="Force recomputation even if caches are valid")
            ] = False,
            dry_run: Annotated[bool, typer.Option("--dry-run", help="Validate config and print plan")] = False,
        ) -> None:
            """Run a Python Prefect workflow using its Pydantic/YAML configuration profile."""
            console = Console()
            try:
                cli_overrides: dict[str, Any] = parse_cli_overrides(set_values)
                if pathspec:
                    cli_overrides["pathspecs"] = pathspec

                wf_key = workflow_name.split("/", 1)[0]
                workflows = discover_workflows(include_builtins=True)
                model_cls = workflows.get(wf_key)
                if model_cls is not None:
                    if to:
                        for field_candidate in ("output_dir", "md_output_dir", "pdf_output_dir", "output_file"):
                            if field_candidate in model_cls.model_fields:
                                cli_overrides[field_candidate] = to
                                break
                    if base_dir:
                        for field_candidate in ("base_dir", "sources", "input_dir"):
                            if field_candidate in model_cls.model_fields:
                                cli_overrides[field_candidate] = base_dir
                                break

                cfg = resolve_workflow(workflow_name, cli_overrides=cli_overrides, force=force)
            except WorkflowResolutionError as exc:
                console.print(Panel(str(exc), title="Workflow Resolution Error", border_style="red"))
                raise typer.Exit(1) from exc
            except Exception as exc:
                console.print(
                    Panel(
                        f"Unexpected error during workflow resolution: {type(exc).__name__}: {exc}",
                        title="Configuration Error",
                        border_style="red",
                    )
                )
                raise typer.Exit(1) from exc

            if dry_run:
                _render_workflow_summary(workflow_name, cfg)
                console.print(Panel("Dry run complete — no execution performed.", border_style="green"))
                return

            try:
                cfg.execute()
                console.print(Panel(f"Workflow '{workflow_name}' completed.", border_style="green"))
            except WorkflowExecutionError as exc:
                console.print(Panel(str(exc), title="Workflow Execution Error", border_style="red"))
                raise typer.Exit(1) from exc
            except Exception as exc:
                console.print(
                    Panel(
                        f"Unexpected error during workflow execution: {type(exc).__name__}: {exc}",
                        title="Execution Error",
                        border_style="red",
                    )
                )
                raise typer.Exit(1) from exc

        @cli_app.command("list")
        def list_items() -> None:
            """List all available Python Prefect workflows and their profiles."""
            console = Console()
            workflows = discover_workflows(include_builtins=True)
            if not workflows:
                console.print("[dim]No workflows configured.[/dim]")
                return

            tbl = Table(title="Workflows", show_header=True, header_style="bold cyan", show_lines=True)
            tbl.add_column("Workflow", style="bold green", no_wrap=True)
            tbl.add_column("Profiles", style="yellow")
            tbl.add_column("Flow", style="dim")
            tbl.add_column("Description", style="white")

            for name, model_cls in sorted(workflows.items()):
                profiles = ", ".join(list_workflow_profiles(name))
                desc = ""
                try:
                    desc = model_cls.from_profile("default", section=name, allow_missing=True).description
                except Exception:
                    desc = ""
                tbl.add_row(name, profiles, model_cls.flow, desc or "[dim]-[/dim]")

            console.print(tbl)
            console.print("[dim]Run a workflow: cli workflow run <name>[/<profile>][/dim]")

        @cli_app.command("show")
        def show(
            workflow_name: Annotated[str, typer.Argument(help="Workflow name or 'workflow/profile' to inspect")],
        ) -> None:
            """Show the Python flow, profiles, and effective configuration of a workflow."""
            console = Console()
            try:
                cfg = resolve_workflow(workflow_name)
            except WorkflowResolutionError as exc:
                console.print(Panel(str(exc), title="Not Found", border_style="red"))
                raise typer.Exit(1) from exc
            _render_workflow_summary(workflow_name, cfg)

        @cli_app.command("validate")
        def validate() -> None:
            """Validate all configured workflows and _model config sections."""
            from genai_tk.config_mgmt.config_model import validate_config_models

            console = Console()
            errors: list[str] = []
            ok: list[str] = []

            try:
                validated_sections = validate_config_models()
                for sec_name, val in sorted(validated_sections.items()):
                    if isinstance(val, dict):
                        ok.append(f"config:{sec_name} ({len(val)} profile(s))")
                    else:
                        ok.append(f"config:{sec_name}")
            except Exception as exc:
                errors.append(f"config_models: {exc}")

            for name, model_cls in sorted(discover_workflows(include_builtins=True).items()):
                try:
                    model_cls.resolve_flow_callable()
                    profs = list_workflow_profiles(name)
                    for p in profs:
                        resolve_workflow(f"{name}/{p}")
                    ok.append(f"workflow:{name} ({len(profs)} profile(s))")
                except Exception as exc:
                    errors.append(f"workflow:{name}: {exc}")

            if ok:
                console.print(Panel("\n".join(f"[green]✓[/green] {n}" for n in ok), title="Validated"))
            if errors:
                console.print(Panel("\n".join(errors), title="Validation Errors", border_style="red"))
                raise typer.Exit(1)

        @cli_app.command("serve")
        def serve(
            workflow_name: Annotated[
                str,
                typer.Argument(help="Workflow name, or 'workflow_name/profile'."),
            ],
            set_values: Annotated[
                list[str] | None,
                typer.Option("--set", help="Override values using KEY=VALUE syntax", metavar="KEY=VALUE"),
            ] = None,
            deployment_name: Annotated[
                str | None,
                typer.Option("--name", "-n", help="Deployment name (defaults to workflow name)"),
            ] = None,
            cron: Annotated[
                str | None,
                typer.Option("--cron", help="Cron schedule string (e.g. '0 2 * * *')"),
            ] = None,
            interval: Annotated[
                int | None,
                typer.Option("--interval", help="Schedule interval in seconds"),
            ] = None,
        ) -> None:
            """Serve a Python Prefect flow as a long-running deployment."""
            console = Console()
            try:
                cli_overrides = parse_cli_overrides(set_values)
                cfg = resolve_workflow(workflow_name, cli_overrides=cli_overrides)
                flow_fn = cfg.resolve_flow_callable()
            except WorkflowResolutionError as exc:
                console.print(Panel(str(exc), title="Workflow Resolution Error", border_style="red"))
                raise typer.Exit(1) from exc

            serve_kwargs: dict[str, Any] = {"parameters": cfg.flow_kwargs()}
            if cron:
                serve_kwargs["cron"] = cron
            if interval:
                serve_kwargs["interval"] = interval

            deploy_name = deployment_name or workflow_name.replace("/", "-")
            console.print(
                Panel(
                    f"Starting deployment [bold]{deploy_name}[/bold] (blocking)\n"
                    f"Flow:    {cfg.flow}\n"
                    f"Profile: {cfg.profile_name}\n\n"
                    f"Trigger runs from: [cyan]cli prefect ui[/cyan]",
                    title="cli workflow serve",
                    border_style="cyan",
                )
            )
            # The resolved callable is a Prefect ``@flow``-decorated function,
            # which exposes ``serve``; the import resolver only knows it as Callable.
            cast("Any", flow_fn).serve(name=deploy_name, **serve_kwargs)
