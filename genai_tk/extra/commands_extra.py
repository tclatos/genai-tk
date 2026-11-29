"""CLI commands for AI Extra functionality."""

import asyncio
from typing import Annotated

import typer
from typer import Option

from genai_tk.cli.base import CliTopCommand


class ExtraCommands(CliTopCommand):
    def get_description(self) -> tuple[str, str]:
        return "tools", "Utilities and extra tools"

    def register_sub_commands(self, cli_app: typer.Typer) -> None:
        @cli_app.command()
        def gpt_researcher(
            query: Annotated[str, typer.Argument(help="Research query to investigate")],
            config_name: Annotated[
                str, typer.Option("--config", "-c", help="Configuration name from gpt_researcher.yaml")
            ] = "default",
            verbose: Annotated[bool, Option("--verbose", "-v", help="Enable verbose output")] = False,
        ) -> None:
            """Run GPT Researcher with configuration from gpt_researcher.yaml.

            Example:
                uv run cli tools gpt-researcher "Latest developments in AI" --config detailed
            """
            from genai_tk.extra.gpt_researcher_helper import run_gpt_researcher

            try:
                print(f"Running GPT Researcher with config: {config_name}")
                print(f"Query: {query}")
                result = asyncio.run(run_gpt_researcher(query=query, config_name=config_name, verbose=verbose))
                print("\n" + "=" * 80)
                print("RESEARCH REPORT")
                print("=" * 80)
                print(result.report)
            except Exception as e:
                print(f"Error running GPT Researcher: {str(e)}")
                if verbose:
                    import traceback

                    traceback.print_exc()
