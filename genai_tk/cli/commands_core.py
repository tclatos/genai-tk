"""CLI commands for interacting with AI Core functionality.

This module provides command-line interface commands for:
- Running LLMs directly
- Executing registered Runnable chains
- Getting information about available models and chains
- Working with embeddings

The commands are registered with a Typer CLI application and provide:
- Input/output handling (including stdin)
- Configuration of LLM parameters
- Streaming support
- Caching options
"""

import sys
from typing import Annotated, Optional, cast

import typer
from typer import Option

from genai_tk.cli.base import CliTopCommand


class CoreCommands(CliTopCommand):
    """Core commands for interacting with AI models."""

    description: str = "Core commands interacting with AI models."

    def get_description(self) -> tuple[str, str]:
        return "core", self.description

    def register_sub_commands(self, cli_app: typer.Typer) -> None:
        # Import CacheMethod here instead of at module level to defer expensive dependencies
        from genai_tk.core.cache import CacheMethod

        @cli_app.command()
        def llm(
            input: Annotated[
                str | None, typer.Option("--input", "-i", help="Input text or '-' to read from stdin")
            ] = None,
            cache: Annotated[CacheMethod, typer.Option(help="Cache strategy")] = CacheMethod.MEMORY,
            temperature: Annotated[
                float, Option("--temperature", "--temp", min=0.0, max=1.0, help="Model temperature (0-1)")
            ] = 0.0,
            stream: Annotated[bool, Option("--stream", "-s", help="Stream output progressively")] = False,
            reasoning: Annotated[
                bool, Option("--reasoning", help="Enable reasoning/thinking mode (for compatible models)")
            ] = False,
            raw: Annotated[bool, Option(help="Output raw LLM response object")] = False,
            lc_verbose: Annotated[bool, Option("--verbose", "-v", help="Enable LangChain verbose mode")] = False,
            lc_debug: Annotated[bool, Option("--debug", "-d", help="Enable LangChain debug mode")] = False,
            llm: Annotated[str, Option("--llm", "-m", help="LLM identifier (ID or tag from config)")] = "default",
        ) -> None:
            """
            Invoke an LLM.

            input can be either taken from stdin (Unix pipe), or given with the --input param
            If runnable_name is provided, runs the specified Runnable with the given input.

            The LLM can be changed using --llm. This can be either an LLM ID or a tag defined in config (e.g., 'fake', 'powerful_model').
            If not specified, the default model is used.
            'cache' is the prompt caching strategy, and it can be either 'sqlite' (default) or 'memory'.

            Examples:
                uv run cli core llm "Tell me a joke" --llm fake
                uv run cli core llm "Explain AI" --llm parrot_local_fake
            """

            from langchain_core.output_parsers import StrOutputParser
            from rich import print as pprint

            from genai_tk.agents.langchain_setup import setup_langchain
            from genai_tk.core.factories.llm_factory import LlmFactory

            try:
                llm_id = LlmFactory.resolve_llm_identifier(llm)
            except ValueError as e:
                print(f"Error: {e}")
                return

            if not setup_langchain(llm_id, lc_debug, lc_verbose, cache):
                return

            # Check if executed as part ot a pipe
            if not input and not sys.stdin.isatty():
                input = sys.stdin.read()
            if not input or len(input) < 2:
                print("Error: Input parameter or something in stdin is required")
                return

            try:
                llm_factory = LlmFactory(
                    # Keep the original llm (with any inline "(effort)" suffix) so that
                    # LlmFactory.model_post_init can extract the reasoning effort. The
                    # pre-resolved llm_id is passed alongside to avoid duplicate
                    # resolution warnings.
                    llm=llm,
                    llm_id=llm_id,
                    json_mode=False,
                    streaming=stream,
                    reasoning=reasoning,
                    cache=cache,
                    llm_params={"temperature": temperature},
                )
            except Exception as e:
                # Construction can fail before ``info`` exists (e.g. an invalid
                # inline reasoning-effort value). Surface it as a clean error panel
                # rather than letting a traceback escape.
                from pydantic import ValidationError
                from rich.console import Console
                from rich.panel import Panel

                if isinstance(e, ValidationError):
                    # Strip the pydantic wrapper (type tag, input dump, docs URL)
                    # and keep only the underlying validation messages.
                    msg = "; ".join(
                        str(err.get("msg", "")).removeprefix("Value error, ").strip() for err in e.errors()
                    ).strip() or str(e)
                else:
                    msg = str(e)
                Console().print(
                    Panel(
                        f"[bold]{type(e).__name__}[/bold]\n{msg}",
                        title="[red]Model Init Error[/red]",
                        border_style="red",
                        expand=False,
                    )
                )
                return

            try:
                llm_model = llm_factory.get()
            except Exception as e:
                from rich.console import Console
                from rich.panel import Panel

                Console().print(
                    Panel(
                        f"[bold]{type(e).__name__}[/bold]\n{e}\n\n"
                        f"[dim]Model: [cyan]{llm_factory.info.model}[/cyan]   "
                        f"Provider: [cyan]{llm_factory.info.provider}[/cyan][/dim]",
                        title="[red]Model Init Error[/red]",
                        border_style="red",
                        expand=False,
                    )
                )
                return

            try:
                if raw:
                    if stream:
                        for chunk in llm_model.stream(input):
                            pprint(chunk)
                    else:
                        result = llm_model.invoke(input)
                        pprint(result)
                else:
                    from langchain_core.runnables import RunnableConfig

                    from genai_tk.extra.monitoring.tracing import get_monitoring_callbacks

                    callbacks = get_monitoring_callbacks()
                    chain = llm_model | StrOutputParser()
                    invoke_cfg: RunnableConfig = cast(  # ty: ignore[redundant-cast]
                        "RunnableConfig", {"callbacks": callbacks} if callbacks else {}
                    )
                    if stream:
                        for s in chain.stream(input, config=invoke_cfg):
                            print(s, end="", flush=True)
                        print("\n")
                    else:
                        parsed = chain.invoke(input, config=invoke_cfg)
                        pprint(parsed)
            except Exception as e:
                from rich.console import Console
                from rich.panel import Panel

                err_type = type(e).__name__
                msg = str(e)
                # Extract the most useful line from httpx/openai errors
                for line in reversed(msg.splitlines()):
                    line = line.strip()
                    if line and not line.startswith("openai.") and "Error" not in line[:6]:
                        msg = line
                        break
                model_used = llm_factory.info.model if hasattr(llm_factory, "info") else (llm or "default")
                provider_used = llm_factory.info.provider if hasattr(llm_factory, "info") else ""
                Console().print(
                    Panel(
                        f"[bold]{err_type}[/bold]\n{msg}\n\n"
                        f"[dim]Model: [cyan]{model_used}[/cyan]   Provider: [cyan]{provider_used}[/cyan][/dim]\n"
                        f"[dim]Tip: run [bold]uv run cli info llm-profile {llm or 'MODEL_ID'}[/bold] to inspect the model[/dim]",
                        title="[red]API Error[/red]",
                        border_style="red",
                        expand=False,
                    )
                )

        @cli_app.command()
        def embedd(
            input: Annotated[str, typer.Argument(help="Text to embed")],
            model: Annotated[str, Option("--model", "-m", help="Embeddings model ID or tag")] = "default",
        ) -> None:
            """
            Invoke an embedder.

            ex: uv run cli embedd "string to be embedded"
            """

            from rich.console import Console
            from rich.table import Table

            from genai_tk.core.factories.embeddings_factory import EmbeddingsFactory

            factory = EmbeddingsFactory(
                embeddings=model,
            )
            embedder = factory.get()
            vector = embedder.embed_documents([input])

            console = Console()
            table = Table(title="Embeddings Summary", show_header=True, header_style="bold magenta")
            table.add_column("Property", style="cyan")
            table.add_column("Value", style="green")

            table.add_row("Model", factory.embeddings_id or "default")
            table.add_row("Vector Length", str(len(vector[0])))
            table.add_row("First 40 Elements", ", ".join(f"{x:.4f}" for x in vector[0][:40]) + " [...]")

            console.print(table)

        @cli_app.command(name="mcp-call")
        def mcp_call(
            server: Annotated[str, typer.Argument(help="MCP server name from config (mcpServers)")],
            server_args: Annotated[
                list[str] | None,
                typer.Argument(
                    help="Extra args appended to the server command args (e.g. an extra path for the MCP server)"
                ),
            ] = None,
            tool: Annotated[Optional[str], typer.Option("--tool", "-t", help="Tool name to call")] = None,
            tool_args: Annotated[
                Optional[str],
                typer.Option("--tool-args", help='JSON dict of arguments for the tool, e.g. \'{"path": "/tmp"}\''),
            ] = None,
        ) -> None:
            """Connect to an MCP server and list its tools, or call a specific tool.

            When called without ``--tool``, connects to the server and prints a table of
            all available tools with their descriptions.  With ``--tool``, calls that
            tool with the optional ``--tool-args`` JSON payload and prints the result.

            If ``server_args`` are provided they are *appended* to the ``args``
            list in the server config – useful to add extra allowed paths to the
            MCP server.

            Examples:
                cli core mcp-call filesystem
                cli core mcp-call filesystem /home/tcl/prj
                cli core mcp-call filesystem /home/tcl/prj --tool list_directory --tool-args '{"path": "."}'
                cli core mcp-call tavily-mcp --tool tavily-search --tool-args '{"query": "LangChain news"}'
            """
            import asyncio
            import json

            from rich.console import Console
            from rich.table import Table

            console = Console()

            async def _run() -> None:
                from genai_tk.core.mcp_client import get_mcp_servers_dict, open_mcp_client

                try:
                    servers = get_mcp_servers_dict(filter=[server])
                except ValueError as exc:
                    console.print(f"[bold red]Error:[/bold red] {exc}")
                    raise typer.Exit(code=2) from exc

                server_params_dict = servers[server]

                if server_args:
                    server_params_dict = dict(server_params_dict)
                    server_params_dict["args"] = list(server_params_dict.get("args", [])) + list(server_args)

                async with open_mcp_client(server_params_dict) as client:
                    if tool is None:
                        tools_response = await client.list_tools()
                        tools_list = getattr(tools_response, "tools", tools_response)
                        tbl = Table(
                            title=f"Tools – [bold cyan]{server}[/bold cyan]",
                            show_header=True,
                            header_style="bold magenta",
                        )
                        tbl.add_column("Tool", style="cyan", no_wrap=True)
                        tbl.add_column("Description")
                        for t in tools_list:
                            tbl.add_row(t.name, getattr(t, "description", "") or "")
                        console.print(tbl)
                    else:
                        kwargs: dict = {}
                        if tool_args:
                            try:
                                kwargs = json.loads(tool_args)
                            except json.JSONDecodeError as exc:
                                console.print(f"[red]--tool-args is not valid JSON: {exc}[/red]")
                                raise typer.Exit(1) from exc

                        console.print(
                            f"Calling [bold cyan]{server}[/bold cyan] → [bold yellow]{tool}[/bold yellow]"
                            + (f" with {kwargs}" if kwargs else "")
                            + " …"
                        )
                        result = await client.call_tool(tool, kwargs)
                        if getattr(result, "is_error", False):
                            console.print("[bold red]Tool execution error:[/bold red]")
                        content_list = getattr(result, "content", []) or []
                        for content in content_list:
                            if hasattr(content, "text"):
                                console.print(content.text)
                            else:
                                console.print(content)
                        structured = getattr(result, "structured_content", None)
                        if structured and not content_list:
                            console.print(structured)

            asyncio.run(_run())

        @cli_app.command()
        def similarity(
            sentences: Annotated[list[str], typer.Argument(help="List of sentences to compare (first is reference)")],
            model: Annotated[str, Option("--model", "-m", help="Embeddings model ID or tag")] = "default",
        ) -> None:
            """
            Calculate semantic similarity between sentences using cosine similarity.

            The first sentence is used as reference and compared to the others.

            Example:
                uv run cli core similarity "This is a test" "This is another test" "Completely different"
            """
            from genai_tk.core.factories.embeddings_factory import EmbeddingsFactory, get_embeddings

            def cosine_similarity(a: list, b: list) -> list:
                import numpy as np

                a_arr = np.array(a)
                b_arr = np.array(b)
                norms_a = np.linalg.norm(a_arr, axis=1, keepdims=True)
                norms_b = np.linalg.norm(b_arr, axis=1, keepdims=True)
                result = (a_arr / norms_a) @ (b_arr / norms_b).T
                return result.tolist()

            if len(sentences) < 2:
                print("Error: At least 2 sentences are required")
                return

            resolved_id, error_msg = EmbeddingsFactory.resolve_embeddings_identifier_safe(model)
            if error_msg:
                print(error_msg)
                return

            embedder = get_embeddings(embeddings=resolved_id or "default")

            # Generate embeddings for all sentences
            vectors = embedder.embed_documents(sentences)

            # Calculate similarity between first sentence and others
            reference_vector = [vectors[0]]
            other_vectors = vectors[1:]

            similarities = cosine_similarity(reference_vector, other_vectors)

            # Display results in table format
            from rich.console import Console
            from rich.table import Table

            console = Console()
            table = Table(title="Semantic Similarity", show_header=True, header_style="bold blue")
            table.add_column("Reference Sentence", style="cyan")
            table.add_column("Comparison Sentence", style="green")
            table.add_column("Score", style="magenta", justify="right")

            for i, score in enumerate(similarities[0]):
                table.add_row(sentences[0], sentences[i + 1], f"{score:.3f}")

            console.print(table)

        @cli_app.command()
        def classifier(
            state: Annotated[
                str | None,
                Option("--state", "-s", help="Text or JSON state to classify. Reads from stdin if omitted or '-'"),
            ] = None,
            model: Annotated[
                str, Option("--model", "-m", help="Decision model ID or tag (e.g. 'default', 'clef_flash', 'fake')")
            ] = "default",
            noul: Annotated[
                str | None,
                Option("--noul", help="Binary question instructions (returns probability yes in [0, 1])"),
            ] = None,
            choice: Annotated[
                str | None,
                Option("--choice", help="Categorical question instructions (pairs with --criteria)"),
            ] = None,
            score: Annotated[
                str | None,
                Option("--score", help="Ordinal rubric question instructions (pairs with --criteria)"),
            ] = None,
            criteria: Annotated[
                str | None,
                Option(
                    "--criteria",
                    "-c",
                    help="Criteria for choice (key:desc, key:desc) or score (comma-separated ordered levels)",
                ),
            ] = None,
            demo: Annotated[bool, Option("--demo", help="Run a multi-question demo classification")] = False,
            use_chat: Annotated[
                str | None, Option("--use-chat", help="Wrap a regular chat LLM as a decision model fallback")
            ] = None,
        ) -> None:
            """Invoke a Decision / System One model (Noul, Choice, Score).

            Evaluates structured state against narrow decision questions with calibrated probabilities.

            Examples:
                uv run cli core classifier -s "Server is returning 500 error on checkout" --noul "Is this urgent?"
                uv run cli core classifier -s "I want a refund" --choice "department" -c "billing: refunds/invoices, tech: bugs, sales: upgrades"
                uv run cli core classifier -s "Third failure today!" --score "frustration" -c "Calm, Annoyed, Furious"
                uv run cli core classifier --demo --model fake
            """
            import json

            from rich.console import Console
            from rich.table import Table

            from genai_tk.core.decision_models import (
                Choice,
                ClassifierRequest,
                DecisionState,
                Noul,
                Question,
                Score,
            )
            from genai_tk.core.factories import (
                get_decision_model,
                get_decision_model_from_chat_model,
            )

            console = Console()

            # Handle state input
            state_text = state
            if demo and not state_text:
                state_text = "My payouts have been failing for 3 days. Can someone fix this now?!"
            elif not state_text or state_text == "-":
                if not sys.stdin.isatty():
                    state_text = sys.stdin.read().strip()
                elif not demo:
                    console.print("[red]Error: Please provide --state or pipe text via stdin, or use --demo.[/red]")
                    return

            # Try to parse state as JSON if applicable
            # NOTE: state_text can still be None here (interactive tty without --demo);
            # the decision model validation reports that path.
            parsed_state: DecisionState = state_text  # type: ignore[assignment]  # ty: ignore[invalid-assignment]  # paired: mypy ignores this line too
            if state_text and state_text.startswith(("{", "[")):
                try:
                    parsed_state = json.loads(state_text)
                except Exception:
                    parsed_state = state_text

            questions: dict[str, Question] = {}

            if demo:
                questions["is_urgent"] = Noul(
                    instructions="Does this message convey urgency?",
                    criteria={"true": "Explicitly time-sensitive", "false": "No urgency expressed"},
                )
                questions["department"] = Choice(
                    instructions="Which team should handle this?",
                    criteria={
                        "billing": "Payments, invoicing, refunds",
                        "technical": "Bugs, outages, integrations",
                        "sales": "Pricing, upgrades, new accounts",
                    },
                )
                questions["frustration"] = Score(
                    instructions="How frustrated is the customer?",
                    criteria=["Calm", "Frustrated", "Very angry"],
                )
            else:
                if noul:
                    questions["noul_q"] = Noul(instructions=noul)

                if choice:
                    crit_dict: dict[str, str] = {}
                    if criteria:
                        # Parse key:desc, key:desc
                        for part in criteria.split(","):
                            if ":" in part:
                                k, v = part.split(":", 1)
                                crit_dict[k.strip()] = v.strip()
                            else:
                                crit_dict[part.strip()] = part.strip()
                    else:
                        crit_dict = {"yes": "Affirmative", "no": "Negative"}
                    questions["choice_q"] = Choice(instructions=choice, criteria=crit_dict)

                if score:
                    crit_list: list[str] = []
                    if criteria:
                        crit_list = [p.strip() for p in criteria.split(",") if p.strip()]
                    else:
                        crit_list = ["Low", "Medium", "High"]
                    questions["score_q"] = Score(instructions=score, criteria=crit_list)

            if not questions:
                console.print(
                    "[red]Error: Specify at least one question via --noul, --choice, --score, or --demo.[/red]"
                )
                return

            req = ClassifierRequest(state=parsed_state, questions=questions)

            try:
                if use_chat:
                    dec_model = get_decision_model_from_chat_model(use_chat)
                else:
                    dec_model = get_decision_model(model)
            except Exception as e:
                console.print(f"[red]Failed to load decision model '{model}': {e}[/red]")
                return

            console.print(f"[bold cyan]Invoking decision model:[/bold cyan] {getattr(dec_model, 'model', model)}")
            try:
                response = dec_model.invoke(req)
            except Exception as e:
                console.print(f"[red]Error during classification: {e}[/red]")
                return

            # Render results
            table = Table(title=f"Decisions Output ({response.model})", show_header=True, header_style="bold magenta")
            table.add_column("Question ID", style="cyan")
            table.add_column("Type", style="green")
            table.add_column("Decision / Answer", style="bold yellow")
            table.add_column("Confidence / Probabilities", style="white")

            for q_id, ans in response.answers.items():
                if ans.type == "noul":
                    table.add_row(
                        q_id,
                        "Noul (binary)",
                        f"P(yes) = {ans.noul:.3f}",
                        f"{'YES' if ans.noul >= 0.5 else 'NO'} (p={ans.noul:.2f})",
                    )
                elif ans.type == "choice":
                    probs_str = ", ".join(f"{k}: {p:.2f}" for k, p in ans.probabilities.items())
                    table.add_row(
                        q_id,
                        "Choice",
                        ans.choice,
                        f"conf: {ans.confidence:.2f} | {probs_str}",
                    )
                elif ans.type == "score":
                    probs_str = ", ".join(f"L{k}: {p:.2f}" for k, p in ans.probabilities.items())
                    table.add_row(
                        q_id,
                        "Score",
                        f"{ans.score:.2f}",
                        f"conf: {ans.confidence:.2f} | {probs_str}",
                    )

            console.print(table)
            if response.usage.input_tokens or response.usage.cost:
                console.print(
                    f"[dim]Tokens in: {response.usage.input_tokens} | Cost: ${response.usage.cost or 0.0:.6f}[/dim]"
                )
