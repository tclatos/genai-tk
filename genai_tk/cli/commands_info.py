"""CLI commands for information and utility operations.

This module provides command-line interface commands for:
- Displaying system information (config, models, tools)
- Listing directory contents with pattern matching
- Managing command registry
- MCP tools inspection

The commands are registered with a Typer CLI application and provide:
- Configuration display and validation
- Model and component listing
- Directory listing with glob pattern support
- Path resolution utilities
"""

import os
from pathlib import Path
from typing import Annotated

import typer
from pydantic import BaseModel
from typer import Option

from genai_tk.cli.base import CliTopCommand
from genai_tk.config_mgmt.config_mngr import global_config


def _mask_api_key(value: str, visible: int = 6) -> str:
    """Return value with only the first/last `visible` characters shown, e.g. 'sk-eden...a5897'."""
    if len(value) <= visible * 2:
        return "*" * len(value)
    return f"{value[:visible]}...{value[-5:]}"


# ---------------------------------------------------------------------------
# `cli info doctor` — environment pre-flight checks
# ---------------------------------------------------------------------------


class CheckResult(BaseModel):
    """Outcome of a single `cli info doctor` check."""

    name: str
    ok: bool
    warn: bool = False
    """When True with ``ok=True``, show a warning instead of a pass (does not fail the doctor)."""
    detail: str = ""
    hint: str = ""


def _doctor_check_features() -> list[CheckResult]:
    """Check optional-feature availability."""
    from genai_tk.config_mgmt.features import available_features, missing_features

    results: list[CheckResult] = []
    missing = missing_features()
    detail = f"installed: {', '.join(available_features()) or '—'}"
    if missing:
        detail += f" | missing: {', '.join(missing)}"
    results.append(
        CheckResult(
            name="optional features",
            ok=True,
            warn=bool(missing),
            detail=detail,
            hint="install with: uv sync --extra <name>" if missing else "",
        )
    )
    return results


def _doctor_check_profiles() -> list[CheckResult]:
    """Check that every agent profile's LLM id, middleware classes and skill dirs resolve."""
    from genai_tk.agents.harness.profiles import load_agent_profiles

    try:
        profiles, _defaults, _default_key = load_agent_profiles()
    except Exception as exc:
        return [
            CheckResult(
                name="agent profiles",
                ok=False,
                detail=f"failed to load: {exc}",
                hint="fix the validation errors in config/agents.yaml or config/agents/",
            )
        ]
    if not profiles:
        return [
            CheckResult(
                name="agent profiles",
                ok=True,
                warn=True,
                detail="no agent profiles found",
                hint="define profiles under config/agents.yaml or config/agents/",
            )
        ]

    from genai_tk.config_mgmt.import_utils import ImportResolver
    from genai_tk.core.factories.llm_factory import LlmFactory
    from genai_tk.core.providers import PROVIDER_INFO

    results: list[CheckResult] = []
    for key, profile in sorted(profiles.items()):
        label = f"profile '{key}'"
        llm_id = getattr(profile, "llm", None)
        if llm_id and llm_id != "default":
            resolved, error = LlmFactory.resolve_llm_identifier_safe(str(llm_id))
            if resolved is None:
                results.append(
                    CheckResult(
                        name=f"model for {label}",
                        ok=False,
                        detail=f"{llm_id}: {error}",
                        hint=(
                            "declare the model explicitly in config/providers/llm.yaml "
                            "— never rely on models.dev fuzzy resolution"
                        ),
                    )
                )
            else:
                results.append(CheckResult(name=f"model for {label}", ok=True, detail=f"{llm_id} → {resolved}"))
            provider = str(llm_id).rpartition("@")[2]
            provider_info = PROVIDER_INFO.get(provider)
            if provider_info and provider_info.api_key_env_var and not os.environ.get(provider_info.api_key_env_var):
                results.append(
                    CheckResult(
                        name=f"API key for {label}",
                        ok=True,
                        warn=True,
                        detail=f"{provider_info.api_key_env_var} is not set",
                        hint=f"set {provider_info.api_key_env_var} in ~/.env or the environment",
                    )
                )
        for middleware in getattr(profile, "middlewares", None) or []:
            class_path = getattr(middleware, "class_path", None)
            if not class_path:
                continue
            try:
                ImportResolver.import_from_qualified(class_path)
                results.append(CheckResult(name=f"middleware for {label}", ok=True, detail=class_path))
            except Exception as exc:
                results.append(
                    CheckResult(
                        name=f"middleware for {label}",
                        ok=False,
                        detail=f"{class_path}: {exc}",
                        hint=(
                            "verify the class path against the actual module layout "
                            "(genai_tk.agents.langchain.middleware.*, genai_graph.agent.middleware.*)"
                        ),
                    )
                )
        for skill_dir in getattr(profile, "skill_directories", None) or []:
            try:
                from genai_tk.config_mgmt.file_patterns import resolve_config_path

                path = Path(resolve_config_path(str(skill_dir)))
            except Exception:
                path = Path(str(skill_dir))
            if not path.exists():
                results.append(
                    CheckResult(
                        name=f"skills dir for {label}",
                        ok=True,
                        warn=True,
                        detail=f"{skill_dir} does not exist",
                        hint="create the directory or fix the profile's skill_directories",
                    )
                )
    return results


def _doctor_check_prefect() -> CheckResult:
    """Check whether the managed Prefect server is reachable (or would auto-start)."""
    from genai_tk.utils.prefect_server import prefect_server

    try:
        server = prefect_server()
        if server.is_running():
            return CheckResult(name="prefect server", ok=True, detail=f"running at {server.api_url}")
        auto_start = getattr(server._config, "auto_start", True)
        if auto_start:
            return CheckResult(
                name="prefect server",
                ok=True,
                warn=True,
                detail=f"not running at {server.api_url} (auto-start enabled — flows will start it)",
            )
        return CheckResult(
            name="prefect server",
            ok=True,
            warn=True,
            detail=f"not running at {server.api_url} (auto-start disabled — flows may fail)",
            hint="start it with: prefect server start",
        )
    except Exception as exc:
        return CheckResult(name="prefect server", ok=True, warn=True, detail=f"could not check: {exc}")


def _doctor_check_models_cache() -> CheckResult:
    """Check that the models.dev catalogue cache exists, parses, and is populated."""
    import json
    import time

    from genai_tk.core.models_db import _default_cache_path

    cache = _default_cache_path()
    if not cache.exists():
        return CheckResult(
            name="models.dev cache",
            ok=False,
            detail=f"missing at {cache}",
            hint="run 'cli info llm-profile --reload' once online, or declare all models explicitly in llm.yaml",
        )
    try:
        raw = json.loads(cache.read_text(encoding="utf-8"))
        count = sum(len(p.get("models", {})) for p in raw.values() if isinstance(p, dict))
    except Exception as exc:
        return CheckResult(
            name="models.dev cache",
            ok=False,
            detail=f"corrupt at {cache}: {exc}",
            hint="delete the file and run 'cli info llm-profile --reload' when online",
        )
    age_hours = (time.time() - cache.stat().st_mtime) / 3600
    return CheckResult(name="models.dev cache", ok=True, detail=f"{count} models at {cache} (age {age_hours:.0f}h)")


def _doctor_check_proxy(offline: bool, timeout: float) -> list[CheckResult]:
    """Check loopback proxy bypass and reachability of LLM API hosts."""
    from genai_tk.utils.net_env import default_bypass_hosts, no_proxy_entries

    results: list[CheckResult] = []
    missing_loopback = [h for h in ("localhost", "127.0.0.1") if h not in no_proxy_entries()]
    results.append(
        CheckResult(
            name="proxy bypass for localhost",
            ok=not missing_loopback,
            detail=(
                "NO_PROXY covers loopback"
                if not missing_loopback
                else f"NO_PROXY missing: {', '.join(missing_loopback)} — Prefect health checks break behind proxies"
            ),
            hint="" if not missing_loopback else "run 'cli info doctor --fix' or add the hosts to NO_PROXY",
        )
    )
    if offline:
        results.append(CheckResult(name="API host reachability", ok=True, detail="skipped (--offline)"))
        return results

    from genai_tk.utils.net_env import recommended_bypass_hosts

    classification = recommended_bypass_hosts(default_bypass_hosts(), timeout=timeout)
    if classification["bypass_needed"]:
        blocked = ", ".join(classification["bypass_needed"])
        results.append(
            CheckResult(
                name="API host reachability",
                ok=False,
                detail=f"blocked by proxy but reachable directly: {blocked}",
                hint=(
                    "run 'cli info doctor --fix' to persist the bypass into the project .env "
                    "(or add these hosts to NO_PROXY)"
                ),
            )
        )
        return results
    detail = f"reachable: {', '.join(classification['proxy_ok']) or '—'}"
    unreachable = classification["unreachable"]
    if unreachable:
        detail += f" | unreachable (offline/firewalled): {', '.join(unreachable)}"
    results.append(CheckResult(name="API host reachability", ok=True, warn=bool(unreachable), detail=detail))
    return results


def _api_key_results(tagged_models: dict[str, str], env: dict[str, str]) -> list[CheckResult]:
    """Build one API-key check per provider referenced by *tagged_models* (``"llm:default" -> "id@provider"``).

    A missing key fails the check when a ``default`` model needs it, and only warns otherwise.
    """
    from genai_tk.core.providers import get_provider_api_env_var

    tags_by_provider: dict[str, list[str]] = {}
    for tag, model_id in tagged_models.items():
        if "@" in model_id:
            tags_by_provider.setdefault(model_id.rsplit("@", 1)[1], []).append(tag)

    results: list[CheckResult] = []
    for provider, tags in sorted(tags_by_provider.items()):
        try:
            env_var = get_provider_api_env_var(provider)
        except ValueError:
            continue
        if not env_var:
            continue
        used_by = ", ".join(sorted(tags))
        if env.get(env_var, "").strip():
            results.append(CheckResult(name=f"API key {env_var}", ok=True, detail=f"set — used by {used_by}"))
            continue
        critical = any(tag.endswith(":default") for tag in tags)
        results.append(
            CheckResult(
                name=f"API key {env_var}",
                ok=not critical,
                warn=not critical,
                detail=f"missing — needed by {used_by} ({provider})",
                hint=f"Add {env_var}=... to your .env (or ~/.env), or point those model tags at another provider.",
            )
        )
    return results


def _doctor_check_api_keys() -> list[CheckResult]:
    """Check that API keys exist for every provider used by the configured LLM / embeddings model tags."""
    tagged: dict[str, str] = {}
    for kind in ("llm", "embeddings"):
        if global_config().get(f"{kind}.models", default=None) is None:
            continue
        models = global_config().get_dict(f"{kind}.models")
        tagged |= {f"{kind}:{tag}": str(model_id) for tag, model_id in models.items() if model_id}
    return _api_key_results(tagged, dict(os.environ))


def _doctor_run_checks(*, offline: bool, timeout: float) -> list[CheckResult]:
    """Run all doctor checks and collect their results."""
    results: list[CheckResult] = []
    results += _doctor_check_features()
    results += _doctor_check_api_keys()
    results += _doctor_check_profiles()
    results.append(_doctor_check_prefect())
    results.append(_doctor_check_models_cache())
    results += _doctor_check_proxy(offline, timeout)
    return results


def _merge_env_file(env_path: Path, hosts: list[str]) -> str:
    """Merge *hosts* into the NO_PROXY/no_proxy entries of a .env file, replacing old entries.

    Returns a human-readable change summary.
    """
    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    kept: list[str] = []
    existing: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(("NO_PROXY=", "no_proxy=", "export NO_PROXY=", "export no_proxy=")):
            value = stripped.split("=", 1)[1].strip().strip('"').strip("'")
            for entry in value.split(","):
                entry = entry.strip()
                if entry and entry not in existing:
                    existing.append(entry)
            continue
        kept.append(line)
    merged = existing + [h for h in hosts if h not in existing]
    added = [h for h in hosts if h not in existing]
    while kept and not kept[-1].strip():
        kept.pop()
    block = [
        "",
        "# Proxy bypass written by 'cli info doctor --fix' — hosts that must not use the HTTP proxy.",
        f"no_proxy={','.join(merged)}",
        f"NO_PROXY={','.join(merged)}",
    ]
    env_path.write_text("\n".join(kept + block) + "\n", encoding="utf-8")
    return f"{env_path}: NO_PROXY/no_proxy now covers {len(merged)} host(s) (added: {', '.join(added) or '—'})"


def _comment_bashrc_proxy_exports(bashrc: Path) -> str | None:
    """Comment out `export no_proxy=`/`export NO_PROXY=` lines in a shell rc file.

    Returns a human-readable change summary, or None when there was nothing to do.
    """
    if not bashrc.exists():
        return None
    lines = bashrc.read_text(encoding="utf-8").splitlines()
    out: list[str] = []
    changed = 0
    for line in lines:
        if line.strip().startswith(("export no_proxy=", "export NO_PROXY=")):
            out.append(f"# disabled by 'cli info doctor --fix' (managed via ~/.env): {line}")
            changed += 1
        else:
            out.append(line)
    if not changed:
        return None
    bashrc.write_text("\n".join(out) + "\n", encoding="utf-8")
    return f"{bashrc}: commented out {changed} hand-maintained no_proxy export line(s)"


def _doctor_apply_fix(*, timeout: float) -> list[str]:
    """Compute and persist the proxy bypass: ~/.env + .bashrc cleanup + in-process env.

    The bypass is persisted to ``~/.env`` (machine-level) — never to a project
    ``.env``, which would shadow ``~/.env``. Per-project extra hosts belong in
    the ``net.proxy_bypass_hosts`` YAML key; they are merged into ``NO_PROXY``
    automatically when the config loads.
    """
    from genai_tk.utils.net_env import ensure_no_proxy_hosts, no_proxy_entries, recommended_bypass_hosts

    classification = recommended_bypass_hosts(timeout=timeout)
    # Existing bypass entries (e.g. package hosts from shell startup files) are kept;
    # loopback always bypasses; bypass_needed hosts are those the proxy blocks.
    hosts = no_proxy_entries() + [h for h in ("localhost", "127.0.0.1", "::1") if h not in no_proxy_entries()]
    hosts += [h for h in classification["bypass_needed"] if h not in hosts]

    changes: list[str] = []
    env_path = Path.home() / ".env"
    changes.append(_merge_env_file(env_path, hosts))
    bashrc_change = _comment_bashrc_proxy_exports(Path.home() / ".bashrc")
    if bashrc_change:
        changes.append(bashrc_change)
    ensure_no_proxy_hosts(hosts)
    changes.append(
        "Restart your shell (or: unset NO_PROXY no_proxy) so the new ~/.env values take effect — "
        "shell exports are not overridden by .env."
    )
    changes.append(
        "Per-project extra hosts: add them to 'net.proxy_bypass_hosts' in the project YAML "
        "config — they are merged into NO_PROXY automatically when the config loads."
    )
    return changes


class InfoCommands(CliTopCommand):
    """Information and listing commands."""

    description: str = "Information and listing commands."

    def get_description(self) -> tuple[str, str]:
        return "info", self.description

    def register_sub_commands(self, cli_app: typer.Typer) -> None:
        @cli_app.command("config")
        def config() -> None:
            """
            Display current configuration, available LLM tags, and API keys.
            """

            from langsmith import utils as ls_utils
            from rich.console import Console
            from rich.panel import Panel
            from rich.table import Table

            from genai_tk.core.factories.embeddings_factory import EmbeddingsFactory
            from genai_tk.core.factories.llm_factory import PROVIDER_INFO, LlmFactory

            console = Console()

            console.print(
                Panel(f"[bold blue]Active context:[/bold blue] {global_config().active_context}", expand=False)
            )

            # Default models info — resolve from config without instantiating (avoids validation errors)
            llm_models_config = global_config().get("llm.models", {})
            default_llm_id = llm_models_config.get("default", "—") if llm_models_config else "—"
            try:
                default_embeddings = EmbeddingsFactory(embeddings=None)
                default_embeddings_id = str(default_embeddings.embeddings_id)
            except Exception:
                default_embeddings_id = str(global_config().get("embeddings.models.default", "—"))

            models_table = Table(title="Default Components", show_header=True, header_style="bold magenta")
            models_table.add_column("Type", style="cyan")
            models_table.add_column("Model ID", style="green")

            models_table.add_row("LLM", str(default_llm_id))
            models_table.add_row("Embeddings", default_embeddings_id)

            console.print(models_table)

            # LLM Tags info with enhanced details
            tags_table = Table(
                title="🏷️  LLM Tags (Use these with --llm option)", show_header=True, header_style="bold magenta"
            )
            tags_table.add_column("Tag", style="cyan", width=15)
            tags_table.add_column("LLM ID", style="green", width=25)
            tags_table.add_column("Provider", style="blue", width=12)
            tags_table.add_column("Status", style="yellow", width=12)
            tags_table.add_column("Usage Example", style="dim white", width=30)

            # Get all LLM tags from config under llm.models.*
            llm_models_config = global_config().get("llm.models", {})
            tag_count = 0
            # Handle both regular dict and OmegaConf DictConfig
            if llm_models_config and hasattr(llm_models_config, "items"):
                for tag, llm_id in llm_models_config.items():
                    if tag != "default":  # Skip the default entry as it's shown above
                        # Check if the LLM ID is available (has API keys and module)
                        is_available = llm_id in LlmFactory.known_items()
                        status = "[green]✓ available[/green]" if is_available else "[red]✗ unavailable[/red]"

                        # Extract provider from LLM ID (part after @ separator)
                        provider = "unknown"
                        if isinstance(llm_id, str) and "@" in llm_id:
                            provider = llm_id.split("@")[1]

                        # Create usage example
                        example = f"--llm {tag}"

                        tags_table.add_row(tag, str(llm_id), provider, status, example)
                        tag_count += 1

            if tag_count == 0:
                tags_table.add_row(
                    "[dim]No tags configured[/dim]",
                    "[dim]N/A[/dim]",
                    "[dim]N/A[/dim]",
                    "[dim]N/A[/dim]",
                    "[dim]Configure in config file[/dim]",
                )

            console.print(tags_table)

            # Add helpful usage information
            if tag_count > 0:
                console.print(
                    Panel(
                        "[bold cyan]💡 Usage Tips:[/bold cyan]\n"
                        "• Use tags with [bold]--llm[/bold] option: [green]uv run cli llm 'Hello' --llm fast_model[/green]\n"
                        "• Tags are easier to remember than full LLM IDs\n"
                        "• Configure more tags in your configuration file under [bold]llm.models[/bold]",
                        title="How to use LLM Tags",
                        border_style="cyan",
                        expand=False,
                    )
                )

            # API keys info
            keys_table = Table(title="Available API Keys", show_header=True, header_style="bold magenta")
            keys_table.add_column("Provider", style="cyan")
            keys_table.add_column("Environment Variable", style="green")
            keys_table.add_column("Status", style="yellow")

            for provider, provider_info in PROVIDER_INFO.items():
                key_name = provider_info.api_key_env_var
                if key_name:
                    key_value = os.environ.get(key_name)
                    status = f"[green]✓ {_mask_api_key(key_value)}[/green]" if key_value else "[red]✗ not set[/red]"
                    keys_table.add_row(provider, key_name, status)

            console.print(keys_table)

            # KV Store info
            from genai_tk.extra.kv_store_factory import KvStoreConfig, get_async_kv_store, get_available_stores

            try:
                available_stores = get_available_stores()
                stores_config: dict[str, KvStoreConfig] = global_config().section_dict(
                    "kv_store", KvStoreConfig, inject_name=False
                )

                kv_stores_table = Table(title="🗄️  Available KV Stores", show_header=True, header_style="bold magenta")
                kv_stores_table.add_column("Store ID", style="cyan", width=15)
                kv_stores_table.add_column("Type", style="green", width=25)
                kv_stores_table.add_column("Args", style="blue", width=30)
                kv_stores_table.add_column("Status", style="yellow", width=15)

                for store_id in available_stores:
                    cfg = stores_config.get(store_id)
                    store_type = cfg.type.split(".")[-1] if cfg else "Unknown"
                    args_display = ", ".join(f"{k}={v}" for k, v in (cfg.args.items() if cfg else []))
                    if len(args_display) > 28:
                        args_display = args_display[:25] + "..."
                    try:
                        get_async_kv_store(store_id)
                        status = "[green]✓ available[/green]"
                    except Exception as e:
                        err = str(e)[:17]
                        status = f"[red]✗ {err}[/red]"
                    kv_stores_table.add_row(store_id, store_type, args_display, status)

                if not available_stores:
                    kv_stores_table.add_row(
                        "[dim]No stores configured[/dim]",
                        "[dim]N/A[/dim]",
                        "[dim]Configure in config file[/dim]",
                        "[dim]N/A[/dim]",
                    )

                console.print(kv_stores_table)

            except Exception as e:
                console.print(f"[yellow]Warning: Could not load KV store information: {e}[/yellow]")

            console.print(f"LangSmith Tracing: {ls_utils.tracing_is_enabled()}")

            # Monitoring state from .genai_tk
            try:
                from genai_tk.cli.commands_monitoring import _state_file, read_monitoring_state

                ms = read_monitoring_state()
                sf = _state_file()
                mon_table = Table(title="Monitoring State (.genai_tk)", show_header=True, header_style="bold magenta")
                mon_table.add_column("Key", style="cyan", width=16)
                mon_table.add_column("Value", style="green")
                if ms:
                    for k, v in ms.items():
                        mon_table.add_row(str(k), str(v))
                    mon_table.add_row("[dim]file[/dim]", str(sf))
                else:
                    mon_table.add_row("[dim]status[/dim]", "[yellow]not set[/yellow]  (run: cli monitoring start)")
                console.print(mon_table)
            except Exception as e:
                console.print(f"[yellow]Warning: Could not load monitoring state: {e}[/yellow]")

        @cli_app.command("doctor")
        def doctor(
            fix: Annotated[
                bool,
                typer.Option(
                    "--fix",
                    help=(
                        "Write the computed proxy bypass (NO_PROXY) into ~/.env and "
                        "comment out hand-maintained no_proxy exports in ~/.bashrc."
                    ),
                ),
            ] = False,
            offline: Annotated[
                bool, typer.Option("--offline", help="Skip network probes (CI-safe); only static checks run.")
            ] = False,
            timeout: Annotated[float, typer.Option("--timeout", help="Per-probe network timeout in seconds.")] = 3.0,
        ) -> None:
            """Pre-flight the environment: features, profile models & middleware, Prefect, model cache, proxy.

            Checks exactly the failure modes hit in past projects: optional extras missing,
            models referenced by agent profiles not declared in llm.yaml, stale middleware
            class paths, unreachable Prefect server, absent models.dev cache, and corporate
            proxies blocking localhost or LLM API hosts.

            Examples:
                ```bash
                cli info doctor
                cli info doctor --fix       # persist the computed proxy bypass into ~/.env
                cli info doctor --offline   # static checks only (CI-safe)
                ```
            """
            from rich.console import Console
            from rich.table import Table

            console = Console()
            console.print("[cyan]Running environment pre-flight checks…[/cyan]\n")
            results = _doctor_run_checks(offline=offline, timeout=timeout)

            change_lines: list[str] = []
            if fix:
                change_lines = _doctor_apply_fix(timeout=timeout)
                # Re-check proxy after the fix — the in-process NO_PROXY now covers the bypassed hosts.
                results = [r for r in results if r.name not in ("proxy bypass for localhost", "API host reachability")]
                results += _doctor_check_proxy(offline=False, timeout=timeout)

            table = Table(title="cli info doctor — pre-flight checks", show_header=True, header_style="bold magenta")
            table.add_column("Check", style="cyan")
            table.add_column("Status", no_wrap=True)
            table.add_column("Detail", style="white")
            failed = False
            for result in results:
                if not result.ok:
                    status = "[red]✗ FAIL[/red]"
                    failed = True
                elif result.warn:
                    status = "[yellow]⚠ warn[/yellow]"
                else:
                    status = "[green]✓ pass[/green]"
                table.add_row(result.name, status, result.detail)
            console.print(table)

            hints = list(dict.fromkeys(r.hint for r in results if r.hint))
            if hints:
                console.print("\n[bold]Hints:[/bold]")
                for hint in hints:
                    console.print(f"  💡 {hint}")
            for line in change_lines:
                console.print(f"[green]✓ {line}[/green]")

            if failed:
                console.print("\n[red]Doctor found problems.[/red]")
                raise typer.Exit(1)
            console.print("\n[green]All checks passed.[/green]")

        @cli_app.command("models")
        def models() -> None:
            """
            List the known LLMs, embeddings models, and vector stores.
            """
            import os
            from collections import Counter

            from rich.columns import Columns
            from rich.console import Console
            from rich.panel import Panel
            from rich.table import Table
            from rich.text import Text

            from genai_tk.core.factories.embeddings_factory import EmbeddingsFactory
            from genai_tk.core.factories.llm_factory import LlmFactory
            from genai_tk.core.providers import PROVIDER_INFO

            console = Console()

            # --- LLM providers table ---
            llm_items_dict = LlmFactory.known_items_dict()
            provider_counts: Counter[str] = Counter(info.provider for info in llm_items_dict.values())

            prov_table = Table(show_header=True, header_style="bold blue", box=None, padding=(0, 2))
            prov_table.add_column("Provider", style="cyan", no_wrap=True)
            prov_table.add_column("Type", style="white", no_wrap=True)
            prov_table.add_column("API Key", no_wrap=True)
            prov_table.add_column("Models", style="dim white", justify="right", no_wrap=True)

            for provider_id in sorted(provider_counts):
                pinfo = PROVIDER_INFO.get(provider_id)
                type_str = (
                    Text("gateway", style="dim cyan") if pinfo and pinfo.gateway else Text("direct", style="dim green")
                )
                if pinfo and pinfo.api_key_env_var:
                    key_name = pinfo.api_key_env_var
                    key_set = bool(os.environ.get(key_name))
                    key_str = Text(f"✓ {key_name}", style="green") if key_set else Text(f"✗ {key_name}", style="red")
                else:
                    key_str = Text("not required", style="dim")
                prov_table.add_row(provider_id, type_str, key_str, str(provider_counts[provider_id]))

            llm_panel = Panel(prov_table, title="[bold blue]LLM Providers[/bold blue]", border_style="blue")

            # --- Embeddings as compact bullet list ---
            embeddings_items = EmbeddingsFactory.known_items()
            embeddings_content = Columns([f"• {item}" for item in embeddings_items], equal=True, expand=True)
            embeddings_panel = Panel(
                embeddings_content, title="[bold green]Embeddings[/bold green]", border_style="green"
            )

            console.print(llm_panel)
            console.print()
            console.print(embeddings_panel)

        @cli_app.command("llm-profile")
        def llm_profile(
            model_id: Annotated[
                str | None,
                typer.Argument(
                    help=(
                        "Model ID from registry (e.g. gpt_41mini@openai, gpt_oss120@openrouter) "
                        "or a raw provider model name (e.g. gpt-4o-mini). "
                        "Optional when --reload is used alone."
                    )
                ),
            ] = None,
            reload: bool = typer.Option(
                False, "--reload", help="Re-download models.dev database before looking up the profile"
            ),
        ) -> None:
            """Display the LangChain ModelProfile for a model.

            Looks up profile data (context window, max output tokens, capability flags) from
            the models.dev database via the LangChain ModelProfile registry, then overlays
            any overrides defined in the local llm.yaml configuration.

            When called with only ``--reload`` (no MODEL_ID), refreshes the local database and exits.

            Examples:
                ```bash
                uv run cli info llm-profile --reload
                uv run cli info llm-profile gpt_41mini@openai
                uv run cli info llm-profile gpt_oss120@openrouter --reload
                uv run cli info llm-profile gpt-4o-mini
                ```
            """
            import os
            from difflib import SequenceMatcher

            from rich.console import Console, Group
            from rich.panel import Panel
            from rich.rule import Rule
            from rich.table import Table
            from rich.text import Text

            from genai_tk.core.factories.llm_factory import LlmFactory, lookup_model_entry, resolve_model
            from genai_tk.core.models_db import get_models_db
            from genai_tk.core.providers import PROVIDER_INFO

            console = Console()

            if reload:
                console.print("[cyan]Reloading models.dev catalogue…[/cyan]")
                get_models_db.invalidate()  # type: ignore[attr-defined]  # ty: ignore[missing-attribute]  # paired: mypy ignores this line too
                models_db = get_models_db()
                models_db.fetch()
                get_models_db.invalidate()  # type: ignore[attr-defined]  # reload from freshly saved file  # ty: ignore[missing-attribute]  # paired: mypy ignores this line too
                get_models_db()
                console.print("[green]✓ models.dev database updated.[/green]")

            if model_id is None:
                return

            # --- Resolve LlmInfo: exact match first, then fuzzy ---
            llm_info = None
            fuzzy_alternatives: list[tuple[str, float]] = []
            resolved_canonical: str | None = None

            if "@" in model_id:
                from genai_tk.core.factories.llm_factory import _split_inline_reasoning_effort, _split_inline_routing

                clean_model_id, _ = _split_inline_reasoning_effort(model_id)
                clean_model_id, _ = _split_inline_routing(clean_model_id)

                # Step 1: exact match in known items (exceptions + registry)
                llm_info = LlmFactory.known_items_dict().get(clean_model_id)

                # Step 2: fuzzy resolution for compact aliases like haiku45@anthropic
                if llm_info is None:
                    compact, _, provider_id = clean_model_id.rpartition("@")
                    try:
                        from genai_tk.core.factories.llm_factory import LlmInfo

                        canon, _fp, fuzzy_alternatives = resolve_model(compact, provider_id)
                        resolved_canonical = canon
                        best_score = fuzzy_alternatives[0][1] if fuzzy_alternatives else 0.0
                        if best_score < 0.6:
                            top3 = [name for name, _ in fuzzy_alternatives[:3]]
                            console.print(
                                f"[yellow]⚠ Low-confidence resolution: '{model_id}' → '{canon}@{provider_id}' "
                                f"(score {best_score:.2f}). Did you mean one of: {top3}?[/yellow]"
                            )
                        llm_info = LlmFactory.known_items_dict().get(f"{canon}@{provider_id}")
                        if llm_info is None:
                            llm_info = LlmInfo(id=clean_model_id, provider=provider_id, model=canon)
                    except ValueError as e:
                        console.print(f"[yellow]Could not fuzzy-resolve '{model_id}': {e}[/yellow]")
            else:
                # No provider specified: search across all providers
                # Check exact known items first
                known_dict = LlmFactory.known_items_dict()
                for key, item in known_dict.items():
                    if "@" in key:
                        model_part = key.split("@")[0]
                        if model_part.lower() == model_id.lower():
                            llm_info = item
                            break

                # If not found in known items, search across models.dev database
                if llm_info is None:
                    db = get_models_db()
                    cross_provider_matches: list[tuple[str, str, float]] = []  # (provider, model_name, score)

                    for provider_id, models_dict in db._providers.items():
                        prov_info = PROVIDER_INFO.get(provider_id)

                        # Only include providers with available API keys
                        has_key = False
                        if prov_info and prov_info.api_key_env_var:
                            has_key = bool(os.environ.get(prov_info.api_key_env_var))

                        if not has_key:
                            continue  # Skip providers without API keys

                        # Get models for this provider
                        for model_name, _ in models_dict.items():
                            # For gateway providers, extract the model name part (after /)
                            lookup_name = model_name
                            if prov_info and prov_info.gateway and "/" in model_name:
                                lookup_name = model_name.split("/", 1)[1]

                            score = SequenceMatcher(None, model_id.lower(), lookup_name.lower()).ratio()
                            if score > 0.5:  # slightly higher threshold for gateway provider matching
                                cross_provider_matches.append((provider_id, model_name, score))

                    # Sort by score descending
                    cross_provider_matches.sort(key=lambda x: -x[2])

                    if cross_provider_matches:
                        # Display cross-provider fuzzy matches
                        console.print()
                        console.print(Rule(f"[bold cyan]{model_id}[/bold cyan]", style="cyan"))
                        console.print()

                        match_table = Table(
                            title="[bold yellow]Available matches (providers with API keys)[/bold yellow]",
                            show_header=True,
                            header_style="bold yellow",
                            box=None,
                            padding=(0, 1),
                        )
                        match_table.add_column("Rank", style="dim", width=3)
                        match_table.add_column("Model ID (model@provider)", style="cyan", width=40)
                        match_table.add_column("Score", style="white", width=6)

                        for rank, (prov, mname, score) in enumerate(cross_provider_matches[:10], start=1):
                            # Format as model_name@provider or extract from vendor-prefixed name
                            prov_info_display = PROVIDER_INFO.get(prov)
                            if prov_info_display and prov_info_display.gateway and "/" in mname:
                                display_model = mname.split("/", 1)[1]
                            else:
                                display_model = mname
                            display_id = f"{display_model}@{prov}"
                            match_table.add_row(str(rank), display_id, f"{score:.2f}")

                        console.print(match_table)
                        console.print()
                        console.print("[dim]Try: [bold]cli info llm-profile <model_id>[/bold][/dim]")
                        return
                    else:
                        # No matches found with API keys
                        lc_model_name = model_id
                        lc_provider = "openai"

            # --- Determine model_name / provider for profile lookup ---
            if llm_info is not None:
                lc_model_name = llm_info.model
                lc_provider = llm_info.provider
            elif "@" in model_id:
                model_part, _, provider_part = model_id.rpartition("@")
                lc_model_name = model_part
                lc_provider = provider_part
            else:
                lc_model_name = model_id
                lc_provider = "openai"

            profile = lookup_model_entry(lc_model_name, lc_provider)

            # --- Header ---
            console.print()
            console.print(Rule(f"[bold cyan]{model_id}[/bold cyan]", style="cyan"))
            console.print()

            from genai_tk.core.providers import LAB_INFO

            # --- Left table: llm.yaml registry info ---
            reg_table = Table(
                title="[bold blue]llm.yaml[/bold blue]",
                show_header=True,
                header_style="bold blue",
                box=None,
                padding=(0, 1),
            )
            reg_table.add_column("Field", style="dim", no_wrap=True, min_width=12)
            reg_table.add_column("Value", style="white", min_width=26)
            if llm_info is not None:
                lab_key = llm_info.effective_lab
                lab_display = LAB_INFO[lab_key].display_name if lab_key and lab_key in LAB_INFO else (lab_key or "—")
                reg_table.add_row("ID", f"[cyan]{llm_info.id}[/cyan]")
                reg_table.add_row("Provider", llm_info.provider)
                reg_table.add_row("Lab", lab_display)
                reg_table.add_row("Model", llm_info.model)
                caps_yaml = ", ".join(llm_info.capabilities) if llm_info.capabilities else "[dim]—[/dim]"
                reg_table.add_row("Capabilities", caps_yaml)
                reg_table.add_row("Max tokens", str(llm_info.max_tokens) if llm_info.max_tokens else "[dim]—[/dim]")
                reg_table.add_row(
                    "Context", str(llm_info.context_window) if llm_info.context_window else "[dim]—[/dim]"
                )
            else:
                from genai_tk.core.providers import get_lab_for_model

                lab_key = get_lab_for_model(lc_model_name, lc_provider)
                lab_display = LAB_INFO[lab_key].display_name if lab_key and lab_key in LAB_INFO else (lab_key or "—")
                reg_table.add_row("ID", f"[dim]{model_id}[/dim]")
                reg_table.add_row("Provider", lc_provider)
                reg_table.add_row("Lab", lab_display)
                reg_table.add_row("Model", lc_model_name)
                reg_table.add_row("Capabilities", "[dim]—[/dim]")
                reg_table.add_row("Max tokens", "[dim]—[/dim]")
                reg_table.add_row("Context", "[dim]—[/dim]")

            # Append effective values to left column when there's a profile
            left_renderables: list = [reg_table]
            if llm_info is not None and profile is not None:
                eff_table = Table(
                    title="[bold magenta]Effective[/bold magenta]",
                    show_header=True,
                    header_style="bold magenta",
                    box=None,
                    padding=(0, 1),
                )
                eff_table.add_column("Field", style="dim", no_wrap=True, min_width=12)
                eff_table.add_column("Value", style="white", min_width=26)
                eff_table.add_row("Capabilities", ", ".join(llm_info.effective_capabilities) or "[dim]—[/dim]")
                eff_table.add_row(
                    "Context",
                    f"{llm_info.effective_context_window:,}" if llm_info.effective_context_window else "[dim]—[/dim]",
                )
                eff_table.add_row(
                    "Max tokens",
                    f"{llm_info.effective_max_tokens:,}" if llm_info.effective_max_tokens else "[dim]—[/dim]",
                )
                left_renderables.append(eff_table)

            # --- Right table: model catalogue capabilities ---
            prof_table = Table(
                title="[bold green]Model catalogue[/bold green]",
                show_header=True,
                header_style="bold green",
                box=None,
                padding=(0, 1),
            )
            prof_table.add_column("Capability / Limit", style="dim", no_wrap=True, min_width=20)
            prof_table.add_column("Value", style="white", min_width=10, no_wrap=True)

            if profile:
                prof_table.add_row(
                    "Context window",
                    f"[yellow]{profile.context:,}[/yellow]" if profile.context else "[dim]—[/dim]",
                )
                prof_table.add_row(
                    "Max output tokens",
                    f"[yellow]{profile.output:,}[/yellow]" if profile.output else "[dim]—[/dim]",
                )
                bool_fields = [
                    ("has_vision", "Vision / image"),
                    ("has_thinking", "Reasoning"),
                    ("has_structured_outputs", "Structured output"),
                    ("has_pdf", "PDF"),
                    ("has_audio", "Audio"),
                    ("has_video", "Video"),
                    ("tool_call", "Tool calling"),
                    ("open_weights", "Open weights"),
                ]
                for attr, label in bool_fields:
                    val = getattr(profile, attr)
                    prof_table.add_row(label, "[green]✓[/green]" if val else "[dim]✗[/dim]")
                if profile.cost_input is not None:
                    prof_table.add_row("Cost in ($/M tok)", f"{profile.cost_input}")
                if profile.cost_output is not None:
                    prof_table.add_row("Cost out ($/M tok)", f"{profile.cost_output}")
                if profile.regions:
                    region_display = ", ".join(
                        region.name if region.code == region.name else f"{region.name} ({region.code})"
                        for region in profile.regions
                    )
                    prof_table.add_row("Regions", region_display)
            else:
                prof_table.add_row("[dim italic]no catalogue entry[/dim italic]", "")

            # --- Middle table: provider info ---
            prov_table = Table(
                title="[bold yellow]Provider[/bold yellow]",
                show_header=True,
                header_style="bold yellow",
                box=None,
                padding=(0, 1),
            )
            prov_table.add_column("Field", style="dim", no_wrap=True, min_width=10)
            prov_table.add_column("Value", style="white", min_width=22, no_wrap=True)

            prov_info = PROVIDER_INFO.get(lc_provider)
            if prov_info:
                # Gateway flag
                prov_table.add_row(
                    "Type",
                    "[cyan]gateway[/cyan]" if prov_info.gateway else "[white]direct[/white]",
                )
                # API key availability
                key_var = prov_info.api_key_env_var
                key_val = os.environ.get(key_var) if key_var else None
                if key_var == "":
                    key_status = "[dim]not required[/dim]"
                elif key_val:
                    key_status = f"[green]✓ {_mask_api_key(key_val)}[/green] [dim]{key_var}[/dim]"
                else:
                    key_status = f"[red]✗[/red] [dim]{key_var}[/dim]"
                prov_table.add_row("API key", key_status)
                # Module
                prov_table.add_row("Module", f"[dim]{prov_info.module}[/dim]")
                prov_table.add_row("Class", prov_info.langchain_class)
                # API base (only if overridden)
                if prov_info.api_base:
                    prov_table.add_row("API base", f"[dim]{prov_info.api_base}[/dim]")
                # LiteLLM prefix
                if prov_info.litellm_prefix:
                    prov_table.add_row("LiteLLM prefix", f"[dim]{prov_info.litellm_prefix}[/dim]")
            else:
                prov_table.add_row("[dim italic]unknown provider[/dim italic]", "")

            # --- Side-by-side: Group(reg + eff) | prov | prof ---
            side_grid = Table.grid(padding=(0, 4))
            side_grid.add_column()
            side_grid.add_column()
            side_grid.add_column()
            side_grid.add_row(Group(*left_renderables), prov_table, prof_table)
            console.print(side_grid)

            # --- Fuzzy Resolution (compact, full width below) ---
            if fuzzy_alternatives:
                console.print()
                fuzz_table = Table(
                    title=f"[bold yellow]Fuzzy Resolution[/bold yellow]  [dim]{model_id}[/dim]",
                    show_header=True,
                    header_style="bold yellow",
                    box=None,
                    padding=(0, 1),
                )
                fuzz_table.add_column("#", style="dim", width=2)
                fuzz_table.add_column("Canonical name", style="cyan")
                fuzz_table.add_column("Score", style="white", width=5)
                fuzz_table.add_column("", style="green", width=1)
                for rank, (cname, score) in enumerate(fuzzy_alternatives[:20], start=1):
                    selected = "[bold green]✓[/bold green]" if cname == resolved_canonical else ""
                    fuzz_table.add_row(str(rank), cname, f"{score:.2f}", selected)
                console.print(fuzz_table)

            # --- No profile fallback ---
            if not profile:
                console.print()
                no_profile_text = Text()
                no_profile_text.append("No catalogue entry for ", style="yellow")
                no_profile_text.append(f"{lc_model_name!r}", style="bold")
                no_profile_text.append(f" (provider: {lc_provider}). ", style="dim")
                no_profile_text.append("Run ", style="dim")
                no_profile_text.append("cli info llm-profile --reload", style="bold")
                no_profile_text.append(" to refresh, or add caps to llm.yaml.", style="dim")
                console.print(Panel(no_profile_text, border_style="yellow", expand=False))
                if llm_info is not None and llm_info.effective_capabilities:
                    console.print(
                        f"[cyan]Effective capabilities (yaml override):[/cyan] "
                        f"{', '.join(llm_info.effective_capabilities)}"
                    )

        @cli_app.command("mcp-tools")
        def mcp_tools(
            filter: Annotated[list[str] | None, Option("--filter", "-f", help="Filter tools by server names")] = None,
        ) -> None:
            """Display information about available MCP tools.

            Shows the list of tools from MCP servers along with their descriptions.
            Can be filtered by server names.
            """
            import asyncio

            from rich.console import Console
            from rich.table import Table

            from genai_tk.core.mcp_client import get_mcp_tools_with_schema

            def _format_args(input_schema: dict) -> str:
                """Render inputSchema properties as a compact string."""
                props = input_schema.get("properties", {})
                required = set(input_schema.get("required", []))
                if not props:
                    return ""
                parts = []
                for name, spec in props.items():
                    typ = spec.get("type", "any")
                    suffix = "" if name in required else "?"
                    parts.append(f"{name}:{typ}{suffix}")
                return "  ".join(parts)

            async def display_tools():
                tools_by_server = await get_mcp_tools_with_schema(filter)
                if not tools_by_server:
                    print("No MCP tools found.")
                    return

                console = Console()
                for server_name, tools in tools_by_server.items():
                    table = Table(
                        title=f"Server: {server_name}",
                        show_header=True,
                        header_style="bold magenta",
                        row_styles=["", "dim"],
                        expand=True,
                    )
                    table.add_column("Tool", style="cyan", no_wrap=True, ratio=1)
                    table.add_column("Description", style="green", ratio=3)
                    table.add_column("Arguments", style="yellow", ratio=1)

                    for tool in tools:
                        input_schema = getattr(tool, "input_schema", getattr(tool, "inputSchema", {}))
                        args_str = _format_args(input_schema)
                        table.add_row(tool.name, tool.description or "", args_str)

                    console.print(table)
                    print()  # Add space between tables

            try:
                asyncio.run(display_tools())
            except ValueError as exc:
                Console().print(f"[bold red]Error:[/bold red] {exc}")
                raise typer.Exit(code=2) from exc

        @cli_app.command("commands")
        def commands() -> None:
            """Display all registered CLI commands and subcommands.

            Shows a hierarchical view of all available commands in the CLI,
            including their help text. Similar to --help but provides a complete overview.

            Example:
                uv run cli info commands
            """
            from genai_tk.utils.typer_display import display_command_tree

            display_command_tree(
                cli_app,
                title="[bold cyan]📋 CLI Command Structure[/bold cyan]",
            )

        @cli_app.command("ls")
        def ls(
            target_dir: Annotated[
                str,
                typer.Argument(
                    help=("Directory to list. Supports config variables like ${paths.data_root}"),
                ),
            ],
            pathspec: Annotated[
                list[str] | None,
                typer.Option(
                    "--pathspec",
                    "-p",
                    help="Gitwildmatch pattern (repeatable; prefix ! to exclude). Default: all entries.",
                ),
            ] = None,
            show_hidden: bool = typer.Option(False, "--all", "-a", help="Include hidden files (starting with .)"),
            long_format: bool = typer.Option(False, "--long", "-l", help="Use long listing format with details"),
        ) -> None:
            """List directory contents with pathspec matching and path resolution.

            Supports config variable substitution (e.g., ${paths.data_root}) and
            gitwildmatch patterns (same semantics as .gitignore).

            Examples:
                ```bash
                # List all files in a directory
                cli info ls ./src

                # Use config variables
                cli info ls '${paths.data_root}'

                # List only Python files recursively
                cli info ls ./src --pathspec '**/*.py'

                # Exclude test and cache files
                cli info ls ./src --pathspec '**/*.py' --pathspec '!**/test_*'

                # Long format with all files
                cli info ls ./src --long --all
                ```
            """
            from pathlib import Path

            from loguru import logger
            from rich.console import Console
            from rich.table import Table

            from genai_tk.config_mgmt.file_patterns import resolve_config_path, resolve_files

            console = Console()

            try:
                files = resolve_files(
                    target_dir,
                    pathspecs=pathspec or ["**/*"],
                )
            except Exception as e:
                logger.error("Failed to resolve entries: {}", e)
                raise typer.Exit(1) from e

            # Filter out hidden files if needed
            if not show_hidden:
                files = [f for f in files if not f.name.startswith(".")]

            # Convert to Path objects and sort
            all_entries = sorted([Path(f) for f in files])

            if not all_entries:
                logger.warning("No files or directories found matching patterns in {}", target_dir)
                return

            # Get resolved directory for display

            resolved_dir = resolve_config_path(target_dir)
            target_path = Path(resolved_dir)

            # Display results
            if long_format:
                # Long format with details
                table = Table(
                    title=f"📂 Directory listing: {resolved_dir}",
                    show_header=True,
                    header_style="bold magenta",
                )
                table.add_column("Type", style="cyan", width=8, no_wrap=True)
                table.add_column("Name", style="green")
                table.add_column("Size", style="yellow", justify="right")
                table.add_column("Modified", style="blue")

                for entry in all_entries:
                    import datetime

                    # Determine entry type
                    if entry.is_dir():
                        entry_type = "📁 DIR"
                        size = "-"
                    elif entry.is_file():
                        entry_type = "📄 FILE"
                        try:
                            size = f"{entry.stat().st_size:,}"
                        except OSError:
                            size = "?"
                    else:
                        entry_type = "❓ OTHER"
                        size = "?"

                    # Get modification time
                    try:
                        mtime = datetime.datetime.fromtimestamp(entry.stat().st_mtime)
                        mod_time = mtime.strftime("%Y-%m-%d %H:%M")
                    except OSError:
                        mod_time = "?"

                    table.add_row(
                        entry_type,
                        entry.name,
                        size,
                        mod_time,
                    )

                console.print(table)
                console.print(f"\n[bold]Total:[/bold] {len(all_entries)} entries")

            else:
                # Simple format - just names
                console.print(f"[bold cyan]📂 Directory:[/bold cyan] {resolved_dir}\n")

                for entry in all_entries:
                    # Show relative path when entries are in subdirectories
                    try:
                        rel = entry.relative_to(target_path)
                        display_name = str(rel) if rel.parts else entry.name
                    except ValueError:
                        display_name = entry.name

                    # Add indicator for directories
                    if entry.is_dir():
                        console.print(f"[cyan]{display_name}/[/cyan]")
                    else:
                        console.print(display_name)

                console.print(f"\n[bold]Total:[/bold] {len(all_entries)} entries")

        @cli_app.command("config-keys")
        def config_keys(
            key: Annotated[
                str | None,
                typer.Argument(help="Filter to a specific top-level key (shows its sub-keys and values)."),
            ] = None,
        ) -> None:
            """List top-level config keys and the YAML files that define them.

            Prints a table of every top-level key in the merged configuration with
            the source files that contributed it.  Keys defined in multiple files
            are highlighted in yellow as potential conflicts.

            Pass a KEY argument to drill into a specific key and see its resolved value.

            Examples:
                ```bash
                cli info config-keys
                cli info config-keys llm
                cli info config-keys workflows
                ```
            """
            from omegaconf import DictConfig, OmegaConf
            from rich.console import Console
            from rich.syntax import Syntax
            from rich.table import Table

            from genai_tk.config_mgmt.config_mngr import get_raw_config

            console = Console()
            cfg = global_config()

            if key:
                # Drill into a specific key
                try:
                    import yaml

                    value = cfg.get(key)
                    raw = OmegaConf.to_container(value, resolve=True) if isinstance(value, DictConfig) else value
                    yaml_str = yaml.dump({key: raw}, default_flow_style=False, allow_unicode=True)
                    sources = cfg.config_keys_info().get(key, [])
                    source_str = ", ".join(sources) if sources else "unknown"
                    console.print(f"[dim]Source(s): {source_str}[/dim]\n")
                    console.print(Syntax(yaml_str, "yaml", theme="monokai", line_numbers=False))
                except Exception as e:
                    console.print(f"[red]Key '{key}' not found or cannot be resolved: {e}[/red]")
                return

            # Full table
            info = cfg.config_keys_info()
            raw_cfg = get_raw_config()

            table = Table(
                title="Configuration Keys",
                show_header=True,
                header_style="bold cyan",
                show_lines=False,
            )
            table.add_column("Key", style="bold white", no_wrap=True, min_width=20)
            table.add_column("Sub-keys", style="dim white", min_width=30)
            table.add_column("Source file(s)", style="green", min_width=35)

            from pathlib import Path as _Path

            skip = {"profile", "default_config", "config_dirs", "config_exclude"}

            for top_key in sorted(info.keys()):
                if top_key.startswith(":") or top_key in skip:
                    continue

                sources = info[top_key]
                short_sources: list[str] = []
                for s in sources:
                    try:
                        short_sources.append(str(_Path(s).relative_to(_Path.cwd())))
                    except ValueError:
                        short_sources.append(s)
                sources_str = "\n".join(short_sources)

                # List sub-keys when value is a mapping
                sub_keys_str = ""
                try:
                    val = OmegaConf.select(raw_cfg, top_key)
                    if isinstance(val, DictConfig):
                        sub_keys_str = ", ".join(sorted(str(k) for k in val.keys()))
                        if len(sub_keys_str) > 60:
                            sub_keys_str = sub_keys_str[:57] + "…"
                except Exception:
                    pass

                key_style = "bold yellow" if len(sources) > 1 else "bold white"
                table.add_row(f"[{key_style}]{top_key}[/{key_style}]", sub_keys_str, sources_str)

            console.print(table)
            console.print(
                "\n[dim]Tip: [bold]cli info config-keys <key>[/bold] to inspect a specific key's resolved value.[/dim]"
            )
