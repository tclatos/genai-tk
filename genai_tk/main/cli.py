"""GenAI Lab Command Line Interface.

This module provides the main entry point for the GenAI Lab CLI, offering commands to:
- Run and test LangChain Runnables with various configurations
- Get information about available chains and their schemas
- List available models (LLMs, embeddings, vector stores)
- Execute Fabric patterns for text processing
- Manage LLM configurations and caching

The CLI is built using Typer and supports:
- Interactive command completion
- Help documentation for all commands
- Configuration via environment variables and .env files
- Debug and verbose output modes
- Streaming and non-streaming execution

Command Registration
-------------------
The CLI supports two command registration mechanisms:

1. **Class-based (Recommended)**: Use `CliTopCommand` base class for structured command groups
2. **Function-based (Legacy)**: Use plain functions that accept a `typer.Typer` instance

Example - Class-based Registration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Create a command group class inheriting from `CliTopCommand`:

```python
from typing import Annotated
import typer
from genai_tk.cli.base import CliTopCommand

class MyCommands(CliTopCommand):
    '''My custom command group.'''

    description: str = "My custom command group description"

    def get_description(self) -> tuple[str, str]:
        '''Return command group name and description.'''
        return "mygroup", self.description

    def register_sub_commands(self, cli_app: typer.Typer) -> None:
        '''Register individual commands in this group.'''

        @cli_app.command()
        def hello(name: Annotated[str, typer.Argument(help="Name to greet")]) -> None:
            '''Say hello to someone.'''
            print(f"Hello, {name}!")

        @cli_app.command()
        def goodbye() -> None:
            '''Say goodbye.'''
            print("Goodbye!")
```

Register in `config/app_conf.yaml`:

```yaml
cli:
  commands:
    - mymodule.commands:MyCommands
```

Usage:

```bash
uv run cli mygroup hello World
# Output: Hello, World!

uv run cli mygroup goodbye
# Output: Goodbye!
```

Example - Function-based Registration (Legacy)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Create a registration function:

```python
import typer


def register_commands(cli_app: typer.Typer) -> None:
    '''Register commands using function-based approach.'''

    my_app = typer.Typer(no_args_is_help=True, help="My command group")

    @my_app.command()
    def hello(name: str) -> None:
        '''Say hello.'''
        print(f"Hello, {name}!")

    cli_app.add_typer(my_app, name="mygroup")
```

Register in `config/app_conf.yaml`:

```yaml
cli:
  commands:
    - mymodule.commands:register_commands
```
"""

import sys
from pathlib import Path as _Path

import typer
from dotenv import load_dotenv
from loguru import logger
from pydantic import BaseModel, Field

from genai_tk.cli.base import CliTopCommand

# Import modules where runnables are registered
from genai_tk.config_mgmt.config_exceptions import (
    ConfigError,
    ConfigFileNotFoundError,
    ConfigKeyNotFoundError,
    ConfigParseError,
    ConfigTypeError,
    ConfigValidationError,
)
from genai_tk.config_mgmt.config_mngr import QualifiedCallable, global_config
from genai_tk.config_mgmt.import_utils import ImportResolver
from genai_tk.main.commands_init import InitCommands
from genai_tk.utils.logger_factory import setup_logging

load_dotenv(verbose=True)
# Also load ~/.env so API keys are available when running `uv run cli` directly
# (the justfile uses `set dotenv-path := "~/.env"` but that only applies via `just`)
_home_env = _Path.home() / ".env"
if _home_env.exists():
    load_dotenv(_home_env, verbose=True, override=False)


# ---------------------------------------------------------------------------
# Pydantic config model
# ---------------------------------------------------------------------------


class CliConfig(BaseModel):
    """Typed configuration for the ``cli:`` YAML section."""

    commands: list[QualifiedCallable] = Field(default_factory=list)


PRETTY_EXCEPTION = (
    False  #  Alternative : export _TYPER_STANDARD_TRACEBACK=1  see https://typer.tiangolo.com/tutorial/exceptions/
)

cli_app = typer.Typer(
    add_completion=True,
    no_args_is_help=True,
    pretty_exceptions_enable=PRETTY_EXCEPTION,
)

_KNOWN_CMD_ALIASES: dict[str, list[str]] = {
    "tools": ["commands_extra", "ExtraCommands"],
    "mcpserver": ["mcp", "McpCommands"],
    "echo": ["register_commands"],
}


def _extract_target_command(argv: list[str]) -> str | None:
    """Extract the top-level command or group name from argv, skipping flags."""
    for arg in argv[1:]:
        if not arg.startswith("-"):
            return arg
    return None


def _module_matches_command(module_path: str, cmd_name: str) -> bool:
    """Check if a qualified module name likely corresponds to a CLI command name."""
    cmd_lower = cmd_name.lower()
    mod_lower = module_path.lower()

    if cmd_lower in mod_lower:
        return True

    for alias_mod in _KNOWN_CMD_ALIASES.get(cmd_lower, []):
        if alias_mod.lower() in mod_lower:
            return True

    return False


def load_and_register_commands(cli_app: typer.Typer, target_command: str | None = None) -> None:
    """Load and register CLI commands from config.

    When target_command is specified, only imports and registers the matching
    command module for fast startup. If target_command is None, or if no
    module matches, all configured command modules are registered.

    Supports both class-based (CliTopCommand) and function-based registration.

    Args:
        cli_app: The Typer app instance to register commands to
        target_command: Optional name of the specific command/group being invoked
    """
    try:
        cli_cfg = global_config().section("cli", CliConfig)
        modules = cli_cfg.commands
    except ConfigFileNotFoundError:
        raise  # Let main() handle this — bootstrap commands still run
    except ConfigKeyNotFoundError as e:
        logger.error(f"CLI commands configuration not found: {e.message}\nSuggestion: {e.suggestion}")
        raise typer.Exit(1) from e
    except ConfigTypeError as e:
        logger.error(
            f"Invalid CLI commands configuration type: {e.message}\n"
            f"Expected: {getattr(e.expected_type, '__name__', e.expected_type)}, "
            f"Got: {getattr(e.actual_type, '__name__', e.actual_type)}\n"
            f"Suggestion: {e.suggestion}"
        )
        raise typer.Exit(1) from e
    except ConfigError as e:
        logger.error(f"Configuration error: {e.message}\nSuggestion: {e.suggestion}")
        raise typer.Exit(1) from e

    # If target_command is specified, filter to matching modules
    selected_modules = modules
    if target_command:
        matching = [m for m in modules if _module_matches_command(m, target_command)]
        if matching:
            selected_modules = matching

    # Import and register commands from each selected module
    for module in selected_modules:
        try:
            imported = ImportResolver.import_from_qualified(module)

            # Check if it's a class or function
            if isinstance(imported, type):
                # It's a class - check if it's a CliTopCommand
                if issubclass(imported, CliTopCommand):
                    # Create instance and call register method
                    instance = imported()
                    instance.register(cli_app)
                else:
                    logger.warning(f"Class {imported.__name__} from {module} is not a CliTopCommand")
            else:
                # It's a function - call it directly (old API)
                imported(cli_app)
        except Exception as ex:
            logger.warning(f"Cannot load module {module}: {ex}")
            # Continue loading other modules instead of crashing


def register_commands(cli_app: typer.Typer) -> None:
    """Define additional utility commands for the CLI.

    Args:
        cli_app: The Typer app instance to add commands to

    Adds commands:
    - echo: Simple command to print a message
    - fabric: Execute Fabric patterns on input text
    """

    @cli_app.command()
    def echo(message: str) -> None:
        """Echo the message (for test purpose)"""
        print(message)


def main() -> None:
    """Main entry point for the GenAI Lab CLI.

    Handles logging setup, command registration, and error handling.
    """
    try:
        from pathlib import Path

        from dotenv import load_dotenv

        load_dotenv()
        home_env = Path.home() / ".env"
        if home_env.exists():
            load_dotenv(home_env, override=False)
    except Exception:
        pass

    # We could do better with Typer @cli_app.callback(), but I haven't succeeded
    if "--logging" in sys.argv:
        level = "TRACE"
        sys.argv.remove("--logging")
    else:
        level = None

    # Always register bootstrap commands — no config required.
    InitCommands().register(cli_app)

    # Check if --help is requested or no arguments provided (show custom tree instead of default help)
    if len(sys.argv) == 1 or ("--help" in sys.argv and len(sys.argv) == 2):
        try:
            setup_logging(level)
            load_and_register_commands(cli_app)
        except ConfigFileNotFoundError:
            logger.warning(
                "No config/app_conf.yaml found in this directory.\nRun 'cli init' to copy the default configuration here."
            )
        from genai_tk.utils.typer_display import display_command_tree

        display_command_tree(cli_app)
        return

    target_cmd = _extract_target_command(sys.argv)

    try:
        setup_logging(level)
        load_and_register_commands(cli_app, target_command=target_cmd)
    except ConfigFileNotFoundError:
        # No config in cwd — still let bootstrap commands (init, etc.) run.
        logger.warning(
            "No config/app_conf.yaml found in this directory.\nRun 'cli init' to copy the default configuration here."
        )
    except (ConfigParseError, ConfigValidationError) as e:
        # Fatal configuration errors - display and exit
        logger.error(f"\n{'=' * 60}")
        logger.error(f"❌ Configuration Error: {e.__class__.__name__}")
        logger.error(f"{'=' * 60}")
        logger.error(f"Message: {e.message}")
        if hasattr(e, "suggestion") and e.suggestion:
            logger.error(f"\n💡 Suggestion: {e.suggestion}")
        logger.error(f"{'=' * 60}\n")
        raise typer.Exit(1) from e
    except ConfigError as e:
        # Generic configuration error
        logger.error(f"\n❌ Configuration error: {e.message}")
        if hasattr(e, "suggestion") and e.suggestion:
            logger.error(f"💡 Suggestion: {e.suggestion}")
        raise typer.Exit(1) from e
    except Exception as e:
        # Unexpected error during initialization
        logger.exception(f"Unexpected error during CLI initialization: {e}")
        raise typer.Exit(1) from e

    try:
        cli_app()
    except ConfigError as e:
        # Handle configuration errors during command execution
        logger.error(f"\n❌ {e.__class__.__name__}: {e.message}")
        if hasattr(e, "suggestion") and e.suggestion:
            logger.error(f"💡 Suggestion: {e.suggestion}")
        raise typer.Exit(1) from e


if __name__ == "__main__":
    # cli_app()
    main()
