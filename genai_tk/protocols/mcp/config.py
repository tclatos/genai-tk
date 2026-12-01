"""Pydantic configuration models for genai-tk MCP server exposure.

Defines the schema for ``config/examples/tk_servers.yaml`` files that describe
which tools and agents should be exposed as MCP servers.

Example YAML:
    ```yaml
    mcp_expose_servers:
      search:
        description: "Web search tools exposed as MCP"
        tools:
          - factory: genai_tk.agents.tools.langchain.search_tools_factory.create_search_function
            config:
              verbose: false
        agent:
          enabled: true
          name: run_search_agent
          description: "Run a full ReAct web-search agent"
          llm: gpt_41mini@openai
    ```
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel

from genai_tk.config_mgmt.config_mngr import get_raw_config, global_config


class MCPToolConfig(BaseModel):
    """Configuration for a single tool factory entry in an MCP server.

    Mirrors the ``tools:`` list items in ``langchain.yaml``: every key except
    ``factory`` is passed as a keyword argument to the factory function.  A
    nested ``config`` key (as used by ``create_sql_tool_from_config``) is
    therefore just a regular kwarg named ``config``.

    Example:
        ```yaml
        # Flat kwargs (search tool)
        - factory: mod.create_search_function
          verbose: false
        # Nested config kwarg (SQL tool)
        - factory: mod.create_sql_tool_from_config
          config:
            database_uri: sqlite:///data.db
        ```
    """

    factory: str
    model_config = {"extra": "allow"}

    def factory_kwargs(self) -> dict:
        """Return all fields except ``factory`` as a flat kwargs dict."""
        return {k: v for k, v in self.model_dump().items() if k != "factory"}


class MCPAgentConfig(BaseModel):
    """Optional agent wrapper exposed as a single MCP tool.

    When ``enabled`` is true, the server also exposes a ``name`` tool
    that runs a full ReAct or DeepAgent and returns the final answer.
    """

    enabled: bool = True
    name: str = "run_agent"
    description: str = "Run the agent with a user query and return the final answer."
    llm: str | None = None
    profile: str | None = None
    factory: str | None = None
    config: dict[str, Any] = {}


class MCPServerDefinition(BaseModel):
    """Full definition of a single MCP server to be exposed."""

    name: str
    description: str = ""
    tools: list[MCPToolConfig] = []
    agent: MCPAgentConfig | None = None


def load_mcp_server_definitions(config_path: Path | str | None = None) -> list[MCPServerDefinition]:
    """Load MCP server definitions from a YAML configuration file.

    Supports OmegaConf variable interpolation (e.g., ``${paths.project}``).
    The ``mcp_expose_servers`` key must be a **dict** whose keys are server names::

        mcp_expose_servers:
          search:
            description: "Web search tools"
            tools:
              - factory: mod.create_search_function

    Args:
        config_path: Path to the YAML file. Defaults to
            ``config/examples/tk_servers.yaml`` relative to the project root.

    Returns:
        List of MCPServerDefinition instances.

    Example:
        ```python
        servers = load_mcp_server_definitions()
        for s in servers:
            print(s.name, [t.factory for t in s.tools])
        ```
    """
    if config_path is None:
        project_root = global_config().get_dir_path("paths.project")
        candidates = [
            project_root / "config" / "tk_servers.yaml",
            project_root / "config" / "examples" / "tk_servers.yaml",
        ]
        config_path = next((p for p in candidates if p.exists()), candidates[1])

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(
            f"MCP expose config not found at {path}. Create config/tk_servers.yaml (or config/examples/tk_servers.yaml) or pass an explicit path."
        )

    # Use OmegaConf for variable interpolation
    raw_cfg = OmegaConf.load(path)

    # Merge with global config so ${paths.project} etc. resolve, but keep
    # mcp_expose_servers ONLY from the explicitly-loaded file so callers
    # don't accidentally pick up entries from the global config.
    entries_node = OmegaConf.select(raw_cfg, "mcp_expose_servers", default=OmegaConf.create({}))
    try:
        merged_for_resolve = OmegaConf.merge(get_raw_config(), raw_cfg)
        # Replace the merged mcp_expose_servers with just the file's version
        OmegaConf.update(merged_for_resolve, "mcp_expose_servers", entries_node, merge=False)
    except Exception as e:
        logger.warning("Could not merge with global config for interpolation: {}", e)
        merged_for_resolve = raw_cfg

    if isinstance(merged_for_resolve, DictConfig) and "mcp_expose_servers" in merged_for_resolve:
        resolved_section = OmegaConf.to_container(merged_for_resolve["mcp_expose_servers"], resolve=True)
        raw_dict = {"mcp_expose_servers": resolved_section}
    else:
        raw_dict = {}

    entries = raw_dict.get("mcp_expose_servers", {})

    # Support dict format (name is the key) — the canonical format.
    if isinstance(entries, dict):
        items = [(name, body) for name, body in entries.items()]
    else:
        # Legacy list format: [{"name": "search", ...}, ...]
        items = [(entry["name"], entry) for entry in cast("list[dict[str, Any]]", entries)]

    definitions = []
    for name, entry in items:
        tools_raw = entry.get("tools", [])
        agent_raw = entry.get("agent")
        definitions.append(
            MCPServerDefinition(
                name=name,  # ty: ignore[invalid-argument-type]
                description=entry.get("description", ""),
                tools=[MCPToolConfig(**t) for t in tools_raw],
                agent=MCPAgentConfig(**agent_raw) if agent_raw else None,
            )
        )

    logger.info("Loaded {} MCP server definition(s) from {}", len(definitions), path)
    return definitions


def get_mcp_server_definition(name: str, config_path: Path | str | None = None) -> MCPServerDefinition:
    """Return a single MCP server definition by name.

    Args:
        name: Server name as declared in the YAML.
        config_path: Optional path override.

    Returns:
        The matching MCPServerDefinition.
    """
    definitions = load_mcp_server_definitions(config_path)
    match = next((d for d in definitions if d.name == name), None)
    if match is None:
        available = [d.name for d in definitions]
        raise ValueError(f"MCP server '{name}' not found. Available: {available}")
    return match
