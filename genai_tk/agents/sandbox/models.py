"""Pydantic models for the unified sandbox configuration.

All sandbox technology settings are defined here as a single source of truth.
Loaded from ``config/basic/sandbox.yaml`` via :func:`~genai_tk.agents.sandbox.config.load_sandbox_config`.

Example:
    ```python
    from genai_tk.agents.sandbox.config import load_sandbox_config

    cfg = load_sandbox_config()
    aio = cfg.docker.aio
    print(f"Docker image: {aio.image}  server: {aio.opensandbox_server_url}")
    ```
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class VolumeMountConfig(BaseModel):
    """A bind-mount mapping a host directory into the sandbox container."""

    host_path: str
    container_path: str
    read_only: bool = False


class DockerAioSettings(BaseModel):
    """AioSandboxBackend settings.

    Maps to the ``sandbox.docker.aio`` block in ``sandbox.yaml``.
    Requires a running ``opensandbox-server`` (``uv add opensandbox``).
    """

    image: str = "ghcr.io/agent-infra/sandbox:latest"
    startup_timeout: float = 60.0
    work_dir: str = "/home/user"
    env_vars: dict[str, str] = Field(default_factory=dict)
    opensandbox_server_url: str = "http://localhost:8080"
    host_port: int | None = Field(
        default=None,
        description="Convenience shorthand: if set, overrides the port in opensandbox_server_url.",
    )
    entrypoint: list[str] = Field(default_factory=lambda: ["/opt/gem/run.sh"])
    volumes: list[VolumeMountConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def _apply_host_port(self) -> DockerAioSettings:
        if self.host_port is not None:
            # Replace the port in opensandbox_server_url with the given host_port
            from urllib.parse import urlparse, urlunparse  # noqa: PLC0415

            parsed = urlparse(self.opensandbox_server_url)
            self.opensandbox_server_url = urlunparse(parsed._replace(netloc=f"{parsed.hostname}:{self.host_port}"))
        return self


class DockerSandboxSettings(BaseModel):
    """Combined Docker sandbox settings for AioSandboxBackend."""

    aio: DockerAioSettings = Field(default_factory=DockerAioSettings)


class WasmSandboxSettings(BaseModel):
    """WebAssembly / Pyodide sandbox settings (reserved slot).

    Maps to the ``sandbox.wasm`` block in ``sandbox.yaml``.
    """

    enabled: bool = False


class SandboxConfig(BaseModel):
    """Top-level unified sandbox configuration.

    Loaded from the ``sandbox`` key in ``config/basic/sandbox.yaml``.
    """

    default: str = "local"
    docker: DockerSandboxSettings = Field(default_factory=DockerSandboxSettings)
    wasm: WasmSandboxSettings = Field(default_factory=WasmSandboxSettings)
