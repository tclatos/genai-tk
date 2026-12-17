"""Configuration models for AUIP and AG-UI server endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class AuipTask(BaseModel):
    """A user-facing task mapped to existing agent profiles."""

    name: str
    description: str = ""
    profiles: dict[Literal["langchain", "deerflow"], str]
    skills: list[str] = Field(default_factory=list)
    mcp_servers: list[str] = Field(default_factory=list)
    sandbox: str | None = None


class AuipServerSettings(BaseModel):
    """Network and runtime settings for the AUIP / AG-UI server."""

    host: str = "127.0.0.1"
    port: int = 8000
    default_profile: str = "research"
    allowed_profiles: list[str] = Field(default_factory=lambda: ["*"])
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    title: str = "GenAI Toolkit AUIP Gateway"
    endpoint: str = "/agent"
    thread_history_enabled: bool = False
    max_threads: int = Field(default=100, ge=1)
    thread_files_enabled: bool = False
    max_upload_bytes: int = Field(default=1024 * 1024, ge=1, le=16 * 1024 * 1024)


class AuipConfig(BaseModel):
    """Top-level ``auip:`` section configuration."""

    server: AuipServerSettings = Field(default_factory=AuipServerSettings)
    tasks: dict[str, AuipTask] = Field(default_factory=dict)


def auip_config() -> AuipConfig:
    """Return the global AUIP configuration (from ``auip:`` YAML section)."""
    from genai_tk.config_mgmt.config_mngr import global_config

    return global_config().section("auip", AuipConfig)
