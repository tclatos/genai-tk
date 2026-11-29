"""Unit tests for sandbox Pydantic models."""

from genai_tk.agents.sandbox.models import (
    DockerAioSettings,
    DockerSandboxSettings,
    SandboxConfig,
    WasmSandboxSettings,
)


class TestDockerAioSettings:
    def test_defaults(self) -> None:
        s = DockerAioSettings()
        assert s.image == "ghcr.io/agent-infra/sandbox:latest"
        assert s.startup_timeout == 60.0
        assert s.work_dir == "/home/user"
        assert s.env_vars == {}
        assert s.opensandbox_server_url == "http://localhost:8080"
        assert s.entrypoint == ["/opt/gem/run.sh"]

    def test_custom_values(self) -> None:
        s = DockerAioSettings(opensandbox_server_url="http://10.0.0.1:8080", env_vars={"FOO": "bar"})
        assert s.opensandbox_server_url == "http://10.0.0.1:8080"
        assert s.env_vars == {"FOO": "bar"}

    def test_model_validate(self) -> None:
        s = DockerAioSettings.model_validate({"image": "my-image:1.0", "entrypoint": ["/custom/run.sh"]})
        assert s.image == "my-image:1.0"
        assert s.entrypoint == ["/custom/run.sh"]
        assert s.opensandbox_server_url == "http://localhost:8080"  # default


class TestDockerSandboxSettings:
    def test_defaults(self) -> None:
        s = DockerSandboxSettings()
        assert isinstance(s.aio, DockerAioSettings)

    def test_nested_model_validate(self) -> None:
        s = DockerSandboxSettings.model_validate({"aio": {"opensandbox_server_url": "http://myserver:8080"}})
        assert s.aio.opensandbox_server_url == "http://myserver:8080"


class TestWasmSandboxSettings:
    def test_defaults(self) -> None:
        s = WasmSandboxSettings()
        assert s.enabled is False


class TestSandboxConfig:
    def test_defaults(self) -> None:
        cfg = SandboxConfig()
        assert cfg.default == "local"
        assert isinstance(cfg.docker, DockerSandboxSettings)
        assert isinstance(cfg.wasm, WasmSandboxSettings)

    def test_model_validate_full(self) -> None:
        data = {
            "default": "docker",
            "docker": {
                "aio": {"opensandbox_server_url": "http://prod:8080", "image": "custom:latest"},
            },
            "wasm": {"enabled": False},
        }
        cfg = SandboxConfig.model_validate(data)
        assert cfg.default == "docker"
        assert cfg.docker.aio.opensandbox_server_url == "http://prod:8080"
        assert cfg.docker.aio.image == "custom:latest"

    def test_partial_config(self) -> None:
        cfg = SandboxConfig.model_validate({"default": "docker"})
        assert cfg.default == "docker"
        assert cfg.docker.aio.opensandbox_server_url == "http://localhost:8080"  # default preserved
