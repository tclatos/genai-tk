"""Pydantic configuration base class and discovery helpers for Python Prefect workflows.

Every workflow is implemented as a regular Python ``@flow`` function and paired
with a :class:`WorkflowConfig` subclass (inheriting ``default`` + named profile
support from :class:`~genai_tk.config_mgmt.config_model.ProfiledConfig`).
"""

from __future__ import annotations

import asyncio
import inspect
import json
from abc import ABC
from collections.abc import Callable
from typing import Any, ClassVar

import yaml
from omegaconf import DictConfig, OmegaConf
from pydantic import Field

from genai_tk.config_mgmt.config_mngr import global_config
from genai_tk.config_mgmt.config_model import MODEL_META_KEYS, ProfiledConfig
from genai_tk.config_mgmt.import_utils import ImportResolver


class WorkflowResolutionError(ValueError):
    """Raised when a workflow or profile cannot be resolved or validated."""


class WorkflowExecutionError(RuntimeError):
    """Raised when a Prefect workflow fails at runtime."""


class WorkflowConfig(ProfiledConfig, ABC):
    """Abstract base class for Python Prefect workflow configurations.

    Subclasses set ``config_section`` (the YAML top-level key) and ``flow``
    (dotted path to the Python ``@flow`` callable).

    Example YAML:
        ```yaml
        railway_workflow:
          _model: scnf_mistral.workflow.railway_flow.RailwayWorkflowConfig
          default:
            sources: "${paths.project}/examples"
            out_dir: "${paths.project}/examples/_out"
          onedrive:
            sources: "${oc.env:ONEDRIVE}/prj/sncf-mistral/examples"
        ```
    """

    flow: ClassVar[str] = ""
    """Qualified Python path to the Prefect ``@flow`` callable."""

    profile_name: str = Field(default="default", exclude=True)
    description: str = Field(default="", exclude=True)

    @classmethod
    def resolve_flow_callable(cls) -> Callable[..., Any]:
        """Import and return the associated Prefect ``@flow`` callable."""
        if not cls.flow:
            raise WorkflowResolutionError(f"{cls.__name__} does not define ClassVar 'flow'")
        try:
            return ImportResolver.import_from_qualified(cls.flow)
        except Exception as exc:
            raise WorkflowResolutionError(f"Cannot import flow '{cls.flow}' for {cls.__name__}: {exc}") from exc

    def flow_kwargs(self) -> dict[str, Any]:
        """Return keyword arguments passed to the Python ``@flow`` function."""
        return self.model_dump()

    def execute(self, *, ensure_server: bool = True) -> Any:
        """Execute the Python Prefect ``@flow`` with this validated configuration."""
        flow_fn = self.resolve_flow_callable()

        if ensure_server:
            try:
                auto_start = global_config().get_bool("prefect.auto_start", default=False)
                if auto_start:
                    from genai_tk.utils.prefect_server import prefect_server

                    srv = prefect_server()
                    srv.ensure_running()
                    srv.configure_api_url()
            except Exception:
                pass

        try:
            sig = inspect.signature(flow_fn)
            params = list(sig.parameters.values())
            if len(params) >= 1 and params[0].name == "cfg":
                res = flow_fn(self)
            else:
                res = flow_fn(**self.flow_kwargs())
            if inspect.iscoroutine(res):
                res = asyncio.run(res)
            return res
        except Exception as exc:
            raise WorkflowExecutionError(
                f"Workflow '{self.config_section or type(self).__name__}' failed: {exc}"
            ) from exc

    @classmethod
    def run_profile(
        cls,
        profile: str | None = None,
        *,
        ensure_server: bool = True,
        **overrides: Any,
    ) -> Any:
        """Load *profile* (inheriting from ``default``) and execute the flow."""
        cfg = cls.from_profile(profile, **overrides)
        return cfg.execute(ensure_server=ensure_server)


# ---------------------------------------------------------------------------
# Built-in genai-tk workflow configurations
# ---------------------------------------------------------------------------


class _BuiltinWorkflowConfig(WorkflowConfig, ABC):
    """Built-in workflow config that falls back to ``genai_tk/default_config/examples/workflows.yaml``."""

    @classmethod
    def _load_section_raw(
        cls,
        *,
        section: str | None = None,
        config_path: Any = None,
        project_root: Any = None,
    ) -> dict[str, Any]:
        raw = super()._load_section_raw(section=section, config_path=config_path, project_root=project_root)
        if raw or config_path is not None or project_root is not None:
            return raw
        sec = section or cls.config_section
        if not sec:
            return {}
        try:
            from pathlib import Path

            from genai_tk.config_mgmt.config_model import _load_file_with_context

            default_wf = Path(__file__).parent.parent / "default_config" / "examples" / "workflows.yaml"
            if default_wf.exists():
                loaded = _load_file_with_context(default_wf)
                if isinstance(loaded.get(sec), dict):
                    return loaded[sec]
        except Exception:
            pass
        return {}


class MarkdownizeWorkflowConfig(_BuiltinWorkflowConfig):
    """Configuration for :func:`genai_tk.workflow.markdownize.markdownize_flow`."""

    config_section: ClassVar[str] = "markdownize"
    flow: ClassVar[str] = "genai_tk.workflow.markdownize.markdownize_flow"

    description: str = Field(
        default="Convert directories/zips/files (PDF/DOCX/PPTX/XLSX/images/Markdown) to Markdown",
        exclude=True,
    )
    sources: str | list[str] = "${paths.data_root}"
    md_output_dir: str = "${paths.data_root}/markdown"
    profile: str = "medium"
    batch_size: int = 5
    cache_dir: str | None = None
    pathspecs: list[str] | None = None
    force_stage: str | None = None


class MergeMarkdownWorkflowConfig(_BuiltinWorkflowConfig):
    """Configuration for :func:`genai_tk.workflow.prefect.flows.merge_markdown_flow.merge_markdown_flow`."""

    config_section: ClassVar[str] = "merge_markdown"
    flow: ClassVar[str] = "genai_tk.workflow.prefect.flows.merge_markdown_flow.merge_markdown_flow"

    description: str = Field(default="Merge all Markdown files in a directory into a single MERGED.md", exclude=True)
    base_dir: str = "${paths.data_root}/markdown"


class Office2PdfWorkflowConfig(_BuiltinWorkflowConfig):
    """Configuration for :func:`genai_tk.workflow.prefect.flows.office2pdf_flow.office2pdf_flow`."""

    config_section: ClassVar[str] = "office2pdf"
    flow: ClassVar[str] = "genai_tk.workflow.prefect.flows.office2pdf_flow.office2pdf_flow"

    description: str = Field(
        default="Convert Office documents (PowerPoint, Excel) to PDF via LibreOffice", exclude=True
    )
    sources: str | list[str] = "${paths.data_root}/presentations"
    pdf_output_dir: str = "${paths.data_root}/pdfs"
    pathspecs: list[str] | None = None
    batch_size: int = 5
    cache_dir: str | None = None
    force: bool = False


class RagIngestWorkflowConfig(_BuiltinWorkflowConfig):
    """Configuration for :func:`genai_tk.workflow.prefect.flows.rag_flow.rag_file_ingestion_flow`."""

    config_section: ClassVar[str] = "rag_ingest"
    flow: ClassVar[str] = "genai_tk.workflow.prefect.flows.rag_flow.rag_file_ingestion_flow"

    description: str = Field(default="Ingest files into a retriever (vector) store", exclude=True)
    base_dir: str = "${paths.data_root}/markdown"
    retriever_name: str = "default"
    pathspecs: list[str] | None = None
    batch_size: int = 10
    chunk_size: int = 512
    chunker: str = "auto"
    force: bool = False


class AnonymizeWorkflowConfig(_BuiltinWorkflowConfig):
    """Configuration for :func:`genai_tk.workflow.prefect.flows.anonymize_flow.anonymize_files_flow`."""

    config_section: ClassVar[str] = "anonymize"
    flow: ClassVar[str] = "genai_tk.workflow.prefect.flows.anonymize_flow.anonymize_files_flow"

    description: str = Field(default="Detect and replace PII in text files (Presidio + Faker)", exclude=True)
    base_dir: str = "${paths.data_root}/documents"
    output_dir: str = "${paths.data_root}/anonymized"
    pathspecs: list[str] | None = None
    batch_size: int = 10
    save_mapping: bool = False
    faker_seed: int = 42
    force: bool = False


class AnonymizeAndIngestWorkflowConfig(_BuiltinWorkflowConfig):
    """Configuration for :func:`genai_tk.workflow.prefect.flows.anonymize_flow.anonymize_and_ingest_flow`."""

    config_section: ClassVar[str] = "anonymize_and_ingest"
    flow: ClassVar[str] = "genai_tk.workflow.prefect.flows.anonymize_flow.anonymize_and_ingest_flow"

    description: str = Field(default="Anonymize text files then ingest into a RAG vector store", exclude=True)
    base_dir: str = "${paths.data_root}/documents"
    anon_dir: str = "${paths.data_root}/anonymized"
    retriever_name: str = "default"
    pathspecs: list[str] | None = None
    batch_size: int = 10
    save_mapping: bool = False
    faker_seed: int = 42
    chunk_size: int = 512
    chunker: str = "auto"
    force: bool = False


class LinkMLExtractWorkflowConfig(_BuiltinWorkflowConfig):
    """Configuration for :func:`genai_tk.workflow.prefect.flows.linkml_flow.linkml_extraction_flow`."""

    config_section: ClassVar[str] = "linkml_extract"
    flow: ClassVar[str] = "genai_tk.workflow.prefect.flows.linkml_flow.linkml_extraction_flow"

    description: str = Field(default="Extract structured data from files using LinkML + Pydantic v2", exclude=True)
    base_dir: str = "${paths.data_root}"
    output_dir: str = "${paths.data_root}/structured"
    config_name: str = "default"
    llm: str = "default"
    pathspecs: list[str] | None = None
    batch_size: int = 5
    force: bool = False


class LinkMLRunWorkflowConfig(_BuiltinWorkflowConfig):
    """Configuration for :func:`genai_tk.workflow.prefect.flows.linkml_flow.linkml_single_input_flow`."""

    config_section: ClassVar[str] = "linkml_run"
    flow: ClassVar[str] = "genai_tk.workflow.prefect.flows.linkml_flow.linkml_single_input_flow"

    description: str = Field(
        default="Extract structured data from a single text or file input using LinkML", exclude=True
    )
    input_text: str = ""
    config_name: str = "default"
    llm: str = "default"
    output_dir: str | None = None
    output_file: str | None = None
    force: bool = False


class JsonToTableWorkflowConfig(_BuiltinWorkflowConfig):
    """Configuration for :func:`genai_tk.workflow.prefect.flows.json_to_table_flow.json_to_table_flow`."""

    config_section: ClassVar[str] = "json_to_table"
    flow: ClassVar[str] = "genai_tk.workflow.prefect.flows.json_to_table_flow.json_to_table_flow"

    description: str = Field(default="Convert JSON extraction outputs to CSV or Excel table", exclude=True)
    input_dir: str = "${paths.data_root}/structured"
    output_file: str = "${paths.data_root}/table.csv"
    model: str | None = None
    keys: list[str] | None = None
    pathspecs: list[str] | None = None
    sheet_name: str = "Sheet1"


class LinkMLToTableWorkflowConfig(_BuiltinWorkflowConfig):
    """Configuration for :func:`genai_tk.workflow.prefect.flows.linkml_flow.linkml_to_table_flow`."""

    config_section: ClassVar[str] = "linkml_to_table"
    flow: ClassVar[str] = "genai_tk.workflow.prefect.flows.linkml_flow.linkml_to_table_flow"

    description: str = Field(default="LinkML structured extraction then export to CSV/Excel", exclude=True)
    sources: str = "${paths.data_root}"
    structured_dir: str = "${paths.data_root}/structured"
    output_file: str = "${paths.data_root}/table.csv"
    config_name: str = "default"
    llm: str = "default"
    pathspecs: list[str] | None = None
    batch_size: int = 5
    model: str | None = None
    keys: list[str] | None = None
    sheet_name: str = "Sheet1"
    force: bool = False


BUILTIN_WORKFLOW_CONFIGS: dict[str, type[WorkflowConfig]] = {
    cls.config_section: cls
    for cls in (
        MarkdownizeWorkflowConfig,
        MergeMarkdownWorkflowConfig,
        Office2PdfWorkflowConfig,
        RagIngestWorkflowConfig,
        AnonymizeWorkflowConfig,
        AnonymizeAndIngestWorkflowConfig,
        LinkMLExtractWorkflowConfig,
        LinkMLRunWorkflowConfig,
        JsonToTableWorkflowConfig,
        LinkMLToTableWorkflowConfig,
    )
}


# ---------------------------------------------------------------------------
# Discovery & CLI override helpers
# ---------------------------------------------------------------------------


def parse_cli_overrides(set_values: list[str] | None) -> dict[str, Any]:
    """Parse ``KEY=VALUE`` strings into typed Python values (YAML scalar/JSON parsing)."""
    overrides: dict[str, Any] = {}
    for item in set_values or []:
        if "=" not in item:
            raise WorkflowResolutionError(f"Invalid --set override '{item}'. Expected KEY=VALUE.")
        key, raw_val = item.split("=", 1)
        key = key.strip()
        if not key:
            raise WorkflowResolutionError(f"Empty key in --set override '{item}'.")
        try:
            overrides[key] = yaml.safe_load(raw_val)
        except Exception:
            overrides[key] = raw_val
    return overrides


def discover_workflows(include_builtins: bool = True) -> dict[str, type[WorkflowConfig]]:
    """Discover ``WorkflowConfig`` classes declared in ``global_config()`` (plus built-ins)."""
    from genai_tk.config_mgmt.features import is_available

    found: dict[str, type[WorkflowConfig]] = {}
    if include_builtins:
        has_linkml = is_available("linkml")
        for sec, cls_item in BUILTIN_WORKFLOW_CONFIGS.items():
            if sec.startswith("linkml") and not has_linkml:
                continue
            found[sec] = cls_item

    try:
        cfg = global_config()
        merged = OmegaConf.merge(cfg.root, cfg.selected) if cfg.selected else cfg.root
        if not isinstance(merged, DictConfig):
            return found
        for key in merged.keys():
            key_str = str(key)
            if key_str.startswith(":"):
                continue
            sec = merged.get(key_str)
            if not isinstance(sec, (DictConfig, dict)):
                continue
            model_ref = sec.get("_model") or sec.get(":model")
            if not model_ref or not isinstance(model_ref, str):
                continue
            try:
                cls_obj = ImportResolver.import_from_qualified(model_ref)
                if isinstance(cls_obj, type) and issubclass(cls_obj, WorkflowConfig):
                    found[key_str] = cls_obj
            except Exception:
                continue
    except Exception:
        pass

    return found


def list_workflow_names(include_builtins: bool = True) -> list[str]:
    """Return sorted workflow names available."""
    return sorted(discover_workflows(include_builtins=include_builtins).keys())


def list_workflow_profiles(workflow_name: str) -> list[str]:
    """Return configured profile names for *workflow_name*."""
    workflows = discover_workflows(include_builtins=True)
    if workflow_name not in workflows:
        return []
    profs = workflows[workflow_name].list_profiles(section=workflow_name)
    return profs or ["default"]


def resolve_workflow(
    name_or_profile: str,
    *,
    cli_overrides: dict[str, Any] | None = None,
    force: bool = False,
) -> WorkflowConfig:
    """Resolve ``workflow_name`` or ``workflow_name/profile`` to a validated :class:`WorkflowConfig`."""
    if "/" in name_or_profile:
        workflow_name, profile_name = name_or_profile.split("/", 1)
    else:
        workflow_name, profile_name = name_or_profile, None

    workflows = discover_workflows(include_builtins=True)
    if workflow_name not in workflows:
        available = ", ".join(sorted(workflows)) or "<none>"
        raise WorkflowResolutionError(f"Unknown workflow '{workflow_name}'. Available: {available}")

    model_cls = workflows[workflow_name]
    overrides = dict(cli_overrides or {})
    if force:
        if "force" in model_cls.model_fields:
            overrides.setdefault("force", True)
        if "force_stage" in model_cls.model_fields:
            overrides.setdefault("force_stage", "all")

    try:
        return model_cls.from_profile(
            profile_name,
            section=workflow_name,
            allow_missing=(profile_name in (None, "default")),
            **overrides,
        )
    except Exception as exc:
        raise WorkflowResolutionError(f"Failed resolving '{name_or_profile}': {exc}") from exc


def format_workflow_config_json(cfg: WorkflowConfig) -> str:
    """Serialize a resolved workflow config for CLI inspection."""
    return json.dumps(cfg.flow_kwargs(), indent=2, default=str)


__all__ = [
    "BUILTIN_WORKFLOW_CONFIGS",
    "MODEL_META_KEYS",
    "WorkflowConfig",
    "WorkflowExecutionError",
    "WorkflowResolutionError",
    "discover_workflows",
    "format_workflow_config_json",
    "list_workflow_names",
    "list_workflow_profiles",
    "parse_cli_overrides",
    "resolve_workflow",
]
