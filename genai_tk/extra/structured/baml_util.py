"""Shared utilities for BAML-based structured extraction.

This module provides common functionality for working with BAML clients,
including dynamic loading, type inspection, and validation.
"""

import importlib
import inspect
import os
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Type, get_args, get_origin

from genai_tk.config_mgmt.features import require_feature

require_feature("baml", context="genai_tk.extra.structured.baml_util")

try:
    import baml_lib  # type: ignore[import-not-found]
except ModuleNotFoundError:
    baml_lib = None  # type: ignore[assignment]  # baml_lib removed in baml-py >= 0.100
from baml_py import ClientRegistry  # noqa: E402
from baml_py.logging import set_log_level  # noqa: E402
from loguru import logger  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from genai_tk.config_mgmt.config_mngr import global_config  # noqa: E402
from genai_tk.extra.structured.config import StructuredConfig  # noqa: E402
from genai_tk.extra.structured.exceptions import (  # noqa: E402
    BamlClientLoadError,
    BamlFunctionNotFoundError,
    BamlVersionMismatchError,
)
from genai_tk.utils.hashing import buffer_digest  # noqa: E402
from genai_tk.utils.pydantic_utils.common import validate_pydantic_model  # noqa: E402

_VERSION_RE = re.compile(r"(\d+\.\d+\.\d+)")

_DEFAULT_BAML_HTTP_OPTIONS = {
    "connect_timeout_ms": 10_000,
    "time_to_first_token_timeout_ms": 120_000,
    "idle_timeout_ms": 120_000,
    "request_timeout_ms": 900_000,
}

_BAML_RUNTIME_CLIENT_NAME = "runtime_llm_override"

# BAML logs every LLM call at WARN level, dumping the full prompt. Keep BAML
# quiet unless the developer explicitly opts into verbose BAML logging via
# BAML_LOG (debug/info/trace).
if os.environ.get("BAML_LOG", "").lower() not in {"debug", "info", "trace"}:
    os.environ["BAML_LOG"] = "ERROR"
    set_log_level("ERROR")


def _parse_baml_versions(err_msg: str) -> tuple[str | None, str | None]:
    """Extract (generator_version, library_version) from a BAML version-mismatch error."""
    gen_ver: str | None = None
    lib_ver: str | None = None
    for line in err_msg.splitlines():
        lo = line.lower()
        if "generator" in lo or "baml_client" in lo:
            m = _VERSION_RE.search(line)
            if m:
                gen_ver = m.group(1)
        elif "current version" in lo or "baml-py" in lo:
            m = _VERSION_RE.search(line)
            if m:
                lib_ver = m.group(1)
    return gen_ver, lib_ver


def load_baml_client(config_name: str = "default") -> tuple[Any, Any]:
    """Load BAML client modules dynamically from config.

    Args:
        config_name: Name of the structured config to use

    Returns:
        Tuple of (types_module, async_client_instance)

    Raises:
        ValueError: If BAML client package not found in config
        ImportError: If BAML client modules cannot be imported
    """
    configs = global_config().section_dict("structured", StructuredConfig, inject_name=False)
    if config_name not in configs:
        raise ValueError(
            f"BAML client package not found in config at 'structured.{config_name}'. "
            f"Please configure it in YAML config file (overrides.yaml or else)"
        )
    baml_client_package = configs[config_name].baml_client
    if not baml_client_package:
        raise ValueError(f"BAML client package not configured in 'structured.{config_name}.baml_client'.")

    logger.debug("Loading BAML client from package: {}", baml_client_package)

    try:
        types_module = importlib.import_module(f"{baml_client_package}.types")
    except ImportError as e:
        err_msg = str(e)
        if "out of date" in err_msg or "baml-py" in err_msg:
            gen_ver, lib_ver = _parse_baml_versions(err_msg)
            raise BamlVersionMismatchError(gen_ver, lib_ver, err_msg) from e
        raise BamlClientLoadError(
            config_name, f"Failed to import types module from '{baml_client_package}.types': {e}", e
        ) from e

    try:
        async_client_module = importlib.import_module(f"{baml_client_package}.async_client")
        baml_async_client = async_client_module.b
    except ImportError as e:
        raise BamlClientLoadError(
            config_name, f"Failed to import async client from '{baml_client_package}.async_client': {e}", e
        ) from e
    except AttributeError as e:
        raise BamlClientLoadError(
            config_name, f"Async client module does not have expected 'b' attribute: {e}", e
        ) from e

    return types_module, baml_async_client


def get_return_type_from_baml_function(baml_function_method: Callable[..., Awaitable[Any]]) -> Type[Any] | None:
    """Extract the return type from a BAML function signature.

    Args:
        baml_function_method: BAML async function method

    Returns:
        Return type class (BaseModel, str, int, etc.) if found, None otherwise
    """
    try:
        signature = inspect.signature(baml_function_method)
        return_annotation = signature.return_annotation

        if return_annotation == inspect.Signature.empty:
            return None

        # Handle Awaitable[T] or Coroutine[Any, Any, T]
        origin = get_origin(return_annotation)
        if origin is not None:
            args = get_args(return_annotation)
            if args:
                # For Awaitable[T], get T
                return args[-1] if isinstance(args, tuple) else args

        # Direct type check
        return return_annotation

    except Exception as e:
        logger.debug("Could not extract return type: {}", e)

    return None


def get_baml_function(
    baml_async_client: Any, function_name: str
) -> tuple[Callable[..., Awaitable[Any]], Type[Any] | None]:
    """Get a BAML function and extract its return type.

    Args:
        baml_async_client: BAML async client instance
        function_name: Name of the BAML function

    Returns:
        Tuple of (wrapped_function, return_type_or_none)

    Raises:
        AttributeError: If function not found in client
    """
    try:
        baml_function_method = getattr(baml_async_client, function_name)
    except AttributeError as e:
        raise AttributeError(f"Unknown BAML function '{function_name}' in async client: {e}") from e

    # Extract return type
    return_type = get_return_type_from_baml_function(baml_function_method)

    # Create wrapper function that supports baml_options and dynamic parameters
    async def baml_function_wrapper(*args: Any, baml_options: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        if baml_options:
            return await baml_function_method(*args, baml_options=baml_options, **kwargs)
        return await baml_function_method(*args, **kwargs)

    return baml_function_wrapper, return_type


def _discover_declared_baml_clients(config_name: str = "default") -> set[str]:
    """Discover declared ``client<llm>`` names from the generated ``inlinedbaml`` module."""
    clients: set[str] = {"VisionModel", "ModeleVisionFerroviaire"}
    try:
        configs = global_config().section_dict("structured", StructuredConfig, inject_name=False)
        cfg = configs.get(config_name)
        if cfg and cfg.baml_client:
            inlined = importlib.import_module(f"{cfg.baml_client}.inlinedbaml")
            get_files = getattr(inlined, "get_baml_files", None)
            if callable(get_files):
                for content in get_files().values():
                    for match in re.finditer(r"client<llm>\s+([A-Za-z0-9_]+)", content):
                        clients.add(match.group(1))
    except Exception as exc:
        logger.debug("Could not inspect inlinedbaml clients for config '{}': {}", config_name, exc)
    return clients


def create_baml_client_registry(
    llm_identifier: str,
    temperature: float = 0.0,
    config_name: str = "default",
) -> ClientRegistry:
    """Create a BAML client registry for a specific LLM configuration.

    This function takes an LLM id or tag, resolves it to get the actual LLM information
    (model name, provider, temperature, etc.), and creates a BAML client registry
    configured for that specific LLM, overriding all declared BAML clients so functions
    referencing named clients (e.g. ``VisionModel``, ``ModeleVisionFerroviaire``) also
    use the selected runtime LLM.
    """

    from genai_tk.core.factories.llm_factory import LlmFactory

    try:
        llm_factory = LlmFactory(llm=llm_identifier, llm_params={"temperature": temperature})
        llm_info = llm_factory.info
        llm = llm_factory.get()
        llm_dict = llm.model_dump()

        if llm.__class__.__name__ == "ChatOpenAI":
            provider = "openai-generic" if llm_dict.get("openai_api_base") else "openai"
            model = llm_dict["model_name"]
        else:
            raise ValueError(f"Provider not (yet?) supported for BAML: {llm_info.provider}")  # type: ignore

        # Map langchain field names to BAML field names
        options = {"model": model}
        if "openai_api_key" in llm_dict:
            options["api_key"] = llm_dict["openai_api_key"].get_secret_value()
        if "temperature" in llm_dict:
            options["temperature"] = llm_dict["temperature"]
        if "openai_api_base" in llm_dict:
            options["base_url"] = llm_dict["openai_api_base"]
        if "default_headers" in llm_dict and llm_dict["default_headers"]:
            options["headers"] = dict(llm_dict["default_headers"])
        if hasattr(llm, "extra_body") and llm.extra_body:
            options["extra_body"] = dict(llm.extra_body)
        options["http"] = dict(_DEFAULT_BAML_HTTP_OPTIONS)

        cr = ClientRegistry()
        cr.add_llm_client(name=_BAML_RUNTIME_CLIENT_NAME, provider=provider, options=options)
        for client_name in _discover_declared_baml_clients(config_name=config_name):
            cr.add_llm_client(name=client_name, provider=provider, options=options)
        cr.set_primary(_BAML_RUNTIME_CLIENT_NAME)
        return cr
    except Exception as e:
        raise ValueError(f"Failed to get LLM info for '{llm_identifier}': {e}") from e


def load_and_validate_baml_function(
    config_name: str, function_name: str, require_pydantic: bool = False
) -> tuple[Callable[..., Awaitable[Any]], Type[Any] | None, Any, Any]:
    """Load BAML client and get a validated function with its return type.

    Args:
        config_name: Name of the structured config to use
        function_name: Name of the BAML function to load
        require_pydantic: If True, validates that return type is a Pydantic model

    Returns:
        Tuple of (baml_function, return_type, baml_types, baml_async_client)

    Raises:
        BamlVersionMismatchError: If the installed baml-py version doesn't match the generated client.
        BamlClientLoadError: If the BAML client modules cannot be imported.
        BamlFunctionNotFoundError: If the requested function does not exist in the client.
        BamlInvocationError: If return-type validation fails (require_pydantic=True).
    """
    # Load BAML client — let structured exceptions propagate to the caller
    baml_types, baml_async_client = load_baml_client(config_name)
    logger.debug("Successfully loaded BAML client for config: {}", config_name)

    # Get BAML function and return type
    try:
        baml_function, return_type = get_baml_function(baml_async_client, function_name)
    except AttributeError:
        raise BamlFunctionNotFoundError(function_name, config_name) from None

    # Validate return type if required
    if require_pydantic:
        if return_type is None:
            from genai_tk.extra.structured.exceptions import BamlInvocationError

            raise BamlInvocationError(function_name, "could not deduce return type from BAML function")
        return_type = validate_pydantic_model(return_type, function_name)

    return baml_function, return_type, baml_types, baml_async_client


def create_baml_options(llm: str | None = "default", config_name: str = "default") -> dict[str, Any] | None:
    """Create BAML options dict with client registry for the specified LLM.

    Args:
        llm: LLM identifier (resolves configured default when "default", or None to keep raw client defaults)
        config_name: Structured config name to look up default LLM if llm is "default"

    Returns:
        Dict with client_registry or None if no LLM specified
    """
    if llm is None:
        return None
    if llm == "default":
        try:
            configs = global_config().section_dict("structured", StructuredConfig, inject_name=False)
            cfg = configs.get(config_name)
            if cfg and cfg.llm:
                llm = cfg.llm
        except Exception:
            pass
    return {"client_registry": create_baml_client_registry(llm, config_name=config_name)}


def get_function_parameters(baml_async_client: Any, function_name: str) -> list[str]:
    """Get the parameter names of a BAML function (excluding baml_options).

    Args:
        baml_async_client: BAML async client instance
        function_name: Name of the BAML function

    Returns:
        List of parameter names
    """
    sig = inspect.signature(getattr(baml_async_client, function_name))
    return [p for p in sig.parameters.keys() if p != "baml_options"]


def prompt_fingerprint(function_name: str, config_name: str = "default", **kwargs: Any) -> str:
    """Return a stable hex fingerprint of the output schema that BAML uses.

    Uses baml-lib to render the JSON schema format that BAML sends to the LLM
    for structured output. This fingerprint captures the output structure but
    NOT the full prompt template (which includes custom text and variables).

    Useful for:
    - Detecting when output schema changes
    - Cache invalidation when structure changes
    - Version tracking of data models

    Args:
        function_name: Name of the BAML function
        config_name: Name of the structured config to use
        **kwargs: Not used currently (kept for API compatibility)

    Returns:
        Hex string of the SHA256 hash of the rendered output schema

    Raises:
        ImportError: If baml-lib is not installed
        ValueError: If BAML client or source files cannot be found
    """

    # Load BAML client
    _, baml_async_client = load_baml_client(config_name)

    # Get the BAML function method
    try:
        baml_function_method = getattr(baml_async_client, function_name)
    except AttributeError as e:
        raise AttributeError(f"Unknown BAML function '{function_name}' in async client: {e}") from e

    # Extract return type using existing function
    return_type = get_return_type_from_baml_function(baml_function_method)
    if return_type is None:
        raise ValueError(f"Could not determine return type for BAML function '{function_name}'")

    # Get the type name (e.g., 'Resume' from <class 'baml_client.types.Resume'>)
    return_type_name = return_type.__name__
    logger.debug("Found return type '{}' for function '{}'", return_type_name, function_name)

    # Get BAML source files path from config
    configs = global_config().section_dict("structured", StructuredConfig, inject_name=False)
    if config_name not in configs:
        raise ValueError(f"BAML client package not found in config at 'structured.{config_name}'")
    baml_client_package = configs[config_name].baml_client

    # Determine BAML source directory (typically baml_src alongside the generated client)
    baml_src_dir = baml_client_package.replace(".", "/").replace("/baml_client", "/baml_src")

    # Find the actual path on the filesystem
    current_file = Path(__file__)
    project_roots = [current_file.parent.parent.parent, Path.cwd()]

    baml_schema_content = ""
    found_baml_src = False

    for root in project_roots:
        baml_src_path = root / baml_src_dir
        if baml_src_path.exists():
            found_baml_src = True
            # Read all .baml files (including subdirectories) to get class and enum definitions
            for baml_file in sorted(baml_src_path.rglob("*.baml")):
                with open(baml_file, "r") as f:
                    baml_schema_content += f.read() + "\n"
            break

    if not found_baml_src or not baml_schema_content:
        raise ValueError(
            f"Could not find BAML source files at {baml_src_dir}. "
            "Checked roots: " + ", ".join(str(r) for r in project_roots)
        )

    # Create PyBamlContext for the return type and render schema
    if baml_lib is None:
        raise ImportError(
            "baml_lib is not available in this version of baml-py. "
            "Schema hashing is not supported with baml-py >= 0.100."
        )
    baml_context = baml_lib.PyBamlContext(baml_schema_content, return_type_name)  # pyright: ignore[reportAttributeAccessIssue]
    rendered = baml_context.render_prompt(None, True)

    # Compute hash of the schema using default algorithm (xxh3_64)
    return buffer_digest(rendered.encode())

    # TODO: add digest of the function.


async def baml_invoke(
    function_name: str,
    params: dict[str, Any],
    config_name: str = "default",
    llm: str = "default",
    check_result_is_pydantic: bool = False,
) -> Any:
    """Invoke a BAML function with specified parameters and LLM.

    Args:
        function_name: Name of the BAML function to execute
        params: Dictionary of parameters to pass to the function.
                Can use '__input__' as a generic key for the first parameter.
        config_name: Name of the structured config to use
        llm: LLM identifier (use "default" to use configured default)
        check_result_is_pydantic: If True, validates return type is Pydantic before calling LLM

    Returns:
        Result from the BAML function execution

    Raises:
        BamlVersionMismatchError: If the installed baml-py version doesn't match the generated client.
        BamlClientLoadError: If the BAML client modules cannot be imported.
        BamlFunctionNotFoundError: If the requested function does not exist in the client.
        BamlInvocationError: If return-type validation fails.
    """
    # Load and validate BAML function — structured exceptions propagate directly
    result = load_and_validate_baml_function(config_name, function_name, require_pydantic=check_result_is_pydantic)

    baml_function, return_type, baml_types, baml_async_client = result

    # Create BAML options if LLM is specified
    baml_options = create_baml_options(llm, config_name=config_name)

    # Get function parameters to determine how to call it
    func_params = get_function_parameters(baml_async_client, function_name)

    # Execute the function based on its signature
    if not func_params:
        # Function takes no arguments
        if baml_options:
            return await baml_function(baml_options=baml_options)
        return await baml_function()
    else:
        # Function takes arguments - map params dict to actual parameter names
        # Support generic '__input__' key that maps to first parameter
        params = dict(params)
        if "__input__" in params and func_params:
            input_val = params.pop("__input__")
            if func_params[0] not in params:
                params[func_params[0]] = input_val

        if func_params:
            first_param = func_params[0]
            val = params.get(first_param)
            if isinstance(val, (str, Path)):
                candidate: Path | None = None
                val_str = str(val)
                if "\n" not in val_str and len(val_str) < 1024:
                    try:
                        p = Path(os.path.expandvars(val_str)).expanduser()
                        if p.is_file():
                            candidate = p
                    except OSError:
                        pass
                if candidate is not None:
                    if candidate.suffix.lower() == ".pdf":
                        import base64

                        import baml_py

                        pdf_b64 = base64.b64encode(candidate.read_bytes()).decode("ascii")
                        params[first_param] = baml_py.Pdf.from_base64(pdf_b64)
                    if "source_id" in func_params and (params.get("source_id") in (None, "source")):
                        params["source_id"] = candidate.name

        for p in func_params:
            if p not in params:
                if p in ("source_id", "source", "filename", "file_name"):
                    params[p] = params.get("source_id") or params.get("doc_id") or "source"
                elif p in ("doc_id", "document_id"):
                    params[p] = params.get("doc_id") or params.get("source_id") or "doc"

        # Validate parameter types against the real BAML function signature.
        # If a parameter expects a Pydantic model but receives a plain str,
        # raise a descriptive error rather than silently passing invalid data.
        real_sig = inspect.signature(getattr(baml_async_client, function_name))
        for param_name, param_value in params.items():
            real_param = real_sig.parameters.get(param_name)
            if real_param is None:
                continue
            ann_type = real_param.annotation
            if isinstance(ann_type, type) and issubclass(ann_type, BaseModel) and not isinstance(param_value, ann_type):
                str_fields = [
                    fname
                    for fname, finfo in ann_type.model_fields.items()
                    if finfo.annotation is str or finfo.annotation == "str"
                ]
                hint = (
                    f" Pass a {ann_type.__name__} instance instead (e.g. {ann_type.__name__}({str_fields[0]}=...) )."
                    if str_fields
                    else f" Pass a {ann_type.__name__} instance."
                )
                raise TypeError(
                    f"Parameter '{param_name}' of BAML function '{function_name}' expects"
                    f" {ann_type.__name__} but got {type(param_value).__name__}.{hint}"
                )

        # Pass arguments in order
        args = [params.get(p) for p in func_params]

    try:
        import nemo_relay

        has_relay = True
    except ImportError:
        has_relay = False

    if has_relay:
        # Sanitize input for nemo_relay (media objects like baml_py.Pdf cannot be JSON-serialized)
        relay_input: dict[str, Any] = {}
        for k, v in params.items():
            if type(v).__module__.startswith("baml_py") or "Pdf" in type(v).__name__ or "Image" in type(v).__name__:
                relay_input[k] = f"<{type(v).__name__}>"
            elif isinstance(v, bytes):
                relay_input[k] = f"<bytes: {len(v)}>"
            else:
                relay_input[k] = v

        with nemo_relay.scope.scope(
            name=f"baml.{function_name}",
            scope_type=nemo_relay.ScopeType.Function,
            input=relay_input,
            metadata={"config_name": config_name, "framework": "baml", "llm": llm},
        ):
            if not func_params:
                if baml_options:
                    return await baml_function(baml_options=baml_options)
                return await baml_function()
            if baml_options:
                return await baml_function(*args, baml_options=baml_options)
            return await baml_function(*args)

    if not func_params:
        if baml_options:
            return await baml_function(baml_options=baml_options)
        return await baml_function()
    if baml_options:
        return await baml_function(*args, baml_options=baml_options)
    return await baml_function(*args)


# ---------------------------------------------------------------------------
# BAML source-file parsing — extract @description annotations
# ---------------------------------------------------------------------------


def extract_baml_description(line: str, all_lines: list[str], start_idx: int) -> tuple[str, int] | None:
    """Extract ``@description`` content starting from *line*.

    Handles both single-line ``@description("text")`` and multi-line
    ``@description(#"text"#)`` forms.

    Args:
        line: The source line that contains ``@description``.
        all_lines: Full list of source lines (for multi-line scanning).
        start_idx: 0-based index of *line* in *all_lines*.

    Returns:
        ``(description_text, next_line_index)`` or ``None`` if not found.
    """
    import re

    if "@description" not in line:
        return None

    desc_match = re.search(r"@{1,2}description\s*\(\s*", line)
    if not desc_match:
        return None

    start_pos = desc_match.end()
    current_line_idx = start_idx
    current_text = line[start_pos:]

    if current_text.startswith('#"'):
        current_text = current_text[2:]
        buffer: list[str] = []
        while current_line_idx < len(all_lines):
            if '"#' in current_text:
                buffer.append(current_text[: current_text.index('"#')])
                result = re.sub(r"\s+", " ", "\n".join(buffer).strip())
                return (result, current_line_idx + 1)
            buffer.append(current_text)
            current_line_idx += 1
            current_text = all_lines[current_line_idx] if current_line_idx < len(all_lines) else ""
        return None

    quote_match = re.search(r'(["\'])(.+?)\1', current_text)
    return (quote_match.group(2), start_idx + 1) if quote_match else None


def parse_baml_content(
    content: str,
    classes: dict[str, str],
    fields: dict[str, dict[str, str]],
    enums: dict[str, dict[str, str]],
) -> None:
    """Parse a single BAML source string and populate description dicts in-place.

    Extracts ``@description`` annotations from ``class`` and ``enum`` blocks.

    Args:
        content: Raw BAML file content.
        classes: Dict to populate with ``class_name → description``.
        fields: Dict to populate with ``class_name → {field_name → description}``.
        enums: Dict to populate with ``enum_name → {value_name → description}``.
    """
    import re

    lines = content.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        block_match = re.match(r"^(class|enum)\s+([A-Za-z_]\w*)", line.strip())
        if block_match:
            block_type, block_name = block_match.group(1), block_match.group(2)

            inline = extract_baml_description(line, lines, i)
            if inline and "@description" in line:
                if block_type == "class":
                    classes[block_name] = inline[0]
                else:
                    enums.setdefault(block_name, {})
                i = inline[1]
            else:
                # Look backwards for a preceding @description
                found = False
                for back in range(max(0, i - 3), i):
                    prev = extract_baml_description(lines[back], lines, back)
                    if prev:
                        if block_type == "class":
                            classes[block_name] = prev[0]
                        else:
                            enums.setdefault(block_name, {})
                        found = True
                        break
                if not found and block_type == "enum":
                    enums.setdefault(block_name, {})

            i += 1
            while i < len(lines):
                inner = lines[i].strip()
                if inner == "}":
                    i += 1
                    break
                if block_type == "class":
                    m = re.match(r"([A-Za-z_]\w*)\s+([^@\n]+)", inner)
                    if m:
                        fld = m.group(1)
                        desc = extract_baml_description(lines[i], lines, i)
                        if desc and "@description" in lines[i]:
                            fields.setdefault(block_name, {})[fld] = desc[0]
                            i = desc[1]
                            continue
                else:
                    m = re.match(r"([A-Za-z_]\w*)", inner)
                    if m:
                        val = m.group(1)
                        desc = extract_baml_description(lines[i], lines, i)
                        if desc and "@description" in lines[i]:
                            enums.setdefault(block_name, {})[val] = desc[0]
                            i = desc[1]
                            continue
                        elif block_name in enums and val not in enums[block_name]:
                            enums[block_name][val] = ""
                i += 1
            continue
        i += 1


if __name__ == "__main__":
    """Quick test of prompt_fingerprint function."""
    print("Testing prompt_fingerprint with BAML functions...")
    print("=" * 60)

    # Test FakeResume
    fp1 = prompt_fingerprint("FakeResume")
    print(f"✓ FakeResume schema fingerprint:\n  {fp1}")

    # Test ExtractResume (should have same schema as FakeResume)
    fp2 = prompt_fingerprint("ExtractResume")
    print(f"✓ ExtractResume schema fingerprint:\n  {fp2}")

    # Check if they match (both return Resume type)
    if fp1 == fp2:
        print("\n✓ Both functions use the same 'Resume' schema")
    else:
        print("\n✗ Different schemas (unexpected)")

    # Verify determinism
    fp3 = prompt_fingerprint("FakeResume")
    if fp1 == fp3:
        print("✓ Fingerprint is deterministic")
    else:
        print("✗ Non-deterministic (error!)")

    print("\n" + "=" * 60)
    print("Schema fingerprinting works! ✓")
