"""LinkML-based extraction processor using Pydantic models.

Uses LangChain chat models and with_structured_output(include_raw=True)
with fast-path parsed extraction, json_repair schema-mode recovery,
strict JSON fallback for models without native structured output,
model capability checks via models.dev, and bounded retries.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any, Generic, TypeVar

from langchain_core.messages import HumanMessage
from loguru import logger
from pydantic import BaseModel, ValidationError

from genai_tk.config_mgmt.features import require_feature
from genai_tk.core.factories.llm_factory import LlmFactory, validate_llm_capabilities
from genai_tk.extra.structured.exceptions import (
    LinkMLExtractionError,
    ModelCapabilityError,
    StructuredExtractionError,
)
from genai_tk.extra.structured.linkml_contract import LinkMLContract

require_feature("linkml", context="genai_tk.extra.structured.linkml_processor")

import json_repair  # noqa: E402

T = TypeVar("T", bound=BaseModel)


# ---------------------------------------------------------------------------
# JSON Extraction Helper
# ---------------------------------------------------------------------------


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _strip_think_blocks(text: str) -> str:
    """Remove reasoning <think>...</think> blocks emitted by reasoning models."""
    return _THINK_BLOCK_RE.sub("", text).strip()


def clean_json_schema(schema: Any) -> Any:
    """Recursively strip LinkML runtime metadata ('linkml_meta') from a Pydantic JSON Schema.

    LinkML's PydanticGenerator attaches ``linkml_meta`` inside ``json_schema_extra`` on every
    generated field (including ``anyOf`` optional fields and OntoGPT prompt annotations).
    Providers such as Anthropic, Bedrock, Azure, and Vertex AI reject ``linkml_meta`` inside
    ``anyOf`` with HTTP 400. Stripping it fixes strict structured output and saves tokens.
    """
    if isinstance(schema, dict):
        return {k: clean_json_schema(v) for k, v in schema.items() if k != "linkml_meta"}
    if isinstance(schema, list):
        return [clean_json_schema(item) for item in schema]
    return schema


_CLEAN_SCHEMA_MODEL_CACHE: dict[type[BaseModel], type[BaseModel]] = {}


def _get_clean_schema_model(model: type[T]) -> type[T]:
    """Return a cached subclass of ``model`` whose ``model_json_schema()`` omits ``linkml_meta``."""
    cached = _CLEAN_SCHEMA_MODEL_CACHE.get(model)
    if cached is not None:
        return cached  # type: ignore[return-value]  # ty: ignore[invalid-explicit-return]  # paired: mypy ignores this line too

    try:
        has_linkml_meta = "linkml_meta" in json.dumps(model.model_json_schema())
    except Exception:
        has_linkml_meta = False

    if not has_linkml_meta:
        _CLEAN_SCHEMA_MODEL_CACHE[model] = model
        return model

    # ty cannot resolve the MRO of a dynamically-parametrized base class.
    class _CleanSchemaModel(model):  # type: ignore[valid-type, misc]  # ty: ignore[shadowed-type-variable, unsupported-base]
        @classmethod
        def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
            cleaned = clean_json_schema(super().model_json_schema(*args, **kwargs))
            if isinstance(cleaned, dict):
                cleaned["title"] = model.__name__
            return cleaned

    _CleanSchemaModel.__name__ = model.__name__
    _CleanSchemaModel.__qualname__ = model.__qualname__
    _CleanSchemaModel.__doc__ = model.__doc__
    _CLEAN_SCHEMA_MODEL_CACHE[model] = _CleanSchemaModel
    return _CleanSchemaModel  # type: ignore[return-value]  # ty: ignore[invalid-explicit-return]  # paired: mypy ignores this line too


def _format_template_value(value: Any) -> str:
    """Render a template variable value cleanly into prompt text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        if all(isinstance(item, (str, int, float, bool)) for item in value):
            return "\n".join(f"- {item}" for item in value)
        return json.dumps(value, indent=2, ensure_ascii=False)
    if isinstance(value, dict):
        return json.dumps(value, indent=2, ensure_ascii=False)
    return str(value)


def extract_json_from_raw(raw: Any) -> str:
    """Extract raw JSON text from an AIMessage, tool call, or raw response object."""
    if raw is None:
        return ""

    if isinstance(raw, str):
        return _strip_think_blocks(raw)

    if isinstance(raw, dict):
        if "tool_calls" in raw and raw["tool_calls"]:
            args = raw["tool_calls"][0].get("args")
            if isinstance(args, dict):
                return json.dumps(args)
            if isinstance(args, str):
                return _strip_think_blocks(args)
        if "content" in raw:
            return extract_json_from_raw(raw["content"])
        return json.dumps(raw)

    if hasattr(raw, "tool_calls") and raw.tool_calls:
        args = raw.tool_calls[0].get("args")
        if isinstance(args, dict):
            return json.dumps(args)
        if isinstance(args, str):
            return _strip_think_blocks(args)

    if hasattr(raw, "content"):
        content = raw.content
        if isinstance(content, list):
            text_parts = [part.get("text", "") if isinstance(part, dict) else str(part) for part in content]
            return _strip_think_blocks("".join(text_parts))
        return _strip_think_blocks(str(content))

    return _strip_think_blocks(str(raw))


def _append_instruction_to_messages(prompt_messages: Any, instruction: str) -> Any:
    """Return a copy of prompt_messages with instruction appended, supporting str and multimodal lists."""
    if isinstance(prompt_messages, list):
        augmented = list(prompt_messages)
        if augmented and hasattr(augmented[-1], "content"):
            last_content = augmented[-1].content
            if isinstance(last_content, str):
                augmented[-1] = HumanMessage(content=last_content + instruction)
            elif isinstance(last_content, list):
                augmented[-1] = HumanMessage(content=[*last_content, {"type": "text", "text": instruction}])
            else:
                augmented.append(HumanMessage(content=instruction))
        else:
            augmented.append(HumanMessage(content=instruction))
        return augmented
    return str(prompt_messages) + instruction


def _is_structured_output_unsupported_error(exc: Exception) -> bool:
    """Heuristic to detect provider runtime rejection of native structured output (including OpenRouter body metadata)."""
    body = getattr(exc, "body", None)
    combined = f"{exc} {body if body is not None else ''}".lower()
    return any(
        token in combined
        for token in (
            "response_format",
            "json_schema",
            "output_config.format.schema",
            "structured output",
            "structured_output",
            "additionalproperties",
            "not supported",
            "unsupported schema",
        )
    )


# ---------------------------------------------------------------------------
# Model Capability Validation
# ---------------------------------------------------------------------------


def validate_model_capabilities(
    llm_identifier: str,
    requires_pdf: bool = False,
    requires_vision: bool = False,
) -> None:
    """Verify that the chosen model supports required modalities via models.dev."""
    validate_llm_capabilities(llm_identifier, requires_pdf=requires_pdf, requires_vision=requires_vision)


# ---------------------------------------------------------------------------
# Low-Level LinkML Extract Function
# ---------------------------------------------------------------------------


async def linkml_extract(
    llm: Any,
    prompt_messages: Any,
    model: type[T],
    max_retries: int = 2,
    fallback_prompt: str | None = None,
) -> T:
    """Extract structured data adhering to a LinkML Pydantic model with fast path and json_repair recovery.

    Fast path: native with_structured_output(model, include_raw=True) returns result['parsed'].
    Recovery path: json_repair in schema mode repairs raw JSON and validates against model.
    Fallback path: for models without native structured output, prompts with JSON schema and repairs.
    """
    runnable = None
    use_native = False
    clean_model = _get_clean_schema_model(model)

    try:
        if hasattr(llm, "with_structured_output"):
            runnable = llm.with_structured_output(clean_model, include_raw=True)
            use_native = True
    except (NotImplementedError, AttributeError, Exception) as exc:
        logger.debug("Native with_structured_output not available ({}): using schema prompt fallback", exc)
        use_native = False

    last_error: Exception | None = None

    for attempt in range(max_retries + 1):
        effective_messages = prompt_messages
        if attempt > 0 and last_error is not None:
            feedback = (
                f"\n\n[Validation feedback from previous attempt: {str(last_error)[:600]}]\n"
                "Please correct the invalid field(s) and adhere strictly to the schema and allowed enum values."
            )
            effective_messages = _append_instruction_to_messages(prompt_messages, feedback)

        try:
            if use_native and runnable is not None:
                result = await runnable.ainvoke(effective_messages)

                # Fast path: check if parsed successfully
                if isinstance(result, dict) and result.get("parsed") is not None:
                    try:
                        parsed_obj = result["parsed"]
                        payload = parsed_obj.model_dump() if isinstance(parsed_obj, BaseModel) else parsed_obj
                        return model.model_validate(payload)
                    except ValidationError as val_err:
                        last_error = val_err
                        logger.warning("Native parsed output failed local revalidation: {}", val_err)
                elif isinstance(result, dict) and result.get("parsing_error") is not None:
                    last_error = result["parsing_error"]
                    logger.debug("Native structured output parsing_error: {}", last_error)

                # Recovery path: parse/repair raw output using json_repair with schema mode
                raw = result.get("raw") if isinstance(result, dict) else result
                raw_json = extract_json_from_raw(raw)

                if raw_json:
                    cleaned_schema = clean_json_schema(model.model_json_schema())
                    repaired = json_repair.repair_json(
                        raw_json,
                        schema=cleaned_schema,
                        return_objects=True,
                    )
                    if isinstance(repaired, dict):
                        return model.model_validate(repaired)
            else:
                # Fallback path for models without with_structured_output
                cleaned_schema = clean_json_schema(model.model_json_schema())
                schema_json = json.dumps(cleaned_schema, indent=2)
                schema_instruction = f"\n\nRespond ONLY with a valid JSON object matching this schema:\n{schema_json}"
                augmented_messages = _append_instruction_to_messages(effective_messages, schema_instruction)

                resp = await llm.ainvoke(augmented_messages)
                raw_json = extract_json_from_raw(resp)

                if raw_json:
                    repaired = json_repair.repair_json(
                        raw_json,
                        schema=cleaned_schema,
                        return_objects=True,
                    )
                    if isinstance(repaired, dict):
                        return model.model_validate(repaired)

        except Exception as exc:
            last_error = exc
            if use_native and _is_structured_output_unsupported_error(exc):
                logger.warning(
                    "Native structured output rejected at runtime for {} ({}); falling back to JSON schema prompt.",
                    model.__name__,
                    exc,
                )
                use_native = False
            else:
                logger.warning(
                    "LinkML extraction attempt {}/{} failed for {}: {}",
                    attempt + 1,
                    max_retries + 1,
                    model.__name__,
                    exc,
                )

        if attempt < max_retries:
            await asyncio.sleep(0.5 * (attempt + 1))

    raise LinkMLExtractionError(
        model_name=model.__name__,
        reason=f"Failed to extract valid {model.__name__} after {max_retries + 1} attempts. Last error: {last_error}",
    )


# Backward-compatibility alias
structured_extract = linkml_extract


def sync_linkml_extract[ModelT: BaseModel](
    llm: Any,
    prompt_messages: Any,
    model: type[ModelT],
    max_retries: int = 2,
    fallback_prompt: str | None = None,
) -> ModelT:
    """Synchronously extract structured data using linkml_extract, safely handling running event loops."""
    from concurrent.futures import ThreadPoolExecutor

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        # No running event loop in current thread
        return asyncio.run(
            linkml_extract(
                llm=llm,
                prompt_messages=prompt_messages,
                model=model,
                max_retries=max_retries,
                fallback_prompt=fallback_prompt,
            )
        )

    # Event loop is running in current thread: delegate to worker thread to avoid loop conflict
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(
            lambda: asyncio.run(
                linkml_extract(
                    llm=llm,
                    prompt_messages=prompt_messages,
                    model=model,
                    max_retries=max_retries,
                    fallback_prompt=fallback_prompt,
                )
            )
        ).result()


run_structured_extract = sync_linkml_extract
run_linkml_extract = sync_linkml_extract
sync_structured_extract = sync_linkml_extract


# ---------------------------------------------------------------------------
# High-Level Processor
# ---------------------------------------------------------------------------


class LinkMLProcessor(Generic[T]):
    """LinkML structured extraction processor using Pydantic models.

    Args:
        model_cls: Required Pydantic BaseModel class for extracted output.
        prompt: Optional prompt template string or Path to prompt markdown file.
        llm: LLM identifier / tag (default: 'default').
        kvstore_id: Optional KV store identifier for caching.
        force: Whether to bypass cache.
        max_retries: Bounded retries on malformed or unparseable output.
        contract: Optional LinkMLContract to enrich prompts with enum glossaries and slot guidance.
        use_configured_llm_cache: Whether to apply the configured ``llm.cache`` method to model calls.
    """

    def __init__(
        self,
        model_cls: type[T],
        prompt: str | Path | None = None,
        llm: str = "default",
        kvstore_id: str | None = None,
        force: bool = False,
        max_retries: int = 2,
        contract: LinkMLContract | None = None,
        use_configured_llm_cache: bool = False,
    ) -> None:
        if not (isinstance(model_cls, type) and issubclass(model_cls, BaseModel)):
            raise TypeError(f"model_cls must be a Pydantic BaseModel subclass, got {model_cls}")

        self.model_cls = model_cls
        self.llm = llm
        self.kvstore_id = kvstore_id
        self.force = force
        self.max_retries = max_retries
        self.contract = contract
        self.use_configured_llm_cache = use_configured_llm_cache

        self._prompt_template = self._load_prompt_template(prompt)

    @staticmethod
    def _load_prompt_template(prompt: str | Path | None) -> str:
        if prompt is None:
            return ""
        if isinstance(prompt, Path) or (isinstance(prompt, str) and "\n" not in prompt and len(prompt) < 1024):
            try:
                prompt_path = str(prompt)
                if prompt_path.startswith("package:") or "${" in prompt_path:
                    from genai_tk.config_mgmt.file_patterns import resolve_config_path

                    prompt_path = resolve_config_path(prompt_path)
                p = Path(prompt_path).expanduser()
                if p.is_file():
                    return p.read_text(encoding="utf-8")
            except OSError:
                pass
        return str(prompt)

    def _render_prompt(
        self,
        document_content: str = "",
        template_vars: dict[str, Any] | None = None,
    ) -> str:
        """Render the extraction prompt including template variables, document text, and LinkML glossary/guidance."""
        base = self._prompt_template or "Extract structured data from the document:\n\n{{ document }}"
        rendered = base

        # 1. Substitute named template variables (e.g. {{ opportunity_id }}, {{ category }}, {{ ru_list }})
        if template_vars:
            for key, raw_val in template_vars.items():
                formatted_val = _format_template_value(raw_val)
                pattern = re.compile(r"\{\{\s*" + re.escape(key) + r"\s*\}\}")

                def _substitute(_match: re.Match[str], _value: str = formatted_val) -> str:
                    return _value

                rendered = pattern.sub(_substitute, rendered)
                single_brace = f"{{{key}}}"
                if single_brace in rendered:
                    rendered = rendered.replace(single_brace, formatted_val)

        # 2. Substitute primary document content if provided
        doc_substituted = False
        for token in (
            "{{ document }}",
            "{{document}}",
            "{{ document_text }}",
            "{{ content }}",
            "{document}",
            "{content}",
        ):
            if token in rendered:
                rendered = rendered.replace(token, document_content)
                doc_substituted = True
                break

        if not doc_substituted and document_content:
            rendered = f"{rendered}\n\nDocument:\n{document_content}"

        if self.contract is not None:
            guidance = self.contract.get_slot_prompt_guidance(self.model_cls.__name__)
            if guidance:
                rendered += f"\n\n{guidance}"

            glossary = self.contract.get_enum_glossary(root_class=self.model_cls.__name__)
            if glossary:
                rendered += f"\n\n{glossary}"

        return rendered

    @staticmethod
    def _build_cache_key(document_id: str, template_vars: dict[str, Any] | None) -> str:
        if not template_vars:
            return document_id
        from genai_tk.utils.hashing import buffer_digest

        canonical = json.dumps(template_vars, sort_keys=True, default=str, ensure_ascii=False).encode("utf-8")
        return f"{document_id}:{buffer_digest(canonical)[:12]}"

    async def aextract(
        self,
        document_id: str,
        content: str | Path | bytes = "",
        is_pdf: bool = False,
        template_vars: dict[str, Any] | None = None,
    ) -> T:
        """Asynchronously extract structured data from a single document or parameterized context."""
        from genai_tk.utils.pydantic_utils.kv_store import PydanticStore

        cache_key = self._build_cache_key(document_id, template_vars)
        if self.kvstore_id and not self.force:
            # NOTE: the pydantic-mypy plugin discards the generic parameter,
            # so ``load_object`` is seen as returning ``None``.
            cached: T | None = await PydanticStore(kvstore_id=self.kvstore_id, model=self.model_cls).load_object(
                cache_key
            )  # type: ignore[func-returns-value]
            if cached is not None:
                logger.debug("Loaded cached extraction for '{}'", cache_key)
                return cached

        cache_method = None
        if self.use_configured_llm_cache:
            from genai_tk.config_mgmt.config_mngr import global_config

            cache_method = global_config().get_str("llm.cache", "no_cache") or "no_cache"
        factory = LlmFactory(llm=self.llm, cache=cache_method)

        if is_pdf:
            factory.validate_capabilities(requires_pdf=True)
            doc_text = f"[Attached PDF: {document_id}]"
        else:
            if isinstance(content, Path):
                doc_text = content.read_text(encoding="utf-8")
            elif isinstance(content, bytes):
                doc_text = content.decode("utf-8", errors="replace")
            else:
                doc_text = str(content)

        rendered_prompt = self._render_prompt(doc_text, template_vars=template_vars)
        llm_instance = factory.get()

        if is_pdf:
            messages = [
                factory.create_pdf_message(
                    prompt=rendered_prompt,
                    pdf=content,
                    filename=document_id,
                )
            ]
        else:
            messages = [HumanMessage(content=rendered_prompt)]

        scope_cm: Any = None
        try:
            import nemo_relay

            scope_cm = nemo_relay.scope.scope(
                name=f"linkml.{self.model_cls.__name__}",
                scope_type=nemo_relay.ScopeType.Function,
                input={"document_id": document_id, "model": self.model_cls.__name__},
                metadata={"llm": self.llm},
            )
            scope_cm.__enter__()
        except Exception as exc:  # noqa: BLE001 - tracing must never fail extraction
            logger.debug("LinkML tracing scope unavailable: {}: {}", type(exc).__name__, exc)
            scope_cm = None

        try:
            result = await linkml_extract(
                llm=llm_instance,
                prompt_messages=messages,
                model=self.model_cls,
                max_retries=self.max_retries,
            )
        finally:
            if scope_cm is not None:
                import sys

                exc_info = sys.exc_info()
                try:
                    scope_cm.__exit__(*exc_info) if exc_info[0] is not None else scope_cm.__exit__(None, None, None)
                except Exception as close_exc:  # noqa: BLE001 - concurrent async scopes may close out of LIFO order
                    logger.debug("LinkML tracing scope close skipped: {}: {}", type(close_exc).__name__, close_exc)

        if self.kvstore_id:
            await PydanticStore(kvstore_id=self.kvstore_id, model=self.model_cls).save_obj(cache_key, result)

        return result

    def extract(
        self,
        document_id: str,
        content: str | Path | bytes = "",
        is_pdf: bool = False,
        template_vars: dict[str, Any] | None = None,
    ) -> T:
        """Synchronous extraction for a single document or parameterized context."""
        try:
            return asyncio.run(self.aextract(document_id, content, is_pdf=is_pdf, template_vars=template_vars))
        except RuntimeError:
            import nest_asyncio

            nest_asyncio.apply()
            loop = asyncio.get_running_loop()
            return loop.run_until_complete(
                self.aextract(document_id, content, is_pdf=is_pdf, template_vars=template_vars)
            )

    def analyze_document(self, document_id: str, markdown: str) -> T:
        """Compatibility method for document analysis."""
        return self.extract(document_id, markdown, is_pdf=False)

    async def abatch_analyze_documents(
        self,
        document_ids: list[str],
        contents: list[str | Path],
    ) -> list[T]:
        """Process multiple documents concurrently."""
        tasks = [
            self.aextract(
                doc_id,
                content,
                is_pdf=str(content).lower().endswith(".pdf") if isinstance(content, (str, Path)) else False,
            )
            for doc_id, content in zip(document_ids, contents, strict=True)
        ]

        raw_results = await asyncio.gather(*tasks, return_exceptions=True)
        successful: list[T] = []

        for doc_id, res in zip(document_ids, raw_results, strict=True):
            if isinstance(res, Exception):
                logger.error("Failed to extract document '{}': {}", doc_id, res)
            elif isinstance(res, self.model_cls):
                successful.append(res)

        return successful


# Backward-compatibility alias
PydanticStructuredProcessor = LinkMLProcessor

__all__ = [
    "LinkMLProcessor",
    "PydanticStructuredProcessor",
    "linkml_extract",
    "structured_extract",
    "sync_linkml_extract",
    "sync_structured_extract",
    "run_linkml_extract",
    "run_structured_extract",
    "clean_json_schema",
    "validate_model_capabilities",
    "extract_json_from_raw",
    "ModelCapabilityError",
    "LinkMLExtractionError",
    "StructuredExtractionError",
]
