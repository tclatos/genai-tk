"""Unit tests for PydanticStructuredProcessor and structured_extract."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage

try:
    from genai_tk.extra.structured.exceptions import (
        LinkMLExtractionError,
        ModelCapabilityError,
        StructuredExtractionError,
    )
    from genai_tk.extra.structured.linkml_contract import LinkMLContract
    from genai_tk.extra.structured.linkml_processor import (
        LinkMLProcessor,
        PydanticStructuredProcessor,
        extract_json_from_raw,
        linkml_extract,
        structured_extract,
        validate_model_capabilities,
    )
except ImportError:
    pytest.skip("linkml feature not installed", allow_module_level=True)

from tests.generated.resume import Resume

RESUME_SCHEMA = Path(__file__).parent.parent.parent / "linkml_src" / "resume.yaml"
PROMPT_FILE = Path(__file__).parent.parent.parent / "prompts" / "resume.md"


# ---------------------------------------------------------------------------
# Backward-compatibility alias tests
# ---------------------------------------------------------------------------


def test_backward_compat_aliases() -> None:
    assert PydanticStructuredProcessor is LinkMLProcessor
    assert structured_extract is linkml_extract
    assert StructuredExtractionError is LinkMLExtractionError


# ---------------------------------------------------------------------------
# extract_json_from_raw tests
# ---------------------------------------------------------------------------


def test_extract_json_from_raw_string() -> None:
    assert extract_json_from_raw('{"a": 1}') == '{"a": 1}'
    assert extract_json_from_raw("") == ""


def test_extract_json_from_raw_ai_message() -> None:
    msg = AIMessage(content='{"name": "Alice"}')
    assert extract_json_from_raw(msg) == '{"name": "Alice"}'


def test_extract_json_from_raw_tool_calls() -> None:
    msg = AIMessage(content="", tool_calls=[{"name": "Resume", "args": {"name": "Bob"}, "id": "call_1"}])
    assert extract_json_from_raw(msg) == '{"name": "Bob"}'


def test_extract_json_from_raw_multipart_content() -> None:
    msg = AIMessage(content=[{"type": "text", "text": '{"skills":'}, {"type": "text", "text": ' ["Rust"]}'}])
    assert extract_json_from_raw(msg) == '{"skills": ["Rust"]}'


def test_extract_json_from_raw_strips_think_blocks() -> None:
    msg = AIMessage(content='<think>Let me analyze this carefully...</think>\n{"name": "Alice"}')
    assert extract_json_from_raw(msg) == '{"name": "Alice"}'


@pytest.mark.asyncio
async def test_structured_extract_runtime_fallback_on_provider_rejection() -> None:
    llm = MagicMock()
    runnable = MagicMock()
    # Native structured output fails at runtime with a response_format rejection
    runnable.ainvoke = AsyncMock(side_effect=RuntimeError("400 response_format json_schema not supported"))
    llm.with_structured_output.return_value = runnable

    json_response = (
        '{"name": "Grace Hopper", "email": "grace@navy.mil", "experience": ["Admiral"], "skills": ["COBOL"]}'
    )
    llm.ainvoke = AsyncMock(return_value=AIMessage(content=json_response))

    res = await linkml_extract(llm, "Extract resume", Resume, max_retries=1)
    assert isinstance(res, Resume)
    assert res.name == "Grace Hopper"
    assert llm.ainvoke.await_count == 1


@pytest.mark.asyncio
async def test_structured_extract_retry_includes_validation_feedback() -> None:
    llm = MagicMock()
    runnable = MagicMock()
    # First attempt returns invalid payload (missing required email); second attempt succeeds
    runnable.ainvoke = AsyncMock(
        side_effect=[
            {
                "parsed": None,
                "raw": AIMessage(content='{"name": "Alan"}'),
                "parsing_error": ValueError("email required"),
            },
            {
                "parsed": {
                    "name": "Alan Turing",
                    "email": "alan@bletchley.uk",
                    "experience": ["Cryptanalyst"],
                    "skills": ["Math"],
                },
                "raw": AIMessage(content="ok"),
            },
        ]
    )
    llm.with_structured_output.return_value = runnable

    res = await linkml_extract(llm, "Extract resume", Resume, max_retries=2)
    assert res.name == "Alan Turing"
    assert runnable.ainvoke.await_count == 2
    second_call_prompt = runnable.ainvoke.call_args_list[1].args[0]
    assert "Validation feedback from previous attempt" in str(second_call_prompt)


@pytest.mark.asyncio
async def test_structured_extract_fallback_preserves_multimodal_blocks() -> None:
    from langchain_core.messages import HumanMessage

    llm = MagicMock()
    llm.with_structured_output.side_effect = NotImplementedError("No native structured output")
    json_response = '{"name": "Ada", "email": "ada@example.com", "experience": [], "skills": ["Engines"]}'
    llm.ainvoke = AsyncMock(return_value=AIMessage(content=json_response))

    multimodal_msgs = [
        HumanMessage(content=[{"type": "text", "text": "Extract"}, {"type": "file", "file": {"filename": "a.pdf"}}])
    ]
    res = await linkml_extract(llm, multimodal_msgs, Resume, max_retries=0)
    assert res.name == "Ada"
    sent_msgs = llm.ainvoke.call_args.args[0]
    assert isinstance(sent_msgs[0].content, list)
    assert len(sent_msgs[0].content) == 3
    assert "Respond ONLY with a valid JSON object" in sent_msgs[0].content[-1]["text"]


# ---------------------------------------------------------------------------
# structured_extract tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_structured_extract_fast_path() -> None:
    llm = MagicMock()
    runnable = MagicMock()
    runnable.ainvoke = AsyncMock(
        return_value={
            "parsed": {
                "name": "Jane Doe",
                "email": "jane@example.com",
                "experience": ["5 years backend dev"],
                "skills": ["Python", "FastAPI"],
            },
            "raw": AIMessage(content="ignored"),
        }
    )
    llm.with_structured_output.return_value = runnable

    res = await linkml_extract(llm, "Extract resume", Resume)
    assert isinstance(res, Resume)
    assert res.name == "Jane Doe"
    assert res.email == "jane@example.com"
    assert "Python" in res.skills  # ty: ignore[unsupported-operator]


@pytest.mark.asyncio
async def test_structured_extract_recovery_path_via_json_repair() -> None:
    llm = MagicMock()
    runnable = MagicMock()
    # Parsed failed (None), but raw has truncated JSON that json_repair can salvage
    truncated_json = (
        '{"name": "John Doe", "email": "john@example.com", "experience": ["Founder"], "skills": ["Rust", "C++"'
    )
    runnable.ainvoke = AsyncMock(
        return_value={
            "parsed": None,
            "raw": AIMessage(content=truncated_json),
        }
    )
    llm.with_structured_output.return_value = runnable

    res = await linkml_extract(llm, "Extract resume", Resume)
    assert isinstance(res, Resume)
    assert res.name == "John Doe"
    assert res.email == "john@example.com"
    assert "Rust" in res.skills  # ty: ignore[unsupported-operator]


@pytest.mark.asyncio
async def test_structured_extract_fallback_when_with_structured_output_not_implemented() -> None:
    llm = MagicMock()
    llm.with_structured_output.side_effect = NotImplementedError("Structured output not supported")
    json_response = (
        '{"name": "Sam Smith", "email": "sam@example.com", "experience": ["DevOps"], "skills": ["Kubernetes"]}'
    )
    llm.ainvoke = AsyncMock(return_value=AIMessage(content=json_response))

    res = await linkml_extract(llm, "Extract resume", Resume)
    assert isinstance(res, Resume)
    assert res.name == "Sam Smith"
    assert "Kubernetes" in res.skills  # ty: ignore[unsupported-operator]


@pytest.mark.asyncio
async def test_structured_extract_exhausts_retries_and_raises() -> None:
    llm = MagicMock()
    runnable = MagicMock()
    runnable.ainvoke = AsyncMock(
        return_value={
            "parsed": None,
            "raw": AIMessage(content="Total garbage that cannot produce a resume"),
        }
    )
    llm.with_structured_output.return_value = runnable

    with pytest.raises(LinkMLExtractionError) as exc_info:
        await linkml_extract(llm, "prompt", Resume, max_retries=1)
    assert "Failed to extract valid Resume" in str(exc_info.value)


# ---------------------------------------------------------------------------
# Capability validation tests
# ---------------------------------------------------------------------------


def test_validate_model_capabilities_text_only_rejects_pdf() -> None:
    with pytest.raises(ModelCapabilityError) as exc_info:
        validate_model_capabilities("gpt-3.5-turbo@openai", requires_pdf=True)
    assert "lacks required capability 'pdf'" in str(exc_info.value)


def test_validate_model_capabilities_unknown_model_graceful() -> None:
    # If model is not in models.dev, it logs debug and allows execution
    validate_model_capabilities("custom-internal-model@custom", requires_pdf=True)


# ---------------------------------------------------------------------------
# LinkMLProcessor tests
# ---------------------------------------------------------------------------


def test_processor_initialization_requires_base_model() -> None:
    class NotAModel:
        pass

    with pytest.raises(TypeError):
        LinkMLProcessor(model_cls=NotAModel)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]  # paired: mypy ignores this line too


def test_processor_prompt_rendering_with_contract() -> None:
    contract = LinkMLContract(
        RESUME_SCHEMA,
        root_class="Resume",
        generated_module="tests.generated.resume",
    )
    processor = LinkMLProcessor(
        model_cls=Resume,
        prompt="Candidate text:\n{{ document }}",
        contract=contract,
    )
    rendered = processor._render_prompt("John Smith text")
    assert "Candidate text:\nJohn Smith text" in rendered
    assert "### Field Extraction Guidance" in rendered
    assert "Full name of the candidate" in rendered


@pytest.mark.asyncio
async def test_processor_abatch_analyze_documents(monkeypatch: pytest.MonkeyPatch) -> None:
    processor = LinkMLProcessor(model_cls=Resume, prompt=PROMPT_FILE)

    fake_resume = Resume(
        name="Alice",
        email="alice@example.com",
        experience=["Eng"],
        skills=["Python"],
    )

    async def fake_aextract(doc_id: str, content: str | Path | bytes, is_pdf: bool = False) -> Resume:
        return fake_resume

    monkeypatch.setattr(processor, "aextract", fake_aextract)

    results = await processor.abatch_analyze_documents(
        document_ids=["doc1", "doc2"],
        contents=["content 1", "content 2"],
    )
    assert len(results) == 2
    assert results[0].name == "Alice"
    assert results[1].name == "Alice"


@pytest.mark.asyncio
async def test_processor_opt_in_uses_configured_llm_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    import genai_tk.extra.structured.linkml_processor as processor_module

    cache_reads: list[str] = []
    factory_calls: list[dict[str, object]] = []

    class ConfigStub:
        def get_str(self, key: str, default: str | None = None) -> str:
            cache_reads.append(key)
            return "sqlite"

    class FactoryStub:
        def __init__(self, **kwargs: object) -> None:
            factory_calls.append(kwargs)

        def get(self) -> MagicMock:
            return MagicMock()

    result = Resume(name="Alice", email="alice@example.com", experience=[], skills=[])
    monkeypatch.setattr("genai_tk.config_mgmt.config_mngr.global_config", lambda: ConfigStub())
    monkeypatch.setattr(processor_module, "LlmFactory", FactoryStub)
    monkeypatch.setattr(processor_module, "linkml_extract", AsyncMock(return_value=result))

    configured_processor = LinkMLProcessor(model_cls=Resume, use_configured_llm_cache=True)
    default_processor = LinkMLProcessor(model_cls=Resume)
    await configured_processor.aextract("configured-doc", "content")
    await default_processor.aextract("default-doc", "content")

    assert cache_reads == ["llm.cache"]
    assert factory_calls == [
        {"llm": "default", "cache": "sqlite"},
        {"llm": "default", "cache": None},
    ]


def test_processor_template_vars_and_clean_json_schema() -> None:
    from genai_tk.extra.structured.linkml_processor import clean_json_schema

    processor = LinkMLProcessor(
        model_cls=Resume,
        prompt="Opportunity: {{ opportunity_id }}\nCategory: {{category}}\nRUs:\n{{ ru_list }}\n\n---\n{{ sections_content }}",
    )
    rendered = processor._render_prompt(
        "",
        template_vars={
            "opportunity_id": "alko",
            "category": "sla",
            "ru_list": ["Service Desk", "SCCM"],
            "sections_content": "Section 1: 24/7 support",
        },
    )
    assert "Opportunity: alko" in rendered
    assert "Category: sla" in rendered
    assert "- Service Desk\n- SCCM" in rendered
    assert "Section 1: 24/7 support" in rendered
    assert "\n\nDocument:\n" not in rendered

    # Cache keys differentiate distinct template_vars
    k1 = processor._build_cache_key("alko", {"category": "sla"})
    k2 = processor._build_cache_key("alko", {"category": "scope"})
    assert k1 != k2
    assert processor._build_cache_key("alko", None) == "alko"

    # clean_json_schema strips linkml_meta recursively
    raw_schema = Resume.model_json_schema()
    assert "linkml_meta" in str(raw_schema)
    cleaned = clean_json_schema(raw_schema)
    assert "linkml_meta" not in str(cleaned)


def test_sync_linkml_extract_fast_path() -> None:
    from genai_tk.extra.structured.linkml_processor import sync_linkml_extract

    llm = MagicMock()
    runnable = MagicMock()
    runnable.ainvoke = AsyncMock(
        return_value={
            "parsed": {
                "name": "Bob Smith",
                "email": "bob@example.com",
                "experience": ["3 years lead dev"],
                "skills": ["Python", "Go"],
            },
            "raw": AIMessage(content="ignored"),
        }
    )
    llm.with_structured_output.return_value = runnable

    res = sync_linkml_extract(llm, "Extract resume", Resume)
    assert isinstance(res, Resume)
    assert res.name == "Bob Smith"
    assert res.email == "bob@example.com"


@pytest.mark.asyncio
async def test_linkml_extract_strips_linkml_meta_from_native_structured_output_model() -> None:
    """Ensure with_structured_output receives a model whose JSON Schema omits linkml_meta (Anthropic/Bedrock/Vertex fix)."""
    from pydantic import BaseModel

    captured_models: list[type[BaseModel]] = []
    llm = MagicMock()

    def _capture_with_structured_output(model_arg: type[BaseModel], include_raw: bool = True) -> MagicMock:
        captured_models.append(model_arg)
        runnable = MagicMock()
        runnable.ainvoke = AsyncMock(
            return_value={
                "parsed": {
                    "name": "Ada Lovelace",
                    "email": "ada@example.com",
                    "experience": ["Analytical Engine"],
                    "skills": ["Mathematics"],
                },
                "raw": AIMessage(content="{}"),
                "parsing_error": None,
            }
        )
        return runnable

    llm.with_structured_output.side_effect = _capture_with_structured_output

    res = await linkml_extract(llm, "Extract resume", Resume)
    assert isinstance(res, Resume)
    assert res.name == "Ada Lovelace"
    assert len(captured_models) == 1
    sent_schema = captured_models[0].model_json_schema()
    assert "linkml_meta" not in str(sent_schema)
    assert sent_schema["title"] == "Resume"


@pytest.mark.asyncio
async def test_abatch_analyze_documents_concurrent_relay_scopes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Concurrent aextract calls via abatch_analyze_documents must not fail when NeMo Relay scopes close out of LIFO order."""
    import asyncio
    from unittest.mock import patch

    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    payload_1 = '{"name": "Ada", "email": "ada@example.com", "experience": ["Math"], "skills": ["Engines"]}'
    payload_2 = '{"name": "Grace", "email": "grace@example.com", "experience": ["Navy"], "skills": ["Compilers"]}'
    responses = [payload_1, payload_2]

    class _DelayedFakeChat(FakeListChatModel):
        async def ainvoke(self, input, config=None, **kwargs):  # type: ignore[override]
            await asyncio.sleep(0.01)
            return await super().ainvoke(input, config=config, **kwargs)

    def _fake_get(self):  # type: ignore[no-untyped-def]
        return _DelayedFakeChat(responses=[responses.pop(0)])

    processor = LinkMLProcessor(model_cls=Resume, llm="parrot_local@fake")
    with patch("genai_tk.extra.structured.linkml_processor.LlmFactory.get", _fake_get):
        results = await processor.abatch_analyze_documents(
            document_ids=["doc_1", "doc_2"],
            contents=["Ada resume", "Grace resume"],
        )

    assert [r.name for r in results] == ["Ada", "Grace"]
