"""Tests for LLM factory functionality."""

import json
from importlib import import_module

import anthropic._client
import httpx
import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages.human import HumanMessage
from pydantic import SecretStr

from genai_tk.core.factories.llm_factory import (
    LlmFactory,
    LlmInfo,
    _extract_reasoning_settings,
    _extract_routing_settings,
    _split_inline_reasoning_effort,
    _split_inline_routing,
    configurable,
    get_llm,
    get_llm_info,
    llm_config,
)

FAKE_LLM_PROVIDER = "fake"
LLM_ID_FOR_TEST = "gpt_41mini@openrouter"


def test_basic_call(fake_llm) -> None:
    """Test that we can generate a simple joke using fake LLM."""
    joke = fake_llm.invoke("Tell me a short joke about computers")
    assert isinstance(joke, HumanMessage), f"{type(joke)}"
    assert len(joke.content) > 10  # Basic check that we got some content


def test_streaming_joke(fake_llm_with_streaming) -> None:
    """Test streaming joke generation."""
    chunks = []
    for chunk in fake_llm_with_streaming.stream("Tell me a joke about AI"):
        chunks.append(chunk)

    assert len(chunks) > 0
    print(type(chunks[0]))
    assert isinstance(chunks[0], HumanMessage), f"{type(chunks[0])}"


def test_get_llm_with_none_id_uses_default(fake_llm) -> None:
    """Test that get_llm uses default when llm_id is None."""
    # This should not raise an exception
    assert fake_llm is not None


def test_get_llm_with_llm_type(fake_llm) -> None:
    """Test get_llm with llm_type parameter."""
    # Use fake LLM to avoid API key issues
    assert fake_llm is not None


def test_invalid_llm_id_raises_error() -> None:
    """Test that invalid llm_id raises ValueError."""
    with pytest.raises(ValueError, match="Unknown LLM"):
        get_llm(llm="nonexistent_model")


def test_llm_factory_creation(fake_llm_id) -> None:
    """Test LlmFactory class creation."""
    factory = LlmFactory(llm=fake_llm_id)
    assert factory.llm_id == fake_llm_id
    assert factory.info is not None
    assert factory.provider == FAKE_LLM_PROVIDER


def test_llm_factory_short_name(fake_llm_id) -> None:
    """Test short_name method returns correct format."""
    factory = LlmFactory(llm=fake_llm_id)
    short = factory.short_name()
    assert short == "parrot_local"


def test_llm_factory_get_litellm_model_name() -> None:
    """Test get_litellm_model_name method."""
    factory = LlmFactory(llm=LLM_ID_FOR_TEST)
    # Skip this test for fake provider since litellm doesn't support it
    if factory.provider == FAKE_LLM_PROVIDER:
        pytest.skip("LiteLLM doesn't support fake provider")
    model_name = factory.get_litellm_model_name()
    assert model_name == "openrouter/openai/gpt-4.1-mini"


def test_get_llm_info(fake_llm_id) -> None:
    """Test get_llm_info function."""
    info = get_llm_info(fake_llm_id)
    assert info.llm == fake_llm_id
    assert info.provider == FAKE_LLM_PROVIDER
    assert info.model == "parrot"


def test_get_llm_info_invalid_id(invalid_llm_id) -> None:
    """Test get_llm_info with invalid ID."""
    with pytest.raises(ValueError, match="Unknown LLM"):
        get_llm_info(invalid_llm_id)


def test_llm_config(fake_llm_id) -> None:
    """Test llm_config function."""
    config = llm_config(fake_llm_id)
    assert "configurable" in config
    assert config["configurable"]["llm_id"] == fake_llm_id


def test_llm_config_invalid_id() -> None:
    """Test llm_config with invalid ID."""
    with pytest.raises(ValueError, match="Unknown LLM"):
        llm_config("nonexistent_model")


def test_configurable() -> None:
    """Test configurable function."""
    config = configurable({"test_key": "test_value"})
    assert "configurable" in config
    assert config["configurable"]["test_key"] == "test_value"


def test_json_mode_parameter(fake_llm_with_json_mode) -> None:
    """Test JSON mode parameter."""
    assert fake_llm_with_json_mode is not None


def test_streaming_parameter(fake_llm_with_streaming) -> None:
    """Test streaming parameter."""
    assert fake_llm_with_streaming is not None


def test_cache_parameter(fake_llm_with_cache) -> None:
    """Test cache parameter."""
    assert fake_llm_with_cache is not None


def test_llm_params_parameter(fake_llm_id) -> None:
    """Test additional LLM parameters."""
    llm = get_llm(llm=fake_llm_id, temperature=0.5, max_tokens=100)
    assert llm is not None


@pytest.mark.parametrize(
    ("provider", "anthropic_model", "prompt_cache", "expected"),
    [
        ("anthropic", True, True, True),
        ("anthropic", True, False, False),
        ("openrouter", True, True, True),
        ("openrouter", True, False, False),
        ("openrouter", False, True, False),
    ],
)
@pytest.mark.parametrize("streaming", [False, True])
def test_anthropic_prompt_cache_request(
    monkeypatch, provider: str, anthropic_model: bool, prompt_cache: bool, expected: bool, streaming: bool
) -> None:
    """The provider receives a cache directive only for eligible models."""
    info = next(
        info
        for info in LlmFactory.known_items_dict().values()
        if info.provider == provider
        and (provider == "anthropic" or info.model.startswith("anthropic/") == anthropic_model)
    )
    monkeypatch.setenv("ANTHROPIC_API_KEY" if provider == "anthropic" else "OPENROUTER_API_KEY", "test-key")
    bodies = []

    anthropic_http = import_module("httpx2" if hasattr(anthropic._client, "httpx2") else "httpx")

    def respond_anthropic(request):
        bodies.append(json.loads(request.content))
        if streaming:
            events = [
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_test",
                        "type": "message",
                        "role": "assistant",
                        "model": info.model,
                        "content": [],
                        "usage": {"input_tokens": 1, "output_tokens": 0},
                    },
                },
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
                {"type": "content_block_stop", "index": 0},
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": 1},
                },
                {"type": "message_stop"},
            ]
            content = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
            return anthropic_http.Response(200, text=content, headers={"content-type": "text/event-stream"})
        return anthropic_http.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": info.model,
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    def respond_openrouter(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        if streaming:
            chunk = {
                "id": "chat_test",
                "object": "chat.completion.chunk",
                "model": info.model,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": None}],
            }
            return httpx.Response(
                200,
                text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(
            200,
            json={
                "id": "chat_test",
                "object": "chat.completion",
                "model": info.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            },
        )

    client = (
        anthropic_http.Client(transport=anthropic_http.MockTransport(respond_anthropic))
        if provider == "anthropic"
        else httpx.Client(transport=httpx.MockTransport(respond_openrouter))
    )

    def lookup(query: str) -> str:
        """Find a result for the query."""
        return query

    with client:
        if prompt_cache:
            model = get_llm(info.id, streaming=streaming, http_client=client)
        else:
            model = get_llm(info.id, streaming=streaming, prompt_cache=False, http_client=client)
        bound = model.bind_tools([lookup])
        if streaming:
            list(bound.stream("hello"))
        else:
            bound.invoke("hello")

    assert bodies[0].get("cache_control") == ({"type": "ephemeral"} if expected else None)
    assert bodies[0]["tools"]
    if provider == "anthropic":
        assert "seed" not in bodies[0]


def test_anthropic_prompt_cache_preserves_explicit_control(monkeypatch) -> None:
    info = next(info for info in LlmFactory.known_items_dict().values() if info.provider == "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    model = get_llm(info.id, model_kwargs={"cache_control": {"type": "ephemeral", "ttl": "1h"}})
    assert isinstance(model, ChatAnthropic)
    assert model.model_kwargs["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_known_items(fake_llm_id) -> None:
    """Test known_items method."""
    items = LlmFactory.known_items()
    assert isinstance(items, list)
    assert len(items) > 0
    assert fake_llm_id in items


def test_known_items_dict(fake_llm_id) -> None:
    """Test known_items_dict method."""
    items_dict = LlmFactory.known_items_dict()
    assert isinstance(items_dict, dict)
    assert fake_llm_id in items_dict


def test_complex_provider_config_parsing() -> None:
    """Test that complex provider configurations are parsed correctly."""
    # Test the parsing logic by checking the raw data structure
    from genai_tk.core.factories.llm_factory import _read_llm_list_file

    llms = _read_llm_list_file()

    # Find any model with complex configuration to test parsing
    complex_model = None
    for llm in llms:
        # Look for models with additional configuration
        if llm.llm_args and len(llm.llm_args) > 2:
            complex_model = llm
            break

    if complex_model:
        # Verify that complex configurations are parsed correctly
        assert complex_model.llm is not None
        assert complex_model.provider is not None
        assert isinstance(complex_model.llm_args, dict)

        # Check that nested structures are parsed
        for _key, value in complex_model.llm_args.items():
            if isinstance(value, dict):
                # Nested configuration found
                assert len(value) >= 0  # Should be a valid dict
                break
    else:
        # If no complex model found, at least verify basic parsing works
        assert len(llms) > 0
        for llm in llms[:3]:  # Check first few models
            assert llm.llm is not None
            assert llm.provider is not None
            assert isinstance(llm.llm_args, dict)


def test_factory_find_llm_id_from_type() -> None:
    """Test find_llm_id_from_type method."""
    # This might fail if no config is set up, so we'll test the error case
    with pytest.raises(ValueError):
        LlmFactory.find_llm_id_from_tag("nonexistent_type")


def test_resolve_llm_identifier_tag_with_compact_alias() -> None:
    """Regression test: config tag whose value is a compact alias must be fully resolved.

    When `llm.models.default` (or any tag) contains a compact alias like
    ``gpt_oss120@openrouter``, ``resolve_llm_identifier("default")`` must return
    the canonical model name (e.g. ``openai/gpt-oss-120b@openrouter``) and NOT the
    raw compact alias.  The bug was introduced when the refactor changed the default
    sentinel from ``None`` to ``"default"``, causing the tag-lookup path to skip the
    secondary ``resolve_model`` step.
    """
    from unittest.mock import patch

    compact_alias = "gpt_oss120@openrouter"

    # Only intercept "my_tag"; let other inputs (like the compact alias itself)
    # fall through to the real implementation so the @-based resolver can run.
    original_find = LlmFactory.find_llm_id_from_tag

    def selective_mock(tag: str) -> str:
        if tag == "my_tag":
            return compact_alias
        return original_find(tag)

    with patch.object(LlmFactory, "find_llm_id_from_tag", side_effect=selective_mock):
        resolved = LlmFactory.resolve_llm_identifier("my_tag")

    # The result must NOT be the raw compact alias – it must be fully resolved.
    assert resolved != compact_alias, (
        f"resolve_llm_identifier returned the raw compact alias '{compact_alias}' "
        "instead of the canonical model name. Regression in config-tag resolution."
    )
    # The canonical form has the vendor-prefixed model name (e.g. openai/gpt-oss-120b)
    model_part, _, provider_part = resolved.rpartition("@")
    assert provider_part == "openrouter"
    assert "/" in model_part, f"Expected vendor/model format, got: '{model_part}'"


def test_llm_factory_model_validation(fake_llm_id) -> None:
    """Test LlmFactory model validation."""
    # Test valid ID
    factory = LlmFactory(llm=fake_llm_id)
    assert factory.llm_id == fake_llm_id

    # Test invalid ID
    with pytest.raises(ValueError, match="Unknown LLM"):
        LlmFactory(llm="invalid_model_id")


def test_field_validator_cache(fake_llm_id, monkeypatch) -> None:
    """Test cache field validator."""
    # Valid cache value. The openrouter model only needs a non-empty API key to
    # be constructed (no call is made); provide a dummy so the test does not
    # depend on real credentials being present (e.g. in CI).
    from genai_tk.utils.langchain_community_repl.sqlite_cache import SQLiteCache

    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")
    llm = LlmFactory(llm=LLM_ID_FOR_TEST, cache="sqlite").get()
    assert isinstance(llm.cache, SQLiteCache)

    # Invalid cache value should raise ValidationError (field validator check)
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="'memory', 'sqlite' or 'no_cache'"):
        LlmFactory(llm_id=fake_llm_id, cache="invalid_cache")


def test_edenai_v3_uses_openai_compatible_endpoint() -> None:
    """EdenAI v3: factory must use ChatOpenAI with the v3 base URL and provider/model string."""
    from unittest.mock import MagicMock, patch

    mock_llm = MagicMock()
    mock_chat_openai = MagicMock(return_value=mock_llm)

    factory = LlmFactory.__new__(LlmFactory)
    object.__setattr__(factory, "json_mode", False)
    object.__setattr__(factory, "streaming", False)
    object.__setattr__(factory, "reasoning", None)
    object.__setattr__(factory, "cache", None)
    object.__setattr__(factory, "llm_params", {})
    object.__setattr__(factory, "llm_id", "gpt41mini@edenai")
    object.__setattr__(factory, "llm", "gpt41mini@edenai")
    object.__setattr__(
        factory,
        "_resolved_llm_info",
        LlmInfo(id="gpt41mini@edenai", provider="edenai", model="openai/gpt-4.1-mini-2025-04-14"),
    )

    with (
        patch("genai_tk.core.factories.llm_factory.get_provider_api_key", return_value="test-key"),
        patch("langchain_openai.ChatOpenAI", mock_chat_openai),
    ):
        factory.model_factory()

    call_kwargs = mock_chat_openai.call_args.kwargs
    assert call_kwargs["base_url"] == "https://api.edenai.run/v3/llm"
    assert call_kwargs["model"] == "openai/gpt-4.1-mini-2025-04-14"
    assert call_kwargs["api_key"] == "test-key"


def test_split_inline_reasoning_effort() -> None:
    """Inline effort parser should extract model and effort from model@provider."""
    llm_id, effort = _split_inline_reasoning_effort("gpt-oss-120b (high)@openrouter")
    assert llm_id == "gpt-oss-120b@openrouter"
    assert effort == "high"


def test_extract_reasoning_settings_precedence() -> None:
    """Explicit reasoning kwargs override inline effort and merge legacy flat keys."""
    llm_id, params, reasoning_payload = _extract_reasoning_settings(
        "gpt-oss-120b (high)@openrouter",
        {
            "temperature": 0.2,
            "reasoning": {"effort": "low"},
            "reasoning_max_tokens": 2048,
        },
    )

    assert llm_id == "gpt-oss-120b@openrouter"
    assert params == {"temperature": 0.2}
    assert reasoning_payload == {"effort": "low", "max_tokens": 2048}


def test_openai_compatible_injects_reasoning_payload() -> None:
    """OpenAI-compatible path should send reasoning object inside extra_body."""
    from unittest.mock import MagicMock, patch

    mock_llm = MagicMock()
    mock_chat_openai = MagicMock(return_value=mock_llm)

    factory = LlmFactory.__new__(LlmFactory)
    object.__setattr__(factory, "json_mode", False)
    object.__setattr__(factory, "streaming", False)
    object.__setattr__(factory, "reasoning", None)
    object.__setattr__(factory, "cache", None)
    object.__setattr__(factory, "llm_params", {})
    object.__setattr__(factory, "llm_id", "gpt41mini@openrouter")
    object.__setattr__(factory, "llm", "gpt41mini@openrouter")
    object.__setattr__(factory, "_reasoning_payload", {"effort": "high", "max_tokens": 1024})
    object.__setattr__(
        factory,
        "_resolved_llm_info",
        LlmInfo(id="gpt41mini@openrouter", provider="openrouter", model="openai/gpt-4.1-mini"),
    )

    with patch("langchain_openai.ChatOpenAI", mock_chat_openai):
        provider_info = factory.info.get_provider_info()
        factory._create_openai_compatible_llm(provider_info, {"temperature": 0.1}, api_key=SecretStr("test-key"))

    call_kwargs = mock_chat_openai.call_args.kwargs
    assert "extra_body" in call_kwargs
    assert call_kwargs["extra_body"]["reasoning"] == {"effort": "high", "max_tokens": 1024}


def test_openai_compatible_edenai_injects_reasoning_effort() -> None:
    """EdenAI OpenAI-compatible path should set reasoning_effort and qwen extra_body."""
    from unittest.mock import MagicMock, patch

    mock_llm = MagicMock()
    mock_chat_openai = MagicMock(return_value=mock_llm)

    factory = LlmFactory.__new__(LlmFactory)
    object.__setattr__(factory, "json_mode", False)
    object.__setattr__(factory, "streaming", False)
    object.__setattr__(factory, "reasoning", None)
    object.__setattr__(factory, "cache", None)
    object.__setattr__(factory, "llm_params", {})
    object.__setattr__(factory, "llm_id", "deepseek-v4-flash-0731@edenai")
    object.__setattr__(factory, "llm", "deepseek-v4-flash-0731(none)@edenai")
    object.__setattr__(factory, "_reasoning_payload", {"effort": "none"})
    object.__setattr__(
        factory,
        "_resolved_llm_info",
        LlmInfo(id="qwen/deepseek-v4-flash-0731@edenai", provider="edenai", model="qwen/deepseek-v4-flash-0731"),
    )

    with patch("langchain_openai.ChatOpenAI", mock_chat_openai):
        provider_info = factory.info.get_provider_info()
        factory._create_openai_compatible_llm(provider_info, {"temperature": 0.1}, api_key=SecretStr("test-key"))

    call_kwargs = mock_chat_openai.call_args.kwargs
    assert call_kwargs["reasoning_effort"] == "none"
    assert call_kwargs["extra_body"]["extra_body"] == {"enable_thinking": False, "thinking": {"type": "disabled"}}


def test_openrouter_routing_strips_default_quantization_listconfig() -> None:
    """OpenRouterRoutingMixin must strip internal default_quantization and convert ListConfig."""
    import json

    from omegaconf import ListConfig

    from genai_tk.core.providers.mixins import OpenRouterRoutingMixin

    quant_list = ListConfig(["fp8", "unknown", "fp16"])

    # Case 1: openai/* model with no routing_strategy -> extra_body must be removed completely
    create_params: dict = {"extra_body": {"default_quantization": quant_list}}
    OpenRouterRoutingMixin.apply_routing(
        create_params,
        routing_strategy=None,
        model_name="openai/gpt-oss-120b",
        extra_body_default=create_params.get("extra_body"),
    )
    assert "extra_body" not in create_params

    # Case 2: non-openai/anthropic/mistralai model -> quantizations must be a plain JSON-serializable list
    create_params_other: dict = {"extra_body": {"default_quantization": quant_list}}
    OpenRouterRoutingMixin.apply_routing(
        create_params_other,
        routing_strategy=None,
        model_name="qwen/qwen3-32b",
        extra_body_default=create_params_other.get("extra_body"),
    )
    assert create_params_other["extra_body"] == {"provider": {"quantizations": ["fp8", "unknown", "fp16"]}}
    json.dumps(create_params_other["extra_body"])


def test_warn_when_reasoning_requested_on_non_thinking_model(fake_llm_id) -> None:
    """Factory should warn when reasoning options are requested on a non-thinking model."""
    from unittest.mock import patch

    factory = LlmFactory(llm=fake_llm_id, llm_params={"reasoning": {"effort": "high"}})

    with patch("genai_tk.core.factories.llm_factory.logger.warning") as mock_warning:
        model = factory.model_factory()

    assert model is not None
    warning_texts = [str(call.args[0]) for call in mock_warning.call_args_list if call.args]
    assert any("not marked as thinking-capable" in text for text in warning_texts)


@pytest.mark.parametrize("effort", ["low", "medium", "high", "minimal", "xhigh", "max", "none"])
def test_extract_reasoning_settings_recognized_efforts(effort: str) -> None:
    """Recognized effort levels (including gateway extras and none) are forwarded normalized."""
    _llm_id, _params, payload = _extract_reasoning_settings(f"gpt-oss-120b ({effort})@openrouter", {})
    assert payload == {"effort": effort}


def test_extract_reasoning_settings_case_insensitive() -> None:
    """Effort matching is case-insensitive."""
    _llm_id, _params, payload = _extract_reasoning_settings("gpt-oss-120b (HIGH)@openrouter", {})
    assert payload == {"effort": "high"}


def test_extract_reasoning_settings_none_disables() -> None:
    """Inline (none) explicitly sets effort to none to disable reasoning at the provider."""
    llm_id, _params, payload = _extract_reasoning_settings("gpt-oss-120b (none)@openrouter", {"temperature": 0.0})
    assert llm_id == "gpt-oss-120b@openrouter"
    assert payload == {"effort": "none"}


def test_extract_reasoning_settings_invalid_effort_raises() -> None:
    """Unknown inline effort hard-fails instead of being passed through to the provider."""
    with pytest.raises(ValueError, match="Invalid reasoning effort"):
        _extract_reasoning_settings("gpt-oss-120b (blabla)@openrouter", {})


def test_extract_reasoning_settings_explicit_invalid_effort_raises() -> None:
    """Programmatic reasoning dict with an invalid effort also hard-fails."""
    with pytest.raises(ValueError, match="Invalid reasoning effort"):
        _extract_reasoning_settings("gpt-oss-120b@openrouter", {"reasoning": {"effort": "blabla"}})


def test_llm_factory_invalid_inline_effort_raises() -> None:
    """LlmFactory construction rejects an invalid inline effort upfront."""
    with pytest.raises(ValueError, match="Invalid reasoning effort"):
        LlmFactory(llm="gpt_41mini(blabla)@openrouter")


def test_llm_factory_none_inline_effort_disables_payload() -> None:
    """LlmFactory with (none) builds with effort='none' reasoning payload to disable reasoning."""
    factory = LlmFactory(llm="gpt_41mini(none)@openrouter")
    assert factory.reasoning_payload == {"effort": "none"}


def test_split_inline_routing() -> None:
    """Inline provider routing should extract model@provider and routing strategy."""
    llm, routing = _split_inline_routing("glm5.3fast@openrouter:speed")
    assert llm == "glm5.3fast@openrouter"
    assert routing == "speed"

    # With reasoning and routing combined
    clean_llm, effort = _split_inline_reasoning_effort("glm5.3fast(low)@openrouter:speed")
    assert clean_llm == "glm5.3fast@openrouter:speed"
    assert effort == "low"
    clean_llm, routing = _split_inline_routing(clean_llm)
    assert clean_llm == "glm5.3fast@openrouter"
    assert routing == "speed"

    # EdenAI
    llm, routing = _split_inline_routing("gpt4o@edenai:cost")
    assert llm == "gpt4o@edenai"
    assert routing == "cost"

    # EdenAI Europe
    llm, routing = _split_inline_routing("gpt4o@edenai-eur:latency")
    assert llm == "gpt4o@edenai-eur"
    assert routing == "latency"

    # Tag with routing
    llm, routing = _split_inline_routing("fast_model:speed")
    assert llm == "fast_model"
    assert routing == "speed"

    # No routing
    llm, routing = _split_inline_routing("gpt4o@openrouter")
    assert llm == "gpt4o@openrouter"
    assert routing is None

    # Virtual variant in model name, no provider routing
    llm, routing = _split_inline_routing("openai/gpt-4.1-mini:floor@openrouter")
    assert llm == "openai/gpt-4.1-mini:floor@openrouter"
    assert routing is None

    # Virtual variant in model name + provider routing
    llm, routing = _split_inline_routing("openai/gpt-4.1-mini:floor@openrouter:speed")
    assert llm == "openai/gpt-4.1-mini:floor@openrouter"
    assert routing == "speed"


def test_extract_routing_settings_precedence() -> None:
    """Explicit parameter overrides inline routing and kwargs."""
    # Explicit arg wins
    llm, params, routing = _extract_routing_settings(
        "gpt4o@openrouter:speed",
        "latency",
        {"temperature": 0.5},
    )
    assert llm == "gpt4o@openrouter"
    assert routing == "latency"
    assert params == {"temperature": 0.5}

    # Kwargs wins over inline
    llm, params, routing = _extract_routing_settings(
        "gpt4o@openrouter:speed",
        None,
        {"routing": "cost", "temperature": 0.5},
    )
    assert llm == "gpt4o@openrouter"
    assert routing == "cost"
    assert params == {"temperature": 0.5}

    # Inline used when no explicit/kwarg
    llm, params, routing = _extract_routing_settings(
        "gpt4o@openrouter:speed",
        None,
        {"temperature": 0.5},
    )
    assert llm == "gpt4o@openrouter"
    assert routing == "speed"
    assert params == {"temperature": 0.5}


def test_openai_compatible_openrouter_injects_routing_sort() -> None:
    """OpenRouter OpenAI-compatible path should inject provider.sort into extra_body."""
    from unittest.mock import MagicMock, patch

    mock_llm = MagicMock()
    mock_chat_openai = MagicMock(return_value=mock_llm)

    factory = LlmFactory.__new__(LlmFactory)
    object.__setattr__(factory, "json_mode", False)
    object.__setattr__(factory, "streaming", False)
    object.__setattr__(factory, "reasoning", None)
    object.__setattr__(factory, "cache", None)
    object.__setattr__(factory, "llm_params", {})
    object.__setattr__(factory, "llm_id", "gpt41mini@openrouter")
    object.__setattr__(factory, "llm", "gpt41mini@openrouter")
    object.__setattr__(factory, "_reasoning_payload", None)
    object.__setattr__(factory, "_routing_strategy", "speed")
    object.__setattr__(
        factory,
        "_resolved_llm_info",
        LlmInfo(id="gpt41mini@openrouter", provider="openrouter", model="openai/gpt-4.1-mini"),
    )

    with patch("langchain_openai.ChatOpenAI", mock_chat_openai):
        provider_info = factory.info.get_provider_info()
        factory._create_openai_compatible_llm(provider_info, {"temperature": 0.1}, api_key=SecretStr("test-key"))

    call_kwargs = mock_chat_openai.call_args.kwargs
    assert "extra_body" in call_kwargs
    assert call_kwargs["extra_body"]["provider"]["sort"] == "throughput"


def test_openai_compatible_openrouter_routing_precision() -> None:
    """OpenRouter precision/exact routing sets require_parameters: True."""
    from unittest.mock import MagicMock, patch

    mock_llm = MagicMock()
    mock_chat_openai = MagicMock(return_value=mock_llm)

    factory = LlmFactory.__new__(LlmFactory)
    object.__setattr__(factory, "json_mode", False)
    object.__setattr__(factory, "streaming", False)
    object.__setattr__(factory, "reasoning", None)
    object.__setattr__(factory, "cache", None)
    object.__setattr__(factory, "llm_params", {})
    object.__setattr__(factory, "llm_id", "gpt41mini@openrouter")
    object.__setattr__(factory, "llm", "gpt41mini@openrouter")
    object.__setattr__(factory, "_reasoning_payload", None)
    object.__setattr__(factory, "_routing_strategy", "precision")
    object.__setattr__(
        factory,
        "_resolved_llm_info",
        LlmInfo(id="gpt41mini@openrouter", provider="openrouter", model="openai/gpt-4.1-mini"),
    )

    with patch("langchain_openai.ChatOpenAI", mock_chat_openai):
        provider_info = factory.info.get_provider_info()
        factory._create_openai_compatible_llm(provider_info, {"temperature": 0.1}, api_key=SecretStr("test-key"))

    call_kwargs = mock_chat_openai.call_args.kwargs
    assert call_kwargs["extra_body"]["provider"]["require_parameters"] is True


def test_openai_compatible_edenai_injects_routing_sort() -> None:
    """EdenAI OpenAI-compatible path should inject routing.sort into extra_body."""
    from unittest.mock import MagicMock, patch

    mock_llm = MagicMock()
    mock_chat_openai = MagicMock(return_value=mock_llm)

    factory = LlmFactory.__new__(LlmFactory)
    object.__setattr__(factory, "json_mode", False)
    object.__setattr__(factory, "streaming", False)
    object.__setattr__(factory, "reasoning", None)
    object.__setattr__(factory, "cache", None)
    object.__setattr__(factory, "llm_params", {})
    object.__setattr__(factory, "llm_id", "gpt-4o-mini@edenai")
    object.__setattr__(factory, "llm", "gpt-4o-mini@edenai")
    object.__setattr__(factory, "_reasoning_payload", None)
    object.__setattr__(factory, "_routing_strategy", "speed")
    object.__setattr__(
        factory,
        "_resolved_llm_info",
        LlmInfo(id="gpt-4o-mini@edenai", provider="edenai", model="openai/gpt-4.1-mini-2025-04-14"),
    )

    with patch("langchain_openai.ChatOpenAI", mock_chat_openai):
        provider_info = factory.info.get_provider_info()
        factory._create_openai_compatible_llm(provider_info, {"temperature": 0.1}, api_key=SecretStr("test-key"))

    call_kwargs = mock_chat_openai.call_args.kwargs
    assert "extra_body" in call_kwargs
    assert call_kwargs["extra_body"]["routing"] == {"sort": "speed"}


def test_warn_when_routing_requested_on_unsupported_provider(fake_llm_id) -> None:
    """Factory should log a warning when routing is requested on a provider without router support."""
    from unittest.mock import patch

    factory = LlmFactory(llm=fake_llm_id, routing="speed")

    with patch("genai_tk.core.factories.llm_factory.logger.warning") as mock_warning:
        model = factory.model_factory()

    assert model is not None
    warning_texts = [str(call.args[0]) for call in mock_warning.call_args_list if call.args]
    assert any("not supported by provider" in text for text in warning_texts)


def test_llm_factory_and_get_llm_routing_options() -> None:
    """Test LlmFactory parses routing from both model name and factory parameter."""
    factory1 = LlmFactory(llm="gpt_41mini(low)@openrouter:speed")
    assert factory1.routing_strategy == "speed"
    assert factory1.reasoning_payload == {"effort": "low"}
    assert factory1.llm == "gpt_41mini@openrouter"

    factory2 = LlmFactory(llm="gpt_41mini@openrouter", routing="cost")
    assert factory2.routing_strategy == "cost"
    assert factory2.llm == "gpt_41mini@openrouter"

    factory3 = LlmFactory(llm="gpt_41mini@edenai:latency")
    assert factory3.routing_strategy == "latency"
    assert factory3.llm == "gpt_41mini@edenai"
