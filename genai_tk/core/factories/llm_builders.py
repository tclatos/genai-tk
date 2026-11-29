"""Provider-specific chat model builders and instantiators for LangChain.

Handles OpenAI-compatible endpoints, specialized providers (Mistral, Azure, Ollama,
LiteLLM, HuggingFace, Anthropic, Google, etc.), and fake models for testing.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, cast

from loguru import logger
from pydantic import SecretStr

from genai_tk.core.providers import ProviderInfo

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel

SEED = 42
DEFAULT_MAX_RETRIES = 2


def create_openai_compatible_llm(
    provider: str,
    provider_info: ProviderInfo,
    model_name: str,
    llm_params: dict[str, Any],
    api_key: SecretStr | None,
    reasoning_payload: dict[str, Any] | None = None,
    routing_strategy: str | dict[str, Any] | None = None,
    max_tokens: int | None = None,
    chat_cls: type | None = None,
) -> BaseChatModel:
    """Create an LLM using OpenAI-compatible API."""
    from langchain_openai import ChatOpenAI

    target_cls = chat_cls or ChatOpenAI
    params = llm_params.copy()

    # Handle seed parameter placement
    if provider_info.seed_param_location == "model_kwargs":
        seed = params.pop("seed", SEED)
        params.setdefault("model_kwargs", {})["seed"] = seed
    elif provider_info.seed_param_location is None or provider_info.seed_param_location == "omit":
        params.pop("seed", None)

    # Handle special case: openrouter - add quantization preferences for non-major vendors
    extra_body = None
    if provider_info.extra_body:
        extra_body = provider_info.extra_body.copy()
        if provider == "openrouter":
            openrouter_vendor = model_name.partition("/")[0]
            if openrouter_vendor not in ["openai", "anthropic", "mistralai"]:
                default_quantization = extra_body.pop("default_quantization", [])
                if default_quantization:
                    extra_body = {"provider": {"quantizations": default_quantization}}
                else:
                    extra_body = None

    custom_headers = provider_info.custom_headers.copy() if provider_info.custom_headers else {}

    create_params = {
        "model": model_name,
        "api_key": api_key,
        **params,
    }
    if "max_tokens" not in create_params and max_tokens is not None:
        create_params["max_tokens"] = max_tokens
    if provider_info.api_base:
        create_params["base_url"] = provider_info.api_base
    if extra_body:
        create_params["extra_body"] = extra_body
    if custom_headers:
        create_params["default_headers"] = custom_headers

    if reasoning_payload:
        effort = reasoning_payload.get("effort")
        if provider in ("edenai", "edenai-eur"):
            if effort:
                create_params["reasoning_effort"] = effort
            if model_name.startswith("qwen/"):
                extra_body_payload = create_params.get("extra_body", {}).copy()
                extra_backend = extra_body_payload.get("extra_body", {})
                if not isinstance(extra_backend, dict):
                    extra_backend = {}
                if effort == "none":
                    extra_backend.update({"enable_thinking": False, "thinking": {"type": "disabled"}})
                else:
                    extra_backend.update({"enable_thinking": True})
                extra_body_payload["extra_body"] = extra_backend
                create_params["extra_body"] = extra_body_payload
        else:
            extra_body_payload = create_params.get("extra_body", {}).copy()
            existing_reasoning = extra_body_payload.get("reasoning", {})
            if not isinstance(existing_reasoning, dict):
                existing_reasoning = {}
            existing_reasoning.update(reasoning_payload)
            extra_body_payload["reasoning"] = existing_reasoning
            create_params["extra_body"] = extra_body_payload

    if routing_strategy:
        if provider == "openrouter":
            extra_body_payload = create_params.get("extra_body", {}).copy() if "extra_body" in create_params else {}
            provider_payload = extra_body_payload.get("provider", {})
            if not isinstance(provider_payload, dict):
                provider_payload = {}
            else:
                provider_payload = provider_payload.copy()

            if isinstance(routing_strategy, dict):
                provider_payload.update(routing_strategy)
            else:
                strat = str(routing_strategy).strip().lower()
                if strat in ("speed", "throughput", "fastest", "nitro"):
                    provider_payload["sort"] = "throughput"
                elif strat in ("price", "cost", "cheapest", "floor"):
                    provider_payload["sort"] = "price"
                elif strat in ("latency", "fast", "lowest_latency"):
                    provider_payload["sort"] = "latency"
                elif strat in ("exact", "exacto", "precision", "quality"):
                    provider_payload["require_parameters"] = True
                else:
                    provider_payload["sort"] = strat

            extra_body_payload["provider"] = provider_payload
            create_params["extra_body"] = extra_body_payload

        elif provider in ("edenai", "edenai-eur"):
            extra_body_payload = create_params.get("extra_body", {}).copy() if "extra_body" in create_params else {}
            routing_payload = extra_body_payload.get("routing", {})
            if not isinstance(routing_payload, dict):
                routing_payload = {}
            else:
                routing_payload = routing_payload.copy()

            if isinstance(routing_strategy, dict):
                routing_payload.update(routing_strategy)
            else:
                strat = str(routing_strategy).strip().lower()
                if strat in ("cost", "price", "cheapest", "floor"):
                    routing_payload["sort"] = "cost"
                elif strat in ("speed", "throughput", "fastest", "nitro"):
                    routing_payload["sort"] = "speed"
                elif strat in ("latency", "lowest_latency"):
                    routing_payload["sort"] = "latency"
                elif strat in ("exact", "precision", "exacto", "quality"):
                    routing_payload["sort"] = "exact"
                else:
                    routing_payload["sort"] = strat

            extra_body_payload["routing"] = routing_payload
            create_params["extra_body"] = extra_body_payload

        else:
            logger.warning(
                f"Provider routing '{routing_strategy}' is not supported by provider '{provider}'. Ignoring routing."
            )

    return target_cls(**create_params)


def create_fake_llm(
    model_name: str,
    routing_strategy: Any = None,
    provider: str = "fake",
) -> BaseChatModel:
    """Create a fake LLM for testing."""
    from langchain_core.language_models.fake_chat_models import ParrotFakeChatModel

    if routing_strategy:
        logger.warning(
            f"Provider routing '{routing_strategy}' is not supported by provider '{provider}'. Ignoring routing."
        )

    if model_name == "parrot":
        return ParrotFakeChatModel()
    raise ValueError(f"unsupported fake model {model_name}")


def create_specialized_llm(
    provider: str,
    provider_info: ProviderInfo,
    model_name: str,
    llm_params: dict[str, Any],
    api_key: SecretStr | None,
    routing_strategy: Any = None,
    reasoning: bool | None = None,
    json_mode: bool = False,
) -> BaseChatModel:
    """Create an LLM using provider-specific LangChain classes."""
    if routing_strategy:
        logger.warning(
            f"Provider routing '{routing_strategy}' is not supported by provider '{provider}'. Ignoring routing."
        )

    # --- Mistral: ChatMistralAI ---
    if provider == "mistral":
        from langchain_mistralai import ChatMistralAI

        params = llm_params.copy()
        params.pop("seed", None)
        return ChatMistralAI(model_name=model_name, api_key=api_key, **params)

    # --- Azure: Special handling for model name parsing ---
    if provider == "azure":
        from langchain_openai import AzureChatOpenAI

        params = llm_params.copy()
        name, _, api_version = model_name.partition("/")
        if not api_version:
            special_env = provider_info.get_special_env_vars()
            api_version = special_env.get("api_version") or os.environ.get("OPENAI_API_VERSION") or ""

        llm = AzureChatOpenAI(
            name=name,
            azure_deployment=name,
            model=name,
            api_version=api_version,
            api_key=api_key,
            **params,
        )
        if json_mode:
            from langchain_core.language_models.base import BaseLanguageModel

            llm = cast(BaseLanguageModel, llm.bind(response_format={"type": "json_object"}))
        return llm

    # --- Ollama: Special proxy handling for localhost ---
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        original_proxy_env = {}
        proxy_vars = ["HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"]
        for var in proxy_vars:
            if var in os.environ:
                original_proxy_env[var] = os.environ[var]
                del os.environ[var]

        try:
            reasoning_enabled = reasoning if reasoning is not None else False
            params = llm_params.copy()
            params.pop("seed", None)
            return ChatOllama(
                model=model_name,
                base_url="http://localhost:11434",
                reasoning=reasoning_enabled,
                **params,
            )
        finally:
            for var, value in original_proxy_env.items():
                os.environ[var] = value

    # --- LiteLLM: Router to multiple providers ---
    if provider == "litellm":
        from langchain_litellm import ChatLiteLLM

        return ChatLiteLLM(model=model_name, **llm_params)

    # --- HuggingFace: Uses ChatHuggingFace wrapper ---
    if provider == "huggingface":
        from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint  # type: ignore

        llm = HuggingFaceEndpoint(
            repo_id=model_name,
            task="text-generation",
            do_sample=False,
            provider="auto",
        )  # type: ignore
        return ChatHuggingFace(llm=llm)

    # --- All others: Use LangChain's init_chat_model() factory ---
    from langchain.chat_models import init_chat_model

    return init_chat_model(
        model=model_name,
        model_provider=provider,
        api_key=api_key,
        **llm_params,
    )
