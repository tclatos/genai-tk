"""Embedding models factory and management.

This module provides a comprehensive factory pattern implementation for creating
and managing embedding models from various providers. It supports a wide range
of embedding technologies across cloud-based and local CPU-based models.

Key Features:
- Unified interface for multiple embedding providers
- Dynamic configuration through configuration files
- Secure API key management
- Flexible model caching and persistence
- Seamless integration with vector stores and machine learning workflows

Supported Providers:
- OpenAI
- Google Generative AI
- HuggingFace
- FastEmbed (local)
- EdenAI
- Azure OpenAI
- Ollama
- OpenRouter
- DeepInfra

Example:
    # Get default embeddings
    embeddings = get_embeddings()

    # Get specific model
    embeddings = get_embeddings(embeddings="ada_002@openai")
    vectors = embeddings.embed_documents(["Sample text"])
"""

import os  # noqa: I001
from functools import cached_property
from typing import Annotated, Any
from devtools import debug  # noqa: F401
from dotenv import load_dotenv
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_core.embeddings import Embeddings
from loguru import logger
from omegaconf import DictConfig
from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator

from genai_tk.extra.kv_store_factory import AsyncKeyValueByteStoreAdapter, get_async_kv_store
from genai_tk.config_mgmt.config_mngr import global_config
from genai_tk.utils.hashing import buffer_digest
from genai_tk.utils.singleton import once
from genai_tk.core.providers import (
    get_provider_api_env_var,
    get_provider_api_key,
    get_provider_info,
)

_ = load_dotenv(verbose=True)


class EmbeddingsInfo(BaseModel):
    """Information about an embeddings model.

    Provides comprehensive details about an embedding model, including
    its unique identifier, constructor, provider, and optional API key.

    Attributes:
        id: Unique identifier for the embeddings model
        provider: Name of the provider
        model: Provider-specific model name
        api_key_env_var: Optional API key for accessing the model
        prefix: Optional prefix required by some models in API calls
        dimension: Dimension of the embeddings model
    """

    id: str
    provider: str
    model: str
    prefix: str = ""
    dimension: int | None = None

    @field_validator("id")
    @classmethod
    def validate_id_format(cls, v: str) -> str:
        """Validate that id contains exactly one @ separator."""
        parts = v.split("@")
        if len(parts) != 2:
            raise ValueError("id must have exactly one @ separator (format: model@provider)")
        return v

    def __hash__(self) -> int:
        return hash(self.id)

    def get_provider_info(self):
        """Get ProviderInfo for this embeddings model's provider."""
        return get_provider_info(self.provider)

    def get_use_string(self) -> str:
        """Get the 'use' string in Deer-flow format (module:ClassName)."""
        return self.get_provider_info().get_use_string()

    def get_api_base(self) -> str | None:
        """Get the API base URL for this provider if applicable."""
        return self.get_provider_info().api_base

    def get_api_key_env_var(self) -> str:
        """Get the API key environment variable name for this provider."""
        return self.get_provider_info().api_key_env_var


# ---------------------------------------------------------------------------
# Embeddings configuration schema and typed accessor
# ---------------------------------------------------------------------------


class EmbeddingsModelsConfig(BaseModel):
    """Named embeddings model IDs for each configured tag (``embeddings.models:`` in YAML).

    The ``default`` tag is mandatory; any extra tags (e.g. ``local``, ``fake``) are stored
    as extra fields and accessible via ``get_tag()``.
    """

    default: str = Field(..., description="Default embeddings model (ID or compact alias)")
    model_config = ConfigDict(extra="allow")

    def get_tag(self, tag: str) -> str | None:
        """Return the embeddings ID configured for a named tag (e.g. 'local', 'fake')."""
        if tag == "default":
            return self.default
        return (self.model_extra or {}).get(tag)

    def all_tags(self) -> dict[str, str]:
        """Return all configured tag → embeddings ID mappings."""
        result: dict[str, str] = {"default": self.default}
        result.update({k: v for k, v in (self.model_extra or {}).items() if isinstance(v, str)})
        return result


class EmbeddingsSection(BaseModel):
    """Top-level ``embeddings:`` configuration section (baseline.yaml + providers/embeddings.yaml).

    Example YAML:
    ```yaml
    embeddings:
      models:
        default: ada_002@openai
        local: artic_22@ollama
        fake: embeddings_768@fake
      cache: data/hf_models
      registry:
        - model_id: ada_002
          ...
    ```
    """

    models: EmbeddingsModelsConfig = Field(..., description="Default and tagged embeddings model IDs")
    cache: str | None = Field(None, description="HuggingFace model cache directory")
    registry: list[Any] = Field(default_factory=list, description="Per-model provider entries from embeddings.yaml")
    model_config = ConfigDict(extra="allow")


def embeddings_config() -> EmbeddingsSection:
    """Return typed embeddings configuration (the ``embeddings:`` section of app config).

    Example:
        ```python
        from genai_tk.core.factories.embeddings_factory import embeddings_config

        default_model = embeddings_config().models.default
        hf_cache = embeddings_config().cache
        ```
    """
    from genai_tk.config_mgmt.config_exceptions import yaml_config_validation

    with yaml_config_validation(context="embeddings"):
        raw = global_config().get_dict("embeddings")
        return EmbeddingsSection.model_validate(raw)


def _read_embeddings_list_file() -> list[EmbeddingsInfo]:
    """Read embeddings providers from merged configuration.

    The providers are now merged into the main config via :merge in app_conf.yaml,
    so we read from embeddings instead of loading a separate file.

    Returns:
        List of configured embeddings models
    """
    providers_data = embeddings_config().registry

    if not providers_data:
        logger.warning(
            "No embeddings registry found in config. "
            "Ensure 'config/providers/embeddings.yaml' is in the :merge list in app_conf.yaml"
        )
        return []

    embeddings = []
    for idx, model_entry in enumerate(providers_data):
        if not model_entry or not isinstance(model_entry, dict):
            logger.warning("Skipping invalid embeddings entry at index {}: {}", idx, model_entry)
            continue

        # The model entry has this structure:
        # - model_id: xxx
        #   providers: [...]
        #   dimension: xxx
        model_id = model_entry.get("model_id")

        if not model_id:
            logger.warning("Skipping embeddings entry without model_id at index {}: {}", idx, model_entry)
            continue

        dimension = model_entry.get("dimension")
        providers_list = model_entry.get("providers", [])

        if not providers_list:
            logger.debug("Embeddings model {} has no providers", model_id)
            continue

        for provider_info in providers_list:
            if isinstance(provider_info, (dict, DictConfig)):
                for provider, model_name in provider_info.items():
                    embedding_info = {
                        "id": f"{model_id}@{str(provider)}",
                        "provider": provider,
                        "model": str(model_name),
                        "dimension": dimension,
                    }
                    embeddings.append(EmbeddingsInfo(**embedding_info))
            else:
                logger.warning(f"Unexpected provider format for embeddings {model_id}: {provider_info}")

    if not embeddings:
        logger.warning("No embeddings providers found in configuration")

    return embeddings


class EmbeddingsFactory(BaseModel):
    """Factory for creating and managing embeddings models.

    Provides a flexible and configurable way to instantiate embedding models
    from various providers with support for caching and dynamic configuration.

    Attributes:
        embeddings: Unified embeddings identifier (can be either ID or tag) - recommended
        embeddings_id: (Deprecated) Unique identifier for the embeddings model
        embeddings_tag: (Deprecated) Embeddings tag from config (e.g., 'local', 'default')
        encoding_str: Optional encoding configuration string
        retrieving_str: Optional retrieving configuration string
        cache_embeddings: cache embeddings in a KV store
    """

    embeddings: Annotated[str | None, Field(validate_default=True)] = None
    embeddings_id: Annotated[str | None, Field(validate_default=True)] = None
    embeddings_tag: str | None = None
    encoding_str: str | None = None
    retrieving_str: str | None = None
    cache_embeddings: bool = False

    @property
    def provider(self) -> str:
        """Extract provider from the ID (part after @ separator)."""
        assert self.embeddings_id is not None
        return self.embeddings_id.split("@")[1]

    @computed_field  # type: ignore[prop-decorator]
    @cached_property
    def info(self) -> EmbeddingsInfo:
        """Retrieve embeddings model information.

        Returns:
            Configuration details for the selected embeddings model
        """
        assert self.embeddings_id
        return EmbeddingsFactory.known_items_dict().get(self.embeddings_id)  # type: ignore

    def model_post_init(self, __context: dict) -> None:
        """Post-initialization validation and tag resolution."""
        # Handle deprecation warnings
        if self.embeddings_id is not None:
            logger.warning(
                "⚠️  'embeddings_id' parameter is deprecated. Use 'embeddings' instead. "
                "Example: EmbeddingsFactory(embeddings='ada_002_openai') or EmbeddingsFactory(embeddings='local')"
            )

        if self.embeddings_tag is not None:
            logger.warning(
                "⚠️  'embeddings_tag' parameter is deprecated. Use 'embeddings' instead. "
                "Example: EmbeddingsFactory(embeddings='local')"
            )

        # Check for conflicting parameters
        unified_params_count = sum(
            [self.embeddings is not None, self.embeddings_id is not None, self.embeddings_tag is not None]
        )
        if unified_params_count > 1:
            raise ValueError(
                "Cannot specify multiple embeddings selection parameters. Use 'embeddings' parameter only (recommended)"
            )

        # Resolve unified 'embeddings' parameter
        if self.embeddings is not None:
            resolved_id = EmbeddingsFactory.resolve_embeddings_identifier(self.embeddings)
            object.__setattr__(self, "embeddings_id", resolved_id)

        # Handle legacy embeddings_tag parameter
        elif self.embeddings_tag is not None:
            resolved_id = EmbeddingsFactory.find_embeddings_id_from_tag(self.embeddings_tag)
            object.__setattr__(self, "embeddings_id", resolved_id)

        # Set default if neither embeddings nor embeddings_id nor embeddings_tag provided
        if self.embeddings_id is None:
            default_id = embeddings_config().models.default
            object.__setattr__(self, "embeddings_id", default_id)

        # Final validation that the resolved/default embeddings_id is known
        if self.embeddings_id not in EmbeddingsFactory.known_items():
            raise ValueError(
                f"Unknown embeddings: {self.embeddings_id}; Check API key and module imports. Should be in {EmbeddingsFactory.known_items()}"
            )

    @once
    def known_list() -> list[EmbeddingsInfo]:
        """List all known embeddings models.

        Returns:
            List of all configured embeddings models
        """
        return _read_embeddings_list_file()

    @staticmethod
    def known_items_dict() -> dict[str, EmbeddingsInfo]:
        """Create a dictionary of available embeddings models.

        Returns:
            Dictionary mapping model IDs to their configurations
        """
        return {
            item.id: item
            for item in EmbeddingsFactory.known_list()
            if get_provider_api_env_var(item.provider) is not None
            and (get_provider_api_env_var(item.provider) == "" or get_provider_api_env_var(item.provider) in os.environ)
        }

    @staticmethod
    def known_items() -> list[str]:
        """List identifiers of available embeddings models.

        Returns:
            List of model identifiers
        """
        return sorted(EmbeddingsFactory.known_items_dict().keys())

    @staticmethod
    def find_embeddings_id_from_tag(embeddings_tag: str) -> str:
        """Find embeddings ID from tag in configuration.

        Args:
            embeddings_tag: Tag to lookup (e.g., 'local', 'default')

        Returns:
            Embeddings ID corresponding to the tag

        Raises:
            ValueError: If tag is not found or corresponds to unknown embeddings
        """
        models = embeddings_config().models
        embeddings_id = models.get_tag(embeddings_tag) or "default"
        if embeddings_id == "default":
            raise ValueError(f"Cannot find embeddings of type: '{embeddings_tag}' (no key found in config file)")
        if embeddings_id not in EmbeddingsFactory.known_items():
            raise ValueError(f"Cannot find embeddings '{embeddings_id}' of type: '{embeddings_tag}'")
        return embeddings_id

    @staticmethod
    def resolve_embeddings_identifier(embeddings: str) -> str:
        """Resolve a unified embeddings identifier to an actual embeddings ID.

        This function accepts a string that could be either an embeddings ID or an embeddings tag
        and returns the corresponding embeddings ID.

        Args:
            embeddings: A string that could be either an embeddings ID or an embeddings tag

        Returns:
            The resolved embeddings ID

        Raises:
            ValueError: If the provided string is neither a valid embeddings ID nor a valid embeddings tag
        """
        # Check if it's a known embeddings ID
        if embeddings in EmbeddingsFactory.known_items():
            return embeddings

        # Otherwise, try to resolve it as a tag
        try:
            return EmbeddingsFactory.find_embeddings_id_from_tag(embeddings)
        except ValueError as ex:
            # If not a tag either, give a helpful error message
            raise ValueError(
                f"Unknown embeddings identifier '{embeddings}'. It is neither a valid embeddings ID nor a valid embeddings tag. "
                f"Valid embeddings IDs: {EmbeddingsFactory.known_items()}"
            ) from ex

    @staticmethod
    def resolve_embeddings_identifier_safe(embeddings: str) -> tuple[str | None, str | None]:
        """Safely resolve a unified embeddings identifier to an actual embeddings ID.

        This function accepts a string that could be either an embeddings ID or an embeddings tag
        and returns the corresponding embeddings ID or an error message.

        Args:
            embeddings: A string that could be either an embeddings ID or an embeddings tag

        Returns:
            A tuple of (resolved_id, error_message). If successful, error_message is None.
            If unsuccessful, resolved_id is None and error_message contains user guidance.
        """
        try:
            resolved_id = EmbeddingsFactory.resolve_embeddings_identifier(embeddings)
            return resolved_id, None
        except ValueError:
            error_msg = (
                f"❌ Unknown embeddings identifier '{embeddings}'.\n\n"
                f"💡 To see available options, try:\n"
                f"   • uv run cli info config    (shows embeddings tags like 'local', 'default')\n"
                f"   • uv run cli info models    (shows all available embeddings IDs)\n\n"
                f"🏷️  Available embeddings tags: Use tags defined in your config for easier access\n"
                f"🆔 Available embeddings IDs: {', '.join(EmbeddingsFactory.known_items()[:3])}{'...' if len(EmbeddingsFactory.known_items()) > 3 else ''}"
            )
            return None, error_msg

    def get(self) -> Embeddings:
        """Create an embeddings model instance."""
        provider = self.info.provider
        env_var = get_provider_api_env_var(provider)
        # Only require API key if provider needs one (env_var is not empty string)
        if env_var is None or (env_var != "" and env_var not in os.environ):
            raise EnvironmentError(f"No known API key for : {self.info.id}")
        embeddings = self.model_factory()
        # Some OpenAI-compatible endpoints only accept raw strings, not pre-tokenized
        # arrays. Disable tiktoken-based token encoding when the flag is available.
        if hasattr(embeddings, "check_embedding_ctx_length"):
            embeddings.check_embedding_ctx_length = False  # type: ignore
        if self.cache_embeddings:
            embeddings = self.get_cached_embedder(embeddings)
        return embeddings

    def model_factory(self) -> Embeddings:
        """Create an embeddings model based on configuration via Inversion of Control.

        Uses provider_info.embeddings_class when configured in providers.yaml,
        supporting custom extensions without hardcoded elif chains.

        Returns:
            Instantiated embeddings model

        Raises:
            ValueError: If embeddings model is not supported
        """
        api_key = get_provider_api_key(self.info.provider)
        provider_info = self.info.get_provider_info()
        embeddings_class_path = provider_info.embeddings_class

        if embeddings_class_path:
            from genai_tk.config_mgmt.import_utils import ImportResolver

            cls = ImportResolver.import_from_qualified(embeddings_class_path)
            if cls is not None:
                if hasattr(cls, "create") and callable(cls.create):
                    import inspect

                    create_kwargs: dict[str, Any] = {
                        "model": self.info.model,
                        "api_key": api_key,
                        "base_url": self.info.get_api_base(),
                        "cache": embeddings_config().cache,
                    }
                    sig = inspect.signature(cls.create)
                    has_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                    if not has_var_kwargs:
                        create_kwargs = {k: v for k, v in create_kwargs.items() if k in sig.parameters}
                    return cls.create(**create_kwargs)
                # Try standard instantiations
                try:
                    kwargs: dict[str, Any] = {}
                    if api_key:
                        kwargs["api_key"] = api_key
                    if self.info.get_api_base():
                        kwargs["base_url"] = self.info.get_api_base()
                    if (
                        hasattr(cls, "model_fields") and "model_name" in cls.model_fields
                    ) or self.info.provider == "local":
                        kwargs["model_name"] = self.info.model
                        if embeddings_config().cache:
                            kwargs["cache_dir"] = embeddings_config().cache
                    elif self.info.model:
                        # `model` is the langchain-openai parameter name. Passing
                        # `model_name` (or `cache_dir`) as well makes pydantic models
                        # with extra='allow' fold them into model_kwargs, which are
                        # then forwarded to the HTTP call — rejected by the SDK with
                        # "Embeddings.create() got an unexpected keyword argument
                        # 'model_name'". Persistent caching is handled by
                        # CacheBackedEmbeddings (cache_embeddings=True), not here.
                        kwargs["model"] = self.info.model
                    import inspect

                    sig = inspect.signature(cls.__init__)
                    accepted = sig.parameters.keys()
                    has_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                    if not has_var_kwargs:
                        kwargs = {k: v for k, v in kwargs.items() if k in accepted}
                    return cls(**kwargs)
                except Exception:
                    pass

        # Fallback to standard provider mappings
        if self.info.provider == "openai":
            from langchain_openai import OpenAIEmbeddings

            emb: Embeddings = OpenAIEmbeddings(openai_api_key=api_key)
        elif self.info.provider == "google_genai":
            from langchain_google_genai import GoogleGenerativeAIEmbeddings  # noqa: I001

            emb = GoogleGenerativeAIEmbeddings(model=self.info.model, google_api_key=api_key)
        elif self.info.provider == "huggingface":
            from langchain_huggingface import HuggingFaceEmbeddings

            cache: str | None = embeddings_config().cache or ""
            emb = HuggingFaceEmbeddings(
                model_name=self.info.model,
                model_kwargs={"device": "cpu", "trust_remote_code": True},
                encode_kwargs={"normalize_embeddings": True},
                cache_folder=cache,
            )
        elif self.info.provider == "local":
            from genai_tk.utils.langchain_community_repl.fastembed_embeddings import FastEmbedEmbeddings

            cache = embeddings_config().cache
            kwargs_local: dict[str, Any] = {"model_name": self.info.model}
            if cache:
                kwargs_local["cache_dir"] = cache
            emb = FastEmbedEmbeddings(**kwargs_local)
        elif self.info.provider in ("edenai", "openrouter", "deepinfra"):
            from langchain_openai import OpenAIEmbeddings

            emb = OpenAIEmbeddings(
                model=self.info.model,
                openai_api_key=api_key,
                openai_api_base=self.info.get_api_base()
                if self.info.provider != "deepinfra"
                else "https://api.deepinfra.com/v1/openai",
            )
        elif self.info.provider == "azure":
            from langchain_openai import AzureOpenAIEmbeddings

            name, _, api_version = self.info.model.partition("/")
            emb = AzureOpenAIEmbeddings(
                deployment=name,
                model=name,
                openai_api_version=api_version,
                openai_api_key=api_key or None,
            )
        elif self.info.provider == "ollama":
            from langchain_ollama import OllamaEmbeddings

            emb = OllamaEmbeddings(model=self.info.model)
        elif self.info.provider == "fake":
            from langchain_core.embeddings.fake import DeterministicFakeEmbedding

            emb = DeterministicFakeEmbedding(size=768)  # Default size matching common embedding dimensions
        else:
            raise ValueError(f"unsupported Embeddings class {self.info.provider}")
        return emb

    def get_cached_embedder(self, underlying_embeddings: Embeddings) -> CacheBackedEmbeddings:
        """Create a cached embeddings model.

        Returns:
            Cached embeddings model with persistent storage
        """

        kv_store = get_async_kv_store("default")
        byte_store = AsyncKeyValueByteStoreAdapter(kv_store, collection="cache_embeddings")
        prefix = f"{self.short_name()}-"
        cached_embedder = CacheBackedEmbeddings.from_bytes_store(
            underlying_embeddings=underlying_embeddings,
            document_embedding_cache=byte_store,
            key_encoder=lambda text: prefix + buffer_digest(text.encode()),
            query_embedding_cache=True,
        )
        return cached_embedder

    def short_name(self) -> str:
        """Return the model ID without the provider (everything before @ separator)."""
        return self.info.id.split("@")[0]

    def get_dimension(self) -> int:
        """Get the dimension of the embeddings model from configuration."""
        if self.info.dimension is None:
            raise ValueError(f"Dimension not configured for model '{self.info.id}'")
        return self.info.dimension

    def get_provider_info(self):
        """Get ProviderInfo for this embeddings model's provider."""
        return get_provider_info(self.provider)

    def get_use_string(self) -> str:
        """Get the 'use' string in Deer-flow format (module:ClassName)."""
        return self.get_provider_info().get_use_string()

    def get_api_base(self) -> str | None:
        """Get the API base URL for this provider if applicable."""
        return self.get_provider_info().api_base

    def get_api_key_env_var(self) -> str:
        """Get the API key environment variable name for this provider."""
        return self.get_provider_info().api_key_env_var


def get_embeddings(
    embeddings: str = "default",
    embeddings_id: str | None = None,
    embeddings_tag: str | None = None,
    encoding_str: str | None = None,
    retrieving_str: str | None = None,
    cache_embeddings: bool = False,
) -> Embeddings:
    """Retrieve an embeddings model with optional configuration.

    Provides a convenient way to get an embeddings model with flexible
    configuration options.

    Args:
        embeddings: Unified embeddings identifier (can be either ID or tag) - recommended
        embeddings_id: (Deprecated) Unique identifier for the embeddings model
        embeddings_tag: (Deprecated) Tag (type) of embeddings to use (local, default, etc.)
        encoding_str: Optional encoding configuration string
        retrieving_str: Optional retrieving configuration string
        cache_embeddings: Whether to cache embeddings

    Returns:
        Configured embeddings model

    Examples:
        ```python
        # Get default embeddings
        embeddings = get_embeddings()

        # Get specific model by ID (recommended)
        embeddings = get_embeddings(embeddings="ada_002_openai")

        # Get model by tag (recommended)
        embeddings = get_embeddings(embeddings="local")

        # Deprecated ways (still work but will show warnings)
        embeddings = get_embeddings(embeddings_id="ada_002_openai")
        embeddings = get_embeddings(embeddings_tag="local")

        # Use the embeddings
        vectors = embeddings.embed_documents(["Sample text"])
        ```
    """
    # Show deprecation warnings for old parameters
    if embeddings_id is not None:
        logger.warning(
            "⚠️  'embeddings_id' parameter in get_embeddings() is deprecated. Use 'embeddings' instead. "
            "Example: get_embeddings(embeddings='ada_002_openai')"
        )
    if embeddings_tag is not None:
        logger.warning(
            "⚠️  'embeddings_tag' parameter in get_embeddings() is deprecated. Use 'embeddings' instead. "
            "Example: get_embeddings(embeddings='local')"
        )

    resolved_embeddings = embeddings
    if embeddings == "default" and embeddings_id is not None:
        resolved_embeddings = embeddings_id
    elif embeddings == "default" and embeddings_tag is not None:
        resolved_embeddings = embeddings_tag

    factory = EmbeddingsFactory(
        embeddings=resolved_embeddings,
        encoding_str=encoding_str,
        retrieving_str=retrieving_str,
        cache_embeddings=cache_embeddings,
    )
    info = f"get embeddings: '{factory.embeddings_id}'"
    if embeddings_tag:
        info += f" (from tag: '{embeddings_tag}')"
    info += f" -cache: {cache_embeddings}" if cache_embeddings else ""
    logger.debug(info)
    return factory.get()


# QUICK TEST
if __name__ == "__main__":
    embedder = get_embeddings(embeddings="ada_002_openai")
