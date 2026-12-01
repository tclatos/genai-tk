"""Vector Store Factory.

Creates and manages LangChain VectorStore instances across multiple storage backends.
This module is intentionally scoped to *store creation only* — document ingestion,
retrieval, and deduplication belong to ``genai_tk.core.retriever_factory``.

Backends are referenced by fully-qualified class name:
    - ``genai_tk.core.vector_backends.ChromaBackend`` — persistent or in-memory
    - ``genai_tk.core.vector_backends.InMemoryBackend`` — ephemeral in-process store
    - ``genai_tk.core.vector_backends.PgVectorBackend`` — PostgreSQL with optional hybrid search
    - Any custom class with a ``create()`` or ``create_from_factory()`` classmethod

Configuration example:
    ```yaml
    embeddings_store:
      default:
        backend: genai_tk.core.vector_backends.ChromaBackend
        embeddings: default
        config:
          storage: '::memory::'

      persistent:
        backend: genai_tk.core.vector_backends.ChromaBackend
        embeddings: default
        table_name_prefix: my_docs
        config:
          storage: ${paths.data_root}/vector_store

      pg_store:
        backend: genai_tk.core.vector_backends.PgVectorBackend
        embeddings: default
        config:
          postgres: default
          hybrid_search: false
    ```

Usage:
    ```python
    es = EmbeddingsStore.create_from_config("default")
    vs = es.get_vector_store()  # returns LangChain VectorStore
    results = vs.similarity_search("query", k=4)
    ```
"""

from __future__ import annotations

from typing import Any

from langchain_core.vectorstores import VectorStore
from loguru import logger
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    model_validator,
)

from genai_tk.config_mgmt.config_mngr import global_config
from genai_tk.config_mgmt.import_utils import ImportResolver
from genai_tk.core.factories.embeddings_factory import EmbeddingsFactory

# ---------------------------------------------------------------------------
# Config model (parsed from YAML)
# ---------------------------------------------------------------------------


class EmbeddingsStoreConfig(BaseModel):
    """Typed configuration for a single ``embeddings_store`` YAML entry."""

    backend: str = Field(validation_alias=AliasChoices("backend", "id"))
    embeddings: str | None = None
    embeddings_id: str | None = None
    table_name_prefix: str = "embeddings"
    collection_metadata: dict[str, str] | None = None
    config: dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(extra="ignore")  # silently ignore removed fields (record_manager etc.)

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_fields(cls, data: Any) -> Any:
        """Migrate legacy config keys to the current schema."""
        if not isinstance(data, dict):
            return data
        migrated = dict(data)
        # id → backend
        if "backend" not in migrated and "id" in migrated:
            migrated["backend"] = migrated["id"]
        # chroma_path → config.storage
        cfg = migrated.get("config")
        if isinstance(cfg, dict) and "storage" not in cfg and "chroma_path" in cfg:
            new_cfg = dict(cfg)
            new_cfg["storage"] = new_cfg.pop("chroma_path")
            migrated["config"] = new_cfg
        return migrated

    @model_validator(mode="after")
    def _validate(self) -> "EmbeddingsStoreConfig":
        if self.embeddings and self.embeddings_id:
            raise ValueError("Cannot specify both 'embeddings_id' and 'embeddings' in embeddings_store config")
        return self

    def resolve_embeddings_factory(self) -> EmbeddingsFactory:
        """Resolve the appropriate EmbeddingsFactory from config fields."""
        if self.embeddings_id:
            return EmbeddingsFactory(embeddings=self.embeddings_id)
        if self.embeddings:
            return EmbeddingsFactory(embeddings=self.embeddings)
        return EmbeddingsFactory()


# ---------------------------------------------------------------------------
# Public class
# ---------------------------------------------------------------------------


class EmbeddingsStore(BaseModel):
    """Factory for creating LangChain VectorStore instances from YAML configuration.

    Must be created via ``create_from_config()``.  Direct instantiation is blocked.

    Example:
        ```python
        es = EmbeddingsStore.create_from_config("default")
        vs = es.get_vector_store()
        vs.add_documents(my_docs)
        results = vs.similarity_search("query", k=4)
        ```
    """

    backend: str | None = None
    embeddings_factory: EmbeddingsFactory
    table_name_prefix: str = "embeddings"
    config: dict[str, Any] = {}
    collection_metadata: dict[str, str] | None = None

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def __init__(self, **data: Any) -> None:
        raise RuntimeError(
            "EmbeddingsStore cannot be instantiated directly. "
            "Use EmbeddingsStore.create_from_config(config_tag) instead."
        )

    def model_post_init(self, __context: Any) -> None:
        if "ChromaBackend" in (self.backend or ""):
            storage = self.config.get("storage") or self.config.get("chroma_path")
            if not storage:
                self.config["storage"] = "::memory::"
            elif "chroma_path" in self.config and "storage" not in self.config:
                self.config["storage"] = self.config.pop("chroma_path")

    # ------------------------------------------------------------------
    # Computed properties
    # ------------------------------------------------------------------

    @computed_field  # type: ignore[prop-decorator]
    @property
    def table_name(self) -> str:
        """Unique collection/table name derived from prefix and embeddings ID."""
        return f"{self.table_name_prefix}_{self.embeddings_factory.short_name()}"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def description(self) -> str:
        """Human-readable description of the store configuration."""
        r = f"{self.backend}/{self.table_name}"
        if "ChromaBackend" in (self.backend or ""):
            storage = self.config.get("storage", "::memory::")
            r += " => 'in-memory'" if storage == "::memory::" else " => 'on disk'"
        return r

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def create_from_config(cls, config_tag: str) -> "EmbeddingsStore":
        """Create an EmbeddingsStore from a named YAML configuration.

        Args:
            config_tag: Key in the ``embeddings_store`` YAML section.

        Returns:
            Configured EmbeddingsStore instance.
        """
        try:
            stores: dict[str, EmbeddingsStoreConfig] = global_config().section_dict(
                "embeddings_store", EmbeddingsStoreConfig, inject_name=False
            )
            if config_tag not in stores:
                raise KeyError(config_tag)
            cfg = stores[config_tag]
        except (ValueError, KeyError) as exc:
            raise ValueError(
                f"embeddings_store configuration '{config_tag}' not found. Available: {cls.list_available_configs()}"
            ) from exc

        instance = cls.model_construct(
            backend=cfg.backend,
            embeddings_factory=cfg.resolve_embeddings_factory(),
            table_name_prefix=cfg.table_name_prefix,
            config=cfg.config,
            collection_metadata=cfg.collection_metadata,
        )
        instance.model_post_init(None)
        return instance

    # ------------------------------------------------------------------
    # Core method
    # ------------------------------------------------------------------

    def get_vector_store(self) -> VectorStore:
        """Create and return a configured LangChain VectorStore.

        Returns:
            Configured vector store instance ready for add_documents / similarity_search.
        """
        if not self.backend:
            raise ValueError("No backend configured for this EmbeddingsStore.")

        backend_cls = ImportResolver.import_from_qualified(self.backend)
        embeddings = self.embeddings_factory.get()

        if hasattr(backend_cls, "create_from_factory"):
            vector_store = backend_cls.create_from_factory(
                embeddings_factory=self.embeddings_factory,
                table_name=self.table_name,
                config=self.config,
                collection_metadata=self.collection_metadata,
            )
        else:
            vector_store = backend_cls.create(
                embeddings=embeddings,
                table_name=self.table_name,
                config=self.config,
                collection_metadata=self.collection_metadata,
            )

        logger.debug("Created vector store: {}", self.description)
        return vector_store

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def document_count(self) -> int:
        """Return the number of documents in the store.

        Only supported for Chroma backends.
        """
        if "ChromaBackend" in (self.backend or ""):
            return self.get_vector_store()._collection.count()  # type: ignore[attr-defined]  # ty: ignore[missing-attribute]  # paired: mypy ignores this line too
        raise NotImplementedError(f"document_count() not supported for backend '{self.backend}'")

    def get_stats(self) -> dict[str, Any]:
        """Return a diagnostic dictionary describing the store."""
        stats: dict[str, Any] = {
            "backend": self.backend,
            "table_name": self.table_name,
            "description": self.description,
            "embeddings_model": self.embeddings_factory.embeddings_id,
        }
        try:
            stats["document_count"] = self.document_count()
        except (NotImplementedError, Exception):
            stats["document_count"] = "unknown"

        if "ChromaBackend" in (self.backend or ""):
            storage = self.config.get("storage", "::memory::")
            stats["storage_type"] = "memory" if storage == "::memory::" else "persistent"
            if storage != "::memory::":
                stats["storage_path"] = storage
        return stats

    @staticmethod
    def known_items() -> list[str]:
        """List qualified names of the built-in vector store backends."""
        return [
            "genai_tk.core.vector_backends.ChromaBackend",
            "genai_tk.core.vector_backends.InMemoryBackend",
            "genai_tk.core.vector_backends.PgVectorBackend",
        ]

    @classmethod
    def list_available_configs(cls) -> list[str]:
        """List all config tags available in the ``embeddings_store`` YAML section."""
        try:
            stores: dict[str, EmbeddingsStoreConfig] = global_config().section_dict(
                "embeddings_store", EmbeddingsStoreConfig, inject_name=False
            )
            return list(stores.keys())
        except Exception:
            return []


# ---------------------------------------------------------------------------
# Standalone utility
# ---------------------------------------------------------------------------


def search_one(vc: VectorStore, query: str) -> list:
    """Return the single most similar document from a vector store."""
    return vc.similarity_search(query, k=1)
