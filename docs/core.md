# Core Module (`genai_tk.core`)

## Overview

The `core` module provides foundational components for building AI applications. It handles Language Models, Embeddings, vector databases, caching, and provider management. All components are designed around configuration-driven initialization and support multiple AI providers.

## Key Components

### LLM Factory (`llm_factory.py`)

**Purpose:** Factory pattern for creating and managing Language Learning Models from various providers.

**Features:**
- Support for 100+ LLM providers through LiteLLM and direct integrations
- Model identification via `model_id@provider` format (e.g., `gpt_4o@openai`)
- Runtime model switching and fallback mechanisms
- JSON output mode for structured responses
- Integrated caching and streaming capabilities
- Configuration through `models_providers.yaml` and environment variables

**Configuration:**
```yaml
llm:
  models:
    default: gpt_4o@openai
    fast: gpt_35_turbo@openai
    local: mistral@ollama
  cache:
    method: default  # or "in-memory", "aiolite"
    ttl: 3600
```

**Usage:**
```python
from genai_tk.core.factories.llm_factory import get_llm

# Get default LLM from config
llm = get_llm()

# Get specific model
llm = get_llm(llm="gpt_4o@openai")

# Use with JSON mode for structured output
llm = get_llm(llm="gpt_4o@openai", json_mode=True)

# Inline effort syntax (resolved to reasoning.effort)
llm = get_llm(llm="gpt-oss-120b (high)@openrouter")

# Nested reasoning payload (OpenAI-compatible providers)
llm = get_llm(
    llm="gpt-oss-120b@openrouter",
    reasoning={"effort": "medium", "resume": "cursor-token", "max_tokens": 2048},
)

# Provider routing strategy (OpenRouter / EdenAI)
# 1. Inline in model name after ':' in the router name:
llm = get_llm(llm="glm5.3fast(low)@openrouter:speed")
llm = get_llm(llm="gpt-4o-mini@edenai:cost")

# 2. Factory parameter:
llm = get_llm(llm="gpt_oss120@openrouter", routing="speed")
llm = get_llm(llm="gpt-4o-mini@edenai", routing="cost")

# Stream responses
llm = get_llm()
for chunk in llm.stream("Tell me about AI"):
    print(chunk.content, end="", flush=True)
```

When reasoning options are requested for a model that is not marked as thinking-capable
in models.dev metadata, or when provider routing is requested for an unsupported provider,
the factory logs a warning and continues.

### Provider Architecture & Inversion of Control (`genai_tk.core.providers`)

**Purpose:** Pluggable, extensible provider management using Inversion of Control (IoC), eliminating hardcoded conditional chains across factories.

**Architecture:**
- **Dynamic Registry:** Providers are defined in `config/providers/providers.yaml` and can be extended or overridden dynamically in downstream applications via `global_config().get("providers")`.
- **Role-Based Classes:** Each provider explicitly specifies its implementation classes:
  - `chat_class`: Fully qualified LangChain chat model (`BaseChatModel`).
  - `embeddings_class`: Fully qualified embeddings model (`Embeddings`).
  - `decision_class`: Fully qualified decision model (`BaseDecisionModel`).
  Providers that only support specific workloads (e.g. `laya` is decision-only, `local` is embedding-only) configure only their supported roles.
- **Inheritance & Modular Mixins:** Provider implementations in `genai_tk/core/providers/chat.py` inherit standard LangChain base classes (`ChatOpenAI`, `ChatOllama`, `ChatMistralAI`, etc.) and compose reusable mixins from `genai_tk/core/providers/mixins.py`:
  - `SeedHandlingMixin`: encapsulates seed placement (`root`, `model_kwargs`, or omitted).
  - `OpenRouterRoutingMixin` & `EdenAIRoutingMixin`: translates semantic routing strategies (`speed`, `cost`, `latency`, `exact`).
  - `ReasoningMixin` & `EdenAIReasoningMixin`: translates reasoning effort and provider-specific thinking options (e.g. Qwen on Eden.ai).

**Related:**
- `models_db.py` - Model registry and metadata storage
- `genai_tk/core/providers/` - Provider configuration, chat models, and mixins
- `cache.py` - Response caching system

### Decision Models Factory (`decision_model_factory.py`)

**Purpose:** Factory and abstraction for creating System One / Decision Models that evaluate structured state against typed questions returning calibrated probabilities.

**Features:**
- Support for OpenRouter Decisions API (`/api/alpha/decisions`, `/systemone`)
- Support for TypeSafe System One API
- Support for Eden.ai Decisions API (`/v3/alpha/decisions`)
- Support for Laya multilingual decision models (`convaiinnovations/laya`) via in-process `Router` (sub-35ms) or remote `laya-serve` HTTP daemon
- Support for OpenAI Decisions API via `langchain_openai.decisions.OpenAIDecisions` (`OpenAIDecisionModel`)
- Native support for Cloudflare Clef Flash, Clef, Jev, Solar Decide, Mercury Decide, Laya
- Chat model fallback adapter: convert any standard LangChain `BaseChatModel` into a Decision Model
- Three decision primitives: `Noul` (binary/yes-no), `Choice` (categorical), and `Score` (ordinal rubric)
- Fake decision model (`FakeDecisionModel`) for offline testing

**Configuration:**
```yaml
decision:
  models:
    default: clef_flash@openrouter
    fast: clef_flash@openrouter
    accurate: jev@openrouter
    local: laya@laya
    fake: fake_decision@fake
```

**Usage:**
```python
from genai_tk.core.factories import get_decision_model, get_decision_model_from_chat_model
from genai_tk.core.decision_models import Noul, Choice, Score

# Get configured decision model (OpenRouter, Eden.ai, Laya, or OpenAI)
model = get_decision_model("clef_flash@openrouter")
laya_model = get_decision_model("laya@laya")
eden_model = get_decision_model("jev@edenai")

# Quick binary decision
p_urgent = model.decide_noul("Server 500 on payments", "Is this urgent?")

# Categorical choice
dept = model.decide_choice(
    "Where is my receipt?",
    instructions="Route ticket",
    criteria={"billing": "Payment & invoices", "support": "Technical help"},
)

# Chat model fallback adapter
from genai_tk.core.factories import get_llm

chat_decider = get_decision_model_from_chat_model(get_llm("fake"))
```

### Embeddings Factory (`embeddings_factory.py`)

**Purpose:** Factory for creating and managing embedding models for semantic search and vector operations.

**Features:**
- Support for multiple embedding providers (OpenAI, HuggingFace, Ollama, etc.)
- Configurable dimension and batch size
- Automatic caching with `CacheBackedEmbeddings`
- Flexible initialization from YAML configuration
- KV store integration for persistence

**Configuration:**
```yaml
embeddings:
  default: text_embedding_3_small@openai
  models:
    dense: text_embedding_ada_002@openai
    sparse: bge_small@huggingface
  cache:
    store: sqlite  # or redis, file
```

**Usage:**
```python
from genai_tk.core.factories.embeddings_factory import get_embeddings, EmbeddingsFactory

# Get default embeddings
embeddings = get_embeddings()

# Get specific model
embeddings = get_embeddings(embeddings="text_embedding_3_small@openai")

# Embed documents
vectors = embeddings.embed_documents(["Document 1", "Document 2"])

# Embed query
query_vector = embeddings.embed_query("search term")
```

**Related:**
- `embeddings_store.py` - Vector database management

### Embeddings Store (`embeddings_store.py`)

**Purpose:** Manages vector databases and embeddings storage for RAG applications.

**Features:**
- Multi-backend support (Chroma, Weaviate, PGVector, etc.)
- Dynamic store creation from configuration
- Persistent and temporary store modes
- Serialization for checkpointing

**Configuration:**
```yaml
embeddings_store:
  type: chroma  # chroma, weaviate, pgvector, qdrant
  chroma:
    persist_directory: ./data/chroma
    is_persistent: true
  pgvector:
    connection_string: postgresql://user:pass@localhost/db
```

**Usage:**
```python
from genai_tk.core.embeddings_store import EmbeddingsStore

# Create store from config
store = EmbeddingsStore.from_config()

# Or specify type directly
store = EmbeddingsStore.create("chroma", persist_dir="./data")

# Add documents
store.add_documents(documents)

# Search
results = store.similarity_search("query", k=5)
```

### Cache System (`cache.py`)

**Purpose:** Intelligent caching for LLM responses to reduce API costs and improve performance.

**Features:**
- Multiple cache backends (in-memory, SQLite, Redis)
- Automatic key generation from prompts
- TTL support for expiring old entries
- Optional semantic caching

**Cache Methods:**
- `default` - File-based cache
- `in_memory` - Fast in-memory cache
- `aiolite` - Async SQLite implementation
- `none` - Disable caching

**Configuration:**
```yaml
llm:
  cache:
    method: default
    ttl: 3600  # 1 hour expiration
```

**Usage:**
```python
from genai_tk.core.cache import LlmCache, CacheMethod

# Set cache method globally
LlmCache.set_method("default")

# Create cached LLM
llm = get_llm(cache=CacheMethod.DEFAULT)

# Control caching per call
response = llm.invoke("prompt", cache=False)
```

### Anthropic provider prompt caching

The factory enables [automatic prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
for direct Anthropic models and `anthropic/...` models on
[OpenRouter](https://openrouter.ai/docs/guides/best-practices/prompt-caching). This sends a five-minute
`cache_control` directive with each request, including agent and fallback-model calls. It is separate from the
local exact-response `cache` above: the provider reuses eligible prompt prefixes but still generates a new answer.
Other providers and non-Anthropic OpenRouter models are unchanged.

Automatic caching advances the breakpoint as a conversation grows; it does not guarantee reuse of the system
prompt across unrelated questions. Prefixes must be identical and meet the provider's model-specific minimum
length. Cache writes cost more than uncached input, so one-off requests may cost more. Inspect Anthropic's
`response.usage_metadata["input_token_details"]` (`cache_read` / `cache_creation`) or OpenRouter's usage
metrics to confirm hits. Provider routing and cache expiry can also affect reuse.

```python
# Disable provider prompt caching for a particular model instance.
llm = get_llm("claude-haiku@openrouter", prompt_cache=False)
```

### MCP Client (`mcp_client.py`)

**Purpose:** Model Context Protocol (MCP) client for integrating external tools via standard MCP servers.

**Features:**
- Multi-server MCP client management
- Tool discovery and dynamic loading
- Prompt template integration
- Server lifecycle management

**Configuration:**
```yaml
mcp_servers:
  - name: math_server
    command: python
    args: ["math_server.py"]
  - name: weather_server
    command: python
    args: ["weather_server.py"]
```

**Usage:**
```python
from genai_tk.core.mcp_client import get_mcp_tools_info, get_mcp_servers_dict

# Get info about all available tools
tools_info = await get_mcp_tools_info()

# Get server configurations
servers = get_mcp_servers_dict(filter=["math_server"])

# Use in agent
mcp_tools = await mcp_client.get_tools()
agent.tools.extend(mcp_tools)
```

**Related:** See [MCP Servers Documentation](mcp-servers.md) and [Design 02: IoC Provider Architecture](design/02_ioc_provider_architecture.md).

### Prompts (`prompts.py`)

**Purpose:** Utilities for constructing and managing prompts with consistent formatting.

**Features:**
- Dedenting and whitespace handling
- Dictionary and list message formats
- System and user message templates
- Integration with LangChain prompt templates

**Usage:**
```python
from genai_tk.core.prompts import def_prompt, dedent_ws, dict_input_message

# Create prompt with system and user messages
prompt = def_prompt(system="You are a helpful AI assistant", user="Explain quantum computing")

# Format messages as dictionary
messages = dict_input_message(user="What is machine learning?", system="You are an educator")

# Dedent multi-line strings
text = dedent_ws("""
    This is a
    multi-line string
""")
```

### Models Database (`models_db.py`)

**Purpose:** Central database of supported LLM and embedding models with metadata.

**Features:**
- Model registry with cost and capability information
- Provider mapping for model discovery
- Context window and token limit tracking
- Dynamic model loading from JSON

**Usage:**
```python
from genai_tk.core.models_db import get_models_db

# Get model database
db = get_models_db()

# Query model info
model = db.get_model("gpt_4o@openai")
print(f"Context window: {model.context_window}")
print(f"Cost: {model.cost_per_1k}")

# List all models for a provider
openai_models = db.list_models_for_provider("openai")
```

### Content Blocks & Message Decomposition (`messages.py`)

**Purpose:** Normalized extraction and separation of LangChain 1.6+ `content_blocks` across messages, streaming chunks, and model wrappers.

**Features:**
- Clean separation of user-facing `text` from internal `thinking` (chain-of-thought) traces and `tool_calls`
- Leverages standard `AIMessage.content_blocks` while seamlessly handling `additional_kwargs` (`reasoning_content`, `thought`, `thinking`) across all providers
- Robust tag sanitization (`strip_reasoning_tags`) for models that leak `<think>...</think>` or `assistantfinal` markers
- Emits `ThinkingEvent` and `TokenEvent` in agent harnesses so downstream evaluation and UI components remain unpolluted

**Usage:**
```python
from genai_tk.core.messages import (
    extract_ai_message_parts,
    extract_text_content,
    extract_thinking_content,
    strip_reasoning_tags,
)

# Decompose any message, chunk, or response into structured parts
parts = extract_ai_message_parts(ai_message)
print(parts.text)  # Clean user-facing response only
print(parts.thinking)  # Model reasoning trace
print(parts.tool_calls)  # Extracted tool calls

# Sanitize leaked reasoning tags
clean = strip_reasoning_tags("<think>Step 1...</think>The answer is 42")
assert clean == "The answer is 42"
```

### Providers (`providers.py`)

**Purpose:** Provider configuration, API key management, and LLM class resolution.

**Features:**
- Secure API key loading from environment
- Provider information registry
- Dynamic class loading from module paths
- Support for custom providers

**Configuration:**
```yaml
providers:
  openai:
    api_key_env: OPENAI_API_KEY
    base_url: https://api.openai.com/v1
  custom:
    api_key_env: CUSTOM_API_KEY
    base_url: http://custom-server:8000
```

**Usage:**
```python
from genai_tk.core.providers import get_provider_info, get_provider_api_key, get_provider_api_env_var

# Get provider info
info = get_provider_info("openai")
print(f"Module: {info.module}")
print(f"Class: {info.langchain_class}")

# Get API key
api_key = get_provider_api_key("openai")

# Get env var name
env_var = get_provider_api_env_var("openai")
```

## Configuration

Configuration for LLM models, embeddings, and caching lives in `config/providers/` and `config/baseline.yaml`.
See [docs/configuration.md](configuration.md) for the full system reference.

## Common Patterns

### Pattern 1: Multi-Model Comparison
```python
from genai_tk.core.factories.llm_factory import get_llm

models = ["gpt_4o@openai", "claude_3@anthropic", "mixtral@groq"]

for model_id in models:
    llm = get_llm(llm=model_id)
    response = llm.invoke("Your prompt here")
    print(f"{model_id}: {response.content}")
```

### Pattern 2: Structured Output with Caching
```python
from genai_tk.core.factories.llm_factory import get_llm
from pydantic import BaseModel


class Result(BaseModel):
    answer: str
    confidence: float


# Use JSON mode with caching
llm = get_llm(json_mode=True)
response = llm.with_structured_output(Result).invoke("prompt")
```

### Pattern 3: RAG with Embeddings
```python
from genai_tk.core.factories.embeddings_factory import get_embeddings
from genai_tk.core.embeddings_store import EmbeddingsStore

# Get embeddings and store
embeddings = get_embeddings()
store = EmbeddingsStore.from_config()

# Add documents
store.add_documents(documents)

# Retrieve similar documents
context = store.similarity_search("user query", k=5)
```

## Error Handling

Core components handle optional dependencies gracefully:

```python
from genai_tk.core.embeddings_store import EmbeddingsStore

try:
    # May fail if pgvector not installed
    store = EmbeddingsStore.create("pgvector", ...)
except ImportError as e:
    logger.warning("PGVector not available: {}", e)
    # Fall back to alternative
    store = EmbeddingsStore.create("chroma")
```

## See Also

- [Agents Documentation](agents.md) - Agent implementations using core components
- [Extra Documentation](extra.md) - Extended AI capabilities and RAG
- [Configuration Reference](configuration.md) - Full config system reference
- [LLM Selection](llm-selection.md) - Model IDs, tags, models.dev
- [MCP Servers](mcp-servers.md) - Model Context Protocol integration
- [Testing Guide](TESTING_GUIDE.md) - Testing patterns
