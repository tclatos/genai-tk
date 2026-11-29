# Project Ideas & Backlog

## 1. Core Architecture & LLM Layer

### Prompt Caching (Provider-Side)
- Provider-side prefix prompt caching (distinct from LangChain's exact-match response cache in `genai_tk/core/cache.py`):
  - **OpenAI**: Automatic prefix caching (>1024 tokens, ~50% discount).
  - **Anthropic**: Explicit `cache_control: {"type": "ephemeral"}` blocks (5-min TTL, ~90% read discount).
  - Provide a provider-agnostic API in `LlmFactory`/`get_llm()` that no-ops on unsupported providers.
  - Useful for shared context workloads (DocGraph per-section summarization, multi-turn scratchpads).
  - Reference: [OpenRouter Prompt Caching](https://openrouter.ai/docs/guides/best-practices/prompt-caching).

### LLM Providers & Tooling
- **LiteLLM**:
  - Refactor `get_litellm_model_name` for wider provider support and compatibility with `LlmFactory`.
  - Support LiteLLM naming in CLI (e.g., `uv run cli core llm -i '...' -m openrouter/google/openai/gpt-4.1-mini`).
- **HuggingFace**:
  - Validate streaming support via `StreamingStdOutCallbackHandler` ([HuggingFace Endpoint Docs](https://docs.langchain.com/oss/python/integrations/llms/huggingface_endpoint)).
- **New Decision Models**:
  - `perplexity/pplx-decider-v1.2`
  - `perplexity/pplx-decider-flash-v1.2`
  - `microsoft/microsoft-decision-1`
- **BAML**:
  - Review LLM selection in `genai_tk/extra/structured/baml_util.py`.
- **Documentation**:
  - Update `docs/design/03_core_llm_and_factories.md` with new LLM string formats, modular factory layout, and cache specs.

---

## 2. Middleware & Routing

### Sensitivity & Anonymization Routing
- Refactor `SensitivityRouterMiddleware` to leverage Decision Models (evaluate Laya locally on CPU; benchmark classification latency vs message length).
- Make `SensitivityScorer` an ABC:
  - Implement `DecisionModelSensitivityScorer`.
  - Implement `FilePathSensitivityScorer` using pathspec matching instead of glob syntax.
  - Make scorers chainable (short-circuit on high sensitivity).
- **Interactive Demo**:
  - Create a Streamlit demo showcasing prompt selection across sensitivity levels, anonymization vs safe LLM routing, decision explanations, and configuration inspection (ref: `examples/notebooks/anonymize_rag_pipeline_demo.ipynb`, `examples/notebooks/middleware_anonymization_demo.ipynb`).

---

## 3. RAG & Retrievers Refactoring

### ManagedRetriever Overhaul
- Turn `ManagedRetriever` into an abstract base class (`aquery`, `aadd_documents`, `adelete_collection`, LangChain retriever adapter).
- Leverage hybrid RAG from `zvec` (`genai_tk/core/vector_backends/zvec.py`) alongside PostgreSQL/pgvector, ZeroEntropy, and vector store + BM25 + reranker.
- Implement hybrid search (dense vector + full-text) with configurable reranking (RRF or reranker model).
- Replace `SQLRecordManager` with vector-store document hash checking or `py-key-value` KV store.
- **RAG Tool Factory**:
  - Refactor `genai_tk/tools/langchain/rag_tool_factory.py` to match `cli workflow rag query` behavior (accept query + optional metadata JSON filter), inspired by `sql_tool_factory.py`.
- **Hybrid Search Extension**:
  - Add configurable BM25S + spaCy integration to `genai_tk/core/embeddings_store.py`.
- Update Prefect workflows and examples accordingly.

---

## 4. Agents & Harness Layer

### Multi-Harness & Deep Agents
- Support standard Deep Agent patterns across DeerFlow, DeepAgent-CLI, and LangChain:
  - Specialized profiles: research agent, coder agent, DB expert agent.
  - Multi-configuration testing (sandbox, LLM routing).
  - Reference: [LangChain Deep Agents Examples](https://github.com/langchain-ai/deepagents/tree/main/examples/).
- Add sub-agents support directly in LangChain agent YAML configurations.
- Provide a unified Agent API inspired by DeerFlow to power decoupled web frontends.
- **OpenCode**:
  - Integrate OpenCode SDK ([opencode-sdk-python](https://github.com/anomalyco/opencode-sdk-python)).
- **Sandboxes**:
  - Study [Boxlite](https://github.com/boxlite-ai/boxlite) and NVIDIA Sandbox.
- **TUI & CLI**:
  - Build a Textual-based terminal UI inspired by `deep-agent-cli`, combining LangChain and DeerFlow interactive features.

---

## 5. Security & Governance

- **Policy Engines**:
  - [Open Policy Agent (OPA)](https://github.com/open-policy-agent/opa).
  - [Open-Agent-Policy](https://github.com/proishan11/open-agent-policy).
- **Observability**:
  - NVIDIA NeMo Relay: [Scope Integration](https://docs.nvidia.com/nemo/relay/integrate-into-frameworks/adding-scopes).
- **Skills**:
  - Transition from MCP servers to skills where suitable ([GoFastMCP Skills](https://gofastmcp.com/docs/servers/skills)).
  - Audit and refine skill documentation and usage in `SKILL.md`.

---

## 6. Performance & Dependencies

- **Dependencies**:
  - Clean up / remove `smolagents` and `playwright` (`browser-use-sdk`, `helium`) from all projects.
  - Reduce/remove dependency on `volcenginesdk-*`.
  - Evaluate replacing `tokenizers` with [tokie](https://github.com/chonkie-inc/tokie) (~3MB savings).
  - Evaluate [Docling Serve](https://github.com/docling-project/docling-serve) to minimize local package footprint.
  - Remove redundant local file trace logging.
- **Performance**:
  - Parallelize hybrid search execution.
  - Simplify `cli info config-keys`.
- **Code Quality & Typing**:
  - Eliminate `Any` in favor of explicit domain models, generic types, type aliases, and unions.
  - Replace remaining bare classes and dataclasses with Pydantic v2 models (`model_post_init`, field validators).
- **SQL Replacement**:
  - Replace `langchain_community.utilities.sql_database` with a lightweight, modern SQL utility.

---

## 7. Tooling & Evaluation Candidates

- **Scaffolding**:
  - Separate code scaffolding project (ref: [linkml-project-copier](https://github.com/linkml/linkml-project-copier)).
- **Benchmarks & Memory**:
  - [Backboard LoCoMo Benchmark](https://github.com/Backboard-io/Backboard-Locomo-Benchmark).
  - [Jev-Mem: Faster Memory by Using LLMs Less](https://agentnativedev.medium.com/jev-mem-faster-memory-by-using-llms-less-1e8c06d4fc9f).
- **Libraries to Explore**:
  - [python-inquirer](https://github.com/magmax/python-inquirer) (interactive CLI prompts).
  - [mirage](https://github.com/strukto-ai/mirage).
  - [zensical](https://github.com/zensical/zensical).
  - [pluggy](https://github.com/pytest-dev/pluggy).
- **Document Processing**:
  - [LightOn OCR v3](https://developers.lighton.ai/tutorials/parse).
  - Evaluate spaCy for `rfq_analyst/core/discovery_classifier.py`.
- **Prefect**:
  - Leverage [Prefect v3 Artifacts](https://docs.prefect.io/v3/concepts/artifacts).

---

## 8. Completed

- [x] **LLM Multimodal & PDF Processing**: Extracted PDF processing from `LinkMLProcessor` into `LlmFactory` with cross-provider support (OpenAI, OpenRouter, EdenAI, Anthropic, Google) and modularized `llm_factory.py` (`multimodal.py`, `llm_resolution.py`, `llm_builders.py`).
