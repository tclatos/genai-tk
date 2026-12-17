# DeerFlow 2.x Capabilities: What genai-tk Should Adopt

**Status:** Study and proposal; see roadmap for implementation status.

**Reviewed:** 2026-12-17

**Upstream snapshot:** `bytedance/deer-flow` `main` at
[dccdccb](https://github.com/bytedance/deer-flow/commit/dccdccb8e420cb6226abfdc8788517c670663a43)
(self-reported `2.3.0-dev`; latest release [v2.2.0](https://github.com/bytedance/deer-flow/releases/tag/v2.2.0))

**Original genai-tk pin at the time of research:** `deerflow-harness` 2.1.0 @ `795af20a`
(2026-07-27), about **2,600 commits behind** the studied upstream `main`.

**Implementation update:** the optional harness is now pinned to DeerFlow 2.2.0. Task discovery,
client task selection, and opt-in process-local thread history have been added. History is tested
for LangChain React and DeepAgents, and for embedded DeerFlow with an offline fake model. Opt-in file uploads and downloads work for
eligible state-backed DeepAgents only. Single LangChain question interrupts and DeerFlow
clarification turns can be answered; DeerFlow files and action-approval interrupts remain open.
See [the roadmap](#8-phased-roadmap) for the remaining work.

## 1. Executive Summary

DeerFlow has grown from a "deep research" demo into a full agent platform. It now has a
LangGraph-compatible gateway, user-scoped skills and MCP connections, local and OIDC
authentication, personal access tokens, pluggable RBAC and guardrails, a scheduler, IM channels,
durable subagents and several sandbox providers. Our embedded integration
([genai_tk/agents/deer_flow/](../../genai_tk/agents/deer_flow/)) uses only a small part of this,
and, at the beginning of this study, it was pinned to a pre-release 2.1 snapshot.

Recommendations, in priority order:

1. **Move the pin to v2.2.x (not `main`) and harden the seam first.** Our wrapper depends on
   private `DeerFlowClient` internals (`_ensure_agent`, `_agent`). Upgrade only behind the
   existing contract test
   ([tests/unit_tests/agents/deer_flow/test_upstream_contract.py](../../tests/unit_tests/agents/deer_flow/test_upstream_contract.py)).
   Plan for the v2.2 breaking changes: loopback binding, encrypted credentials, stricter
   multi-process rules and cascading thread deletion.
2. **Make AUIP, not DeerFlow's gateway, the client contract.** The auip-client already talks to
   `cli auip serve`, which dispatches through `create_harness` to either DeepAgents/LangChain or
   embedded DeerFlow. Add a **task catalog** (task → profile, skills, MCP servers, sandbox) and
   the missing interaction features: uploads and artifacts, clarification, todos and subagents,
   and thread history. The client then works with both harnesses in the same way.
3. **Port a small set of DeerFlow middlewares to DeepAgents** rather than importing them.
   The best value-to-effort candidates are loop detection, dangling-tool-call repair, tool-output
   budgeting, read-before-write, clarification and the skill security scanner. DeerFlow is MIT
   licensed, so adapting the code with attribution is allowed.
4. **Adopt DeerFlow's identity and authorization model as a toolkit-level design:**
   `CurrentUser` ContextVar → `Principal` → pluggable `AuthorizationProvider` (RBAC over
   tools, models, skills, MCP servers and routes), enforced in two layers: filtering at agent
   assembly and denial at run time. Implement it once in genai-tk so that both harnesses, the
   AUIP server and genai-graph share it. Do not delegate identity to DeerFlow.

## 2. What Changed Upstream

| Release | Date | Relevant changes |
|---|---:|---|
| [v2.0.0](https://github.com/bytedance/deer-flow/releases/tag/v2.0.0) | 2026-06-25 | Custom agents, user-owned IM connections, loop detection, token tracking |
| [v2.1.0](https://github.com/bytedance/deer-flow/releases/tag/v2.1.0) | 2026-09-24 | Pluggable memory (DeerMem, FTS5/BM25), more sandboxes, extensions, **OIDC/SSO**, **authorization**; `/mnt/skills` reserved |
| [v2.2.0](https://github.com/bytedance/deer-flow/releases/tag/v2.2.0) | 2026-11-04 | Multi-instance operation, goal-driven workflows, extension and model management; **breaking:** loopback binding, encrypted stored credentials, multi-process requirements, cascading thread deletion |

Architecture today ([ARCHITECTURE.md](https://github.com/bytedance/deer-flow/blob/dccdccb8e420cb6226abfdc8788517c670663a43/docs/ARCHITECTURE.md)):

- **Harness**: `backend/packages/harness` (`deerflow.*`). Agent assembly uses LangChain
  `create_agent` with a DeerFlow state schema. It has **no `deepagents` dependency**; DeerFlow
  has its own middleware, delegation and filesystem stack.
- **Gateway**: a FastAPI app (`backend/app`) with an embedded LangGraph-compatible runtime
  (`/api/langgraph/threads/.../runs/stream`, SSE modes `values`, `messages-tuple`, `updates`,
  `custom`, ...) and REST routes for skills, MCP, uploads, memory, auth and scheduling.
- **Frontend**: Next.js using the LangGraph SDK. DeerFlow has **no native AG-UI endpoint**;
  AG-UI consumers can only attach through `astream_events` callbacks.
- **Packaging**: `deerflow-harness` is buildable but **not on PyPI**. A git/subdirectory
  requirement is still the only install path, which we already use.

## 3. Capability Inventory (Pinned vs. Upstream)

The originally pinned 2.1.0 package already contained most building blocks. The gap was mainly that **we did
not use them**, not that they were missing.

| Area | In our pin (2.1.0) | Upstream adds | Used by genai-tk today |
|---|---|---|---|
| Skills | catalog, installer, `security_scanner` + `skillscan`, review analyzer, `tool_policy`, slash commands, user-scoped storage | admin-only toggles, archive install API | Partially: skill dirs staged through `config_bridge` |
| MCP | client, session pool, cache, OAuth (`client_credentials`, `refresh_token`) | per-user personal connections, browser OAuth for deployment servers | Yes: generated `extensions_config.json` |
| Sandbox | local, `aio_sandbox` (agent-infra, local/remote, Redis ownership), boxlite, e2b, warm pool | Kubernetes provisioner, OpenSandbox, boxd, Tenki, veFaaS | Local; AIO concept ported separately for DeepAgents |
| Memory | DeerMem, FTS5/BM25, fact CRUD/export/import | more backends | No |
| Context | summarization, durable/dynamic context, goals, todos | manual compaction | Implicit only |
| Subagents | `task` tool, subagent limits, delegation ledger | durable `batch_task` outliving the lead run | Implicit only |
| Search/web | tavily, exa, brave, ddg, serper, searxng, jina, firecrawl, crawl4ai, browserless, ... | — | Via our own tool config |
| Uploads/artifacts | uploads manager, `present_file`, `get_artifact`, `/mnt/user-data/{uploads,workspace,outputs}` | UI artifact restore | DeerFlow: **no**; AUIP supports state-backed DeepAgents only |
| Interaction | clarification, todo, title, view_image middlewares | — | Events partly mapped |
| Identity | `user_context` ContextVar, `auth` config (local + OIDC) | PATs, admin controls | **No** |
| AuthZ | `authz/` (Principal, RBAC provider, tool filter, guardrail adapter), `guardrails/` | — | **No** |
| Ops | scheduler, run ownership, run events, stream bridge (memory/Redis), SQL persistence + Alembic | IM channels, multi-instance | No |

## 4. Objective 1: auip-client Over Both Harnesses

### 4.1 State at the start of this study

- **Server** ([genai_tk/protocols/auip/server.py](../../genai_tk/protocols/auip/server.py)):
  `POST /agent` (AG-UI SSE), `POST /api/v1/auip/stream` (canonical AUIP SSE), `GET /profiles`
  (which reports the `harness` per profile) and `GET /health`. The profile comes from the query,
  `forwardedProps` or the `x-agent-profile` header.
- **Harness dispatch**: `create_harness` → `LangChainHarness` (react/deep) or
  `DeerFlowHarness` → `EmbeddedDeerFlowClient` (in-process, SQLite checkpointer).
- **Client** (`auip-client`, React 19 + assistant-ui + `@ag-ui/client`): the backend URL is
  hardcoded, the client polls `/profiles`, and it renders text, reasoning and tool calls. It has
  no auth, thread history, uploads, artifacts, clarification, todo/subagent views or task presets,
  and it uses `/agent` rather than the canonical AUIP stream.

The architecture is already right: **the client never needs to know which harness runs**. The
missing piece is a richer, harness-neutral contract.

```text
auip-client ──AG-UI/AUIP SSE──▶ cli auip serve ──▶ create_harness(profile)
                                     │                 ├─ LangChainHarness (DeepAgents)
                                     │                 └─ DeerFlowHarness (embedded DeerFlowClient)
                                     ├─ /tasks, /threads, /uploads, /artifacts   (new)
                                     └─ auth middleware → Principal              (new, §6)
```

### 4.2 Task catalog proposal

Add a `tasks:` config section (typed Pydantic model, read with `global_config().section_dict`)
that turns "common tasks" into first-class, harness-neutral presets:

```yaml
tasks:
  deep_web_research:
    name: Deep internet research
    description: Multi-source research report with citations
    profiles: {deepagent: research, deerflow: research_assistant_df}
    skills: [deep-research]
    mcp_servers: [tavily, fetch]
    sandbox: none
    inputs: [{name: topic, type: text}]
    prompt_template: "Research {topic}. Produce a cited report in outputs/report.md."
  code_analysis:
    name: Repository code analysis
    profiles: {deepagent: coder, deerflow: code_analysis_df}
    skills: [code-documentation]
    mcp_servers: [github]
    sandbox: docker
    inputs: [{name: repo_url, type: url}]
  data_analysis:
    name: Data / SQL analysis
    profiles: {deepagent: chinook, deerflow: chinook_research_df}
    skills: [data-analysis]
    sandbox: docker
    accepts_uploads: [csv, xlsx, parquet]
  document_generation:
    name: Slides / report generation
    skills: [ppt-generation]
    sandbox: docker
```

The server exposes `GET /tasks`. The client shows a task picker plus a **harness toggle**
(`deepagent | deerflow`) and sends `task` + `harness` + `inputs` to the server. The server
resolves them to a profile and validates required MCP servers and API keys, reusing the
`cli doctor` key checks. DeerFlow's bundled skills (`deep-research`, `github-deep-research`,
`code-documentation`, `data-analysis`, `ppt-generation`, ...) are good **source material** for
genai-tk runtime skills. Copy them into `skills/vendor/` through `cli skills add`; do not depend on
DeerFlow's `skills/public` layout, which is not inside the harness package.

### 4.3 Proposed protocol features (priority order)

| Feature | DeerFlow source | DeepAgents source | AUIP / AG-UI work |
|---|---|---|---|
| Configurable server URL + auth header | — | — | Client env var `VITE_AUIP_URL`; `Authorization: Bearer` |
| Thread list / resume | `list_threads`, `get_thread`, checkpointer | LangGraph checkpointer | `GET /threads`, `GET /threads/{id}` (owner-filtered) |
| Uploads | `upload_files` → `/mnt/user-data/uploads` | sandbox backend `write` | `POST /threads/{id}/uploads` |
| Artifacts | `present_file`, `get_artifact` | files written under `outputs/` | `artifact` event + `GET /threads/{id}/artifacts/{path}` |
| Clarification / HITL | `ClarificationMiddleware` ends the run with a tool message | `HumanInTheLoopMiddleware` interrupt | Clarification form and harness-specific continuation |
| Plan / todos | `TodoMiddleware` state | `write_todos` | `STATE_SNAPSHOT`/`STATE_DELTA` → todo panel |
| Subagents | `task` tool, delegation ledger | `task` tool | Nested tool-call rendering with child run id |
| Goal | `get/set_goal` | — | Optional, DeerFlow-only capability flag |

Expose harness differences as **capability flags** on `/profiles`
(`{uploads: true, clarification: true, goals: false}`) so the client hides unsupported controls
instead of failing.

## 5. Objective 2: DeerFlow Components Reusable in DeepAgents

The AIO sandbox precedent shows the right pattern. We did **not** import DeerFlow's
`aio_sandbox`; we re-implemented the idea as a DeepAgents backend
([genai_tk/agents/sandbox/aio_backend.py](../../genai_tk/agents/sandbox/aio_backend.py), built on
OpenSandbox + `execd`). DeerFlow middlewares subclass LangChain `AgentMiddleware`, so they are
*structurally* compatible with `create_deep_agent(middleware=[...])`. Many of them, however, read
DeerFlow's `AppConfig`, thread state keys and runtime context. Importing them directly would tie
the DeepAgents path to the DeerFlow pin.

**Recommendation:** port small, self-contained middlewares into
[genai_tk/agents/langchain/middleware/](../../genai_tk/agents/langchain/middleware/) with MIT
attribution and our own config models. Import only stateless utilities directly.

| Component | Value for DeepAgents | Effort | Approach |
|---|---|---|---|
| `loop_detection_middleware` | High: stops repeated identical tool calls, a frequent failure in long research runs | Low | Port |
| `dangling_tool_call_middleware` | High: repairs histories with unanswered tool calls after interrupts or crashes, which provider APIs reject | Low | Port |
| `tool_output_budget_middleware` + `tool_output_synopsis` | High: overlaps our `observation_truncation_middleware`; DeerFlow adds synopsis and offload | Low–Med | Merge into ours |
| `read_before_write_middleware` | Medium: prevents blind overwrites in the sandbox filesystem | Low | Port |
| `clarification_middleware` | Medium: a structured "ask user" for AUIP clarification | Low | Port, map to the AUIP interrupt |
| `llm_error_handling` / `tool_error_handling` | Medium: overlaps `EmptyResponseRetryMiddleware` | Low | Compare and harvest |
| `token_budget` / `token_usage` | Medium: per-run cost caps, useful with authz quotas | Med | Port, feed NeMo Relay metrics |
| `deferred_tool_filter` + `tool_search` | High with many MCP tools: tools load on demand, which keeps prompts small | Med | Port; must respect authz assembly filtering |
| `sandbox_audit_middleware` | Medium: audit trail of sandbox commands | Low | Port, emit to trajectory store |
| `skills/security_scanner` + `skillscan` | High: scans third-party skills before `cli skills add` | Low | Import or port as a `cli skills validate --scan` step |
| `mcp/session_pool` + OAuth | Medium: reuses MCP sessions and handles OAuth refresh | Med | Evaluate against `langchain-mcp-adapters` first |
| `community/aio_sandbox` warm pool, Redis ownership | Medium for multi-user servers | Med | Borrow design for our OpenSandbox backend |
| `uploads` manager + `/mnt/user-data` convention | High for Objective 1: one virtual path layout for both harnesses | Low | Adopt the convention in our sandbox backends |
| DeerMem memory | Medium: compare with LangGraph store / our KV store | High | Defer |
| Subagent executor (durable `batch_task`) | Low now | High | Defer; DeepAgents `task` is sufficient |

Our existing middlewares (`anonymization`, `sensitivity_router`, `deduplicate`, `wrap_up`,
`prompt_cache`) have no DeerFlow equivalent and stay ours. Conversely, they can be injected into
DeerFlow through `extra_middlewares`, which `EmbeddedDeerFlowClient` already supports.

## 6. Objective 3: Identity and Access Control for genai-tk

### 6.1 What DeerFlow has (verified in the pinned package)

- **`runtime/user_context.py`**: a `CurrentUser` ContextVar set by gateway auth middleware.
  Repositories default to the current user through a sentinel argument, so isolation is
  automatic. An explicit `None` bypasses it for admin or migration jobs.
- **`config/auth_config.py`**: `LocalAuthConfig` and `OIDCAuthConfig` (SSO). Upstream adds
  hashed, scoped **personal access tokens**.
- **`authz/`**:
  - `Principal(user_id, role, oauth_provider, oauth_id, channel_user_id, is_internal, attributes)`
  - `AuthzRequest(resource ∈ {tool, model, skill, sandbox, mcp_server, route}, action, target, context)`
  - `AuthzDecision`, and a pluggable `AuthorizationProvider`
  - built-in `RbacAuthorizationProvider` (role → resource → allow/deny lists; deny wins;
    unknown role raises)
- **Two-layer enforcement**: `tool_filter` removes forbidden tools at agent assembly (so
  `tool_search` cannot bring them back), and `GuardrailAuthorizationAdapter` denies at call time
  through `GuardrailMiddleware`. Config:
  `authorization: {enabled: false, fail_closed: true, default_role: user, provider: {use, config}}`.
- **`guardrails/`**: an OAP-aligned `GuardrailProvider` protocol; `GuardrailRequest` carries
  tool, input, agent, thread, run and identity fields.
- **Persistence**: run ownership, per-user threads, agents and schedules (Alembic migrations).

Upstream's own caveats:

- user scoping is **not** hostile multi-tenant isolation (the multi-tenancy RFC
  [#7652](https://github.com/bytedance/deer-flow/issues/7652) and group ownership
  [#8309](https://github.com/bytedance/deer-flow/issues/8309) are open);
- a gateway admin is effectively a host code executor, through stdio MCP
  ([security guide](https://github.com/bytedance/deer-flow/blob/dccdccb8e420cb6226abfdc8788517c670663a43/docs/guide/security.md)).

### 6.2 Existing genai-graph work and DeepAgents

[genai-graph's UserContext](https://github.com/tclatos/genai-graph/blob/main/genai_graph/kg/access/context.py) already models
a user ID, expanded user/group/role principals, tenant ID and an administrator bypass. Its
document graph tools resolve this context and apply document-level security trimming. There are
unit and graph-level test cases in
[test_access_control.py](https://github.com/tclatos/genai-graph/blob/main/tests/unit_tests/test_access_control.py), but their
existence is not evidence that the full authenticated agent path has been tested. The user
confirms this work is still experimental and can be changed.

On 2026-12-17, the six existing tests passed with `uv run --no-sync pytest --noconftest
tests/unit_tests/test_access_control.py -q --disable-warnings` in genai-graph. They exercise
principal matching and graph security trimming, not authentication-to-agent propagation.
The run also produced a Loguru closed-stream warning during interpreter shutdown.

The LangChain and DeerFlow harness adapters already try to set that graph ContextVar when
`astream(..., context=...)` is called; the AUIP server does not supply an authenticated context.
Nor is this an end-to-end guarantee: DeerFlow bridges its synchronous stream with a new thread,
and Python ContextVars do not automatically propagate to a newly created thread. The LangChain
adapter places context in `configurable`; this is not proof that LangGraph `ToolRuntime.context`
is populated. Test both paths before relying on them.

**Yes, the proposed identity and access control can be used with LangChain DeepAgents.**
DeepAgents run on LangGraph and accept LangChain middleware. A trusted server can supply a typed
principal through supported runtime context, filter tools at agent assembly and authorize every
tool call in middleware; graph tools can receive an adapter-derived `UserContext` for document
trimming. Verify propagation through async tool calls, subagents and thread/executor boundaries.
This needs implementation and adversarial end-to-end tests, not just a middleware declaration.

The AUIP server currently has no authentication or RBAC and accepts any caller. PII
anonymization and sensitivity routing exist but do not establish identity. Treat the graph
context as a valuable starting point, not a production security boundary.

### 6.3 Proposed design (toolkit-owned)

Proposed direction: place the shared authenticated principal and authorization interfaces in a
harness-neutral toolkit package, then adapt it to graph's document-trimming context rather than
maintaining two independent identity sources. Revisit the graph model and its admin bypass
before stabilizing either API:

```python
class Principal(BaseModel):
    user_id: str
    roles: list[str] = Field(default_factory=lambda: ["user"])
    tenant: str | None = None
    groups: list[str] = Field(default_factory=list)
    auth_method: Literal["anonymous", "api_key", "oidc", "pat"] = "anonymous"
    attributes: dict[str, str] = Field(default_factory=dict)

current_principal: ContextVar[Principal | None]

class AuthzRequest(BaseModel):
    resource: Literal["tool", "model", "skill", "mcp_server", "sandbox", "profile", "task", "route"]
    action: Literal["use", "read", "write", "admin"] = "use"
    target: str

class AuthorizationProvider(Protocol):
    def authorize(self, principal: Principal, request: AuthzRequest) -> AuthzDecision: ...
```

Enforcement points:

1. **AUIP server**: a FastAPI dependency authenticates the caller (phase 1: static API keys in
   config; phase 2: OIDC JWT validation via JWKS; phase 3: PATs), sets `current_principal`, and
   filters `/profiles`, `/tasks` and `/threads` by authorization.
2. **Agent assembly** (`create_langchain_agent`, `config_bridge`): drop disallowed tools, skills,
   MCP servers and models *before* the agent is built (fail-closed).
3. **Run time**: an `AuthzMiddleware` (LangChain `wrap_tool_call`) re-checks each call. For
   DeerFlow profiles, pass the principal fields through `DeerFlowClient` authorization context
   keys (`user_id`, `user_role`, ...). DeerFlow's own `authz` then provides defence in depth, or we
   register our provider as its `provider.use`.
4. **Data**: thread ownership (`thread_id → user_id`) recorded by the AUIP server; per-user skill
   and upload directories; derive the graph `UserContext` only from a trusted authenticated
   principal, and propagate it to genai-graph security trimming and NeMo Relay trajectories
   (audit: who ran what, with which tools). Never accept caller-supplied `is_admin`, roles or
   principals as authority. Audit every graph retrieval path and test tenant boundaries, admin
   bypass and context cleanup before treating trimming as a security guarantee.
5. **Sensitivity routing**: combine the principal's clearance with
   `sensitivity_router_middleware` decisions, e.g. only some roles may route sensitive data to
   external models.

Config keeps DeerFlow's shape so that one YAML can drive both:

```yaml
security:
  auth: {mode: api_key, api_keys: {"${oc.env:AUIP_KEY_ALICE}": {user_id: alice, roles: [analyst]}}}
  authorization:
    enabled: true
    fail_closed: true
    default_role: user
    rbac:
      analyst: {tool: {allow: ["*"], deny: [shell]}, mcp_server: {allow: [tavily, github]}}
      user: {tool: {allow: [web_search, fetch]}, model: {deny: ["*@openai"]}}
```

What **not** to take: DeerFlow's local account/password store, its admin UI and its IM channel
identity mapping. These belong to a product, not a toolkit; use an external IdP through OIDC.

## 7. Risks

- **Upgrade validation**: the pinned version is now v2.2.0; private-API coupling
  (`_ensure_agent`, `_agent`, config caching patch in `embedded_client.py`) remains a risk.
  The corrected contract reference points to
  [test_upstream_contract.py](../../tests/unit_tests/agents/deer_flow/test_upstream_contract.py).
  DeerFlow's bridge does not accept the toolkit's fake provider and can fall back to `gpt-4`;
  preparation alone is not proof of a working agent turn. Avoid unexpected real-model calls.
- **Upstream churn**: middleware names and config sections change often. Porting (copy with
  attribution) isolates the DeepAgents path from this.
- **Skills layout**: the known `UserScopedSkillStorage` legacy-fallback behaviour and the reserved
  `/mnt/skills` path (v2.1) affect how `config_bridge` stages genai-tk skills. This is deferred
  with the DeerFlow skill rework.
- **Security posture**: embedded DeerFlow with stdio MCP equals host code execution. An
  authenticated AUIP server must not let non-admin users change MCP configuration.
- **Not on PyPI**: the git direct-URL requirement stays, so the Copier template must keep the
  `deerflow` extra optional.

## 8. Phased Roadmap

| Phase | Status and remaining work |
|---|---|
| 0 | Contract reference corrected; stream modes and upload/artifact signatures covered. Expand coverage as APIs are adopted. |
| 1 | Pinned v2.2.0; updated the embedded tool hook and MCP compatibility, and missing skill roots warn instead of breaking preparation. Two real embedded DeerFlow turns with a fake model and SQLite checkpointer pass through both AUIP streams. Live providers and the example profiles are not end-to-end validated. |
| 2 | `auip.tasks`, `GET /tasks`, profile capabilities, configurable client URL, task/harness selection and AG-UI streaming are implemented. The client deliberately retains `/agent` rather than the incompatible canonical AUIP endpoint. Mappings select configured profiles; metadata does not enable resources or validate keys, skills, services or sandboxes. Validate both research and code-analysis tasks end to end on both harnesses; add readiness checks. |
| 3 | Opt-in server-instance-only history is tested for LangChain React, DeepAgents and offline DeerFlow, and advertised for all three; DeerFlow live-provider continuity remains unverified. Opt-in uploads and artifact retrieval are tested only for DeepAgents using the default state backend without skills; files can persist in durable checkpoints. Single LangChain question interrupts and DeerFlow clarification turns can be answered via an explicit ID; DeerFlow continues with a new message rather than a LangGraph resume. The response is not streamed and structured DeerFlow forms are rendered as text. AG-UI shows transient todo and delegated-task lifecycle events; both harnesses' delegation and DeerFlow planning are tested offline. History and file access are unauthenticated and shared, and the session index is lost on restart. Implement and verify DeerFlow file access; file support for skill-enabled or sandbox-backed agents; structured forms, simultaneous and action-approval interrupts; canonical AUIP and history restoration for plans and delegation. |
| 4 | **Open:** evaluate and port selected middleware and skill-scanning functionality, with focused tests and attribution. |
| 5 | **Open:** shared identity, authentication and authorization for both harnesses and AUIP; exercise the existing graph context through an authenticated DeepAgent, including negative access tests. |
| 6 | **Open:** OIDC, PATs, tenant/ownership enforcement, graph security trimming and audit propagation; validate the full multi-user path. |

## 9. References

- DeerFlow repository: <https://github.com/bytedance/deer-flow> (MIT)
- [Architecture](https://github.com/bytedance/deer-flow/blob/dccdccb8e420cb6226abfdc8788517c670663a43/docs/ARCHITECTURE.md),
  [API reference](https://github.com/bytedance/deer-flow/blob/dccdccb8e420cb6226abfdc8788517c670663a43/backend/docs/API.md),
  [API and embedded client guide](https://github.com/bytedance/deer-flow/blob/dccdccb8e420cb6226abfdc8788517c670663a43/docs/guide/api-and-client.md)
- [MCP guide](https://github.com/bytedance/deer-flow/blob/dccdccb8e420cb6226abfdc8788517c670663a43/docs/guide/mcp.md),
  [Sandbox guide](https://github.com/bytedance/deer-flow/blob/dccdccb8e420cb6226abfdc8788517c670663a43/docs/guide/sandbox.md),
  [Subagents](https://github.com/bytedance/deer-flow/blob/dccdccb8e420cb6226abfdc8788517c670663a43/docs/guide/subagents.md),
  [Memory](https://github.com/bytedance/deer-flow/blob/dccdccb8e420cb6226abfdc8788517c670663a43/docs/guide/memory.md)
- [Guardrails](https://github.com/bytedance/deer-flow/blob/dccdccb8e420cb6226abfdc8788517c670663a43/backend/docs/GUARDRAILS.md),
  [Authorization provider](https://github.com/bytedance/deer-flow/blob/dccdccb8e420cb6226abfdc8788517c670663a43/backend/packages/harness/deerflow/authz/provider.py),
  [Security notice](https://github.com/bytedance/deer-flow/blob/dccdccb8e420cb6226abfdc8788517c670663a43/docs/guide/security.md)
- Open upstream proposals: multi-tenancy [#7652](https://github.com/bytedance/deer-flow/issues/7652),
  group ownership [#8309](https://github.com/bytedance/deer-flow/issues/8309)
- Related genai-tk documents: [deer-flow.md](../deer-flow.md), [harness.md](../harness.md),
  [AUIP study](agent_user_interaction_protocol_and_relay.md),
  [NemoClaw assessment](nemoclaw_harness_assessment.md),
  [Design 05](../design/05_agent_harness_and_middleware.md),
  [Design 06](../design/06_sandbox_and_codeact.md)
