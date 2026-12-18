# Design 10: Agent-User Interaction Protocol (AUIP) & Multimodal Frontends

## 1. Architectural Challenge: Decoupling Execution from Presentation

In early autonomous agent systems, execution and presentation were tightly coupled:
- **Terminal Coupling**: Middlewares such as `RichToolCallMiddleware` hooked into tool execution loops to write ANSI escape codes directly to `stdout`.
- **Headless Failure**: In background tasks, batch evaluations (e.g. FinanceBench, OfficeQA), and cloud API servers, hardcoded terminal prints polluted application logs with unrenderable formatting.
- **Framework Fragmentation**: Display logic written for LangChain did not function for DeerFlow or custom graph engines.
- **Unidirectional Display**: Terminal logging middlewares could not support bidirectional Human-in-the-Loop (HITL) scenarios (e.g. asking for user confirmation before executing destructive commands).

`genai-tk` resolves these issues through the **Agent-User Interaction Protocol (AUIP)**, establishing a clean boundary between agent runtimes and presentation frontends.

```mermaid
flowchart TD
    subgraph Execution["Agent Execution Runtimes"]
        LC["LangChain / DeepAgents"]
        DF["DeerFlow Harness"]
    end

    subgraph Observability["Telemetry & Event Bus"]
        RELAY["NVIDIA NeMo Relay Engine"]
        BRIDGE["RelayAuipBridge (genai_tk/protocols/auip/relay_bridge.py)"]
    end

    subgraph Protocol["AUIP Event & Control Hub"]
        OUTBOUND["AUIP Outbound Stream (Tokens, Tools, Artifacts, HITL)"]
        INBOUND["AUIP Inbound Channel (Prompts, Approvals, Interrupts)"]
    end

    subgraph Frontends["Multimodal Client Adapters"]
        CLI["1. Console CLI (RichAuipRenderer)"]
        TUI["2. Terminal TUI (Textual Cockpit)"]
        ST["3. Streamlit Workbench (StreamlitAuipConsumer)"]
        WEB["4. Remote Web App (FastAPI SSE / WebSockets)"]
    end

    Execution --> RELAY
    RELAY --> BRIDGE
    BRIDGE --> OUTBOUND
    Execution -.->|Direct Token Streaming| OUTBOUND

    OUTBOUND --> CLI
    OUTBOUND --> TUI
    OUTBOUND --> ST
    OUTBOUND --> WEB

    CLI --> INBOUND
    TUI --> INBOUND
    ST --> INBOUND
    WEB --> INBOUND
    INBOUND --> Execution
```

---

## 2. NeMo Relay as the Universal Lifecycle Tap

Rather than injecting presentation middlewares into agent execution stacks, `genai-tk` leverages **NeMo Relay** ([Design 09: Observability, Trajectories & Evaluation Architecture](09_observability_and_trajectories.md)) as the universal event tap:
- **Hierarchical Scopes**: NeMo Relay captures `Agent` start/stop, `Step` transitions, `LLM` token usage, and `Tool` invocations across both LangChain and DeerFlow.
- **Structured Attributes**: Captures exact tool names, arguments, return values, timing, and errors without touching standard output.
- **Semantic Marks**: Records events like `skill.load`, planning updates, and subagent handoffs.
- **Live Event Listener Bus**: `add_relay_event_listener()` allows `RelayAuipBridge` to tap into live events without altering the execution pipeline.

---

## 3. Formal AUIP Specification

The protocol defines typed Pydantic v2 schemas in `genai_tk.protocols.auip`:

### Outbound Events (Agent -> Client)

| Event Type (`type`) | Payload Model | Purpose |
|---|---|---|
| `stream.token` | `AuipTokenEvent` | Incremental assistant response text chunks |
| `stream.thinking` | `AuipThinkingEvent` | Model internal reasoning / scratchpad trace |
| `phase.change` | `AuipPhaseEvent` | Cognitive node transition (e.g. `planner`, `researcher`) or planning todos |
| `tool.call` | `AuipToolCallEvent` | External tool call invocation details and authorization state |
| `tool.result` | `AuipToolResultEvent` | Captured tool output, execution duration (ms), and status |
| `artifact.emit` | `AuipArtifactEvent` | Rich outputs (code, tables, Mermaid diagrams, file paths) |
| `hitl.request` | `AuipHitlRequestEvent` | Clarification questions or authorization approval requests |
| `telemetry.usage` | `AuipUsageTelemetryEvent` | Turn-level prompt/completion tokens, latency, cost, model ID |
| `turn.error` | `AuipErrorEvent` | Unhandled exceptions or safety violations |
| `turn.end` | `AuipEndEvent` | Turn conclusion signal |

### Inbound Control Messages (Client -> Agent)

| Message Type (`type`) | Payload Model | Purpose |
|---|---|---|
| `user.message` | `AuipUserMessage` | User prompt initiating or continuing a turn |
| `hitl.response` | `AuipHitlResponse` | User reply to a pending `hitl.request` |
| `tool.decision` | `AuipToolDecision` | Human approval, rejection, or amendment of a pending tool call |
| `control.interrupt`| `AuipInterruptControl` | Cancellation, pause, or steering signals |

---

## 4. Multimodal Frontends

AUIP enables a single agent backend to serve diverse client form factors:

### 1. Console CLI (`cli agents run`)
- Consumes `harness.astream_auip()`.
- Uses `RichAuipRenderer` (`genai_tk/protocols/auip/renderers/rich_console.py`).
- Renders live spinners for tool invocations, one-line summary briefs with duration, loaded skill badges, and formatted Markdown answers.

### 2. Terminal TUI (`cli agents tui`)
- Textual-based split-screen cockpit.
- Left pane displays the live nested cognitive step tree with collapsible tool parameter/result inspectors.
- Right pane displays streaming conversational markdown and interactive approval prompts.

### 3. Streamlit Webapp (`genai_tk/webapp`)
- Driven by `stream_harness_turn()` in `genai_tk/webapp/ui_components/harness_workbench.py`.
- Maps AUIP events to native `st.status()`, `st.chat_message()`, `st.expander()`, and interactive code/Mermaid artifact visualizers.

### 4. Remote Web App Gateway (SSE / WebSockets) & AG-UI Standard Interoperability
- **Official AG-UI Protocol Bridge**: `harness_events_to_ag_ui()` in [genai_tk/protocols/auip/ag_ui_bridge.py](/home/tcl/prj/genai-tk/genai_tk/protocols/auip/ag_ui_bridge.py) adapts canonical agent harness events into official AG-UI standard events (`RUN_STARTED`, `TEXT_MESSAGE_CONTENT`, `TOOL_CALL_START`, `TOOL_CALL_RESULT`, `REASONING_*`, etc.) encoded via `ag-ui-protocol`.
- **FastAPI Gateway**: Implemented in [genai_tk/protocols/auip/server.py](/home/tcl/prj/genai-tk/genai_tk/protocols/auip/server.py):
  - `GET /`: Information page linking to API documentation and the separate web client.
  - `POST /agent`: Standard AG-UI Server-Sent Events endpoint consumed out-of-the-box by `@assistant-ui/react-ag-ui` and `@ag-ui/client`.
  - `POST /api/v1/auip/stream`: Canonical AUIP SSE endpoint.
  - `GET /tasks`: Configured task presets and their available harness-to-profile mappings.
  - `GET /profiles`: Enumerate discoverable agent profiles across LangChain and DeerFlow,
    including their resolved `llm` identifier (profile override or LangChain configured default).
    DeerFlow profiles without an explicit LLM return `null` rather than assuming
    their automatic model selection matches the LangChain default.
    If resolution is unavailable, the configured identifier is returned, or `null`
    when no explicit identifier is available; the server logs a warning.
  - `GET /health`: Liveness probe.
- **Dedicated Web Client**: [auip-client](/home/tcl/prj/auip-client), a modern React + Vite + TypeScript web interface built with `@assistant-ui/react` and `@assistant-ui/react-ag-ui`, featuring real-time token streaming, collapsible chain-of-thought blocks, tool call inspection badges, and a live agent profile selector.
- **CLI Commands**: `cli auip serve --profile <profile> --port <port>` and `cli auip info` provided by [genai_tk/protocols/auip/cli_commands.py](/home/tcl/prj/genai-tk/genai_tk/protocols/auip/cli_commands.py).
- Detailed implementation patterns and client code are documented in the skill `agent-user-interaction-protocol`.

The gateway does not serve the chat UI. Start [auip-client](https://github.com/tclatos/auip-client)
separately with `cli auip client` and open the URL printed by Vite. A sibling `auip-client`
checkout is discovered automatically; otherwise use `--client-dir /path/to/auip-client`.
Install Node.js and the checkout's npm dependencies first. Use `--server-url` to set the client's
default gateway URL (a URL previously saved in the browser takes precedence), `--port` for the
client port, and `--open` to request opening a browser. The client binds to localhost and
the gateway must be started separately.

Tasks are configured under `auip.tasks` in [config/auip.yaml](../../config/auip.yaml), with a
profile key for each supported harness. `/tasks` omits mappings to missing or mismatched
profiles; the task metadata does not install or activate skills, MCP servers or sandboxes.
Configure those on each selected profile. Discovery does not verify installed extras, API keys,
external services or sandbox availability. `/profiles` capability flags report end-to-end gateway
support. The gateway does not authenticate callers: bind it to a trusted local interface and do
not expose it to untrusted networks.

Optional `auip.server.thread_history_enabled: true` enables a shared in-process thread store for
both streaming endpoints and `GET /api/v1/auip/threads` and `GET /api/v1/auip/threads/{id}`.
The stream response exposes `X-AUIP-Thread-ID`; use the same ID and profile to resume. Overlapping
runs and profile changes return 409. Completed text messages are retained; after an error or
unsupported interruption the thread remains readable but is marked `resumable: false` and further
runs return 409. Disconnected runs continue until the harness finishes. History is experimental and currently
advertised for LangChain React, DeepAgent and DeerFlow profiles. DeerFlow continuity is tested
offline with its real embedded runtime and SQLite checkpointer but a fake model; live providers,
tools and example profiles still require end-to-end validation.

The store has no authentication or ownership checks: every caller can read every thread. Enable it
only on a trusted local server. It is process-local, not shared between workers, and is lost at
restart even when a profile uses a durable checkpointer. It holds at most `max_threads` (default
100), including failed threads; there is no eviction or deletion, and new threads return 503 when
full.

Set `auip.server.thread_files_enabled: true` as well to opt into thread files. This is supported
only for LangChain DeepAgent profiles with the default in-state backend, no skill directories,
and file tools enabled; check `/profiles` capability flags. After an initial successful turn:

- `PUT /api/v1/auip/threads/{id}/uploads/{filename}` accepts raw bytes and returns the virtual
  `/uploads/{filename}` path. Include that path in the next prompt; uploading does not start a run.
- `GET /api/v1/auip/threads/{id}/artifacts` lists readable `/outputs/{filename}` state files;
  `GET /api/v1/auip/threads/{id}/artifacts/{filename}` downloads one as an attachment. Prompt
  the agent to write deliverables under `/outputs/`; files elsewhere are not exposed.

Only safe flat filenames are accepted, and no server host paths are read. Each upload is limited to
`max_upload_bytes` (default 1 MiB, configurable up to 16 MiB), with at most ten distinct names per
thread. Artifacts over 5 MiB are not listed or downloadable. Operations return 409 while a turn is
running, awaiting clarification, or after a failed turn, and 404 for unsupported profiles. Binary data is
stored in state, but whether an agent can interpret it depends on its tools and model. Files follow
the graph checkpointer; a configured durable checkpointer may retain their content after restart.
Overwrites and subsequent runs can leave earlier file versions in checkpoint history; the per-file
and filename limits do not bound accumulated checkpoint storage.
This facility is not an OS sandbox or an authentication boundary. React, DeerFlow, and DeepAgent
profiles using skills, host filesystems or sandbox backends do not advertise file support.

For a single LangChain question interrupt (a string or an object with a `question` string), the
clarification event and thread detail include its `interrupt_id`. While it is pending, normal
turns return 409. `POST /api/v1/auip/threads/{id}/resume` with
`{"interrupt_id": "...", "response": "..."}` resumes the actual checkpointed graph and returns
the updated thread detail after the run completes. The client restores the question after reopening
the thread and offers a response form. DeerFlow clarification ends its turn rather than raising a
LangGraph interrupt: the same endpoint validates a gateway-generated ID and continues with the
reply as the next message. Its formatted question is displayed as text, not a structured form.
Repeated questions can be answered in turn; stale IDs return 409. This is not a streaming resume
endpoint. Multiple simultaneous interrupts and approval/action payloads remain unsupported.
The process-local session and pending question are lost on restart, even with a durable graph
checkpointer.

The AG-UI stream emits a `todos` custom event after a successful `write_todos` call and
`subagent` running/finished events for `task` or `batch_task` tool calls. The client displays
these as a plan and delegated tasks; “finished” does not imply success. These views are
transient and are not restored from thread history. Todo support requires the selected profile
to enable a compatible planning tool. Delegation has been tested offline with DeepAgent and
DeerFlow using fake models. These custom events are not emitted by the canonical AUIP stream.

---

## 5. Deprecation & Retirement of `RichToolCallMiddleware`

`RichToolCallMiddleware` in `genai_tk/agents/langchain/middleware/rich_middleware.py` is formally deprecated:
- Removed from default configurations (`config/examples/agents/defaults.yaml`, `config/agents/langchain/browser.yaml`).
- Removed from sibling projects (`wiki`, `genai-graph`, `rfq-analyst`, `ekg-atos`).
- Retained as a backward-compatibility stub emitting `DeprecationWarning` if referenced by legacy third-party configurations.
