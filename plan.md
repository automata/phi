# Phi Implementation Plan

## Goal

Build Phi as a standalone Python coding-agent product with three interchangeable ways to run it:

1. An interactive terminal coding agent.
2. A Python SDK usable inside another application.
3. An optional HTTP/WebSocket server that keeps sessions, RLM runtimes, and long-running jobs alive.

Add an optional Factory layer for neurosymbolic optimization across coding-agent rollouts. Every mode must use the same agent, session, event, and storage contracts.

The server is optional. The CLI and SDK must work without it. The server must be usable by any HTTP/WebSocket client without application-specific behavior.

> **Existing implementation requirement:** `phi/` already contains a basic CLI and coding agent implementation. The implementation work must preserve and migrate its working behavior rather than replacing it with a disconnected prototype. In particular, retain OpenAI subscription compatibility, OpenRouter support, and every other currently supported provider/authentication path. Provider integrations and credential/configuration handling should move into `phi/ai`, behind the provider-neutral interface, while the CLI and SDK continue to expose them.

## Non-negotiable constraints

- No database. Persist everything as files.
- Use append-only JSONL for sessions and event logs.
- Keep the session JSONL format and directory layout compatible with the existing external session files.
- Do not add application-specific naming, authentication, routes, or frontend logic to Phi.
- Use a stable, documented HTTP/WebSocket protocol for all clients.
- Local and remote execution must expose equivalent typed events.
- RLM is opt-in. Normal CLI and SDK sessions must not require an RLM kernel.
- Factory optimization must be opt-in and must not alter the normal coding-agent API.
- Do not make the CLI render directly from the agent loop. Render events in the frontend layer.

## Target architecture

```text
phi/
  agent/       portable agent loop, messages, tools, events, harness
  ai/          provider-neutral model interface and provider adapters
  coding/      coding session, tools, context, project resources
  session/     JSONL storage, tree navigation, replay, locking
  runtime/     embedded and remote runtime backends
  server/      HTTP API, WebSocket API, registry, event fanout
  rlm/         optional kernel, bridge, child agents, snapshots
  factory/     rollouts, evaluation, credit assignment, optimization
  cli/         Typer commands and interactive terminal application
  tui/         Textual application, widgets, themes, event rendering
```

The dependency direction must be:

```text
cli/tui ───────┐
server ────────┼──> runtime/coding ──> agent/ai/session
factory ───────┘
rlm ───────────────> runtime/coding/agent/session
```

Core packages must not import CLI, TUI, server, or Factory code.

## Phase 0: Project and dependency foundation

1. Replace the current monolithic execution path incrementally; do not delete working behavior until the new path has coverage.
2. Add the dependencies required by the Tau-style implementation:
   - `anyio`
   - `httpx`
   - `pydantic`
   - `rich`
   - `textual`
   - `typer`
3. Add HTTP server dependencies:
   - `fastapi` or Starlette-compatible routing
   - `uvicorn`
   - WebSocket support
4. Make RLM dependencies optional if practical:
   - `jupyter_client`
   - `ipykernel`
   - namespace serialization support
5. Add strict formatting, linting, typing, and test configuration.
6. Keep provider credentials out of module-import side effects. Configuration must be passed into constructors or loaded explicitly by the CLI.

## Milestone 1: Core agent product

Complete Phases 1–6. Phase 0 is prerequisite project setup, not part of either milestone. At the end of this milestone, Phi must work as a standalone interactive CLI, an embedded Python SDK, and an optional HTTP/SSE/WebSocket service with compatible file-backed sessions and optional RLM.

## Phase 1: Tau-style agent core

Implement the portable core first.

### Typed messages

Create Pydantic models for:

- user messages;
- assistant messages;
- tool-result messages;
- custom/system messages;
- ordered text, thinking, image, and tool-call content blocks;
- tool calls;
- usage and stop reasons.

Support conversion between typed messages and provider payloads.

### Typed tools

Create an `AgentTool` abstraction containing:

- name;
- label;
- description;
- JSON-schema parameters;
- async execution function;
- cancellation support;
- progress updates.

Return structured `AgentToolResult` values with content, details, and error state.

Keep the current `read`, `write`, `edit`, and `bash` behavior as coding-tool adapters rather than embedding them in the model loop.

### Provider interface

Define one provider-neutral streaming protocol:

```python
class ModelProvider(Protocol):
    async def stream_response(
        self,
        *,
        model: str,
        system: str,
        messages: list[AgentMessage],
        tools: list[AgentTool],
        signal: CancellationToken | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]: ...
```

Adapt the current providers to this protocol. Normalize text, thinking, tool-call, completion, usage, and error events.

### Agent loop and harness

Implement the Tau-style loop:

```text
agent_start
  turn_start
    provider stream
    assistant message events
    tool execution events
    tool results
  turn_end
agent_end
```

The loop must support:

- continuation after tool calls;
- cancellation;
- steering input while running;
- queued follow-up input;
- configurable maximum turns;
- event listeners;
- deterministic fake providers for tests.

Expose:

```python
harness = AgentHarness(config)
async for event in harness.prompt("Inspect this repository"):
    ...
```

## Phase 2: Coding session and file storage

### Coding session

Implement:

```python
session = await CodingSession.open(
    cwd=".",
    model="model-name",
    runtime=EmbeddedRuntime(),
)

async for event in session.prompt("Fix the failing tests"):
    ...
```

`CodingSession` owns:

- working directory;
- system prompt and project instructions;
- coding tools;
- model configuration;
- session store;
- event persistence;
- compaction and context reconstruction;
- cancellation;
- optional RLM runtime.

It must not own terminal rendering.

### Session format

Create a `SessionStore` with a configurable root and a compatibility profile for the existing JSONL layout.

The implementation must preserve:

- append-only JSONL files;
- workspace-derived session directories;
- timestamp-prefixed filenames ending in `_<session_id>.jsonl`;
- session header records;
- model-change records;
- message records;
- content block shapes;
- event IDs and `parentId` chains;
- timestamps;
- session metadata/update records.

The canonical records must support the following shapes:

```json
{"type":"session","version":3,"id":"...","timestamp":"...","cwd":"..."}
{"type":"model_change","id":"...","parentId":null,"timestamp":"...","provider":"...","modelId":"..."}
{"type":"message","message":{"role":"user","content":[{"type":"text","text":"..."}]}}
{"type":"message","message":{"role":"assistant","content":[{"type":"text","text":"..."}]}}
{"type":"message","message":{"role":"toolResult","content":[{"type":"text","text":"..."}],"toolCallId":"...","toolName":"...","isError":false}}
```

Do not hard-code an application-specific home directory. Support:

```text
--session-root PATH
PHI_SESSION_ROOT=PATH
```

The default root may be Phi's own user data directory, but an operator must be able to point Phi at an existing compatible session root.

### Storage requirements

- Use file locks for concurrent writers.
- Flush each appended record before publishing the corresponding event.
- Never rewrite the historical JSONL file for ordinary operations.
- Derive session lists and summaries by scanning files; do not maintain a database or required index.
- Tolerate incomplete trailing lines during recovery.
- Provide session replay, branch/leaf navigation, resume, export, and deletion.
- Add golden-file tests for existing compatible sessions.

## Phase 3: Interactive CLI

The default command must behave like a small terminal coding agent:

```bash
phi
phi --cwd /path/to/project
phi --session SESSION_ID
phi -p "summarize this repository"
```

Use the same terminal stack and design principles as Tau:

- Typer for command parsing;
- Textual for the interactive TUI;
- Rich for non-interactive and formatted output;
- one event renderer shared by TUI, print mode, JSON output, and transcript output.

Implement the first CLI commands:

```text
phi                         interactive session
phi -p PROMPT               print/one-shot mode
phi sessions                list and inspect sessions
phi resume SESSION_ID       resume a session
phi serve                   start the optional server
phi version
```

The interactive TUI must support:

- streaming assistant text;
- thinking/tool activity display;
- tool results and errors;
- interrupt/cancel;
- steering and follow-up messages;
- session resume;
- model selection;
- compaction;
- RLM status when RLM is enabled.

Keep the CLI functional in embedded mode before adding server connectivity.

## Phase 4: Runtime backends and client SDK

Define a runtime abstraction shared by local and remote execution:

```python
class RuntimeBackend(Protocol):
    async def open_session(self, config) -> SessionHandle: ...
    async def prompt(self, session_id, message) -> AsyncIterator[Event]: ...
    async def inspect_session(self, session_id) -> SessionSnapshot: ...
    async def cancel(self, session_id) -> None: ...
```

Implement:

```text
EmbeddedRuntime   direct in-process calls
ServerRuntime     HTTP/WebSocket client calls
```

Expose a public SDK facade:

```python
from phi import AgentHarness, CodingSession, PhiClient

# Embedded
session = await CodingSession.open(cwd=".")

# Remote
client = PhiClient("http://localhost:8787", token="...")
session = await client.sessions.open(cwd=".")

async for event in session.prompt("Continue the work"):
    print(event)
```

Local and remote sessions must use the same Pydantic event types and session semantics.

## Phase 5: HTTP and WebSocket server

Implement `phi serve` using an ASGI server.

Required configuration:

```text
--host
--port
--session-root
--working-root
--token or authentication provider
--cors-origin
```

The server must be usable by generic clients. It must not contain frontend-specific naming or business logic.

### HTTP API

Provide stable versioned routes while retaining unversioned compatibility aliases where needed:

```text
GET    /health
GET    /capabilities

GET    /sessions
GET    /sessions/{session_id}
PATCH  /sessions/{session_id}
DELETE /sessions/{session_id}
GET    /sessions/{session_id}/events
POST   /sessions/{session_id}/prompt
POST   /sessions/{session_id}/cancel

GET    /runs
GET    /runs/{run_id}
GET    /runs/{run_id}/events
```

Also provide an HTTP streaming endpoint compatible with existing clients:

```text
POST /chat/stream
```

It should emit SSE records containing normalized event payloads, including session creation, tokens, tool calls, tool results, completion, and errors.

HTTP endpoints must:

- validate session IDs and paths;
- return JSON errors;
- support authorization through a configurable mechanism;
- never expose arbitrary filesystem paths;
- use the same SessionStore as embedded mode.

### WebSocket API

Provide a single bidirectional endpoint:

```text
/ws
```

Use JSON envelopes with explicit operation and resource fields:

```json
{"op":"authenticate","token":"..."}
{"op":"subscribe","resource":"session","id":"...","after":"event-id"}
{"op":"prompt","session_id":"...","content":"..."}
{"op":"cancel","session_id":"..."}
{"op":"subscribe","resource":"run","id":"...","after":"event-id"}
```

Server messages must include:

```json
{"type":"event","resource":"session","id":"...","event":{...}}
{"type":"ack","request_id":"..."}
{"type":"error","code":"...","message":"..."}
```

Requirements:

- stable event IDs;
- replay from an `after` event ID;
- reconnect support;
- ping/pong and idle timeouts;
- cancellation on disconnect according to session policy;
- bounded per-client queues;
- authorization before subscriptions;
- no credentials in logs;
- configurable CORS and WebSocket origin checks.

Use HTTP for request/response and SSE for compatibility. Use WebSocket for bidirectional control and multiplexed live events. All three transports must map to the same internal event bus.

## Phase 6: Optional RLM runtime

RLM must be an optional capability of a session/runtime, not a prerequisite for the CLI or server.

Implement:

```text
persistent IPython kernel per enabled session
Python-side rlm API
host-request bridge
child-agent registry
depth and budget limits
cancellation and restart
namespace snapshots after the basic runtime works
```

Illustrative SDK usage:

```python
session = await CodingSession.open(
    cwd=".",
    rlm=True,
)

child = await session.rlm("Inspect the failing test independently")
result = await session.rlm.wait(child.id)
```

The host owns kernel lifecycle, tools, permissions, child sessions, and event persistence. The kernel only requests host operations through a validated bridge.

Persist RLM state as files:

```text
<data-root>/rlm/<session-id>/namespace.snapshot
<data-root>/rlm/<session-id>/events.jsonl
<data-root>/rlm/<session-id>/children.jsonl
```

Expose RLM events through the normal event stream and WebSocket subscriptions.

## Milestone 2: Self-improving agent platform

Complete the remaining phases. Start with the Factory optimization loop using the existing coding-agent behavior. Add System 1/System 2 orchestration only after Factory rollouts, evaluation, and agent-state updates are working.

## Phase 7: Factory optimization layer

Implement a separate optional package named `factory` before introducing System 1/System 2 orchestration. The first version must optimize the existing coding-agent policy as a black box.

Public concepts:

```python
agent = AgentSpec(...)

factory = Factory(
    agent=agent,
    dataset=dataset,
    evaluator=evaluator,
    optimizer=optimizer,
)

await factory.run()
```

`AgentSpec` initially contains the externally controllable agent state:

- system/developer prompts;
- model and routing choice;
- tool policy;
- memory;
- skills;
- examples;
- retry and planning strategies;
- provider configuration references, without storing credentials in run artifacts.

Reserve extension points for later reasoning policies, but do not require System 1/System 2 to run a Factory rollout.

A factory iteration must:

1. sample a task;
2. create a fresh sandbox or branch;
3. run a normal embedded or server-backed coding session;
4. capture the complete trace;
5. evaluate tests, lint, runtime behavior, and diff quality;
6. assign credit over the trajectory;
7. produce an update proposal;
8. validate the candidate on held-out tasks;
9. promote only accepted agent-spec versions.

Use black-box strategies initially:

- reflection-based memory updates;
- prompt mutation;
- model and provider selection;
- tool-policy mutation;
- skill extraction;
- population-based candidates.

### Factory file layout

```text
<data-root>/factory/runs/<run-id>/metadata.json
<data-root>/factory/runs/<run-id>/events.jsonl
<data-root>/factory/runs/<run-id>/agent-specs/<version>.json
<data-root>/factory/runs/<run-id>/rollouts/<rollout-id>/trace.jsonl
<data-root>/factory/runs/<run-id>/rollouts/<rollout-id>/result.json
```

Factory runs must be resumable from files and observable through HTTP and WebSocket APIs. Expose run summaries, rollout status, event logs, scores, diagnoses, and agent-spec changes without requiring a database.

## Phase 8: System 1/System 2 reasoning

Add a reasoning orchestration layer above `AgentHarness`.

### System 1

A fast policy for ordinary action selection:

- inspect files;
- run focused commands;
- apply small edits;
- follow known skills and heuristics.

### System 2

A deliberate policy invoked selectively for:

- uncertainty;
- repeated failures;
- contradictory evidence;
- risky or large changes;
- stalled progress;
- symbolic constraint violations;
- explicit user request.

System 2 may use RLM child agents, alternative models, planning, reflection, and trajectory analysis.

### Symbolic state

Maintain an explicit world state containing:

- task and goals;
- repository facts;
- file and dependency information;
- test/lint status;
- constraints;
- current plan;
- observed failures;
- termination conditions.

Models propose actions. A symbolic validator checks actions before execution. Test results and tool results update the symbolic state.

Do not let System 1 or System 2 directly mutate durable agent policy. They emit typed update proposals instead.

## Phase 9: Server-managed jobs

The server may manage sessions, RLM kernels, and Factory runs, but it must remain optional.

Implement a file-backed registry:

```text
<data-root>/runtime/sessions.jsonl
<data-root>/runtime/jobs.jsonl
<data-root>/runtime/leases/<id>.lock
```

The registry is a recovery aid, not the source of truth. Session and run files remain authoritative.

On server restart:

- discover sessions and runs by scanning files;
- mark stale jobs as interrupted;
- reconnect or restart RLM kernels according to policy;
- allow clients to replay events from stable IDs.

## Phase 10: Testing and acceptance criteria

### Core tests

- typed message serialization;
- provider event normalization;
- tool execution and cancellation;
- steering and follow-up behavior;
- deterministic agent-loop tests.

### Storage tests

- read existing compatible JSONL fixtures;
- write byte/schema-compatible records;
- preserve parent chains;
- resume and branch sessions;
- recover from incomplete trailing lines;
- concurrent append locking;
- scan without a database.

### CLI/TUI tests

- interactive startup;
- print mode;
- resume by session ID;
- streamed tokens and tool events;
- interrupt behavior;
- shared event rendering.

### Transport tests

- embedded and remote event parity;
- HTTP session lifecycle;
- SSE streaming;
- WebSocket authentication;
- subscribe/replay/reconnect;
- prompt and cancellation;
- bounded queues and disconnect handling.

### RLM tests

- opt-in kernel startup;
- host bridge request/response;
- child lifecycle;
- depth and budget limits;
- restart and snapshot behavior;
- RLM events visible through SDK and transports.

### Factory tests

- isolated rollouts;
- evaluator results;
- trace persistence;
- update proposal validation;
- held-out validation before promotion;
- run resume;
- live run events over HTTP/WebSocket.

## Implementation order

### Prerequisite: Phase 0

1. Project and dependency foundation.

### Milestone 1: Phases 1–6

2. Typed agent core and provider interface.
3. Coding tools and `CodingSession`.
4. Compatible JSONL `SessionStore`.
5. Embedded SDK.
6. Textual/Rich/Typer CLI.
7. HTTP API, SSE, and WebSocket protocol.
8. Remote SDK client and server-managed sessions.
9. Optional RLM runtime.

### Milestone 2: Phases 7–10

10. Factory rollouts, evaluation, and optimization using the existing coding-agent behavior.
11. System 1/System 2 orchestration and symbolic state.
12. Server-managed Factory jobs and observability.
13. Full acceptance and integration test suite.

At every phase, preserve a working standalone CLI and run the full test suite. No phase should introduce a required database, required server process, or required RLM kernel.
