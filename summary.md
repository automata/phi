# Prime Agent RLM and Tau API Summary

## 1. Prime Agent's RLM implementation

Prime Agent's RLM is a **persistent IPython control plane** around the agent.

### Architecture

```text
Agent host
  ├── owns model calls, tools, sessions, child agents
  └── starts/manages an IPython kernel

IPython kernel
  ├── persistent Python namespace
  ├── executes model-generated code
  ├── exposes `rlm`, skills, and harness APIs
  └── calls back into the host through Jupyter Comm messages
```

Relevant files:

- `prime-agent/packages/coding-agent/src/core/tools/ipython.ts`
- `prime-agent/packages/coding-agent/src/core/kernel/index.ts`
- `prime-agent/prime-agent-runtime/src/rlm/__init__.py`
- `prime-agent/packages/coding-agent/src/core/rlm-runtime.ts`
- `prime-agent/packages/coding-agent/src/core/agent-session.ts`

### IPython tool

The `ipython` tool:

- launches one persistent IPython kernel per session;
- preserves variables, imports, helper functions, and async tasks between calls;
- executes Python code and `%%bash` cells;
- captures stdout, stderr, return values, exceptions, diffs, images, and agent messages;
- serializes the namespace with `dill`;
- restores state after session resume or kernel restart;
- serializes executions so two cells cannot run concurrently;
- supports interruption, restart, and cancellation.

The kernel is bootstrapped with:

```python
import rlm
rlm = rlm.rlm
```

Python skills are also imported into the kernel and made callable.

### Host bridge

The kernel-side `rlm.host_request()` opens a Jupyter Comm named `host.request`:

```python
await host_request("rlm.run", {"prompt": "...", "kwargs": {...}})
```

The TypeScript host:

1. receives the Comm message;
2. looks up a handler by request type;
3. executes the host-side operation;
4. replies with `{status: "ok", ...}` or `{status: "error", ...}`.

This generic bridge is used for:

- `rlm.run`
- `rlm.find_models`
- `rlm.list_subagents`
- `rlm.delete_subagent`
- goals
- compaction
- refinement
- agent messaging
- agent observation
- heartbeats
- MCP integrations

### Recursive subagents

The Python API is:

```python
child = await rlm("review the API", name="api-reviewer")
```

Important behavior:

- `rlm()` returns immediately after child admission;
- it does not wait for the child's answer;
- the returned handle contains `rlm_child_id`, `name`, `session_dir`, and `model`;
- children run in separate sessions and directories;
- children inherit the parent's model, tools, system configuration, and working directory;
- recursion is limited using `RLM_DEPTH` and `RLM_MAX_DEPTH`;
- children can optionally choose an authenticated model using `rlm.find_models()`;
- child status is tracked as queued/running/completed/error/cancelled;
- completed children remain inspectable until explicitly deleted.

The child's answer arrives through:

```python
await agent_message.send(answer, receiver_role="parent")
```

or through files written into the child session directory.

The host maintains the child registry, cancellation callbacks, lifecycle events, usage attribution, retention, deletion, and UI/ACP updates.

### Continual harness

`prime-agent-runtime/src/rlm/harness.py` stores persistent JSON state containing:

- prompt notes;
- memories;
- skills;
- reusable subagent specifications;
- refinement events.

It supports local/session-scoped state and global state:

```python
rlm.harness.create_memory(...)
rlm.harness.create_skill(...)
rlm.harness.create_subagent(...)
rlm.harness.record_refinement(...)
rlm.harness.overview()
```

This is separate from RLM itself:

```text
Continual harness = persisted reusable knowledge/configuration
RLM = runtime, IPython kernel, recursion, host bridge
```

### What Phi would need for equivalent RLM functionality

Recommended modules:

```text
phi/
  agent/
    harness.py
    session.py
    events.py
    messages.py
    tools.py
  ai/
    provider.py
    openrouter.py
    codex.py
  rlm/
    runtime.py          # Python-side rlm API
    kernel.py           # IPython process manager
    bridge.py           # host_request protocol
    subagents.py        # child lifecycle
    state.py            # namespace snapshot/restore
    harness.py          # persistent continual harness
  coding/
    tools.py
    session.py
```

The minimum implementation should be:

1. Replace Phi's current plain `dict` transcript with typed message models.
2. Add a persistent IPython kernel managed by Phi.
3. Add a Python `rlm` module exposing:
   - `rlm(prompt, **kwargs)`
   - `rlm.run(...)`
   - `rlm.find_models(...)`
   - `rlm.list_subagents()`
   - `rlm.delete_subagent(...)`
   - `rlm.host_request(...)`
4. Add a host request dispatcher.
5. Add host-owned child `AgentSession` objects.
6. Add depth limits and child directories.
7. Make child results arrive through messaging/files rather than the `rlm()` return value.
8. Add namespace snapshots only after the basic kernel works.

Since Phi is Python, `jupyter_client`/`ipykernel` could replace Prime Agent's hand-written Jupyter/ZMQ protocol implementation.

---

## 2. Tau's main API

Tau is not currently an RLM implementation. Its main contribution is a clean, layered agent API.

```text
tau_coding → tau_agent → tau_ai
```

### `tau_agent`: portable agent core

Public facade: `tau/src/tau_agent/__init__.py`

Core APIs:

```python
harness = AgentHarness(
    AgentHarnessConfig(
        provider=provider,
        model="model-name",
        system="You are a coding agent.",
        tools=[...],
    )
)

async for event in harness.prompt("Inspect this repository"):
    ...
```

`AgentHarness` owns:

- in-memory transcript;
- prompting and continuation;
- steering messages;
- follow-up messages;
- cancellation;
- event listeners;
- tool execution through the agent loop.

The low-level loop is:

```python
run_agent_loop(...)
```

It repeatedly:

1. sends the current context to the provider;
2. streams an assistant response;
3. collects tool calls;
4. executes tools;
5. appends tool results;
6. continues until no more tools are requested.

### Typed messages

Tau uses Pydantic models instead of raw dictionaries:

- `UserMessage`
- `AssistantMessage`
- `ToolResultMessage`
- `CustomMessage`
- `BashExecutionMessage`
- `CompactionSummaryMessage`
- `ToolCall`
- `Usage`

Assistant content is represented as ordered blocks:

```python
AssistantMessage(
    content=[
        TextContent(text="..."),
        ToolCall(name="read", arguments={"path": "README.md"}),
    ]
)
```

### Typed tools

Tools are ordinary async functions wrapped in `AgentTool`:

```python
AgentTool(
    name="read",
    label="read",
    description="Read a file",
    parameters={...},
    execute_fn=execute,
)
```

Results are structured:

```python
AgentToolResult(
    content=[TextContent(text="...")],
    details={...},
    is_error=False,
)
```

Tools support cancellation and streaming progress callbacks.

### Event-first API

Tau never makes the core render output directly. It emits events:

```text
agent_start
turn_start
message_start
message_update
message_end
tool_execution_start
tool_execution_update
tool_execution_end
turn_end
agent_end
```

Frontends consume those events. The TUI, print mode, JSON output, and custom clients all use the same event stream.

### `tau_ai`: provider abstraction

`tau_ai` normalizes provider-specific streaming APIs into a provider-neutral interface:

```python
class ModelProvider(Protocol):
    def stream_response(
        self,
        *,
        model: str,
        system: str,
        messages: list[AgentMessage],
        tools: list[AgentTool],
        signal: CancellationToken | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        ...
```

Providers emit normalized text, thinking, tool-call, completion, and error events.

### `tau_coding`: application layer

`CodingSession` wraps `AgentHarness` with coding-agent behavior:

```python
session = await CodingSession.load(config)

async for event in session.prompt("Fix the failing tests"):
    render(event)
```

It adds:

- durable JSONL sessions;
- session resume and branching;
- coding tools;
- project context and `AGENTS.md`;
- skills and prompt templates;
- slash commands;
- compaction;
- provider/model switching;
- thinking-level controls;
- session statistics;
- extensions;
- project trust;
- export.

The intended custom frontend API is essentially:

```python
async for event in session.prompt(text):
    render_event(event)
```

For input while the agent is busy:

```python
session.prompt(text, streaming_behavior="steer")
session.prompt(text, streaming_behavior="follow_up")
```

---

## 3. How Phi should adopt Tau's API

Phi currently has:

- a monolithic `llm.py`;
- synchronous generators;
- raw dictionary messages;
- globally configured tools;
- environment variables required at import time;
- no reusable harness/session abstraction.

A good migration path is:

### Phase 1: Tau-style core

Create:

```text
phi/agent/messages.py
phi/agent/events.py
phi/agent/tools.py
phi/agent/provider.py
phi/agent/loop.py
phi/agent/harness.py
```

Convert the current `prompt()` function into an async event-producing loop.

### Phase 2: Provider adapters

Keep the existing OpenRouter and Codex implementations, but make both implement one provider protocol. Move model credentials and configuration out of module globals.

### Phase 3: Coding session

Add:

```python
session = await CodingSession.load(...)
async for event in session.prompt(...):
    ...
```

This should own Phi's coding tools, working directory, system prompt, and persistence.

### Phase 4: JSONL sessions

Use Tau's append-only tree model:

```text
session_info
model_change
user message
assistant message
tool result
leaf
compaction
```

This enables resume, branching, and later RLM child sessions.

### Phase 5: RLM kernel

Add the persistent IPython kernel and host bridge on top of `CodingSession`.

The key design principle should be:

```text
AgentHarness = reusable brain
CodingSession = coding environment
RLM = persistent Python control plane and recursive orchestration
Frontend = event consumer
```

This gives Phi Tau's clean public API while adding Prime Agent's more powerful RLM runtime later.
