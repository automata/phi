# AGENTS.md

## Conversational style

- Keep responses concise and technical.
- Do not add filler, emojis, or unrelated commentary.
- State the files changed and validation performed when completing work.

## Project structure

- `src/phi/agent/` contains the transport-neutral agent loop, messages, tools, and events.
- `src/phi/ai/` contains provider interfaces and provider adapters.
- `src/phi/coding/` contains the coding-session layer and working-directory tools.
- `src/phi/session/` contains append-only JSONL storage and session tree navigation.
- `src/phi/runtime/` contains runtime backends and runtime configuration.
- `tests/` contains the test suite.

Keep dependency direction intact: core agent and storage code must not import CLI, TUI,
server, or Factory layers. Provider credentials must never be required as an import-time
side effect.

## Python guidelines

- Use Python 3.11 syntax and type annotations.
- Import every module at the beginning of the file. Do not add imports inside functions,
  methods, or conditional branches. Resolve dependency cycles by restructuring modules,
  not by using local imports.
- Prefer small, focused changes over rewrites.
- Keep public APIs typed and data-oriented. Use Pydantic models for wire-facing messages
  and events, and preserve existing JSONL field names and parent chains.
- Keep I/O asynchronous at public session boundaries. Move blocking filesystem and
  subprocess work off the event loop.
- Do not render terminal output from agent or coding-session logic; emit typed events for
  frontends to consume.
- Do not store credentials, tokens, generated session data, or local environment files
  in the repository.
- Use append-only writes for session history. Do not rewrite historical JSONL for normal
  operations, and flush durable records before publishing dependent events.

## Editing and validation

- Check nearby code and related tests before editing.
- Preserve OpenRouter, OpenAI Codex/subscription, and existing tool behavior when changing
  provider or coding-session code.
- Add or update tests for storage compatibility, typed serialization, resume behavior,
  cancellation, and provider changes as appropriate.
- Run these checks before completing a change:

```bash
source .venv/bin/activate
ruff check src tests
mypy src
pytest -q
```

Do not manually edit generated package metadata or cache directories.
