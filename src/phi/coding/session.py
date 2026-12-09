"""Durable coding sessions built on the portable agent harness."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..agent import AgentEvent, AgentHarness, AgentHarnessConfig, AgentMessage, AgentTool
from ..agent.messages import UserMessage
from ..ai import ModelProvider
from ..session import SessionStore
from .tools import coding_tools

_DEFAULT_SYSTEM = (
    "You are Phi, a careful coding agent. Inspect the repository before making changes. "
    "Use the available tools, keep edits focused, and verify your work."
)


@dataclass(slots=True)
class CodingSessionConfig:
    cwd: str | Path = "."
    model: str = ""
    system_prompt: str | None = None
    provider: ModelProvider | None = None
    tools: list[AgentTool] | None = None
    session_root: str | Path | None = None
    session_id: str | None = None
    max_turns: int = 20
    runtime: Any = None
    rlm: bool = False

    @property
    def system(self) -> str:
        return self.system_prompt or _DEFAULT_SYSTEM


class CodingSession:
    """A working directory, harness, and append-only durable transcript.

    Rendering is intentionally absent from this class.  Consumers receive the
    same :class:`~phi.agent.events.AgentEvent` values as an embedded harness.
    """

    def __init__(
        self,
        *,
        config: CodingSessionConfig,
        store: SessionStore,
        session_id: str,
        session_path: Path,
        harness: AgentHarness,
    ) -> None:
        self.config = config
        self.cwd = Path(config.cwd).expanduser().resolve()
        self.model = config.model
        self.store = store
        self.session_id = session_id
        self.path = session_path
        self.session_path = session_path
        self.runtime = config.runtime
        self.rlm_enabled = config.rlm
        self.harness = harness
        self._persisted_messages: set[int] = set()
        self._closed = False
        self._last_record_id: str | None = store.leaf_id(session_id)
        self.harness.add_listener(self._persist_event)

    @classmethod
    async def open(
        cls,
        cwd: str | Path = ".",
        model: str = "",
        runtime: Any = None,
        *,
        system: str | None = None,
        system_prompt: str | None = None,
        provider: ModelProvider | None = None,
        tools: list[AgentTool] | None = None,
        session_root: str | Path | None = None,
        session_store: SessionStore | None = None,
        max_turns: int = 20,
        session_id: str | None = None,
        rlm: bool = False,
    ) -> CodingSession:
        """Open a new session, or resume ``session_id`` when supplied."""
        root = session_store or SessionStore(
            session_root
            if session_root is not None
            else getattr(runtime, "session_root", None)
        )
        resolved_cwd = Path(cwd).expanduser().resolve()
        if session_id is None:
            sid, path = root.create(cwd=resolved_cwd)
            if model or provider is not None:
                provider_name = _provider_name(provider, model)
                root.append_model_change(sid, provider=provider_name, model=model)
        else:
            path = root.open(session_id)
            sid = session_id
            header = root.header(sid)
            if not model:
                model = _session_model(root, sid) or str(header.get("model") or "")
            if cwd == "." and header.get("cwd"):
                resolved_cwd = Path(str(header["cwd"])).expanduser().resolve()

        prompt_system = system_prompt if system_prompt is not None else system
        if prompt_system is None:
            prompt_system = _load_project_instructions(resolved_cwd) or _DEFAULT_SYSTEM
        message_list = root.messages(sid)
        harness = AgentHarness(
            AgentHarnessConfig(
                provider=provider,
                model=model,
                system=prompt_system,
                tools=tools if tools is not None else coding_tools(resolved_cwd),
                max_turns=max_turns,
            )
        )
        harness.messages = list(message_list)
        session = cls(
            config=CodingSessionConfig(
                cwd=resolved_cwd,
                model=model,
                system_prompt=prompt_system,
                provider=provider,
                tools=harness.config.tools,
                session_root=root.root,
                session_id=sid,
                max_turns=max_turns,
                runtime=runtime,
                rlm=rlm,
            ),
            store=root,
            session_id=sid,
            session_path=path,
            harness=harness,
        )
        session._persisted_messages = {id(message) for message in message_list}
        return session

    @classmethod
    async def load(
        cls,
        session_id: str,
        *,
        session_root: str | Path | None = None,
        session_store: SessionStore | None = None,
        provider: ModelProvider | None = None,
        model: str = "",
        system: str | None = None,
        system_prompt: str | None = None,
        max_turns: int = 20,
        runtime: Any = None,
        rlm: bool = False,
    ) -> CodingSession:
        """Resume a session by id."""
        info_store = session_store or SessionStore(session_root)
        info = info_store.find(session_id)
        return await cls.open(
            cwd=info.cwd or ".",
            model=model or info.model or "",
            runtime=runtime,
            system=system if system is not None else system_prompt,
            provider=provider,
            session_root=info_store.root,
            session_store=info_store,
            max_turns=max_turns,
            session_id=session_id,
            rlm=rlm,
        )

    @property
    def messages(self) -> list[AgentMessage]:
        return self.harness.transcript

    @property
    def transcript(self) -> list[AgentMessage]:
        return self.messages

    @property
    def id(self) -> str:
        return self.session_id

    @property
    def is_running(self) -> bool:
        return self.harness.is_running

    @property
    def system_prompt(self) -> str:
        return self.harness.config.system

    def prompt(
        self, text: str, *, streaming_behavior: str = "auto"
    ) -> AsyncIterator[AgentEvent]:
        if self._closed:
            raise RuntimeError("session is closed")
        return self.harness.prompt(text, streaming_behavior=streaming_behavior)

    def steer(self, text: str) -> AsyncIterator[AgentEvent]:
        return self.prompt(text, streaming_behavior="steer")

    def follow_up(self, text: str) -> AsyncIterator[AgentEvent]:
        return self.prompt(text, streaming_behavior="follow_up")

    def cancel(self) -> None:
        self.harness.cancel()

    def set_model(self, model: str, *, provider: str | None = None) -> None:
        """Change the model for subsequent turns and persist the change."""
        self.model = model
        self.harness.config.model = model
        provider_name = provider or _provider_name(self.config.provider, model)
        self._last_record_id = self.store.append_model_change(
            self.session_id,
            provider=provider_name,
            model=model,
            parent_id=self._last_record_id,
        )

    async def compact(self, summary: str, *, keep_last: int = 4) -> None:
        """Persist a compaction marker and reduce the in-memory context.

        Compaction is deliberately explicit in this phase: callers provide the
        summary, so no extra model call or provider-specific token estimator is
        required.
        """
        if keep_last < 0:
            raise ValueError("keep_last must be non-negative")
        prior = self._last_record_id
        self._last_record_id = self.store.append(
            self.session_id,
            {"type": "compaction", "summary": summary, "keepLast": keep_last},
            parent_id=prior,
        )
        self.harness.messages = self.harness.messages[-keep_last:] if keep_last else []

    async def branch(self, *, leaf_id: str | None = None) -> CodingSession:
        sid, _path = self.store.branch(self.session_id, leaf_id=leaf_id, cwd=self.cwd)
        return await CodingSession.load(
            sid,
            session_store=self.store,
            provider=self.config.provider,
            model=self.model,
            system=self.system_prompt,
            max_turns=self.config.max_turns,
            runtime=self.runtime,
            rlm=self.rlm_enabled,
        )

    def replay(self, *, leaf_id: str | None = None) -> list[Any]:
        return self.store.replay(self.session_id, leaf_id=leaf_id)

    def export(self, destination: str | Path | None = None) -> str | Path:
        return self.store.export(self.session_id, destination)

    async def close(self) -> None:
        self._closed = True
        self.cancel()

    def _persist_event(self, item: AgentEvent) -> None:
        """Persist logical records before the event is yielded to callers."""
        if item.type == "turn_start":
            # The harness appends the user message immediately before emitting
            # turn_start.  This ordering gives the store a durable user record
            # before the frontend observes the turn.
            for message in reversed(self.harness.messages):
                if isinstance(message, UserMessage):
                    self._persist_message(message)
                    break
        elif item.type == "message_end" and item.message is not None:
            record_id = self._persist_message(item.message)
            if record_id is not None:
                item.event_id = record_id
        elif item.type == "tool_execution_end" and item.tool_result is not None:
            record_id = self._persist_message(item.tool_result)
            if record_id is not None:
                item.event_id = record_id
        elif item.type == "agent_end":
            self._last_record_id = self.store.append_update(
                self.session_id,
                {"status": item.status or "completed"},
                parent_id=self._last_record_id,
            )

    def _persist_message(self, message: AgentMessage) -> str | None:
        key = id(message)
        if key in self._persisted_messages:
            return self._last_record_id
        self._last_record_id = self.store.append_message(
            self.session_id, message, parent_id=self._last_record_id
        )
        self._persisted_messages.add(key)
        return self._last_record_id


def _provider_name(provider: ModelProvider | None, model: str) -> str:
    if provider is not None:
        name = provider.__class__.__name__.removesuffix("Provider")
        return name.lower() or "custom"
    if model.startswith(("openai-codex/", "codex/")):
        return "openai-codex"
    return os.environ.get("LLM_PROVIDER", "openrouter").lower()


def _session_model(store: SessionStore, session_id: str) -> str | None:
    for record in store.records(session_id):
        if record.type == "model_change":
            value = record.data.get("modelId", record.data.get("model"))
            if value:
                return str(value)
    return None


def _load_project_instructions(cwd: Path) -> str | None:
    candidates = [cwd / "AGENTS.md", cwd / ".phi" / "AGENTS.md"]
    # Include parent instructions, nearest first, without reading outside the
    # workspace's ancestry. This is intentionally synchronous startup IO.
    candidates.extend(parent / "AGENTS.md" for parent in cwd.parents)
    contents: list[str] = []
    seen: set[Path] = set()
    for path in candidates:
        path = path.resolve()
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        try:
            contents.append(f"\n## Instructions from {path}\n{path.read_text(encoding='utf-8')}")
        except OSError:
            continue
    return "\n".join(contents) or None


__all__ = ["CodingSession", "CodingSessionConfig"]
