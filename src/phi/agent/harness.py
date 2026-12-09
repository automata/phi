"""The portable, event-first agent harness."""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

from ..ai.legacy import LegacyProvider
from ..ai.provider import AssistantMessageEvent, ModelProvider
from .events import AgentEvent, event
from .messages import (
    AgentMessage,
    AssistantMessage,
    TextContent,
    ThinkingContent,
    ToolCallContent,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from .tools import AgentTool, AgentToolResult, CancellationToken

EventListener = Callable[[AgentEvent], Any]


@dataclass(slots=True)
class AgentHarnessConfig:
    provider: ModelProvider | None = None
    model: str = ""
    system: str = ""
    tools: list[AgentTool] = field(default_factory=list)
    max_turns: int = 20

    @property
    def system_prompt(self) -> str:
        return self.system


class AgentHarness:
    """Run a model/tool conversation without knowing anything about a frontend."""

    def __init__(self, config: AgentHarnessConfig) -> None:
        self.config = config
        self.messages: list[AgentMessage] = []
        self.listeners: list[EventListener] = []
        self.signal = CancellationToken()
        self._active = False
        self._steering: asyncio.Queue[str] = asyncio.Queue()
        self._follow_up: asyncio.Queue[str] = asyncio.Queue()
        self._task: asyncio.Task[Any] | None = None
        self._event_buffer: list[AgentEvent] | None = None

    @property
    def transcript(self) -> list[AgentMessage]:
        return list(self.messages)

    @property
    def is_running(self) -> bool:
        return self._active

    def steer(self, text: str) -> AsyncIterator[AgentEvent]:
        return self.prompt(text, streaming_behavior="steer")

    def follow_up(self, text: str) -> AsyncIterator[AgentEvent]:
        return self.prompt(text, streaming_behavior="follow_up")

    def add_listener(self, listener: EventListener) -> None:
        self.listeners.append(listener)

    def remove_listener(self, listener: EventListener) -> None:
        if listener in self.listeners:
            self.listeners.remove(listener)

    def cancel(self) -> None:
        self.signal.cancel()
        for tool in self.config.tools:
            tool.cancel()

    def prompt(
        self,
        text: str,
        *,
        streaming_behavior: str = "auto",
    ) -> AsyncIterator[AgentEvent]:
        """Return an event stream for a prompt.

        Calling this while a run is active queues input immediately, which
        makes steering/follow-up possible from another asyncio task. The
        returned stream contains an acknowledgement for queued input.
        """
        if self._active:
            behavior = streaming_behavior
            if behavior == "auto":
                behavior = "follow_up"
            if behavior not in {"steer", "follow_up"}:
                raise ValueError("streaming_behavior must be 'auto', 'steer', or 'follow_up'")
            (self._steering if behavior == "steer" else self._follow_up).put_nowait(text)
            return self._queued_events(text, behavior)
        return self._run_prompt(text)

    async def _queued_events(self, text: str, behavior: str) -> AsyncIterator[AgentEvent]:
        yield event("input_queued", data={"content": text, "behavior": behavior})

    async def _run_prompt(self, text: str) -> AsyncIterator[AgentEvent]:
        if self._active:
            # The check in prompt() normally handles this; this guard also
            # protects callers racing the first iteration of the generator.
            self._follow_up.put_nowait(text)
            async for item in self._queued_events(text, "follow_up"):
                yield item
            return
        self._active = True
        self._task = asyncio.current_task()
        provider = self.config.provider
        if provider is None:
            provider = LegacyProvider()
        tools = {tool.name: tool for tool in self.config.tools}

        turns = 0
        pending: str | None = text
        run_status = "completed"
        try:
            yield await self._emit("agent_start", data={"model": self.config.model})
            while turns < self.config.max_turns:
                self.signal.raise_if_cancelled()
                if pending is not None:
                    self.messages.append(UserMessage(content=[TextContent(text=pending)]))
                yield await self._emit("turn_start", data={"turn": turns + 1})
                assistant, usage, provider_error, stream_events = await self._stream_turn(provider, tools)
                for stream_event in stream_events:
                    yield stream_event
                if provider_error is not None:
                    run_status = "error"
                    yield await self._emit("error", error=provider_error)
                    break
                assert assistant is not None
                self.messages.append(assistant)
                if usage is not None:
                    yield await self._emit("usage", usage=usage)

                tool_calls = assistant.tool_calls
                if tool_calls:
                    for call in tool_calls:
                        tool = tools.get(call.name)
                        yield await self._emit(
                            "tool_execution_start",
                            tool_call={"id": call.id, "name": call.name, "arguments": call.arguments},
                        )
                        if tool is None:
                            result = AgentToolResult(
                                content=[TextContent(text=f"unknown tool: {call.name}")],
                                is_error=True,
                            )
                        else:
                            async def update(progress: str, call_id: str = call.id) -> None:
                                await self._emit(
                                    "tool_execution_update",
                                    tool_call={"id": call_id},
                                    delta=progress,
                                )

                            self._event_buffer = []
                            result = await tool.execute(call.id, call.arguments, self.signal, update)
                            progress_events = self._event_buffer
                            self._event_buffer = None
                            for progress_event in progress_events:
                                yield progress_event
                        tool_result = ToolResultMessage(
                            content=result.content,
                            tool_call_id=call.id,
                            tool_name=call.name,
                            is_error=result.is_error,
                            details=result.details,
                        )
                        self.messages.append(tool_result)
                        yield await self._emit(
                            "tool_execution_end",
                            tool_result=tool_result,
                            status="error" if result.is_error else "completed",
                        )
                    yield await self._emit("turn_end", data={"turn": turns + 1})
                    turns += 1
                    pending = await self._next_input()
                    # With no queued input, continue using the assistant/tool
                    # messages already in the transcript.
                    continue

                yield await self._emit("turn_end", data={"turn": turns + 1})
                turns += 1
                pending = await self._next_input()
                if pending is None:
                    break

            if turns >= self.config.max_turns and not self.signal.cancelled:
                yield await self._emit("status", status=f"stopped: reached max_turns={self.config.max_turns}")
            final_status = "cancelled" if self.signal.cancelled else run_status
            yield await self._emit("agent_end", status=final_status)
        except asyncio.CancelledError:
            yield await self._emit("agent_end", status="cancelled")
        except Exception as exc:
            yield await self._emit("error", error=str(exc))
            yield await self._emit("agent_end", status="error")
        finally:
            self._active = False
            self._task = None
            if self.signal.cancelled:
                self.signal = CancellationToken()

    async def _next_input(self) -> str | None:
        # Steering is applied before an eventual follow-up, matching the usual
        # interactive-agent meaning of steering: alter the current trajectory.
        if not self._steering.empty():
            return await self._steering.get()
        if not self._follow_up.empty():
            return await self._follow_up.get()
        return None

    async def _stream_turn(
        self,
        provider: ModelProvider,
        tools: dict[str, AgentTool],
    ) -> tuple[AssistantMessage | None, Usage | None, str | None, list[AgentEvent]]:
        """Consume one normalized provider stream and assemble its message."""
        assembled_blocks: list[Any] = []
        calls: dict[str, ToolCallContent] = {}
        complete: AssistantMessage | None = None
        usage: Usage | None = None
        stop_reason: str | None = None
        self._event_buffer = []
        try:
            await self._emit("message_start", data={"role": "assistant"})
            stream = provider.stream_response(
                model=self.config.model,
                system=self.config.system,
                messages=self.messages,
                tools=list(tools.values()),
                signal=self.signal,
            )
            async for raw in stream:
                self.signal.raise_if_cancelled()
                incoming = raw if isinstance(raw, AssistantMessageEvent) else AssistantMessageEvent.model_validate(raw)
                kind = incoming.type.lower()
                stop_reason = incoming.stop_reason or stop_reason
                if incoming.message is not None:
                    complete = incoming.message
                    usage = incoming.usage or incoming.message.usage or usage
                if kind in {"text", "text_delta", "assistant", "content_delta"}:
                    text = incoming.text or incoming.delta or ""
                    if text:
                        if assembled_blocks and isinstance(assembled_blocks[-1], TextContent):
                            assembled_blocks[-1].text += text
                        else:
                            assembled_blocks.append(TextContent(text=text))
                        await self._emit("message_update", delta=text)
                elif kind in {"thinking", "thinking_delta", "reasoning_delta"}:
                    thinking = incoming.thinking or incoming.text or incoming.delta or ""
                    if thinking:
                        if assembled_blocks and isinstance(assembled_blocks[-1], ThinkingContent):
                            assembled_blocks[-1].thinking += thinking
                        else:
                            assembled_blocks.append(ThinkingContent(thinking=thinking))
                        await self._emit("message_update", thinking=thinking)
                elif kind in {"tool_call", "tool_call_delta", "function_call"}:
                    raw_call = dict(incoming.tool_call or {})
                    call_id = str(incoming.tool_call_id or raw_call.get("id") or f"call_{len(calls)}")
                    call = calls.get(call_id)
                    if call is None:
                        call = ToolCallContent(
                            id=call_id,
                            name=str(incoming.tool_name or raw_call.get("name") or raw_call.get("function", {}).get("name") or ""),
                            arguments={},
                        )
                        calls[call_id] = call
                        assembled_blocks.append(call)
                    arguments = raw_call.get("arguments", raw_call.get("input"))
                    if arguments is None and isinstance(raw_call.get("function"), dict):
                        arguments = raw_call["function"].get("arguments")
                    if isinstance(arguments, dict):
                        call.arguments.update(arguments)
                    elif isinstance(arguments, str) and arguments:
                        try:
                            decoded = json.loads(arguments)
                            if isinstance(decoded, dict):
                                call.arguments.update(decoded)
                        except json.JSONDecodeError:
                            pass
                    delta = incoming.arguments_delta
                    if delta is None and isinstance(incoming.arguments, str):
                        delta = incoming.arguments
                    elif delta is None and isinstance(incoming.arguments, dict):
                        call.arguments.update(incoming.arguments)
                    if delta:
                        try:
                            decoded = json.loads(delta)
                            if isinstance(decoded, dict):
                                call.arguments.update(decoded)
                        except json.JSONDecodeError:
                            pass
                    await self._emit("message_update", tool_call={"id": call.id, "name": call.name})
                elif kind in {"usage", "usage_update"}:
                    usage = incoming.usage
                if incoming.error:
                    return None, usage, incoming.error, self._take_buffer()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return None, usage, str(exc), self._take_buffer()

        if complete is not None:
            assistant = complete
        else:
            assistant = AssistantMessage(
                content=assembled_blocks,
                usage=usage,
                stop_reason=stop_reason,
            )
        await self._emit("message_end", message=assistant)
        return assistant, usage or assistant.usage, None, self._take_buffer()

    def _take_buffer(self) -> list[AgentEvent]:
        buffered = self._event_buffer or []
        self._event_buffer = None
        return buffered

    async def _emit(self, type: str, **fields: Any) -> AgentEvent:
        item = event(type, **fields)
        if self._event_buffer is not None:
            self._event_buffer.append(item)
        for listener in tuple(self.listeners):
            result = listener(item)
            if inspect.isawaitable(result):
                await result
        return item


__all__ = ["AgentHarness", "AgentHarnessConfig"]
