"""Adapters for Phi's original OpenRouter and OpenAI Codex integrations."""

from __future__ import annotations

import asyncio
import json
import queue
from collections.abc import AsyncIterator
from typing import Any

from .. import llm
from ..agent.messages import (
    AgentMessage,
    AssistantMessage,
    TextContent,
    ToolCallContent,
    Usage,
    messages_to_provider_payload,
)
from ..agent.tools import AgentTool, CancellationToken
from .provider import AssistantMessageEvent


class LegacyProvider:
    """Bridge the existing synchronous providers to the async core.

    The legacy implementation remains the source of truth for authentication,
    OpenRouter support, and OpenAI subscription/Codex support. A worker thread
    preserves token streaming without blocking an asyncio event loop.
    """

    def __init__(self, provider: str | None = None) -> None:
        self.provider = provider.lower().replace("_", "-") if provider else None

    async def stream_response(
        self,
        *,
        model: str,
        system: str,
        messages: list[AgentMessage],
        tools: list[AgentTool],
        signal: CancellationToken | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        payload = messages_to_provider_payload(messages)
        if system and not any(item.get("role") in {"system", "developer"} for item in payload):
            payload.insert(0, {"role": "system", "content": system})
        tool_payload = [tool.provider_schema() for tool in tools]
        provider = self.provider
        if provider is None:
            provider = "openai-codex" if model.startswith(("openai-codex/", "codex/")) else "openrouter"
        request_model = model
        if provider in {"openai-codex", "codex"}:
            for prefix in ("openai-codex/", "codex/"):
                if request_model.startswith(prefix):
                    request_model = request_model[len(prefix) :]
                    break

        values: queue.Queue[tuple[str, Any] | None] = queue.Queue()

        def worker() -> None:
            try:
                if provider in {"openai-codex", "codex"}:
                    stream = llm._stream_openai_codex_assistant_message(
                        request_model, tool_payload, payload
                    )
                else:
                    stream = llm._stream_openrouter_assistant_message(
                        request_model, tool_payload, payload
                    )
                while True:
                    try:
                        values.put(("chunk", next(stream)))
                    except StopIteration as stop:
                        values.put(("result", stop.value))
                        break
            except BaseException as exc:
                values.put(("error", exc))
            finally:
                values.put(None)

        asyncio.get_running_loop().run_in_executor(None, worker)
        final: dict[str, Any] | None = None
        while True:
            item = await asyncio.to_thread(values.get)
            if item is None:
                break
            kind, value = item
            if kind == "error":
                yield AssistantMessageEvent(type="error", error=str(value))
                return
            if kind == "chunk":
                chunk_type, chunk_value = value
                if chunk_type == "assistant":
                    yield AssistantMessageEvent(type="text_delta", text=str(chunk_value))
                elif chunk_type in {"thinking", "reasoning"}:
                    yield AssistantMessageEvent(type="thinking_delta", thinking=str(chunk_value))
            else:
                final = value
            if signal is not None and signal.cancelled:
                raise asyncio.CancelledError

        if final is None:
            return
        typed = _legacy_message(final.get("message") or {"role": "assistant"})
        usage = _legacy_usage(final.get("usage"))
        yield AssistantMessageEvent(type="done", message=typed, usage=usage, stop_reason="tool_calls" if typed.tool_calls else "stop")


def _legacy_message(raw: dict[str, Any]) -> AssistantMessage:
    content = raw.get("content") or ""
    blocks: list[Any] = []
    if isinstance(content, str) and content:
        blocks.append(TextContent(text=content))
    for call in raw.get("tool_calls") or []:
        function = call.get("function") or {}
        arguments = function.get("arguments") or "{}"
        try:
            parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
        except json.JSONDecodeError:
            parsed = {}
        blocks.append(
            ToolCallContent(
                id=str(call.get("id") or ""),
                name=str(function.get("name") or ""),
                arguments=parsed if isinstance(parsed, dict) else {},
            )
        )
    return AssistantMessage(content=blocks)


def _legacy_usage(raw: Any) -> Usage:
    if isinstance(raw, Usage):
        return raw
    if not isinstance(raw, dict):
        return Usage()
    return Usage.model_validate(raw)


class OpenRouterProvider(LegacyProvider):
    def __init__(self) -> None:
        super().__init__("openrouter")


class OpenAICodexProvider(LegacyProvider):
    def __init__(self) -> None:
        super().__init__("openai-codex")


def create_provider(provider: str = "openrouter") -> LegacyProvider:
    normalized = provider.lower().replace("_", "-")
    if normalized in {"openai-codex", "codex", "chatgpt"}:
        return OpenAICodexProvider()
    if normalized in {"openrouter", "open-router"}:
        return OpenRouterProvider()
    raise ValueError(f"unsupported provider: {provider}")


__all__ = [
    "LegacyProvider",
    "OpenRouterProvider",
    "OpenAICodexProvider",
    "create_provider",
]
