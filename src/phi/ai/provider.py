"""Provider-neutral streaming contract."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Protocol

from pydantic import BaseModel, Field

from ..agent.messages import AgentMessage, AssistantMessage, ToolCallContent, Usage
from ..agent.tools import AgentTool, CancellationToken


class AssistantMessageEvent(BaseModel):
    """Normalized pieces emitted by a model provider.

    Providers may use ``text_delta``/``thinking_delta`` and ``tool_call_delta``
    events, or emit a complete ``done`` event with an assistant message.
    """

    type: str
    text: str | None = None
    delta: str | None = None
    thinking: str | None = None
    tool_call: ToolCallContent | dict[str, Any] | None = None
    tool_call_id: str | None = None
    tool_name: str | None = None
    arguments_delta: str | None = None
    arguments: str | dict[str, Any] | None = None
    message: AssistantMessage | None = None
    usage: Usage | None = None
    stop_reason: str | None = None
    error: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)

    @property
    def kind(self) -> str:
        return self.type


class ModelProvider(Protocol):
    def stream_response(
        self,
        *,
        model: str,
        system: str,
        messages: list[AgentMessage],
        tools: list[AgentTool],
        signal: CancellationToken | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]: ...


class ProviderError(RuntimeError):
    """A normalized provider failure."""


def provider_tool_payload(tools: list[AgentTool]) -> list[dict[str, Any]]:
    return [tool.provider_schema() for tool in tools]


__all__ = ["AssistantMessageEvent", "ModelProvider", "ProviderError"]
