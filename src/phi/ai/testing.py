"""Deterministic providers useful for unit and integration tests."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterable
from typing import Any

from ..agent.messages import AgentMessage
from ..agent.tools import AgentTool, CancellationToken
from .provider import AssistantMessageEvent


class FakeProvider:
    """Replay scripted response streams, recording every model call."""

    def __init__(self, responses: Iterable[Iterable[AssistantMessageEvent | dict[str, Any]]]) -> None:
        self.responses = [list(response) for response in responses]
        self.calls: list[dict[str, Any]] = []

    async def stream_response(
        self,
        *,
        model: str,
        system: str,
        messages: list[AgentMessage],
        tools: list[AgentTool],
        signal: CancellationToken | None = None,
    ) -> AsyncIterator[AssistantMessageEvent]:
        self.calls.append({"model": model, "system": system, "messages": list(messages), "tools": list(tools)})
        response = self.responses.pop(0) if self.responses else []
        for raw in response:
            if signal is not None:
                signal.raise_if_cancelled()
            yield raw if isinstance(raw, AssistantMessageEvent) else AssistantMessageEvent.model_validate(raw)


__all__ = ["FakeProvider"]
