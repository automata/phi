"""Typed, transport-neutral events emitted by the agent loop."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from .messages import AgentMessage, ToolResultMessage, Usage


class AgentEvent(BaseModel):
    """An event is deliberately data-only so every frontend can render it."""

    type: str
    event_id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    message: AgentMessage | None = None
    delta: str | None = None
    thinking: str | None = None
    tool_call: dict[str, Any] | None = None
    tool_result: ToolResultMessage | None = None
    usage: Usage | None = None
    error: str | None = None
    status: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)

    @property
    def id(self) -> str:
        """Stable short alias useful to event-bus and transport clients."""
        return self.event_id

    @property
    def event_type(self) -> str:
        return self.type


def event(type: str, **fields: Any) -> AgentEvent:
    """Create an event while keeping event construction in one place."""
    return AgentEvent(type=type, **fields)


__all__ = ["AgentEvent", "event"]
