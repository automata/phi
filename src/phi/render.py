"""Shared event formatting for Phi frontends.

The agent and coding-session layers only emit typed events.  This module is
kept free of session and provider concerns so a terminal, a TUI, or another
frontend can use exactly the same representation.
"""

from __future__ import annotations

import sys
from typing import Literal, TextIO

from rich.console import Console

from .agent.events import AgentEvent

RenderMode = Literal["terminal", "json", "transcript"]


class EventRenderer:
    """Render agent events to terminal, JSON-lines, or transcript output."""

    def __init__(
        self,
        *,
        mode: RenderMode = "terminal",
        output: TextIO | None = None,
        console: Console | None = None,
        no_color: bool = False,
    ) -> None:
        if mode not in {"terminal", "json", "transcript"}:
            raise ValueError("mode must be 'terminal', 'json', or 'transcript'")
        self.mode = mode
        self.output = output or sys.stdout
        self.console = console or Console(file=self.output, no_color=no_color)

    def format(self, item: AgentEvent) -> str:
        """Return the machine or transcript representation of an event.

        Terminal mode returns the text associated with an event.  ``emit``
        applies the small amount of terminal-specific streaming behavior (in
        particular, text deltas do not add a newline).
        """
        if self.mode == "json":
            return item.model_dump_json(exclude_none=True)
        if self.mode == "transcript":
            return _transcript_line(item)
        return _terminal_text(item)

    def emit(self, item: AgentEvent) -> str | None:
        """Write one event and return the rendered value, if any."""
        value = self.format(item)
        if not value:
            return None
        if self.mode in {"json", "transcript"}:
            # Do not route machine output through Rich: terminal wrapping can
            # otherwise turn one JSON event into multiple physical lines.
            self.output.write(value + "\n")
            self.output.flush()
        elif item.type == "message_update" and item.delta:
            self.console.print(item.delta, end="")
        elif item.type == "message_update" and item.thinking:
            self.console.print(item.thinking, end="", style="dim")
        else:
            self.console.print(value, markup=False)
        return value


def render_event(item: AgentEvent, *, mode: RenderMode = "transcript") -> str:
    """Return one event in the shared frontend representation."""
    return EventRenderer(mode=mode).format(item)


def _terminal_text(item: AgentEvent) -> str:
    if item.type == "message_update":
        return item.delta or item.thinking or ""
    if item.type == "tool_execution_start" and item.tool_call:
        call = item.tool_call
        return f"\n[tool] {call.get('name', '')} {call.get('arguments', {})}"
    if item.type == "tool_execution_update":
        return item.delta or ""
    if item.type == "tool_execution_end" and item.tool_result is not None:
        result = item.tool_result.text()
        return f"\n[tool result{' (error)' if item.status == 'error' else ''}] {result}".rstrip()
    if item.type == "error":
        return f"\n[error] {item.error or 'unknown error'}"
    if item.type == "status":
        return f"\n[{item.status or 'status'}]"
    if item.type == "agent_end":
        return f"\n[{item.status or 'completed'}]"
    if item.type == "usage" and item.usage is not None:
        return f"\n[usage] {item.usage.total_tokens} tokens"
    return ""


def _transcript_line(item: AgentEvent) -> str:
    timestamp = item.timestamp.isoformat()
    text = _terminal_text(item).replace("\n", "\\n")
    return f"{timestamp} {item.type}{(': ' + text) if text else ''}"


__all__ = ["EventRenderer", "RenderMode", "render_event"]
