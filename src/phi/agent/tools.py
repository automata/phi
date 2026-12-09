"""Typed tools used by the portable agent loop."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import AsyncIterable, Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field, field_validator

from ..tools import execute_tool
from .messages import ContentBlock, TextContent


class CancellationToken:
    """Small cancellation primitive shared by providers and tools."""

    def __init__(self) -> None:
        self._event = asyncio.Event()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def is_cancelled(self) -> bool:
        return self.cancelled

    def cancel(self) -> None:
        self._event.set()

    async def wait(self) -> None:
        await self._event.wait()

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise asyncio.CancelledError


ProgressCallback = Callable[[str], Awaitable[None] | None]
ToolFunction = Callable[..., Any]


class AgentToolResult(BaseModel):
    content: list[ContentBlock] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)
    is_error: bool = False

    @field_validator("content", mode="before")
    @classmethod
    def _coerce_content(cls, value: Any) -> Any:
        if isinstance(value, str):
            return [{"type": "text", "text": value}]
        if value is None:
            return []
        return value

    def text(self) -> str:
        return "".join(block.text for block in self.content if isinstance(block, TextContent))


@dataclass(slots=True)
class AgentTool:
    name: str
    label: str
    description: str
    parameters: dict[str, Any]
    execute_fn: ToolFunction
    _running: set[asyncio.Task[Any]] = field(default_factory=set, init=False, repr=False)

    @property
    def json_schema(self) -> dict[str, Any]:
        return self.parameters

    @property
    def schema(self) -> dict[str, Any]:
        return self.parameters

    def provider_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    @classmethod
    def from_callable(
        cls,
        name: str,
        execute: ToolFunction,
        *,
        label: str | None = None,
        description: str = "",
        parameters: dict[str, Any] | None = None,
    ) -> AgentTool:
        return cls(
            name=name,
            label=label or name,
            description=description,
            parameters=parameters or {"type": "object", "properties": {}},
            execute_fn=execute,
        )

    async def execute(
        self,
        tool_call_id: str,
        arguments: dict[str, Any],
        signal: CancellationToken | None = None,
        on_update: ProgressCallback | None = None,
    ) -> AgentToolResult:
        """Run a tool and normalize strings, iterators, and result objects.

        Four-argument functions are the canonical form. For convenient SDK use,
        one- and two-argument callables (``arguments`` or ``id, arguments``) are
        accepted as well.
        """
        signal = signal or CancellationToken()
        signal.raise_if_cancelled()
        task = asyncio.current_task()
        if task is not None:
            self._running.add(task)
        try:
            kwargs = _call_arguments(self.execute_fn, tool_call_id, arguments, signal, on_update)
            if inspect.iscoroutinefunction(self.execute_fn) or inspect.isasyncgenfunction(self.execute_fn):
                result = self.execute_fn(*kwargs[0], **kwargs[1])
            else:
                # Synchronous adapters (including the original coding tools)
                # must not block the event loop during filesystem/process IO.
                result = await asyncio.to_thread(self.execute_fn, *kwargs[0], **kwargs[1])
            if inspect.isawaitable(result):
                result = await result
            return await _normalize_result(result, on_update, signal)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # tool failures are data, not loop failures
            return AgentToolResult(content=[TextContent(text=f"tool error: {exc}")], is_error=True)
        finally:
            if task is not None:
                self._running.discard(task)

    def cancel(self) -> None:
        for task in tuple(self._running):
            task.cancel()


def _call_arguments(
    fn: ToolFunction,
    call_id: str,
    arguments: dict[str, Any],
    signal: CancellationToken,
    on_update: ProgressCallback | None,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Choose a useful invocation shape without masking errors from the function."""
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return (call_id, arguments, signal, on_update), {}
    params = list(signature.parameters.values())
    if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
        return (call_id, arguments, signal, on_update), {}
    if len(params) >= 4:
        return (call_id, arguments, signal, on_update), {}
    if len(params) == 3:
        return (call_id, arguments, signal), {}
    if len(params) == 2:
        return (call_id, arguments), {}
    if len(params) == 1:
        return (arguments,), {}
    return (), {}


async def _normalize_result(
    result: Any,
    on_update: ProgressCallback | None,
    signal: CancellationToken,
) -> AgentToolResult:
    if isinstance(result, AgentToolResult):
        return result
    if isinstance(result, str):
        return AgentToolResult(content=[TextContent(text=result)])
    if isinstance(result, dict):
        return AgentToolResult.model_validate(result)
    if isinstance(result, AsyncIterable):
        async_parts: list[str] = []
        async for part in result:
            signal.raise_if_cancelled()
            text = str(part)
            async_parts.append(text)
            if on_update is not None:
                update = on_update(text)
                if inspect.isawaitable(update):
                    await update
        return AgentToolResult(content=[TextContent(text="".join(async_parts))])
    if isinstance(result, Iterable):
        parts: list[str] = []
        for part in result:
            signal.raise_if_cancelled()
            text = str(part)
            parts.append(text)
            if on_update is not None:
                update = on_update(text)
                if inspect.isawaitable(update):
                    await update
        return AgentToolResult(content=[TextContent(text="".join(parts))])
    return AgentToolResult(content=[TextContent(text=str(result))])


# Adapters retain the original coding-tool behavior while the loop only knows
# about AgentTool. Importing this module does not load credentials or .env files.
def legacy_coding_tools() -> list[AgentTool]:
    schemas = {
        "read": ("Read a UTF-8 text file", {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}),
        "write": ("Overwrite a UTF-8 text file", {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}),
        "edit": ("Replace exact text in a file", {"type": "object", "properties": {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}}, "required": ["path", "old_text", "new_text"]}),
        "bash": ("Run a shell command in the current directory", {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}),
    }

    result_tools: list[AgentTool] = []
    for current_name, (description, schema) in schemas.items():
        # Bind the name per iteration; this avoids putting dispatch logic in the loop.
        async def execute(call_id: str, args: dict[str, Any], signal: CancellationToken, update: ProgressCallback | None, name: str = current_name) -> AgentToolResult:
            signal.raise_if_cancelled()
            return await _normalize_result(execute_tool(name, args), update, signal)

        result_tools.append(AgentTool(current_name, current_name, description, schema, execute))
    return result_tools


__all__ = ["AgentTool", "AgentToolResult", "CancellationToken", "legacy_coding_tools"]
