"""Low-level entry point for running the portable agent loop."""

from __future__ import annotations

from collections.abc import AsyncIterator

from ..ai.provider import ModelProvider
from .events import AgentEvent
from .harness import AgentHarness, AgentHarnessConfig
from .messages import AgentMessage
from .tools import AgentTool, CancellationToken


async def run_agent_loop(
    *,
    provider: ModelProvider,
    model: str,
    system: str,
    messages: list[AgentMessage],
    prompt: str,
    tools: list[AgentTool] | None = None,
    max_turns: int = 20,
    signal: CancellationToken | None = None,
) -> AsyncIterator[AgentEvent]:
    """Run one conversation against a caller-owned transcript.

    This is the low-level counterpart to :class:`AgentHarness`; the harness
    adds queues, listeners, and lifecycle management.
    """
    harness = AgentHarness(
        AgentHarnessConfig(
            provider=provider,
            model=model,
            system=system,
            tools=tools or [],
            max_turns=max_turns,
        )
    )
    harness.messages = messages
    if signal is not None:
        harness.signal = signal
    async for item in harness.prompt(prompt, streaming_behavior="auto"):
        yield item


__all__ = ["run_agent_loop"]
