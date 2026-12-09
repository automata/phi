"""The interactive Textual frontend.

This frontend deliberately consumes :class:`AgentEvent` values instead of
calling provider or tool code directly.  That keeps it equivalent to print
mode and makes it possible to replace it with another UI.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
from collections.abc import AsyncIterator, Callable
from pathlib import Path

from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Input, RichLog, Static

from ..agent.events import AgentEvent
from ..coding.session import CodingSession
from ..render import EventRenderer


class PhiTui(App[None]):
    """Interactive coding-session application."""

    # The intentionally sparse layout keeps the conversation on a black
    # canvas and leaves the bottom composer/status strip as the only chrome.
    CSS = """
    Screen { background: #000000; }
    #conversation { height: 1fr; border: none; background: #000000; padding: 1 2; }
    #bottom { height: 6; dock: bottom; background: #000000; }
    #prompt-row { height: 3; margin: 0 2; background: #10151b; border-left: heavy #34465d; }
    #prompt-symbol { width: 3; padding: 1 0 0 1; color: #8bd5d0; background: #10151b; }
    #prompt { width: 1fr; height: 3; border: none; background: #10151b; color: #a7abb3; padding: 1 1; }
    #status-row { height: 2; margin: 0 2; background: #000000; }
    #status-left { width: 1fr; color: #657084; padding: 0 0; }
    #status-right { width: auto; min-width: 28; color: #657084; text-align: right; padding: 0 0; }
    """
    BINDINGS = [("ctrl+c", "cancel", "Cancel"), ("ctrl+q", "quit", "Quit")]

    def __init__(
        self,
        session: CodingSession,
        *,
        no_color: bool = False,
        login_handler: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__()
        self.session = session
        self._login_handler = login_handler
        self._stream_task: asyncio.Task[None] | None = None
        self._stream_tasks: set[asyncio.Task[None]] = set()
        self._renderer = EventRenderer(mode="terminal", no_color=no_color)
        self._branch = ""
        self._tokens: int | None = None
        self._branch_task: asyncio.Task[None] | None = None

    def compose(self) -> ComposeResult:
        yield RichLog(id="conversation", wrap=True, highlight=False, markup=False)
        with Vertical(id="bottom"):
            with Horizontal(id="prompt-row"):
                yield Static("φ", id="prompt-symbol")
                yield Input(
                    placeholder="Ask Phi…  Enter submits, Shift+Enter inserts a newline",
                    id="prompt",
                )
            with Horizontal(id="status-row"):
                yield Static(self._status_left(), id="status-left")
                yield Static(self._status_right(), id="status-right")

    def on_mount(self) -> None:
        self.query_one("#prompt", Input).focus()
        self._branch_task = asyncio.create_task(self._load_branch())

    async def _load_branch(self) -> None:
        self._branch = await asyncio.to_thread(_git_branch, self.session.cwd)
        self._refresh_status()

    async def on_input_submitted(self, message: Input.Submitted) -> None:
        text = message.value.strip()
        message.input.value = ""
        if not text:
            return
        if text.startswith("/"):
            await self._command(text)
            return
        behavior = "follow_up" if self.session.is_running else "auto"
        self._start_stream(self.session.prompt(text, streaming_behavior=behavior))

    def _start_stream(self, stream: AsyncIterator[AgentEvent]) -> None:
        task = asyncio.create_task(self._consume(stream))
        self._stream_tasks.add(task)
        self._stream_task = task

    async def _consume(self, stream: AsyncIterator[AgentEvent]) -> None:
        current = asyncio.current_task()
        try:
            async for item in stream:
                self._write_event(item)
        except asyncio.CancelledError:
            raise
        finally:
            if current is not None:
                self._stream_tasks.discard(current)
            if self._stream_task is current:
                self._stream_task = next(iter(self._stream_tasks), None)
            self._refresh_status()

    def _write_event(self, item: AgentEvent) -> None:
        if item.usage is not None:
            self._tokens = item.usage.total_tokens
        value = self._renderer.format(item)
        if value:
            # The same renderer supplies the text; RichLog is responsible only
            # for placing it in the TUI. Deltas are individual entries so the
            # UI remains responsive while a provider is streaming.
            self.query_one("#conversation", RichLog).write(value)
        self._refresh_status()

    async def _command(self, text: str) -> None:
        parts = text[1:].split(maxsplit=1)
        name = parts[0].lower() if parts else ""
        argument = parts[1].strip() if len(parts) > 1 else ""
        if name in {"exit", "quit"}:
            self.exit()
        elif name in {"help", "?"}:
            self._write_line(
                "/help, /model MODEL, /steer TEXT, /follow_up TEXT, "
                "/compact SUMMARY, /cancel, /exit"
            )
        elif name == "cancel":
            self.session.cancel()
            self._write_line("[cancel requested]")
        elif name in {"steer", "follow_up"}:
            if not argument:
                self._write_line(f"usage: /{name} TEXT")
            elif name == "steer":
                self._start_stream(self.session.steer(argument))
            else:
                self._start_stream(self.session.follow_up(argument))
        elif name == "model":
            if not argument:
                self._write_line(f"model: {self.session.model or '(default)'}")
            else:
                self.session.set_model(argument)
                self._write_line(f"model: {argument}")
        elif name == "compact":
            if not argument:
                self._write_line("usage: /compact SUMMARY")
            else:
                await self.session.compact(argument)
                self._write_line("[context compacted]")
        elif name == "login":
            if self._login_handler is None or not argument:
                self._write_line("usage: /login openrouter|openai-codex")
            else:
                await asyncio.to_thread(self._login_handler, argument)
                self._write_line(f"login requested for {argument}")
        else:
            self._write_line(f"unknown command: /{name}")

    def _write_line(self, value: str) -> None:
        self.query_one("#conversation", RichLog).write(value)

    def _refresh_status(self) -> None:
        self.query_one("#status-left", Static).update(self._status_left())
        self.query_one("#status-right", Static).update(self._status_right())

    def _status_left(self) -> str:
        workspace = str(self.session.cwd).replace(str(Path.home()), "~", 1)
        branch = f" ({self._branch})" if self._branch else ""
        rlm = " · RLM" if self.session.rlm_enabled else ""
        return f"{workspace}{branch}{rlm}"

    def _status_right(self) -> str:
        model = self.session.model or "default"
        if model.startswith(("openai-codex/", "codex/")):
            model = "openai:" + model.split("/", 1)[1]
        else:
            provider = os.environ.get("LLM_PROVIDER", "openrouter")
            model = f"{provider}:{model}"
        tokens = "?" if self._tokens is None else str(self._tokens)
        return f"{model}\n{tokens}/256k"

    def action_cancel(self) -> None:
        if self.session.is_running:
            self.session.cancel()
            self._write_line("[cancel requested]")

    async def action_quit(self) -> None:
        self.session.cancel()
        for task in tuple(self._stream_tasks):
            task.cancel()
        self.exit()

    def on_unmount(self) -> None:
        if self._branch_task is not None:
            # The worker is independent of the UI lifecycle and will finish
            # without delaying terminal shutdown.
            self._branch_task.cancel()


def _git_branch(cwd: Path) -> str:
    """Return the current branch without allowing status rendering to fail."""
    try:
        result = subprocess.run(
            ["git", "-C", str(cwd), "branch", "--show-current"],
            capture_output=True,
            check=False,
            text=True,
            timeout=0.5,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip()


def run_interactive(
    session: CodingSession,
    *,
    no_color: bool = False,
    login_handler: Callable[[str], None] | None = None,
) -> None:
    """Run the Textual application for an already-open session."""
    try:
        PhiTui(session, no_color=no_color, login_handler=login_handler).run()
    finally:
        # ``run_interactive`` is a synchronous boundary, so cleanup can use a
        # short private event loop after Textual has released the terminal.
        asyncio.run(session.close())


__all__ = ["PhiTui", "run_interactive"]
