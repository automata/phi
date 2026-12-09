"""Typer command line interface for Phi.

The CLI is an adapter: sessions produce typed events and this module chooses a
frontend for them.  Provider and dotenv configuration is loaded only when an
agent command is actually started.
"""

# Typer's declarative option API necessarily uses calls in function defaults.
# ruff: noqa: B008

from __future__ import annotations

import asyncio
import getpass
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

from . import llm
from .ai.legacy import LegacyProvider
from .coding import CodingSession
from .config import ConfigurationError, PhiConfig, load_config
from .llm import save_openrouter_api_key
from .oauth import OAuthError, login_provider, persist_credential
from .render import EventRenderer, RenderMode
from .session import SessionStore
from .tui import run_interactive

APP_NAME = llm.APP_NAME
APP_VERSION = llm.APP_VERSION

app = typer.Typer(
    name=APP_NAME,
    help="A small, event-driven terminal coding agent.",
    no_args_is_help=False,
    invoke_without_command=True,
)


def _prompt_login_provider() -> str | None:
    """Ask which provider should be authenticated."""
    print("Choose a provider:")
    print("  1. OpenRouter (API key)")
    print("  2. OpenAI subscription (OAuth)")
    try:
        choice = input("Provider [1/2]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return None
    if choice in {"1", "openrouter", "open-router"}:
        return "openrouter"
    if choice in {"2", "openai", "openai-codex", "codex", "chatgpt"}:
        return "openai-codex"
    print("Unknown provider. Choose 1 for OpenRouter or 2 for OpenAI subscription.")
    return None


def _handle_login(provider: str) -> None:
    """Authenticate and persist credentials for one provider."""
    try:
        if provider in {"openrouter", "open-router"}:
            api_key = getpass.getpass("OpenRouter API key: ")
            save_openrouter_api_key(api_key)
        else:
            credential = asyncio.run(login_provider(provider))
            persist_credential(credential)
        print(f"Authenticated with {provider}.")
    except (OAuthError, OSError, RuntimeError) as exc:
        print(f"Login failed: {exc}")
    except (KeyboardInterrupt, EOFError):
        print("Login cancelled.")


def _handle_command(text: str) -> bool:
    """Handle a CLI slash command and return whether it was recognized."""
    parts = text[1:].split(maxsplit=1)
    name = parts[0].lower() if parts else ""
    args = parts[1].strip().lower() if len(parts) > 1 else ""
    if name == "login":
        provider = args or _prompt_login_provider()
        if provider is not None:
            _handle_login(provider)
        return True
    if name in {"help", "?"}:
        print("Commands: /login [openrouter|openai-codex], /help, /exit")
        return True
    if name in {"exit", "quit"}:
        return True
    print(f"Unknown command: /{name}")
    return True


def _startup_config(
    cwd: Path,
    *,
    model: str | None = None,
    provider: str | None = None,
) -> PhiConfig:
    config = load_config(cwd=cwd)
    values: dict[str, Any] = {}
    if model is not None:
        values["model"] = model
    if provider is not None:
        values["provider"] = provider
    return replace(config, **values) if values else config


async def _open_session(
    cwd: Path,
    *,
    model: str | None = None,
    provider: str | None = None,
    session: str | None = None,
    session_root: Path | None = None,
) -> CodingSession:
    stored_model = ""
    if session is not None:
        stored_model = SessionStore(session_root).find(session).model or ""
    try:
        config = _startup_config(cwd, model=model, provider=provider)
    except ConfigurationError:
        # Resuming a persisted session should not require a second MODEL or
        # SYSTEM_PROMPT environment variable.  The session supplies its model
        # and CodingSession can reconstruct project instructions itself.
        if session is None:
            raise
        config = PhiConfig(
            model=model or stored_model,
            system_prompt=os.environ.get("SYSTEM_PROMPT", ""),
            provider=(provider or os.environ.get("LLM_PROVIDER", "openrouter")).lower(),
        )
    # Configure the compatibility adapter explicitly.  LegacyProvider remains
    # provider-neutral from the harness's point of view and preserves both
    # OpenRouter and OpenAI subscription authentication paths.
    llm.configure(config)
    session_cwd: str | Path = "." if cwd == Path(".") else cwd
    return await CodingSession.open(
        cwd=session_cwd,
        model=config.model,
        system=config.system_prompt or None,
        provider=LegacyProvider(),
        session_id=session,
        session_root=session_root,
    )


async def _consume_prompt(
    session: CodingSession,
    prompt: str,
    renderer: EventRenderer,
) -> str:
    status = "completed"
    async for item in session.prompt(prompt):
        renderer.emit(item)
        if item.type == "agent_end" and item.status:
            status = item.status
    return status


def _render_mode(json_output: bool, transcript: bool) -> RenderMode:
    if json_output and transcript:
        raise typer.BadParameter("--json and --transcript cannot be used together")
    if json_output:
        return "json"
    if transcript:
        return "transcript"
    return "terminal"


def _run_print(
    prompt: str,
    *,
    cwd: Path,
    model: str | None,
    provider: str | None,
    session_id: str | None,
    session_root: Path | None,
    json_output: bool,
    transcript: bool,
    no_color: bool,
) -> None:
    """Run one prompt and stream the shared event representation."""
    mode = _render_mode(json_output, transcript)
    renderer = EventRenderer(mode=mode, no_color=no_color)

    async def run() -> str:
        session = await _open_session(
            cwd,
            model=model,
            provider=provider,
            session=session_id,
            session_root=session_root,
        )
        try:
            return await _consume_prompt(session, prompt, renderer)
        finally:
            await session.close()

    try:
        status = asyncio.run(run())
    except (ConfigurationError, FileNotFoundError, ValueError, RuntimeError) as exc:
        if mode == "json":
            print(json.dumps({"type": "error", "error": str(exc)}))
        else:
            Console(stderr=True).print(f"error: {exc}")
        raise typer.Exit(code=2) from exc
    if status == "error":
        raise typer.Exit(code=1)


async def _plain_interactive(
    session: CodingSession,
    *,
    no_color: bool = False,
) -> None:
    """Small stdin fallback used for pipes and environments without a TTY."""
    renderer = EventRenderer(mode="terminal", no_color=no_color)
    while True:
        try:
            text = await asyncio.to_thread(input, "φ ")
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            return
        text = text.strip()
        if not text:
            continue
        if text.lower() in {"exit", "quit", "/exit", "/quit"}:
            print("bye")
            return
        if text.startswith("/"):
            if text[1:].split(maxsplit=1)[0].lower() == "model":
                parts = text.split(maxsplit=1)
                if len(parts) == 1:
                    print(f"model: {session.model or '(default)'}")
                else:
                    session.set_model(parts[1].strip())
                    print(f"model: {session.model}")
            elif text[1:].split(maxsplit=1)[0].lower() == "cancel":
                session.cancel()
                print("cancel requested")
            elif text[1:].split(maxsplit=1)[0].lower() in {"steer", "follow_up"}:
                parts = text.split(maxsplit=1)
                if len(parts) == 1:
                    print("usage: /steer TEXT" if text.startswith("/steer") else "usage: /follow_up TEXT")
                else:
                    behavior = "steer" if text.startswith("/steer") else "follow_up"
                    async for item in session.prompt(parts[1], streaming_behavior=behavior):
                        renderer.emit(item)
            elif text[1:].split(maxsplit=1)[0].lower() == "compact":
                parts = text.split(maxsplit=1)
                if len(parts) == 1:
                    print("usage: /compact SUMMARY")
                else:
                    await session.compact(parts[1])
                    print("context compacted")
            else:
                _handle_command(text)
            continue
        behavior = "follow_up" if session.is_running else "auto"
        async for item in session.prompt(text, streaming_behavior=behavior):
            renderer.emit(item)



def _run_interactive(
    *,
    cwd: Path,
    model: str | None,
    provider: str | None,
    session_id: str | None,
    session_root: Path | None,
    no_color: bool,
) -> None:
    async def open_it() -> CodingSession:
        return await _open_session(
            cwd,
            model=model,
            provider=provider,
            session=session_id,
            session_root=session_root,
        )

    try:
        session = asyncio.run(open_it())
    except (ConfigurationError, FileNotFoundError, ValueError, RuntimeError) as exc:
        Console(stderr=True).print(f"error: {exc}")
        raise typer.Exit(code=2) from exc

    try:
        if sys.stdin.isatty() and sys.stdout.isatty():
            run_interactive(session, no_color=no_color, login_handler=_handle_login)
        else:
            asyncio.run(_plain_interactive(session, no_color=no_color))
    finally:
        try:
            asyncio.run(session.close())
        except RuntimeError:
            # Textual may still own the event loop during shutdown; its app
            # also closes the session from on_unmount.
            pass


@app.callback()
def main(
    ctx: typer.Context,
    prompt: str | None = typer.Option(None, "-p", "--prompt", help="Run one prompt and exit."),
    cwd: Path = typer.Option(Path("."), "--cwd", help="Working directory for the session."),
    session: str | None = typer.Option(None, "--session", help="Resume a session by ID."),
    model: str | None = typer.Option(None, "--model", help="Override the configured model."),
    provider: str | None = typer.Option(None, "--provider", help="Override the model provider."),
    session_root: Path | None = typer.Option(None, "--session-root", help="Session storage root."),
    json_output: bool = typer.Option(False, "--json", help="Emit one JSON event per line."),
    transcript: bool = typer.Option(False, "--transcript", help="Emit a durable text transcript."),
    no_color: bool = typer.Option(False, "--no-color", help="Disable terminal color."),
    version: bool = typer.Option(False, "--version", is_eager=True, help="Show Phi's version."),
) -> None:
    """Start an interactive session when no subcommand is supplied."""
    if version:
        typer.echo(f"{APP_NAME} {APP_VERSION}")
        raise typer.Exit()
    if ctx.invoked_subcommand is not None:
        return
    if prompt is not None:
        _run_print(
            prompt,
            cwd=cwd,
            model=model,
            provider=provider,
            session_id=session,
            session_root=session_root,
            json_output=json_output,
            transcript=transcript,
            no_color=no_color,
        )
    else:
        if json_output or transcript:
            raise typer.BadParameter("--json/--transcript require -p")
        _run_interactive(
            cwd=cwd,
            model=model,
            provider=provider,
            session_id=session,
            session_root=session_root,
            no_color=no_color,
        )


@app.command("sessions")
def sessions_command(
    session_id: str | None = typer.Argument(None, help="Inspect one session by ID."),
    cwd: Path | None = typer.Option(None, "--cwd", help="Only list sessions for this workspace."),
    session_root: Path | None = typer.Option(None, "--session-root", help="Session storage root."),
    json_output: bool = typer.Option(False, "--json", help="Emit session metadata as JSON."),
    events: bool = typer.Option(False, "--events", help="Include records when inspecting a session."),
) -> None:
    """List sessions, or inspect a session when an ID is supplied."""
    store = SessionStore(session_root)
    try:
        if session_id is not None:
            info = store.find(session_id)
            value: dict[str, Any] = {
                "id": info.id,
                "cwd": info.cwd,
                "path": str(info.path),
                "timestamp": info.timestamp,
                "updated_at": info.updated_at,
                "model": info.model,
                "provider": info.provider,
                "message_count": info.message_count,
                "title": info.title,
            }
            if events:
                value["events"] = store.read_records(session_id)
            if json_output:
                typer.echo(json.dumps(value, ensure_ascii=False, default=str))
            else:
                for key, item in value.items():
                    if key != "events":
                        typer.echo(f"{key}: {item}")
                if events:
                    typer.echo(json.dumps(value["events"], ensure_ascii=False, indent=2, default=str))
            return
        items = store.list_sessions(cwd=cwd)
        if json_output:
            typer.echo(json.dumps([_session_dict(item) for item in items], ensure_ascii=False))
            return
        table = Table("ID", "Updated", "Messages", "Model", "Workspace", title="Phi sessions")
        for item in items:
            table.add_row(item.id, item.updated_at, str(item.message_count), item.model or "", item.cwd)
        Console().print(table)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc


@app.command("resume")
def resume_command(
    session_id: str = typer.Argument(..., help="Session ID to resume."),
    prompt: str | None = typer.Option(None, "-p", "--prompt", help="Prompt immediately after resuming."),
    cwd: Path = typer.Option(Path("."), "--cwd", help="Override the session workspace."),
    model: str | None = typer.Option(None, "--model", help="Override the configured model."),
    provider: str | None = typer.Option(None, "--provider", help="Override the model provider."),
    session_root: Path | None = typer.Option(None, "--session-root", help="Session storage root."),
    json_output: bool = typer.Option(False, "--json", help="Emit one JSON event per line."),
    transcript: bool = typer.Option(False, "--transcript", help="Emit a text transcript."),
    no_color: bool = typer.Option(False, "--no-color", help="Disable terminal color."),
) -> None:
    """Resume an existing session in the interactive frontend."""
    if prompt is not None:
        _run_print(
            prompt,
            cwd=cwd,
            model=model,
            provider=provider,
            session_id=session_id,
            session_root=session_root,
            json_output=json_output,
            transcript=transcript,
            no_color=no_color,
        )
    else:
        if json_output or transcript:
            raise typer.BadParameter("--json/--transcript require -p")
        _run_interactive(
            cwd=cwd,
            model=model,
            provider=provider,
            session_id=session_id,
            session_root=session_root,
            no_color=no_color,
        )


@app.command("version")
def version_command() -> None:
    """Print Phi's installed version."""
    typer.echo(f"{APP_NAME} {APP_VERSION}")


@app.command("serve")
def serve_command() -> None:
    """Start the optional server when the server package is enabled."""
    typer.echo("server support is not installed yet", err=True)
    raise typer.Exit(code=1)


def _session_dict(item: Any) -> dict[str, Any]:
    return {
        "id": item.id,
        "cwd": item.cwd,
        "path": str(item.path),
        "timestamp": item.timestamp,
        "updated_at": item.updated_at,
        "model": item.model,
        "provider": item.provider,
        "message_count": item.message_count,
        "title": item.title,
    }


if __name__ == "__main__":
    app()
