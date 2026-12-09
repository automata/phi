"""Coding tools bound to a session working directory."""

from __future__ import annotations

import queue
import subprocess
import threading
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any

from ..agent.tools import AgentTool


def _path(cwd: Path, value: str) -> Path:
    candidate = Path(value).expanduser()
    return candidate if candidate.is_absolute() else cwd / candidate


def _read(cwd: Path, args: dict[str, Any]) -> str:
    return _path(cwd, str(args["path"])).read_text(encoding="utf-8")


def _write(cwd: Path, args: dict[str, Any]) -> str:
    target = _path(cwd, str(args["path"]))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(str(args["content"]), encoding="utf-8")
    return f"wrote {args['path']}"


def _edit(cwd: Path, args: dict[str, Any]) -> str:
    target = _path(cwd, str(args["path"]))
    original = target.read_text(encoding="utf-8")
    old = str(args["old_text"])
    if old not in original:
        return "edit failed: old_text not found"
    target.write_text(original.replace(old, str(args["new_text"]), 1), encoding="utf-8")
    return f"edited {args['path']}"


def _bash(cwd: Path, command: str, timeout: float = 30) -> Generator[str, None, None]:
    """Yield command output while retaining the original tool semantics."""
    output_queue: queue.Queue[str | None] = queue.Queue()
    process: subprocess.Popen[str] | None = None

    def enqueue(stream: Any) -> None:
        try:
            for line in iter(stream.readline, ""):
                output_queue.put(line)
        finally:
            stream.close()
            output_queue.put(None)

    try:
        process = subprocess.Popen(
            command,
            shell=True,
            cwd=str(cwd),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=1,
        )
        streams = [stream for stream in (process.stdout, process.stderr) if stream is not None]
        threads = [threading.Thread(target=enqueue, args=(stream,), daemon=True) for stream in streams]
        for thread in threads:
            thread.start()
        done = 0
        saw_output = False
        timed_out = False
        deadline = time.monotonic() + timeout
        while done < len(streams):
            if not timed_out and time.monotonic() >= deadline and process.poll() is None:
                timed_out = True
                process.kill()
            try:
                line = output_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if line is None:
                done += 1
            else:
                saw_output = True
                yield line
        process.wait()
        if timed_out:
            yield f"\n(command timed out after {timeout:g}s)"
        elif not saw_output:
            yield "(no output)"
    except Exception as exc:
        yield f"tool error: {exc}"
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()


def coding_tools(cwd: str | Path) -> list[AgentTool]:
    """Return fresh tools whose relative paths and commands use ``cwd``."""
    root = Path(cwd).expanduser().resolve()

    def make(name: str, description: str, schema: dict[str, Any], execute: Any) -> AgentTool:
        return AgentTool(name, name, description, schema, execute)

    return [
        make(
            "read",
            "Read a UTF-8 text file",
            {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            lambda args: _read(root, args),
        ),
        make(
            "write",
            "Overwrite a UTF-8 text file",
            {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
            lambda args: _write(root, args),
        ),
        make(
            "edit",
            "Replace exact text in a file",
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
            lambda args: _edit(root, args),
        ),
        make(
            "bash",
            "Run a shell command in the current working directory",
            {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
            lambda args: _bash(root, str(args["command"])),
        ),
    ]


__all__ = ["coding_tools"]
