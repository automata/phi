import json
import os
import queue
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Generator
from pathlib import Path
from typing import Any

tools = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a UTF-8 text file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Overwrite a UTF-8 text file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Replace exact text in a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command in the current directory",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
]


def tool_read(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")

def tool_write(path: str, content: str) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"wrote {path}"

def tool_edit(path: str, old_text: str, new_text: str) -> str:
    p = Path(path)
    original = p.read_text(encoding="utf-8")
    if old_text not in original:
        return "edit failed: old_text not found"
    p.write_text(original.replace(old_text, new_text, 1), encoding="utf-8")
    return f"edited {path}"

def tool_bash(command: str, timeout: float = 30) -> Generator[str, None, None]:
    """Run a shell command and yield stdout/stderr lines as they arrive."""
    output_seen = False
    process: subprocess.Popen[str] | None = None
    output_queue: queue.Queue[str | None] = queue.Queue()

    def enqueue_lines(stream) -> None:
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
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=1,
        )

        streams = [stream for stream in (process.stdout, process.stderr) if stream is not None]
        threads = [threading.Thread(target=enqueue_lines, args=(stream,), daemon=True) for stream in streams]
        for thread in threads:
            thread.start()

        finished_streams = 0
        timed_out = False
        deadline = time.monotonic() + timeout

        while finished_streams < len(streams):
            if not timed_out and time.monotonic() >= deadline and process.poll() is None:
                timed_out = True
                process.kill()

            try:
                line = output_queue.get(timeout=0.1)
            except queue.Empty:
                if process.poll() is not None and all(not thread.is_alive() for thread in threads):
                    break
                continue

            if line is None:
                finished_streams += 1
                continue

            output_seen = True
            yield line

        process.wait()
        if timed_out:
            output_seen = True
            yield f"\n(command timed out after {timeout:g}s)"
        elif not output_seen:
            yield "(no output)"
    except Exception as e:
        yield f"tool error: {e}"
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()


def execute_tool(name: str, args: dict) -> str | Generator[str, None, None]:
    try:
        if name == "read":
            return tool_read(args["path"])
        if name == "write":
            return tool_write(args["path"], args["content"])
        if name == "edit":
            return tool_edit(args["path"], args["old_text"], args["new_text"])
        if name == "bash":
            return tool_bash(args["command"])
        return f"unknown tool: {name}"
    except Exception as e:
        return f"tool error: {e}"


