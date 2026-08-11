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
    {
        "type": "function",
        "function": {
            "name": "factory_send_message",
            "description": "Send a message to another factory agent",
            "parameters": {
                "type": "object",
                "properties": {
                    "recipients": {"type": "array", "items": {"type": "string"}},
                    "subject": {"type": "string"},
                    "body": {"type": "string"},
                    "ticket_id": {"type": "string"},
                },
                "required": ["recipients", "subject", "body"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "factory_read_inbox",
            "description": "Read this factory agent's inbox",
            "parameters": {
                "type": "object",
                "properties": {"unread_only": {"type": "boolean"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "factory_get_ticket",
            "description": "Get a factory ticket by id",
            "parameters": {
                "type": "object",
                "properties": {"ticket_id": {"type": "string"}},
                "required": ["ticket_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "factory_update_ticket",
            "description": "Update a factory ticket status or fields",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticket_id": {"type": "string"},
                    "status": {"type": "string"},
                    "result_summary": {"type": "string"},
                    "blocker": {"type": "string"},
                },
                "required": ["ticket_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "factory_create_ticket",
            "description": "Create a follow-up factory ticket",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "description": {"type": "string"},
                    "dependencies": {"type": "array", "items": {"type": "string"}},
                    "expected_files": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["title", "description"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "factory_acquire_locks",
            "description": "Acquire file locks before editing files in a factory",
            "parameters": {
                "type": "object",
                "properties": {
                    "paths": {"type": "array", "items": {"type": "string"}},
                    "ticket_id": {"type": "string"},
                },
                "required": ["paths"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "factory_release_locks",
            "description": "Release file locks held by this factory agent",
            "parameters": {
                "type": "object",
                "properties": {"paths": {"type": "array", "items": {"type": "string"}}},
                "required": ["paths"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "factory_locked_paths",
            "description": "List locked paths for this factory",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

def _factory_config() -> tuple[str, str, str, str] | None:
    api = os.environ.get("SUUPER_FACTORY_API_URL")
    factory_id = os.environ.get("SUUPER_FACTORY_ID")
    agent_id = os.environ.get("SUUPER_FACTORY_AGENT_ID")
    token = os.environ.get("SUUPER_FACTORY_TOKEN", "")
    if not api or not factory_id or not agent_id:
        return None
    return api.rstrip("/"), factory_id, agent_id, token


def _factory_request(method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    config = _factory_config()
    if config is None:
        raise RuntimeError("factory tools are not configured")
    api, _factory_id, _agent_id, token = config
    data = json.dumps(payload or {}).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(api + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8")
        raise RuntimeError(f"factory API error {exc.code}: {detail}") from exc


def _factory_assert_can_edit(path: str) -> None:
    config = _factory_config()
    if config is None:
        return
    _api, factory_id, agent_id, _token = config
    _factory_request("POST", f"/api/factory/{factory_id}/locks/check", {"owner": agent_id, "path": path})


def tool_read(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")

def tool_write(path: str, content: str) -> str:
    _factory_assert_can_edit(path)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"wrote {path}"

def tool_edit(path: str, old_text: str, new_text: str) -> str:
    _factory_assert_can_edit(path)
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

def tool_factory_send_message(recipients: list[str], subject: str, body: str, ticket_id: str | None = None) -> str:
    _api, factory_id, agent_id, _token = _factory_config() or ("", "", "", "")
    if not factory_id:
        return "factory tools are not configured"
    message = _factory_request(
        "POST",
        f"/api/factory/{factory_id}/messages",
        {"sender": agent_id, "recipients": recipients, "subject": subject, "body": body, "ticket_id": ticket_id},
    )
    return json.dumps(message)


def tool_factory_read_inbox(unread_only: bool = False) -> str:
    _api, factory_id, agent_id, _token = _factory_config() or ("", "", "", "")
    if not factory_id:
        return "factory tools are not configured"
    inbox = _factory_request("GET", f"/api/factory/{factory_id}/messages/inbox/{agent_id}?unread_only={str(unread_only).lower()}")
    return json.dumps(inbox)


def tool_factory_get_ticket(ticket_id: str) -> str:
    _api, factory_id, _agent_id, _token = _factory_config() or ("", "", "", "")
    if not factory_id:
        return "factory tools are not configured"
    return json.dumps(_factory_request("GET", f"/api/factory/{factory_id}/tickets/{ticket_id}"))


def tool_factory_update_ticket(ticket_id: str, **patch: Any) -> str:
    _api, factory_id, _agent_id, _token = _factory_config() or ("", "", "", "")
    if not factory_id:
        return "factory tools are not configured"
    patch = {key: value for key, value in patch.items() if value is not None}
    return json.dumps(_factory_request("PATCH", f"/api/factory/{factory_id}/tickets/{ticket_id}", patch))


def tool_factory_create_ticket(title: str, description: str, dependencies: list[str] | None = None, expected_files: list[str] | None = None) -> str:
    _api, factory_id, agent_id, _token = _factory_config() or ("", "", "", "")
    if not factory_id:
        return "factory tools are not configured"
    return json.dumps(
        _factory_request(
            "POST",
            f"/api/factory/{factory_id}/tickets",
            {
                "title": title,
                "description": description,
                "dependencies": dependencies or [],
                "expected_files": expected_files or [],
                "created_by": agent_id,
            },
        )
    )


def tool_factory_acquire_locks(paths: list[str], ticket_id: str | None = None) -> str:
    _api, factory_id, agent_id, _token = _factory_config() or ("", "", "", "")
    if not factory_id:
        return "factory tools are not configured"
    return json.dumps(
        _factory_request(
            "POST",
            f"/api/factory/{factory_id}/locks/acquire",
            {"owner": agent_id, "paths": paths, "ticket_id": ticket_id},
        )
    )


def tool_factory_release_locks(paths: list[str]) -> str:
    _api, factory_id, agent_id, _token = _factory_config() or ("", "", "", "")
    if not factory_id:
        return "factory tools are not configured"
    return json.dumps(
        _factory_request(
            "POST",
            f"/api/factory/{factory_id}/locks/release",
            {"owner": agent_id, "paths": paths},
        )
    )


def tool_factory_locked_paths() -> str:
    _api, factory_id, _agent_id, _token = _factory_config() or ("", "", "", "")
    if not factory_id:
        return "factory tools are not configured"
    return json.dumps(_factory_request("GET", f"/api/factory/{factory_id}/locks"))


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
        if name == "factory_send_message":
            return tool_factory_send_message(args["recipients"], args["subject"], args["body"], args.get("ticket_id"))
        if name == "factory_read_inbox":
            return tool_factory_read_inbox(bool(args.get("unread_only", False)))
        if name == "factory_get_ticket":
            return tool_factory_get_ticket(args["ticket_id"])
        if name == "factory_update_ticket":
            ticket_id = args.pop("ticket_id")
            return tool_factory_update_ticket(ticket_id, **args)
        if name == "factory_create_ticket":
            return tool_factory_create_ticket(args["title"], args["description"], args.get("dependencies"), args.get("expected_files"))
        if name == "factory_acquire_locks":
            return tool_factory_acquire_locks(args["paths"], args.get("ticket_id"))
        if name == "factory_release_locks":
            return tool_factory_release_locks(args["paths"])
        if name == "factory_locked_paths":
            return tool_factory_locked_paths()
        return f"unknown tool: {name}"
    except Exception as e:
        return f"tool error: {e}"


