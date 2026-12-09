"""Compatible JSONL session storage.

The store intentionally has no index.  A session is one append-only JSONL
file; files can therefore be copied, inspected, and recovered without Phi.
The default layout follows the pi/Tau convention::

    <root>/<encoded-working-directory>/<timestamp>_<session-id>.jsonl

Older files are accepted as long as they contain a ``session`` header.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..agent.messages import AgentMessage, Message, ToolResultMessage, message_from_provider_payload

try:  # pragma: no cover - fcntl is unavailable on Windows
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]


_SESSION_FILE = re.compile(r"^(?P<timestamp>.+)_(?P<id>[A-Za-z0-9-]+)\.jsonl$")
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


class CompatibilityProfile:
    """Names used by compatible session files.

    The profile is deliberately small.  It is an extension point for future
    session dialects, while the default remains compatible with version 3
    files produced by Tau/pi-style agents.
    """

    def __init__(self, *, version: int = 3) -> None:
        self.version = version


@dataclass(frozen=True, slots=True)
class SessionRecord:
    """A parsed record and its source file."""

    data: dict[str, Any]
    path: Path
    line_number: int = 0

    @property
    def type(self) -> str:
        return str(self.data.get("type", ""))

    @property
    def id(self) -> str | None:
        value = self.data.get("id")
        return str(value) if value is not None else None

    @property
    def parent_id(self) -> str | None:
        value = self.data.get("parentId", self.data.get("parent_id"))
        return str(value) if value is not None else None


@dataclass(frozen=True, slots=True)
class SessionInfo:
    """Metadata derived by scanning one session file."""

    id: str
    path: Path
    cwd: str
    timestamp: str
    updated_at: str
    model: str | None = None
    provider: str | None = None
    message_count: int = 0
    title: str | None = None

    @property
    def session_id(self) -> str:
        return self.id


RecordList = list[SessionRecord]
SessionInfoList = list[SessionInfo]
RecordDataList = list[dict[str, Any]]


class SessionStore:
    """Manage append-only JSONL sessions under a configurable root."""

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        compatibility: CompatibilityProfile | str | None = None,
        compatibility_profile: CompatibilityProfile | str | None = None,
    ) -> None:
        selected_profile = compatibility if compatibility is not None else compatibility_profile
        if isinstance(selected_profile, str):
            selected_profile = CompatibilityProfile()
        self.root = (
            Path(root).expanduser()
            if root is not None
            else self.default_root()
        ).resolve()
        self.compatibility = selected_profile or CompatibilityProfile()

    @staticmethod
    def default_root() -> Path:
        configured = os.environ.get("PHI_SESSION_ROOT")
        if configured:
            return Path(configured).expanduser().resolve()
        return (Path.home() / ".phi" / "sessions").resolve()

    @staticmethod
    def workspace_path(cwd: str | Path) -> str:
        return encode_workspace(cwd)

    def workspace_dir(self, cwd: str | Path) -> Path:
        return self.root / encode_workspace(cwd)

    def session_path(self, session_id: str) -> Path:
        """Find a session by id without trusting user-provided filesystem paths."""
        self._validate_id(session_id)
        matches = [info.path for info in self.list() if info.id == session_id]
        if not matches:
            raise FileNotFoundError(f"session not found: {session_id}")
        if len(matches) > 1:
            # IDs should be unique, but choosing the newest makes recovery from
            # hand-copied session roots deterministic.
            return max(matches, key=lambda p: p.stat().st_mtime_ns)
        return matches[0]

    def create(
        self,
        *,
        cwd: str | Path,
        session_id: str | None = None,
        timestamp: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str, Path]:
        """Create a session header and return ``(id, path)``."""
        sid = session_id or str(uuid4())
        self._validate_id(sid)
        directory = self.workspace_dir(cwd)
        directory.mkdir(parents=True, exist_ok=True)
        stamp = timestamp or _timestamp()
        path = directory / f"{stamp}_{sid}.jsonl"
        if path.exists():
            raise FileExistsError(path)
        header: dict[str, Any] = {
            "type": "session",
            "version": self.compatibility.version,
            "id": sid,
            "timestamp": timestamp or _iso_now(),
            "cwd": str(Path(cwd).expanduser().resolve()),
        }
        if metadata:
            header.update(metadata)
        self._append_path(path, header)
        return sid, path

    def open(self, session_id: str) -> Path:
        """Open an existing session and return its path."""
        return self.session_path(session_id)

    def append(
        self,
        session_id: str,
        record: dict[str, Any],
        *,
        parent_id: str | None = None,
    ) -> str | None:
        """Append one record, adding compatible ids and timestamps.

        Existing ids are preserved so imported files and replay remain stable.
        Message records receive a parent chain by default.  Header records are
        never modified.
        """
        path = self.session_path(session_id)
        value = dict(record)
        record_type = str(value.get("type", ""))
        auto_parent = record_type != "session" and "parentId" not in value and parent_id is None
        if record_type != "session":
            value.setdefault("id", str(uuid4()))
            if not auto_parent:
                value.setdefault("parentId", parent_id)
            value.setdefault("timestamp", _iso_now())
        self._append_path(path, value, auto_parent=auto_parent)
        return str(value["id"]) if value.get("id") is not None else None

    def append_model_change(
        self,
        session_id: str,
        *,
        provider: str,
        model: str,
        parent_id: str | None = None,
    ) -> str:
        return self.append(
            session_id,
            {"type": "model_change", "provider": provider, "modelId": model},
            parent_id=parent_id,
        ) or ""

    def append_message(
        self,
        session_id: str,
        message: AgentMessage | dict[str, Any],
        *,
        parent_id: str | None = None,
    ) -> str:
        payload = (
            message.model_dump(mode="json", exclude_none=True)
            if isinstance(message, AgentMessage)
            else dict(message)
        )
        # Session files use the camelCase names used by the compatible Tau/pi
        # format, while the in-memory Pydantic models use Python snake_case.
        if isinstance(message, ToolResultMessage):
            payload["toolCallId"] = payload.pop("tool_call_id", payload.get("toolCallId", ""))
            payload["toolName"] = payload.pop("tool_name", payload.get("toolName", ""))
            payload["isError"] = payload.pop("is_error", payload.get("isError", False))
        return self.append(session_id, {"type": "message", "message": payload}, parent_id=parent_id) or ""

    def append_update(
        self,
        session_id: str,
        data: dict[str, Any],
        *,
        parent_id: str | None = None,
    ) -> str:
        return self.append(session_id, {"type": "session_update", **data}, parent_id=parent_id) or ""

    def records(self, session_id: str | Path) -> list[SessionRecord]:
        path = self._path_for(session_id)
        result: list[SessionRecord] = []
        for number, raw in enumerate(_read_lines(path), 1):
            try:
                value = json.loads(raw)
            except json.JSONDecodeError:
                # _read_lines only yields complete lines.  Skipping a malformed
                # line makes manually repaired files usable without rewriting them.
                continue
            if isinstance(value, dict):
                result.append(SessionRecord(value, path, number))
        return result

    def read_records(self, session_id: str | Path) -> list[dict[str, Any]]:
        return [record.data for record in self.records(session_id)]

    def header(self, session_id: str | Path) -> dict[str, Any]:
        for record in self.records(session_id):
            if record.type == "session":
                return dict(record.data)
        raise ValueError("session has no session header")

    def messages(
        self,
        session_id: str | Path,
        *,
        leaf_id: str | None = None,
    ) -> list[Message]:
        records = self._tree_records(session_id, leaf_id)
        message_records = [
            record
            for record in records
            if record.type == "message" and isinstance(record.data.get("message"), dict)
        ]
        # A compaction marker is append-only, so resume can reconstruct the
        # reduced context without modifying the historical transcript.
        for record in reversed(records):
            if record.type != "compaction":
                continue
            keep = record.data.get("keepLast", record.data.get("firstKept"))
            if isinstance(keep, int) and keep >= 0:
                message_records = message_records[-keep:] if keep else []
            break
        result: list[Message] = []
        for record in message_records:
            try:
                result.append(message_from_provider_payload(record.data["message"]))
            except Exception:
                # A newer/custom message should not make an otherwise usable
                # session impossible to resume.
                continue
        return result

    def replay(self, session_id: str | Path, *, leaf_id: str | None = None) -> list[SessionRecord]:
        """Return records in tree order, optionally ending at a leaf."""
        return self._tree_records(session_id, leaf_id)

    def leaf_id(self, session_id: str | Path) -> str | None:
        records = self.records(session_id)
        records_with_ids = [record for record in records if record.id and record.type != "session"]
        ids = {record.id for record in records_with_ids}
        for record in reversed(records_with_ids):
            if record.id and record.id in ids and not any(
                other.parent_id == record.id for other in records_with_ids
            ):
                return record.id
        return next((record.id for record in reversed(records_with_ids) if record.id), None)

    def list_sessions(self, *, cwd: str | Path | None = None) -> SessionInfoList:
        base = self.workspace_dir(cwd) if cwd is not None else self.root
        if not base.exists():
            return []
        result: SessionInfoList = []
        for path in sorted(base.rglob("*.jsonl")):
            try:
                info = self._info(path)
            except (OSError, ValueError):
                continue
            if info is not None:
                result.append(info)
        return sorted(result, key=lambda item: item.timestamp, reverse=True)

    # ``list`` is the concise historical spelling; defining it as an alias
    # keeps the class-level name from shadowing ``list[...]`` annotations.
    list = list_sessions

    def read(self, session_id: str | Path) -> RecordDataList:
        """Compatibility alias for :meth:`read_records`."""
        return self.read_records(session_id)

    def iter_records(self, session_id: str | Path) -> Iterator[SessionRecord]:
        yield from self.records(session_id)

    def find(self, session_id: str) -> SessionInfo:
        path = self.session_path(session_id)
        info = self._info(path)
        if info is None:
            raise ValueError(f"invalid session file: {path}")
        return info

    def delete(self, session_id: str) -> None:
        path = self.session_path(session_id)
        path.unlink()
        lock = Path(f"{path}.lock")
        try:
            lock.unlink()
        except FileNotFoundError:
            pass

    def export(self, session_id: str, destination: str | Path | None = None) -> str | Path:
        path = self.session_path(session_id)
        if destination is None:
            return path.read_text(encoding="utf-8")
        target = Path(destination).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        return target

    def branch(
        self,
        session_id: str,
        *,
        leaf_id: str | None = None,
        cwd: str | Path | None = None,
    ) -> tuple[str, Path]:
        """Create a new session containing the selected ancestor path."""
        source_header = self.header(session_id)
        branch_cwd = cwd or source_header.get("cwd") or "."
        new_id, path = self.create(cwd=branch_cwd)
        selected = self.replay(session_id, leaf_id=leaf_id)
        for record in selected:
            if record.type == "session":
                continue
            # Preserve record ids and parent links: this is what permits a
            # caller to resume exactly at a selected tree leaf.
            self._append_path(path, record.data)
        return new_id, path

    def _tree_records(self, session_id: str | Path, leaf_id: str | None) -> RecordList:
        records = self.records(session_id)
        if leaf_id is None:
            return records
        by_id = {record.id: record for record in records if record.id}
        if leaf_id not in by_id:
            raise KeyError(f"record not found: {leaf_id}")
        selected: RecordList = []
        current: SessionRecord | None = by_id[leaf_id]
        while current is not None:
            selected.append(current)
            current = (
                by_id.get(current.parent_id) if current.parent_id is not None else None
            )
        selected.reverse()
        headers = [record for record in records if record.type == "session"]
        return headers[:1] + selected

    def _path_for(self, value: str | Path) -> Path:
        if isinstance(value, Path) or (isinstance(value, str) and value.endswith(".jsonl")):
            path = Path(value).expanduser().resolve()
            if not path.is_relative_to(self.root):
                raise ValueError("session path is outside the session root")
            return path
        return self.session_path(str(value))

    def _info(self, path: Path) -> SessionInfo | None:
        records = self.records(path)
        if not records:
            return None
        header = next((r.data for r in records if r.type == "session"), None)
        if header is None or not header.get("id"):
            return None
        model_record = next((r.data for r in records if r.type == "model_change"), {})
        messages = [r for r in records if r.type == "message"]
        timestamp = str(header.get("timestamp") or _iso_now())
        updated = str(records[-1].data.get("timestamp") or timestamp)
        title = None
        if messages and isinstance(messages[0].data.get("message"), dict):
            content = messages[0].data["message"].get("content")
            if isinstance(content, list) and content and isinstance(content[0], dict):
                title = str(content[0].get("text") or "")[:80] or None
        return SessionInfo(
            id=str(header["id"]),
            path=path,
            cwd=str(header.get("cwd") or ""),
            timestamp=timestamp,
            updated_at=updated,
            model=str(model_record.get("modelId")) if model_record.get("modelId") else None,
            provider=str(model_record.get("provider")) if model_record.get("provider") else None,
            message_count=len(messages),
            title=title,
        )

    def _validate_id(self, value: str) -> None:
        if not value or not _SAFE_ID.fullmatch(value):
            raise ValueError("invalid session id")

    def _append_path(
        self,
        path: Path,
        value: dict[str, Any],
        *,
        auto_parent: bool = False,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = Path(f"{path}.lock")
        with lock_path.open("a+") as lock:
            if fcntl is not None:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                if auto_parent:
                    value["parentId"] = _leaf_id_from_path(path)
                encoded = (
                    json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"
                ).encode("utf-8")
                with path.open("ab") as handle:
                    handle.write(encoded)
                    handle.flush()
                    os.fsync(handle.fileno())
            finally:
                if fcntl is not None:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


@contextmanager
def _locked_file(path: Path) -> Iterator[Any]:
    """Kept private for compatibility with downstream store subclasses."""
    with path.open("a+") as handle:
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield handle
        finally:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _read_lines(path: Path) -> Iterator[str]:
    if not path.exists():
        return
    data = path.read_bytes()
    # splitlines() drops an incomplete trailing line, as required for crash
    # recovery, while retaining all complete lines.
    for line in data.splitlines():
        if line.strip():
            yield line.decode("utf-8", errors="replace")


def _leaf_id_from_path(path: Path) -> str | None:
    records: list[dict[str, Any]] = []
    for raw in _read_lines(path):
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            records.append(value)
    candidates = [
        value
        for value in records
        if value.get("id") and value.get("type") != "session"
    ]
    ids = {str(value["id"]) for value in candidates}
    for value in reversed(candidates):
        if not any(str(child.get("parentId")) == str(value["id"]) for child in candidates):
            return str(value["id"])
    return next(iter(ids), None)


def _iso_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _timestamp() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H-%M-%S.%fZ")


def encode_workspace(cwd: str | Path) -> str:
    """Encode an absolute workspace in the pi-compatible directory style."""
    resolved = str(Path(cwd).expanduser().resolve())
    return "--" + resolved.lstrip("/").replace("/", "-")


def decode_workspace(value: str) -> Path:
    if value.startswith("--"):
        return Path("/") / value[2:].replace("-", "/")
    return Path(value.replace("-", "/"))


__all__ = [
    "CompatibilityProfile",
    "SessionInfo",
    "SessionRecord",
    "SessionStore",
    "decode_workspace",
    "encode_workspace",
]
