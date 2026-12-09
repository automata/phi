"""Runtime markers used by embedded coding sessions.

The full remote runtime is introduced in a later phase.  Keeping this small
object here lets applications pass an explicit embedded runtime today without
making a server or kernel a dependency.
"""

from dataclasses import dataclass


@dataclass(slots=True)
class EmbeddedRuntime:
    """Marker/configuration for direct in-process execution."""

    session_root: str | None = None


__all__ = ["EmbeddedRuntime"]
