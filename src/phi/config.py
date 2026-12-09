"""Explicit application configuration.

Importing :mod:`phi` must be safe for SDK users and tooling.  In particular,
reading ``.env`` and validating model credentials are application-startup
concerns, not module-import concerns.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


class ConfigurationError(RuntimeError):
    """Raised when the explicitly loaded Phi configuration is incomplete."""


@dataclass(frozen=True, slots=True)
class PhiConfig:
    """Non-secret settings needed to start a Phi agent.

    Provider credentials are intentionally not part of this object. Provider
    adapters may receive credentials through their own explicit configuration
    in later layers, or resolve them when a request is made.
    """

    model: str
    system_prompt: str
    provider: str = "openrouter"

    @classmethod
    def from_environment(
        cls,
        environ: Mapping[str, str] | None = None,
    ) -> PhiConfig:
        """Build configuration from an environment mapping without mutating it."""
        values = os.environ if environ is None else environ
        model = values.get("MODEL") or values.get("SUUPER_MODEL")
        system_prompt = values.get("SYSTEM_PROMPT") or values.get("SUUPER_SYSTEM_PROMPT")
        if not model:
            raise ConfigurationError("missing required environment variable: MODEL or SUUPER_MODEL")
        if not system_prompt:
            raise ConfigurationError(
                "missing required environment variable: SYSTEM_PROMPT or SUUPER_SYSTEM_PROMPT"
            )

        provider = (
            values.get("LLM_PROVIDER") or values.get("SUUPER_LLM_PROVIDER") or "openrouter"
        ).lower()
        return cls(model=model, system_prompt=system_prompt, provider=provider)


def _dotenv_candidates(cwd: Path | None = None) -> list[Path]:
    """Return local dotenv candidates in the same order as the CLI search."""
    candidates = [Path.cwd() if cwd is None else cwd]
    here = Path(__file__).resolve()
    candidates.extend(parent for parent in here.parents)

    paths: list[Path] = []
    seen: set[Path] = set()
    for directory in candidates:
        path = directory / ".env"
        if path not in seen:
            seen.add(path)
            paths.append(path)
    return paths


def load_config(
    *,
    dotenv_path: str | Path | None = None,
    cwd: str | Path | None = None,
    load_dotenv_file: bool = True,
) -> PhiConfig:
    """Load startup configuration explicitly.

    Environment variables already present in the process win over values in a
    dotenv file, matching the behavior of the previous CLI. Passing
    ``load_dotenv_file=False`` is useful for embedding Phi in another process.
    """
    if load_dotenv_file:
        path = Path(dotenv_path).expanduser() if dotenv_path is not None else None
        if path is not None:
            load_dotenv(path, override=False)
        else:
            for candidate in _dotenv_candidates(Path(cwd).expanduser() if cwd else None):
                if candidate.exists():
                    load_dotenv(candidate, override=False)
                    break
    return PhiConfig.from_environment()
