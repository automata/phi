"""Backward-compatible import location for the provider contract."""

from ..ai.provider import AssistantMessageEvent, ModelProvider, ProviderError

__all__ = ["AssistantMessageEvent", "ModelProvider", "ProviderError"]
