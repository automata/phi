"""Provider-neutral AI interfaces and legacy provider adapters."""

from .legacy import LegacyProvider, OpenAICodexProvider, OpenRouterProvider, create_provider
from .provider import AssistantMessageEvent, ModelProvider, ProviderError
from .testing import FakeProvider

__all__ = [
    "AssistantMessageEvent",
    "create_provider",
    "FakeProvider",
    "LegacyProvider",
    "ModelProvider",
    "OpenAICodexProvider",
    "OpenRouterProvider",
    "ProviderError",
]
