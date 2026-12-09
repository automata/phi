"""Typed messages exchanged by the agent and model providers."""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator


class TextContent(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ThinkingContent(BaseModel):
    type: Literal["thinking"] = "thinking"
    thinking: str


class ImageContent(BaseModel):
    type: Literal["image"] = "image"
    # Providers commonly use either a URL or a base64 data URL.
    source: str | dict[str, Any]
    media_type: str | None = None


class ToolCallContent(BaseModel):
    type: Literal["toolCall"] = "toolCall"
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


ContentBlock: TypeAlias = Annotated[
    TextContent | ThinkingContent | ImageContent | ToolCallContent,
    Field(discriminator="type"),
]


class Usage(BaseModel):
    """Provider-independent token accounting."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0


class AgentMessage(BaseModel):
    """Base class for a message in the portable transcript."""

    model_config = ConfigDict(extra="allow")
    role: str
    content: list[ContentBlock] = Field(default_factory=list)

    @field_validator("content", mode="before")
    @classmethod
    def _coerce_content(cls, value: Any) -> Any:
        if isinstance(value, str):
            return [{"type": "text", "text": value}]
        if value is None:
            return []
        return value

    def text(self) -> str:
        return "".join(block.text for block in self.content if isinstance(block, TextContent))


class SystemMessage(AgentMessage):
    role: Literal["system"] = "system"


class UserMessage(AgentMessage):
    role: Literal["user"] = "user"


class AssistantMessage(AgentMessage):
    role: Literal["assistant"] = "assistant"
    usage: Usage | None = None
    stop_reason: str | None = None

    @property
    def tool_calls(self) -> list[ToolCallContent]:
        return [block for block in self.content if isinstance(block, ToolCallContent)]


class ToolResultMessage(AgentMessage):
    role: Literal["toolResult"] = "toolResult"
    tool_call_id: str
    tool_name: str = ""
    is_error: bool = False
    details: dict[str, Any] = Field(default_factory=dict)


class CustomMessage(AgentMessage):
    role: Literal["custom"] = "custom"
    name: str | None = None


Message: TypeAlias = SystemMessage | UserMessage | AssistantMessage | ToolResultMessage | CustomMessage

# Tau and provider integrations use both names; aliases keep the public API
# readable without creating duplicate wire types.
TextBlock = TextContent
ThinkingBlock = ThinkingContent
ImageBlock = ImageContent
ToolCall = ToolCallContent


def _block_to_provider(block: ContentBlock) -> dict[str, Any]:
    if isinstance(block, TextContent):
        return {"type": "text", "text": block.text}
    if isinstance(block, ThinkingContent):
        return {"type": "thinking", "thinking": block.thinking}
    if isinstance(block, ImageContent):
        return {"type": "image", "source": block.source, "media_type": block.media_type}
    return {
        "type": "tool_use",
        "id": block.id,
        "name": block.name,
        "input": block.arguments,
    }


def message_to_provider_payload(message: AgentMessage) -> dict[str, Any]:
    """Convert a typed message to the OpenAI-compatible chat shape.

    Adapters may further transform this payload for APIs with a different wire
    format. Keeping this conversion here means fake providers and third-party
    providers can use the same transcript representation.
    """
    if isinstance(message, ToolResultMessage):
        payload: dict[str, Any] = {
            "role": "tool",
            "tool_call_id": message.tool_call_id,
            "content": [{"type": "text", "text": block.text} for block in message.content if isinstance(block, TextContent)],
        }
        if message.tool_name:
            payload["name"] = message.tool_name
        return payload

    payload = {"role": "user" if isinstance(message, UserMessage) else message.role}
    if isinstance(message, AssistantMessage):
        text = [block.text for block in message.content if isinstance(block, TextContent)]
        payload["content"] = "".join(text) if text else None
        calls = [block for block in message.content if isinstance(block, ToolCallContent)]
        if calls:
            payload["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": _json_arguments(call.arguments)},
                }
                for call in calls
            ]
    elif isinstance(message, CustomMessage):
        payload["role"] = "user"
        payload["name"] = message.name or "custom"
        payload["content"] = [_block_to_provider(block) for block in message.content]
    else:
        payload["content"] = [_block_to_provider(block) for block in message.content]
    return payload


def _json_arguments(arguments: dict[str, Any]) -> str:
    return json.dumps(arguments, separators=(",", ":"))


def messages_to_provider_payload(messages: list[AgentMessage]) -> list[dict[str, Any]]:
    return [message_to_provider_payload(message) for message in messages]


def message_from_provider_payload(payload: dict[str, Any]) -> Message:
    """Parse an OpenAI-compatible payload into the portable message model."""
    role = str(payload.get("role") or "custom")
    raw_content = payload.get("content")
    blocks: list[dict[str, Any]] = []
    if isinstance(raw_content, str):
        if raw_content:
            blocks.append({"type": "text", "text": raw_content})
    elif isinstance(raw_content, list):
        for item in raw_content:
            if isinstance(item, str):
                blocks.append({"type": "text", "text": item})
            elif isinstance(item, dict):
                kind = item.get("type")
                if kind in {"text", "input_text", "output_text"}:
                    blocks.append({"type": "text", "text": str(item.get("text") or "")})
                elif kind in {"thinking", "reasoning"}:
                    blocks.append({"type": "thinking", "thinking": str(item.get("thinking") or item.get("text") or "")})
                elif kind == "image":
                    blocks.append({"type": "image", "source": item.get("source") or item.get("url") or ""})
    if role == "assistant":
        for raw_call in payload.get("tool_calls") or []:
            function = raw_call.get("function") or {}
            arguments = function.get("arguments") or {}
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {}
            blocks.append({
                "type": "toolCall",
                "id": str(raw_call.get("id") or ""),
                "name": str(function.get("name") or ""),
                "arguments": arguments if isinstance(arguments, dict) else {},
            })
        return AssistantMessage(content=_typed_blocks(blocks), stop_reason=payload.get("stop_reason"))
    if role in {"tool", "toolResult"}:
        return ToolResultMessage(
            content=_typed_blocks(blocks),
            tool_call_id=str(payload.get("tool_call_id", payload.get("toolCallId")) or ""),
            tool_name=str(payload.get("name", payload.get("tool_name", payload.get("toolName"))) or ""),
            is_error=bool(payload.get("is_error", payload.get("isError", False))),
            details=payload.get("details") or {},
        )
    if role in {"system", "developer"}:
        return SystemMessage(content=_typed_blocks(blocks))
    if role == "user":
        return UserMessage(content=_typed_blocks(blocks))
    return CustomMessage(content=_typed_blocks(blocks), name=str(payload.get("name") or "") or None)


def _typed_blocks(raw: list[dict[str, Any]]) -> list[ContentBlock]:
    return TypeAdapter(list[ContentBlock]).validate_python(raw)


def messages_from_provider_payload(payloads: list[dict[str, Any]]) -> list[AgentMessage]:
    return [message_from_provider_payload(payload) for payload in payloads]
