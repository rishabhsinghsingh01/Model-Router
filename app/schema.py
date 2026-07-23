"""Unified request/response schema (OpenAI chat-completions shape).

These are the canonical internal models used across the gateway. The public
contract mirrors OpenAI's `/v1/chat/completions` so clients integrate once.
Adapters translate these models to/from provider wire formats. Keep these
models provider-agnostic.
"""

from __future__ import annotations

import time
import uuid
from typing import Literal, Optional

from pydantic import BaseModel, Field

Role = Literal["system", "user", "assistant", "tool"]


class Message(BaseModel):
    """A single chat message in the unified schema."""

    role: Role
    content: Optional[str] = None
    name: Optional[str] = None
    tool_call_id: Optional[str] = None


class UnifiedChatRequest(BaseModel):
    """Incoming request body for POST /v1/chat/completions."""

    model: str
    messages: list[Message]
    stream: bool = False
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    stop: Optional[list[str]] = None
    # Unknown/extra fields are preserved so they can be passed through to
    # upstreams without the gateway needing to know every provider option.
    model_config = {"extra": "allow"}


class Delta(BaseModel):
    """The incremental message payload carried by a streamed choice."""

    role: Optional[Role] = None
    content: Optional[str] = None


class DeltaChoice(BaseModel):
    """A single streamed choice delta in the unified (OpenAI-style) output."""

    index: int = 0
    delta: Delta = Field(default_factory=Delta)
    finish_reason: Optional[str] = None


class UnifiedStreamChunk(BaseModel):
    """One normalized SSE chunk emitted to the client."""

    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex}")
    object: str = "chat.completion.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str = ""
    choices: list[DeltaChoice] = Field(default_factory=list)

    def to_sse(self) -> str:
        """Serialize this chunk to an SSE `data: {json}\\n\\n` frame."""
        return f"data: {self.model_dump_json(exclude_none=True)}\n\n"
