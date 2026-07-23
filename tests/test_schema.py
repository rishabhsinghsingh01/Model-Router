"""Unit tests for the unified schema models."""

from __future__ import annotations

import json

from app.schema import (
    Delta,
    DeltaChoice,
    Message,
    UnifiedChatRequest,
    UnifiedStreamChunk,
)


# --- happy cases ---------------------------------------------------------


def test_to_sse_frame_format():
    """to_sse emits a well-formed `data: {json}\\n\\n` frame."""
    chunk = UnifiedStreamChunk(
        model="gpt-4o-mini",
        choices=[DeltaChoice(index=0, delta=Delta(content="hi"))],
    )
    frame = chunk.to_sse()
    assert frame.startswith("data: ")
    assert frame.endswith("\n\n")

    payload = json.loads(frame[len("data: "):].strip())
    assert payload["model"] == "gpt-4o-mini"
    assert payload["choices"][0]["delta"]["content"] == "hi"


def test_stream_chunk_defaults_are_populated():
    """id/created/object get sensible auto-generated defaults."""
    chunk = UnifiedStreamChunk()
    assert chunk.id.startswith("chatcmpl-")
    assert chunk.object == "chat.completion.chunk"
    assert isinstance(chunk.created, int) and chunk.created > 0
    assert chunk.choices == []


# --- edge cases ----------------------------------------------------------


def test_to_sse_excludes_none_fields():
    """None-valued fields are omitted from the serialized frame."""
    chunk = UnifiedStreamChunk(
        model="m", choices=[DeltaChoice(index=0, delta=Delta(role="assistant"))]
    )
    payload = json.loads(chunk.to_sse()[len("data: "):].strip())
    # content is None -> should be absent; finish_reason None -> absent.
    assert "content" not in payload["choices"][0]["delta"]
    assert "finish_reason" not in payload["choices"][0]


def test_request_allows_passthrough_extra_fields():
    """Unknown client fields are preserved (extra='allow')."""
    request = UnifiedChatRequest(
        model="router/default",
        messages=[Message(role="user", content="hi")],
        tools=[{"type": "function", "function": {"name": "f"}}],
    )
    dumped = request.model_dump()
    assert dumped["tools"][0]["function"]["name"] == "f"


def test_request_defaults_stream_false():
    """`stream` defaults to False when not provided."""
    request = UnifiedChatRequest(
        model="m", messages=[Message(role="user", content="hi")]
    )
    assert request.stream is False
