"""Unit tests for provider adapters (pure translation logic). No network."""

from __future__ import annotations

import json

from app.config import ProviderConfig
from app.providers import AnthropicAdapter, OpenAIAdapter, get_adapter
from app.schema import Message, UnifiedChatRequest


def _openai_config() -> ProviderConfig:
    return ProviderConfig(
        name="openai",
        base_url="https://api.openai.test",
        api_key="sk-openai",
        model="gpt-4o-mini",
    )


def _anthropic_config() -> ProviderConfig:
    return ProviderConfig(
        name="anthropic",
        base_url="https://api.anthropic.test",
        api_key="sk-ant",
        model="claude-3-5-sonnet-latest",
    )


def test_openai_build_request_shape():
    """OpenAI adapter builds correct URL, Bearer auth, and streaming body."""
    request = UnifiedChatRequest(
        model="router/default",
        stream=True,
        messages=[Message(role="user", content="hi")],
    )
    built = OpenAIAdapter().build_request(_openai_config(), request)

    assert built.method == "POST"
    assert str(built.url) == "https://api.openai.test/v1/chat/completions"
    assert built.headers["Authorization"] == "Bearer sk-openai"

    body = json.loads(built.content)
    assert body["model"] == "gpt-4o-mini"  # upstream model, not the route name
    assert body["stream"] is True
    assert body["messages"][0]["content"] == "hi"


def test_openai_parse_chunk_content_and_done():
    """OpenAI adapter normalizes a delta line and ignores [DONE]/non-data."""
    adapter = OpenAIAdapter()
    line = (
        'data: {"id":"c","model":"gpt-4o-mini","choices":'
        '[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}'
    )
    chunk = adapter.parse_chunk(line)
    assert chunk is not None
    assert chunk.choices[0].delta.content == "Hello"

    assert adapter.parse_chunk("data: [DONE]") is None
    assert adapter.parse_chunk("event: something") is None
    assert adapter.parse_chunk("") is None


def test_anthropic_build_request_lifts_system_prompt():
    """Anthropic adapter uses x-api-key and lifts the system message out."""
    request = UnifiedChatRequest(
        model="router/default",
        stream=True,
        max_tokens=256,
        messages=[
            Message(role="system", content="Be concise."),
            Message(role="user", content="hi"),
        ],
    )
    built = AnthropicAdapter().build_request(_anthropic_config(), request)

    assert str(built.url) == "https://api.anthropic.test/v1/messages"
    assert built.headers["x-api-key"] == "sk-ant"
    assert built.headers["anthropic-version"]

    body = json.loads(built.content)
    assert body["system"] == "Be concise."
    assert all(m["role"] != "system" for m in body["messages"])
    assert body["messages"][0] == {"role": "user", "content": "hi"}
    assert body["max_tokens"] == 256
    assert body["stream"] is True


def test_anthropic_parse_chunk_content_block_delta():
    """Anthropic adapter maps typed events to unified deltas."""
    adapter = AnthropicAdapter()

    delta = adapter.parse_chunk(
        'data: {"type":"content_block_delta",'
        '"delta":{"type":"text_delta","text":"Hi"}}'
    )
    assert delta is not None
    assert delta.choices[0].delta.content == "Hi"

    start = adapter.parse_chunk('data: {"type":"message_start","message":{}}')
    assert start is not None
    assert start.choices[0].delta.role == "assistant"

    stop = adapter.parse_chunk('data: {"type":"message_stop"}')
    assert stop is not None
    assert stop.choices[0].finish_reason == "stop"

    assert adapter.parse_chunk('data: {"type":"ping"}') is None


def test_get_adapter_registry():
    """get_adapter returns the right instances and rejects unknown names."""
    assert isinstance(get_adapter("openai"), OpenAIAdapter)
    assert isinstance(get_adapter("anthropic"), AnthropicAdapter)
    try:
        get_adapter("nope")
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError for unknown provider")


# --- edge cases ----------------------------------------------------------


def test_openai_build_request_passes_through_extra_fields():
    """Unknown client fields (e.g. tools) reach the OpenAI body."""
    request = UnifiedChatRequest(
        model="router/default",
        stream=True,
        messages=[Message(role="user", content="hi")],
        tools=[{"type": "function"}],
    )
    body = json.loads(OpenAIAdapter().build_request(_openai_config(), request).content)
    assert body["tools"] == [{"type": "function"}]


def test_openai_parse_chunk_multiple_choices_and_role():
    adapter = OpenAIAdapter()
    line = (
        'data: {"id":"c","model":"m","choices":['
        '{"index":0,"delta":{"role":"assistant"},"finish_reason":null},'
        '{"index":1,"delta":{"content":"x"},"finish_reason":"stop"}]}'
    )
    chunk = adapter.parse_chunk(line)
    assert chunk is not None
    assert chunk.choices[0].delta.role == "assistant"
    assert chunk.choices[1].delta.content == "x"
    assert chunk.choices[1].finish_reason == "stop"


def test_anthropic_joins_multiple_system_messages():
    request = UnifiedChatRequest(
        model="router/default",
        stream=True,
        messages=[
            Message(role="system", content="A"),
            Message(role="system", content="B"),
            Message(role="user", content="hi"),
        ],
    )
    body = json.loads(AnthropicAdapter().build_request(_anthropic_config(), request).content)
    assert body["system"] == "A\n\nB"


def test_anthropic_defaults_max_tokens_when_missing():
    request = UnifiedChatRequest(
        model="router/default",
        stream=True,
        messages=[Message(role="user", content="hi")],
    )
    body = json.loads(AnthropicAdapter().build_request(_anthropic_config(), request).content)
    assert body["max_tokens"] >= 1  # required by Anthropic even if client omits


def test_anthropic_maps_stop_and_stop_reason():
    request = UnifiedChatRequest(
        model="router/default",
        stream=True,
        stop=["END"],
        messages=[Message(role="user", content="hi")],
    )
    body = json.loads(AnthropicAdapter().build_request(_anthropic_config(), request).content)
    assert body["stop_sequences"] == ["END"]

    adapter = AnthropicAdapter()
    chunk = adapter.parse_chunk(
        'data: {"type":"message_delta","delta":{"stop_reason":"max_tokens"}}'
    )
    assert chunk is not None
    assert chunk.choices[0].finish_reason == "length"


# --- failure cases -------------------------------------------------------


def test_openai_parse_chunk_malformed_json_returns_none():
    """A malformed data line is skipped (never raises)."""
    assert OpenAIAdapter().parse_chunk("data: {not json") is None


def test_anthropic_parse_chunk_malformed_json_returns_none():
    assert AnthropicAdapter().parse_chunk("data: {broken") is None


def test_anthropic_parse_chunk_ignores_unknown_events():
    adapter = AnthropicAdapter()
    assert adapter.parse_chunk('data: {"type":"content_block_start"}') is None
    assert adapter.parse_chunk('event: ping') is None
