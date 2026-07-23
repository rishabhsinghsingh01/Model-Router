"""Unit/integration tests for the routing + fallback loop in isolation.

Uses respx to mock upstreams and drives `stream_completion` directly so we can
assert the fallback invariants without going through the ASGI layer.
"""

from __future__ import annotations

from typing import AsyncIterator

import httpx
import pytest
import respx

from app.config import load_settings
from app.router import (
    NoProviderAvailableError,
    UpstreamStatusError,
    _is_fallback_eligible,
    stream_completion,
)
from app.schema import Message, UnifiedChatRequest
from conftest import ANTHROPIC_STREAM_URL, OPENAI_STREAM_URL

_SSE_HEADERS = {"content-type": "text/event-stream"}

OPENAI_SSE = (
    'data: {"id":"c","model":"m","choices":'
    '[{"index":0,"delta":{"content":"OAI"},"finish_reason":"stop"}]}\n\n'
    "data: [DONE]\n\n"
)
ANTHROPIC_SSE = (
    'data: {"type":"content_block_delta",'
    '"delta":{"type":"text_delta","text":"ANT"}}\n\n'
    'data: {"type":"message_stop"}\n\n'
)


def _request(model: str = "router/default") -> UnifiedChatRequest:
    return UnifiedChatRequest(
        model=model, stream=True, messages=[Message(role="user", content="hi")]
    )


async def _collect(agen: AsyncIterator[bytes]) -> str:
    return b"".join([frame async for frame in agen]).decode()


# --- happy cases ---------------------------------------------------------


@respx.mock
async def test_first_provider_streams_and_terminates():
    respx.post(OPENAI_STREAM_URL).mock(
        return_value=httpx.Response(200, headers=_SSE_HEADERS, content=OPENAI_SSE)
    )
    async with httpx.AsyncClient() as client:
        body = await _collect(stream_completion(load_settings(), client, _request()))
    assert "OAI" in body
    assert body.rstrip().endswith("data: [DONE]")


def test_is_fallback_eligible_truth_table():
    assert _is_fallback_eligible(429, 0) is True
    assert _is_fallback_eligible(503, 0) is True
    assert _is_fallback_eligible(500, 0) is False  # not in transient set
    assert _is_fallback_eligible(429, 10) is False  # already committed


# --- fallback / failure cases -------------------------------------------


@respx.mock
async def test_transient_429_falls_back():
    respx.post(OPENAI_STREAM_URL).mock(return_value=httpx.Response(429))
    anthropic = respx.post(ANTHROPIC_STREAM_URL).mock(
        return_value=httpx.Response(200, headers=_SSE_HEADERS, content=ANTHROPIC_SSE)
    )
    async with httpx.AsyncClient() as client:
        body = await _collect(stream_completion(load_settings(), client, _request()))
    assert anthropic.called
    assert "ANT" in body


@respx.mock
async def test_transport_error_before_commit_falls_back():
    respx.post(OPENAI_STREAM_URL).mock(side_effect=httpx.ConnectError("boom"))
    respx.post(ANTHROPIC_STREAM_URL).mock(
        return_value=httpx.Response(200, headers=_SSE_HEADERS, content=ANTHROPIC_SSE)
    )
    async with httpx.AsyncClient() as client:
        body = await _collect(stream_completion(load_settings(), client, _request()))
    assert "ANT" in body


@respx.mock
async def test_non_transient_status_raises_and_does_not_fall_back():
    respx.post(OPENAI_STREAM_URL).mock(return_value=httpx.Response(400))
    anthropic = respx.post(ANTHROPIC_STREAM_URL).mock(
        return_value=httpx.Response(200, headers=_SSE_HEADERS, content=ANTHROPIC_SSE)
    )
    async with httpx.AsyncClient() as client:
        agen = stream_completion(load_settings(), client, _request())
        with pytest.raises(UpstreamStatusError) as info:
            await agen.__anext__()
    assert info.value.status_code == 400
    assert not anthropic.called


@respx.mock
async def test_all_transient_raises_no_provider_available():
    respx.post(OPENAI_STREAM_URL).mock(return_value=httpx.Response(503))
    respx.post(ANTHROPIC_STREAM_URL).mock(return_value=httpx.Response(503))
    async with httpx.AsyncClient() as client:
        agen = stream_completion(load_settings(), client, _request())
        with pytest.raises(NoProviderAvailableError):
            await agen.__anext__()


async def test_empty_chain_raises(monkeypatch):
    """A route mapping to an empty chain raises NoProviderAvailableError."""
    monkeypatch.setenv("ROUTES", '{"router/default": []}')
    async with httpx.AsyncClient() as client:
        agen = stream_completion(load_settings(), client, _request())
        with pytest.raises(NoProviderAvailableError):
            await agen.__anext__()


# --- edge cases ----------------------------------------------------------


@respx.mock
async def test_unconfigured_provider_is_skipped(monkeypatch):
    """An empty API key removes a provider from the effective chain."""
    monkeypatch.setenv("OPENAI_API_KEY", "")  # openai now unconfigured
    from app.config import get_settings

    get_settings.cache_clear()
    anthropic = respx.post(ANTHROPIC_STREAM_URL).mock(
        return_value=httpx.Response(200, headers=_SSE_HEADERS, content=ANTHROPIC_SSE)
    )
    async with httpx.AsyncClient() as client:
        body = await _collect(stream_completion(load_settings(), client, _request()))
    assert anthropic.called
    assert "ANT" in body


@respx.mock
async def test_malformed_chunk_midstream_is_skipped():
    """A malformed data line mid-stream is dropped; the stream still finishes."""
    sse = (
        'data: {"id":"c","model":"m","choices":'
        '[{"index":0,"delta":{"content":"good"},"finish_reason":null}]}\n\n'
        "data: {broken json\n\n"
        'data: {"id":"c","model":"m","choices":'
        '[{"index":0,"delta":{"content":"more"},"finish_reason":"stop"}]}\n\n'
        "data: [DONE]\n\n"
    )
    respx.post(OPENAI_STREAM_URL).mock(
        return_value=httpx.Response(200, headers=_SSE_HEADERS, content=sse)
    )
    async with httpx.AsyncClient() as client:
        body = await _collect(stream_completion(load_settings(), client, _request()))
    assert "good" in body and "more" in body
    assert body.rstrip().endswith("data: [DONE]")
