"""Integration tests for the gateway endpoint against a mocked upstream.

Drives the FastAPI app in-process via httpx.ASGITransport and mocks the
outbound provider calls with respx, so the tests are deterministic and need no
real API keys.
"""

from __future__ import annotations

from typing import AsyncIterator

import httpx
import pytest
import respx

from app.main import app
from app.router import stream_completion
from app.schema import Message, UnifiedChatRequest
from conftest import (
    ANTHROPIC_STREAM_URL,
    OPENAI_STREAM_URL,
)

OPENAI_SSE = (
    'data: {"id":"c","model":"gpt-4o-mini","choices":'
    '[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}\n\n'
    'data: {"id":"c","model":"gpt-4o-mini","choices":'
    '[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}\n\n'
    'data: {"id":"c","model":"gpt-4o-mini","choices":'
    '[{"index":0,"delta":{"content":"!"},"finish_reason":"stop"}]}\n\n'
    "data: [DONE]\n\n"
)

ANTHROPIC_SSE = (
    'event: message_start\n'
    'data: {"type":"message_start","message":{"id":"m"}}\n\n'
    'event: content_block_delta\n'
    'data: {"type":"content_block_delta",'
    '"delta":{"type":"text_delta","text":"Hi from Claude"}}\n\n'
    'event: message_stop\n'
    'data: {"type":"message_stop"}\n\n'
)

_SSE_HEADERS = {"content-type": "text/event-stream"}

_PAYLOAD = {
    "model": "router/default",
    "stream": True,
    "messages": [{"role": "user", "content": "hi"}],
}


class _FailingByteStream(httpx.AsyncByteStream):
    """Yields some bytes then raises, to simulate a mid-stream disconnect."""

    def __init__(self, chunks: list[bytes], exc: Exception):
        self._chunks = chunks
        self._exc = exc

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk
        raise self._exc

    async def aclose(self) -> None:  # pragma: no cover - nothing to close
        pass


class _RecordingByteStream(httpx.AsyncByteStream):
    """Endless stream that records whether it was closed (cancellation test)."""

    def __init__(self):
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        while True:
            yield (
                b'data: {"choices":[{"index":0,'
                b'"delta":{"content":"x"}}]}\n\n'
            )

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture
async def api_client() -> AsyncIterator[httpx.AsyncClient]:
    """FastAPI test client with a manually-wired outbound httpx client."""
    outbound = httpx.AsyncClient()
    app.state.http_client = outbound
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver"
    ) as client:
        yield client
    await outbound.aclose()


@respx.mock
async def test_clean_stream_passthrough(api_client: httpx.AsyncClient):
    """A healthy upstream stream is proxied through as OpenAI-style SSE."""
    respx.post(OPENAI_STREAM_URL).mock(
        return_value=httpx.Response(200, headers=_SSE_HEADERS, content=OPENAI_SSE)
    )

    resp = await api_client.post("/v1/chat/completions", json=_PAYLOAD)

    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    body = resp.text
    assert "Hello" in body
    assert body.rstrip().endswith("data: [DONE]")


@respx.mock
async def test_transient_error_falls_back_before_first_token(
    api_client: httpx.AsyncClient,
):
    """429 before any token triggers transparent fallback to the backup."""
    openai_route = respx.post(OPENAI_STREAM_URL).mock(
        return_value=httpx.Response(429, json={"error": "rate limited"})
    )
    anthropic_route = respx.post(ANTHROPIC_STREAM_URL).mock(
        return_value=httpx.Response(200, headers=_SSE_HEADERS, content=ANTHROPIC_SSE)
    )

    resp = await api_client.post("/v1/chat/completions", json=_PAYLOAD)

    assert resp.status_code == 200
    assert openai_route.called
    assert anthropic_route.called
    assert "Hi from Claude" in resp.text


@respx.mock
async def test_error_after_first_token_does_not_switch(
    api_client: httpx.AsyncClient,
):
    """Once the first chunk is flushed, a later failure ends the stream."""
    first_chunk = (
        b'data: {"id":"c","model":"gpt-4o-mini","choices":'
        b'[{"index":0,"delta":{"content":"partial"},"finish_reason":null}]}\n\n'
    )
    respx.post(OPENAI_STREAM_URL).mock(
        return_value=httpx.Response(
            200,
            headers=_SSE_HEADERS,
            stream=_FailingByteStream(
                [first_chunk], httpx.RemoteProtocolError("upstream dropped")
            ),
        )
    )
    anthropic_route = respx.post(ANTHROPIC_STREAM_URL).mock(
        return_value=httpx.Response(200, headers=_SSE_HEADERS, content=ANTHROPIC_SSE)
    )

    resp = await api_client.post("/v1/chat/completions", json=_PAYLOAD)

    assert resp.status_code == 200
    assert "partial" in resp.text
    # Committed to OpenAI: must NOT fall back to Anthropic mid-stream.
    assert not anthropic_route.called
    assert "Hi from Claude" not in resp.text


@respx.mock
async def test_all_providers_fail_returns_502(api_client: httpx.AsyncClient):
    """If the whole chain fails before the first token, return a real 502."""
    respx.post(OPENAI_STREAM_URL).mock(return_value=httpx.Response(503))
    respx.post(ANTHROPIC_STREAM_URL).mock(return_value=httpx.Response(503))

    resp = await api_client.post("/v1/chat/completions", json=_PAYLOAD)

    assert resp.status_code == 502
    assert resp.json()["error"]["type"] == "upstream_unavailable"


async def test_non_streaming_request_rejected(api_client: httpx.AsyncClient):
    """The MVP gateway is streaming-only."""
    resp = await api_client.post(
        "/v1/chat/completions", json={**_PAYLOAD, "stream": False}
    )
    assert resp.status_code == 400


@respx.mock
async def test_non_transient_upstream_status_is_surfaced(
    api_client: httpx.AsyncClient,
):
    """A non-transient upstream error (400) is surfaced, not masked as 502."""
    respx.post(OPENAI_STREAM_URL).mock(return_value=httpx.Response(400))
    anthropic_route = respx.post(ANTHROPIC_STREAM_URL).mock(
        return_value=httpx.Response(200, headers=_SSE_HEADERS, content=ANTHROPIC_SSE)
    )
    resp = await api_client.post("/v1/chat/completions", json=_PAYLOAD)
    assert resp.status_code == 400
    assert resp.json()["error"]["type"] == "upstream_error"
    assert not anthropic_route.called


async def test_invalid_payload_returns_422(api_client: httpx.AsyncClient):
    """Missing required `messages` field yields an OpenAI-style 422."""
    resp = await api_client.post(
        "/v1/chat/completions", json={"model": "router/default", "stream": True}
    )
    assert resp.status_code == 422
    assert resp.json()["error"]["type"] == "invalid_request_error"


@respx.mock
async def test_request_id_header_is_echoed(api_client: httpx.AsyncClient):
    """The gateway echoes an x-request-id on responses."""
    respx.post(OPENAI_STREAM_URL).mock(
        return_value=httpx.Response(200, headers=_SSE_HEADERS, content=OPENAI_SSE)
    )
    resp = await api_client.post(
        "/v1/chat/completions", json=_PAYLOAD, headers={"x-request-id": "abc123"}
    )
    assert resp.headers.get("x-request-id") == "abc123"


async def test_healthz(api_client: httpx.AsyncClient):
    resp = await api_client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


@respx.mock
async def test_client_disconnect_cancels_upstream():
    """Breaking out of the stream closes the upstream connection."""
    recording = _RecordingByteStream()
    respx.post(OPENAI_STREAM_URL).mock(
        return_value=httpx.Response(200, headers=_SSE_HEADERS, stream=recording)
    )

    from app.config import load_settings

    request = UnifiedChatRequest(
        model="router/default",
        stream=True,
        messages=[Message(role="user", content="hi")],
    )

    async with httpx.AsyncClient() as client:
        agen = stream_completion(load_settings(), client, request)
        first = await agen.__anext__()  # commit to the provider
        assert b"data:" in first
        await agen.aclose()  # simulate client disconnect / cancellation

    assert recording.closed is True
