"""Provider adapters: translate unified schema <-> provider wire formats.

TODO (file): Implement one adapter per upstream. Each adapter is a small,
    pure translation layer:
      - build the outbound HTTP request (URL, headers, JSON body),
      - normalize each raw upstream SSE line into a UnifiedStreamChunk.
    Keeping these pure makes them trivially unit-testable.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional, Protocol

import httpx

from .config import ProviderConfig
from .schema import Delta, DeltaChoice, UnifiedChatRequest, UnifiedStreamChunk

logger = logging.getLogger("model_router.providers")

ANTHROPIC_VERSION = "2023-06-01"
# Anthropic requires max_tokens; use a sane default when the client omits it.
DEFAULT_MAX_TOKENS = 1024

# Map Anthropic stop reasons onto OpenAI-style finish_reason values.
_ANTHROPIC_STOP_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
}


def _upstream_model(config: ProviderConfig, request: UnifiedChatRequest) -> str:
    """Resolve the real upstream model id.

    The request `model` is a route name; a provider config may pin a specific
    upstream model. Fall back to the request model when it does not.
    """
    return getattr(config, "model", None) or request.model


class ProviderAdapter(Protocol):
    """Common interface every provider adapter must implement."""

    def build_request(
        self, config: ProviderConfig, request: UnifiedChatRequest
    ) -> httpx.Request:
        """Translate a UnifiedChatRequest into an upstream httpx.Request."""
        ...

    def parse_chunk(self, raw_line: str) -> Optional[UnifiedStreamChunk]:
        """Normalize one raw upstream SSE line into a unified chunk.

        Returns None for keep-alives / non-data lines and for the provider's
        end-of-stream sentinel.
        """
        ...


def _extract_data_payload(raw_line: str) -> Optional[str]:
    """Return the JSON payload of an SSE `data:` line, or None for other lines."""
    line = raw_line.strip()
    if not line or not line.startswith("data:"):
        return None
    return line[len("data:"):].strip()


def _safe_json(payload: str, provider: str) -> Optional[dict[str, Any]]:
    """Parse a JSON SSE payload, logging and swallowing malformed data.

    A single malformed chunk must never tear down a live client stream, so we
    log a warning and skip it rather than raising.
    """
    try:
        return json.loads(payload)
    except (json.JSONDecodeError, ValueError):
        logger.warning("%s: skipping undecodable SSE payload: %r", provider, payload)
        return None


class OpenAIAdapter:
    """Adapter for OpenAI `/v1/chat/completions`."""

    name = "openai"

    def build_request(
        self, config: ProviderConfig, request: UnifiedChatRequest
    ) -> httpx.Request:
        """Build the OpenAI request: Bearer auth, unified body with stream=true."""
        body: dict[str, Any] = request.model_dump(exclude_none=True)
        body["model"] = _upstream_model(config, request)
        body["stream"] = True

        url = f"{config.base_url.rstrip('/')}/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        return httpx.Request("POST", url, headers=headers, json=body)

    def parse_chunk(self, raw_line: str) -> Optional[UnifiedStreamChunk]:
        """Parse an OpenAI SSE line into a unified chunk.

        OpenAI chunks already share our shape, so this is mostly a re-validation
        pass. `[DONE]` and non-data lines yield None.
        """
        payload = _extract_data_payload(raw_line)
        if payload is None or payload == "[DONE]":
            return None

        data = _safe_json(payload, self.name)
        if data is None:
            return None

        choices = [
            DeltaChoice(
                index=choice.get("index", 0),
                delta=Delta(**(choice.get("delta") or {})),
                finish_reason=choice.get("finish_reason"),
            )
            for choice in data.get("choices", [])
        ]
        # Only override the model defaults (id/created) when the upstream
        # actually provided them; otherwise fall back to generated values.
        fields: dict[str, Any] = {"model": data.get("model", ""), "choices": choices}
        if data.get("id"):
            fields["id"] = data["id"]
        if data.get("created"):
            fields["created"] = data["created"]
        return UnifiedStreamChunk(**fields)


class AnthropicAdapter:
    """Adapter for Anthropic `/v1/messages`."""

    name = "anthropic"

    def build_request(
        self, config: ProviderConfig, request: UnifiedChatRequest
    ) -> httpx.Request:
        """Build the Anthropic request.

        Lifts `system` messages into the top-level `system` field, maps the
        remaining conversation turns, and sets streaming + required max_tokens.
        """
        system_parts = [
            m.content
            for m in request.messages
            if m.role == "system" and m.content
        ]
        turns = [
            {"role": m.role, "content": m.content or ""}
            for m in request.messages
            if m.role in ("user", "assistant")
        ]

        body: dict[str, Any] = {
            "model": _upstream_model(config, request),
            "messages": turns,
            "stream": True,
            "max_tokens": request.max_tokens or DEFAULT_MAX_TOKENS,
        }
        if system_parts:
            body["system"] = "\n\n".join(system_parts)
        if request.temperature is not None:
            body["temperature"] = request.temperature
        if request.top_p is not None:
            body["top_p"] = request.top_p
        if request.stop:
            body["stop_sequences"] = request.stop

        url = f"{config.base_url.rstrip('/')}/v1/messages"
        headers = {
            "x-api-key": config.api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        return httpx.Request("POST", url, headers=headers, json=body)

    def parse_chunk(self, raw_line: str) -> Optional[UnifiedStreamChunk]:
        """Parse an Anthropic typed SSE event into a unified chunk.

        Handles `message_start` (role), `content_block_delta` (text), and
        `message_delta`/`message_stop` (finish_reason). All other events
        (ping, content_block_start/stop, index bookkeeping) yield None.
        """
        payload = _extract_data_payload(raw_line)
        if payload is None:
            return None

        data = _safe_json(payload, self.name)
        if data is None:
            return None

        event_type = data.get("type")

        if event_type == "message_start":
            return self._chunk(Delta(role="assistant"))

        if event_type == "content_block_delta":
            delta = data.get("delta") or {}
            text = delta.get("text")
            if not text:
                return None
            return self._chunk(Delta(content=text))

        if event_type == "message_delta":
            stop_reason = (data.get("delta") or {}).get("stop_reason")
            if stop_reason:
                return self._chunk(Delta(), finish_reason=self._finish(stop_reason))
            return None

        if event_type == "message_stop":
            return self._chunk(Delta(), finish_reason="stop")

        return None

    @staticmethod
    def _finish(stop_reason: str) -> str:
        return _ANTHROPIC_STOP_REASONS.get(stop_reason, "stop")

    @staticmethod
    def _chunk(delta: Delta, finish_reason: Optional[str] = None) -> UnifiedStreamChunk:
        return UnifiedStreamChunk(
            choices=[DeltaChoice(index=0, delta=delta, finish_reason=finish_reason)]
        )


_ADAPTERS: dict[str, ProviderAdapter] = {
    "openai": OpenAIAdapter(),
    "anthropic": AnthropicAdapter(),
}


def get_adapter(provider_name: str) -> "ProviderAdapter":
    """Return the adapter instance for a provider name."""
    try:
        return _ADAPTERS[provider_name]
    except KeyError:
        raise ValueError(f"Unknown provider: {provider_name!r}") from None
