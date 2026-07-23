"""Routing + pre-first-token fallback loop.

Given a UnifiedChatRequest, resolve its provider chain and try each provider in
order. Fallback is allowed ONLY before the first byte is flushed to the client.
Once the first chunk is yielded, the stream is committed to that provider and a
later failure ends the stream (no mid-stream switching).
"""

from __future__ import annotations

import logging
from typing import AsyncIterator

import httpx

from .config import Settings, get_provider_chain
from .providers import get_adapter
from .schema import UnifiedChatRequest

logger = logging.getLogger("model_router.router")

# Upstream status codes we treat as transient (retry on the next provider).
TRANSIENT_STATUS_CODES = {429, 502, 503}

# SSE terminator emitted to the client once the committed stream completes.
_DONE_FRAME = b"data: [DONE]\n\n"


class NoProviderAvailableError(RuntimeError):
    """Raised when every provider in the chain failed before committing."""


class UpstreamStatusError(RuntimeError):
    """A non-transient upstream error status that should surface to the client.

    Unlike transient statuses (429/502/503) we do NOT fall back on these, since
    retrying a different provider is unlikely to help (e.g. a malformed request
    or an auth problem) and would only mask the real cause.
    """

    def __init__(self, status_code: int, provider: str):
        self.status_code = status_code
        self.provider = provider
        super().__init__(f"{provider} returned non-transient status {status_code}")


def _is_fallback_eligible(status_code: int, bytes_sent: int) -> bool:
    """We may still fall over only for a transient status before any output."""
    return status_code in TRANSIENT_STATUS_CODES and bytes_sent == 0


async def stream_completion(
    settings: "Settings",
    client: httpx.AsyncClient,
    request: UnifiedChatRequest,
    request_id: str = "-",
) -> AsyncIterator[bytes]:
    """Yield SSE bytes for the response, applying pre-first-token fallback.

    `request_id` is used purely for log correlation.
    """
    chain = get_provider_chain(settings, request.model)
    if not chain:
        raise NoProviderAvailableError(
            f"No provider chain configured for model {request.model!r}"
        )

    logger.info(
        "[%s] routing model=%r via chain=%s", request_id, request.model, chain
    )
    last_error: Exception | None = None

    for provider_name in chain:
        provider = settings.providers.get(provider_name)
        if provider is None or not provider.is_configured:
            logger.warning(
                "[%s] skipping unconfigured provider %r", request_id, provider_name
            )
            continue

        # Building the upstream request can fail (unknown provider, bad input).
        # That is never client-fatal while we still have providers to try.
        try:
            adapter = get_adapter(provider.adapter)
            upstream_request = adapter.build_request(provider, request)
        except Exception as exc:  # noqa: BLE001 - deliberately broad; then fall back
            last_error = exc
            logger.exception(
                "[%s] failed to build request for %r, falling back",
                request_id,
                provider_name,
            )
            continue

        bytes_sent = 0
        logger.debug("[%s] attempting provider %r", request_id, provider_name)

        try:
            async with client.stream(
                upstream_request.method,
                upstream_request.url,
                headers=upstream_request.headers,
                content=upstream_request.content,
                timeout=provider.timeout_seconds,
            ) as response:
                # Header phase: this is the ONLY window where fallback is safe.
                if response.status_code >= 400:
                    await response.aread()
                    if _is_fallback_eligible(response.status_code, bytes_sent):
                        last_error = httpx.HTTPStatusError(
                            f"{provider_name} returned {response.status_code}",
                            request=upstream_request,
                            response=response,
                        )
                        logger.warning(
                            "[%s] transient %s from %r, falling back",
                            request_id,
                            response.status_code,
                            provider_name,
                        )
                        continue
                    # Non-transient: surface to the client instead of falling back.
                    logger.error(
                        "[%s] non-transient %s from %r; surfacing to client",
                        request_id,
                        response.status_code,
                        provider_name,
                    )
                    raise UpstreamStatusError(response.status_code, provider_name)

                # Committed: stream and normalize chunks to the client.
                logger.info("[%s] committed to provider %r", request_id, provider_name)
                async for line in response.aiter_lines():
                    chunk = adapter.parse_chunk(line)
                    if chunk is None:
                        continue
                    frame = chunk.to_sse().encode("utf-8")
                    bytes_sent += len(frame)
                    yield frame

                yield _DONE_FRAME
                logger.info(
                    "[%s] provider %r completed (%d bytes)",
                    request_id,
                    provider_name,
                    bytes_sent,
                )
                return

        except UpstreamStatusError:
            # Non-transient upstream error: propagate, do not fall back.
            raise
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            if bytes_sent == 0:
                # Failure before committing => transparently try the next provider.
                last_error = exc
                logger.warning(
                    "[%s] %s from %r before first token, falling back: %s",
                    request_id,
                    type(exc).__name__,
                    provider_name,
                    exc,
                )
                continue
            # Already committed: cannot switch. End the stream (no disruption).
            logger.error(
                "[%s] upstream %r failed mid-stream after commit: %s",
                request_id,
                provider_name,
                exc,
            )
            return
        except Exception as exc:  # noqa: BLE001 - guard against unexpected errors
            if bytes_sent == 0:
                last_error = exc
                logger.exception(
                    "[%s] unexpected error from %r before first token, falling back",
                    request_id,
                    provider_name,
                )
                continue
            logger.exception(
                "[%s] unexpected error from %r after commit; ending stream",
                request_id,
                provider_name,
            )
            return

    logger.error(
        "[%s] all providers in chain %s failed for model %r",
        request_id,
        chain,
        request.model,
    )
    raise NoProviderAvailableError(
        f"All providers in chain {chain} failed for model {request.model!r}"
    ) from last_error
