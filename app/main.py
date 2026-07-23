"""FastAPI application host and the unified chat-completions endpoint.

Creates the FastAPI app, manages a shared pooled httpx.AsyncClient across the
app lifespan, exposes POST /v1/chat/completions, and returns a StreamingResponse
that pipes normalized SSE chunks to the client.
"""

from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from .config import get_settings
from .logging_config import configure_logging
from .router import NoProviderAvailableError, UpstreamStatusError, stream_completion
from .schema import UnifiedChatRequest

configure_logging()
logger = logging.getLogger("model_router.api")


def _error_body(message: str, error_type: str) -> dict:
    """OpenAI-style error envelope."""
    return {"error": {"message": message, "type": error_type}}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Create and dispose a shared, pooled httpx client for all requests."""
    limits = httpx.Limits(max_connections=100, max_keepalive_connections=20)
    async with httpx.AsyncClient(
        limits=limits,
        timeout=httpx.Timeout(60.0, connect=10.0),
        http2=False,
    ) as client:
        app.state.http_client = client
        logger.info("HTTP client initialized")
        try:
            yield
        finally:
            logger.info("HTTP client closing")


app = FastAPI(title="Model Router", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def request_context(request: Request, call_next):
    """Attach a request id for log correlation and echo it in the response."""
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    request.state.request_id = request_id
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("[%s] unhandled error in request pipeline", request_id)
        return JSONResponse(
            status_code=500,
            content=_error_body("Internal server error.", "internal_error"),
            headers={"x-request-id": request_id},
        )
    response.headers["x-request-id"] = request_id
    return response


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Return validation failures as an OpenAI-style 422 error."""
    request_id = getattr(request.state, "request_id", "-")
    logger.info("[%s] request validation failed: %s", request_id, exc.errors())
    return JSONResponse(
        status_code=422,
        content=_error_body("Invalid request payload.", "invalid_request_error"),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """Catch-all so unexpected errors never leak a stack trace to clients."""
    request_id = getattr(request.state, "request_id", "-")
    logger.exception("[%s] unhandled exception: %s", request_id, exc)
    return JSONResponse(
        status_code=500,
        content=_error_body("Internal server error.", "internal_error"),
    )


@app.post("/v1/chat/completions")
async def chat_completions(request: UnifiedChatRequest, http_request: Request):
    """Unified streaming chat-completions endpoint."""
    request_id = getattr(http_request.state, "request_id", "-")

    if not request.stream:
        return JSONResponse(
            status_code=400,
            content=_error_body(
                'This MVP gateway supports streaming only; set "stream": true.',
                "invalid_request_error",
            ),
        )

    settings = get_settings()
    client: httpx.AsyncClient = http_request.app.state.http_client

    source = stream_completion(settings, client, request, request_id=request_id)

    # Prime the first frame *before* opening the SSE response. This is the
    # pre-first-token window: if the whole chain fails here we can still return
    # a real 502 instead of a 200 stream that only contains an error event.
    try:
        first_frame = await source.__anext__()
    except StopAsyncIteration:
        first_frame = None
    except NoProviderAvailableError as exc:
        logger.warning("[%s] all providers failed before first token: %s", request_id, exc)
        return JSONResponse(
            status_code=502,
            content=_error_body("All upstream providers failed.", "upstream_unavailable"),
        )
    except UpstreamStatusError as exc:
        logger.warning(
            "[%s] non-transient upstream error %s from %s",
            request_id,
            exc.status_code,
            exc.provider,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_body(
                f"Upstream provider returned status {exc.status_code}.",
                "upstream_error",
            ),
        )
    except Exception:
        logger.exception("[%s] unexpected error before first token", request_id)
        return JSONResponse(
            status_code=500,
            content=_error_body("Internal server error.", "internal_error"),
        )

    async def event_stream() -> AsyncIterator[bytes]:
        try:
            if first_frame is not None:
                yield first_frame
            # Committed to a provider; a later failure just ends the stream.
            async for frame in source:
                if await http_request.is_disconnected():
                    logger.info("[%s] client disconnected; aborting stream", request_id)
                    break
                yield frame
        except Exception:
            # We are already mid-stream (200 sent); we cannot change the status.
            # Log and surface a terminal error event rather than crashing.
            logger.exception("[%s] error while streaming committed response", request_id)
            yield (
                b'data: {"error": {"message": "Upstream stream failed", '
                b'"type": "upstream_error"}}\n\n'
            )
        finally:
            await source.aclose()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "x-request-id": request_id,
        },
    )


@app.get("/healthz")
async def healthz():
    """Liveness probe."""
    return {"status": "ok"}
