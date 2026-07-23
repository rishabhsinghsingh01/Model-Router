# Model Router

A lightweight, production-oriented **unified LLM API gateway** — an OpenRouter-style router built with **FastAPI + httpx**.

It exposes a single OpenAI-compatible endpoint, translates the request to whichever upstream provider is selected, streams the response back as Server-Sent Events (SSE), and **transparently fails over to a backup provider on transient errors — as long as no tokens have been sent to the client yet.**

---

## Features

- **Unified API & schema translation** — one OpenAI-style contract (`POST /v1/chat/completions`) in front of multiple providers (OpenAI, Anthropic). Clients write their integration once.
- **Streaming proxy** — upstream chunks are piped back to the client as `text/event-stream` (chunked transfer encoding) with per-event flushing, using precise connection-level streaming (no full-response buffering).
- **Resilient fallback routing** — on a transient upstream error (`429`, `502`, `503`) that occurs **before the first token is streamed**, the gateway silently switches to the next provider in the chain. The client sees no disruption.
- **Clean provider abstraction** — each provider is a small adapter (request translation + chunk normalization). Adding a provider is one file.

### Explicit non-goals (MVP scope)

- **No mid-stream failover.** Once the first chunk has been flushed to the client, the stream is committed to that provider; a later failure ends the stream rather than switching. Fallback is strictly a *pre-first-token* guarantee.
- No tool-call streaming normalization, no cross-provider usage aggregation, no circuit breakers (simple retry/next-provider loop only).

---

## Architecture

### Request flow

```mermaid
flowchart TB
    C[Client] -->|POST /v1/chat/completions<br/>OpenAI-style JSON| EP[FastAPI Endpoint]
    EP --> V[Validate + parse UnifiedChatRequest]
    V --> R[Router: resolve model -> ordered provider chain]
    R --> LOOP{For each provider in chain}

    LOOP -->|translate request| AD[Provider Adapter]
    AD --> HX["httpx.AsyncClient.stream()"]
    HX -->|read status + headers<br/>before first byte| GATE{Status OK?}

    GATE -->|429 / 502 / 503<br/>and nothing sent yet| LOOP
    GATE -->|2xx| COMMIT[Commit to this provider]

    COMMIT --> PUMP[Stream loop:<br/>read chunk -> normalize -> SSE -> flush]
    PUMP -->|data: {...}\n\n| C
    PUMP -->|end| DONE["data: [DONE]"]
    DONE --> C

    LOOP -.chain exhausted.-> ERR[502 error response]
    ERR --> C
```

### Fallback boundary (the key invariant)

Fallback is only possible **before the first byte is written to the client**. This is what guarantees "no client disruption during the switch."

```mermaid
flowchart LR
    subgraph SAFE[Safe to switch providers]
        A[Open upstream stream] --> B[Read status + headers]
    end
    subgraph COMMITTED[Committed - cannot switch]
        D[First chunk flushed to client] --> E[Continue streaming] --> F["[DONE]"]
    end
    B -->|2xx| D
    B -->|429/502/503| A2[Try next provider]
    A2 -.-> A
```

### Components

| Component | Responsibility |
|---|---|
| `main.py` (FastAPI app) | Hosts `POST /v1/chat/completions`, returns a `StreamingResponse`, wires client-disconnect cancellation. |
| `router.py` | Resolves the model to an ordered provider chain and runs the pre-first-token fallback loop over `httpx`. |
| `providers.py` | Per-provider adapters: `translate_request` (unified → provider wire format) and `parse_chunk` (provider SSE → unified OpenAI-style delta). |
| `schema.py` | Unified request/response models (OpenAI chat-completions shape). |
| `config.py` | Loads provider config (base URLs, auth env vars, model → chain map) from env / JSON. |

---

## API

### `POST /v1/chat/completions`

OpenAI-compatible request body:

```json
{
  "model": "router/default",
  "stream": true,
  "messages": [
    { "role": "system", "content": "You are a helpful assistant." },
    { "role": "user", "content": "Hello!" }
  ],
  "temperature": 0.7,
  "max_tokens": 512
}
```

**Streaming response** (`Content-Type: text/event-stream`), OpenAI-style regardless of which upstream served it:

```
data: {"id":"...","choices":[{"delta":{"role":"assistant"},"index":0}]}

data: {"id":"...","choices":[{"delta":{"content":"Hello"},"index":0}]}

data: {"id":"...","choices":[{"delta":{"content":"!"},"index":0,"finish_reason":"stop"}]}

data: [DONE]
```

The `model` field selects a **route** (an ordered provider chain), not a single upstream model — see configuration.

---

## Configuration

Providers and routing are configured via environment variables and a model → chain map.

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | API key for OpenAI upstream. |
| `OPENAI_BASE_URL` | Default `https://api.openai.com`. |
| `ANTHROPIC_API_KEY` | API key for Anthropic upstream. |
| `ANTHROPIC_BASE_URL` | Default `https://api.anthropic.com`. |
| `REQUEST_TIMEOUT` | Per-upstream connect/read timeout (seconds). |

**Route map** (example): `router/default` → `[openai, anthropic]`. If OpenAI returns `429/502/503` before the first token, the request transparently falls over to Anthropic.

---

## Running locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

export OPENAI_API_KEY=sk-...
export ANTHROPIC_API_KEY=sk-ant-...

uvicorn app.main:app --reload --port 8000
```

Example request:

```bash
curl -N http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"router/default","stream":true,
       "messages":[{"role":"user","content":"Say hi"}]}'
```

`-N` disables curl buffering so you can watch chunks arrive live.

---

## Testing

Deterministic tests run against a **local stub upstream** — no real API keys required.

- **Unit tests** — adapter request translation and chunk normalization (both providers), route/chain resolution.
- **Integration tests** (`httpx.ASGITransport` + a scripted stub upstream):
  - clean SSE stream → assert correct passthrough and `[DONE]`,
  - upstream returns `429` before streaming → assert transparent fallback to the backup provider,
  - client disconnect → assert the upstream connection is cancelled (no leaked sockets).

```bash
pytest -q
```

---

## CI/CD

GitHub Actions (`.github/workflows/ci.yml`) runs on every `push` and `pull_request`:

1. Checkout
2. Set up Python
3. `pip install -r requirements.txt`
4. `pytest`

No secrets required — the suite uses stub upstreams.

---

## Project layout

```
model-router/
├── app/
│   ├── main.py          # FastAPI app + endpoint + StreamingResponse
│   ├── router.py        # provider chain + pre-first-token fallback loop
│   ├── providers.py     # OpenAI + Anthropic adapters
│   ├── schema.py        # unified OpenAI-style request/response models
│   └── config.py        # provider + route configuration
├── tests/
│   ├── test_providers.py
│   └── test_gateway.py
├── .github/workflows/ci.yml
├── requirements.txt
└── README.md
```

> Note: only this README exists so far. The `app/`, `tests/`, and CI files are the planned layout for the implementation step.
