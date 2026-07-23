"""Quick manual smoke test: POST a streaming chat request to the gateway.

Usage (from the project root, with the venv):
    .\\.venv\\Scripts\\python.exe scripts\\smoke_test.py
    .\\.venv\\Scripts\\python.exe scripts\\smoke_test.py "Write a haiku about the sea"

Env overrides:
    GATEWAY_URL   default http://localhost:8000
    MODEL         default router/default
"""

from __future__ import annotations

import json
import os
import sys

import httpx

GATEWAY_URL = os.getenv("GATEWAY_URL", "http://localhost:8000")
MODEL = os.getenv("MODEL", "router/default")


def main() -> int:
    prompt = " ".join(sys.argv[1:]) or "Say hello in one short sentence."
    payload = {
        "model": MODEL,
        "stream": True,
        "messages": [{"role": "user", "content": prompt}],
    }

    url = f"{GATEWAY_URL}/v1/chat/completions"
    print(f"POST {url}\nprompt: {prompt!r}\n--- response ---")

    try:
        with httpx.Client(timeout=120.0) as client:
            with client.stream("POST", url, json=payload) as resp:
                if resp.status_code != 200:
                    resp.read()
                    print(f"[HTTP {resp.status_code}] {resp.text}")
                    return 1

                request_id = resp.headers.get("x-request-id", "-")
                for line in resp.iter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[len("data:"):].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    for choice in chunk.get("choices", []):
                        token = (choice.get("delta") or {}).get("content")
                        if token:
                            print(token, end="", flush=True)
                print(f"\n--- done (x-request-id: {request_id}) ---")
    except httpx.ConnectError:
        print(f"Could not connect to {GATEWAY_URL}. Is the server running?")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
