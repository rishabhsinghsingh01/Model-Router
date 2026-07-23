"""Diagnostic: call DigitalOcean inference DIRECTLY (bypassing the gateway).

Reads OPENAI_* values from .env and posts to {base}/v1/chat/completions exactly
like DigitalOcean's example client. Prints the constructed URL, status code, and
response body so we can tell a URL problem (404) from an auth/model problem (403).

The API key is read from the environment and is never hardcoded or printed.
"""

from __future__ import annotations

import os
import sys

import requests
from dotenv import load_dotenv

load_dotenv()

base_url = os.getenv("OPENAI_BASE_URL", "https://inference.do-ai.run")
api_key = os.getenv("OPENAI_API_KEY", "")
# Allow overriding the model on the command line to probe tier access, e.g.:
#   python scripts/do_direct.py openai-gpt-5-mini
model = sys.argv[1] if len(sys.argv) > 1 else os.getenv("OPENAI_MODEL", "openai-gpt-4o")

url = f"{base_url.rstrip('/')}/v1/chat/completions"
print(f"URL:   {url}")
print(f"model: {model}")
print(f"key:   {'set (' + str(len(api_key)) + ' chars)' if api_key else 'MISSING'}")
print("--- direct DigitalOcean response ---")

headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {api_key}",
}
data = {
    "model": model,
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "max_tokens": 100,
}

response = requests.post(url, headers=headers, json=data, timeout=60)
print(f"HTTP {response.status_code}")
print(response.text)
