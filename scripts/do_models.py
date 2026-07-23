"""Diagnostic: list the models your DigitalOcean key can access.

GET {base}/v1/models with your model access key. Read-only. Key is not printed.
"""

from __future__ import annotations

import json
import os

import httpx
from dotenv import load_dotenv

load_dotenv()

base_url = os.getenv("OPENAI_BASE_URL", "https://inference.do-ai.run")
api_key = os.getenv("OPENAI_API_KEY", "")

url = f"{base_url.rstrip('/')}/v1/models"
print(f"GET {url}")

resp = httpx.get(url, headers={"Authorization": f"Bearer {api_key}"}, timeout=30.0)
print(f"HTTP {resp.status_code}")
try:
    data = resp.json()
except Exception:
    print(resp.text)
else:
    models = [m.get("id") for m in data.get("data", [])] if isinstance(data, dict) else data
    print(json.dumps(models, indent=2))
