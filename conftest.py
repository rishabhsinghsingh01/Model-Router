"""Shared pytest fixtures.

Sets deterministic provider config via environment variables (pointing at
`*.test` hosts that respx intercepts) and clears the cached settings so each
test sees a fresh, fully-configured Settings object.
"""

from __future__ import annotations

import pytest

from app.config import get_settings

OPENAI_BASE_URL = "https://api.openai.test"
ANTHROPIC_BASE_URL = "https://api.anthropic.test"

OPENAI_STREAM_URL = f"{OPENAI_BASE_URL}/v1/chat/completions"
ANTHROPIC_STREAM_URL = f"{ANTHROPIC_BASE_URL}/v1/messages"


@pytest.fixture(autouse=True)
def configure_env(monkeypatch):
    """Provide test API keys / base URLs and reset the settings cache."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    monkeypatch.setenv("OPENAI_BASE_URL", OPENAI_BASE_URL)
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("OPENAI_ADAPTER", "openai")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-anthropic")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", ANTHROPIC_BASE_URL)
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest")
    # Tests exercise the native Anthropic adapter; pin it regardless of .env.
    monkeypatch.setenv("ANTHROPIC_ADAPTER", "anthropic")
    monkeypatch.delenv("ROUTES", raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
