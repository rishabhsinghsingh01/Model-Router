"""Unit tests for configuration loading and route resolution."""

from __future__ import annotations

import pytest

from app.config import (
    DEFAULT_ROUTES,
    ProviderConfig,
    get_provider_chain,
    load_settings,
)


# --- happy cases ---------------------------------------------------------


def test_load_settings_defaults():
    """Both providers load and the default route chain is present."""
    settings = load_settings()
    assert set(settings.providers) == {"openai", "anthropic"}
    assert settings.routes["router/default"] == ["openai", "anthropic"]
    assert settings.providers["openai"].is_configured  # keys set by conftest


def test_get_provider_chain_known_route():
    settings = load_settings()
    assert get_provider_chain(settings, "router/default") == ["openai", "anthropic"]


# --- edge cases ----------------------------------------------------------


def test_get_provider_chain_unknown_model_falls_back_to_default():
    settings = load_settings()
    assert get_provider_chain(settings, "does-not-exist") == settings.default_chain


def test_routes_env_override(monkeypatch):
    """A ROUTES JSON override is parsed and used."""
    monkeypatch.setenv("ROUTES", '{"fast": ["anthropic"], "router/default": ["openai"]}')
    settings = load_settings()
    assert get_provider_chain(settings, "fast") == ["anthropic"]
    assert get_provider_chain(settings, "router/default") == ["openai"]


def test_provider_config_is_configured():
    assert ProviderConfig("openai", "u", "key", "m").is_configured is True
    assert ProviderConfig("openai", "u", "", "m").is_configured is False


def test_provider_adapter_defaults_and_override(monkeypatch):
    """adapter defaults per provider and can be overridden (DigitalOcean case)."""
    settings = load_settings()
    assert settings.providers["openai"].adapter == "openai"
    assert settings.providers["anthropic"].adapter == "anthropic"

    # DigitalOcean serves Claude via the OpenAI-compatible API.
    monkeypatch.setenv("ANTHROPIC_ADAPTER", "openai")
    settings = load_settings()
    assert settings.providers["anthropic"].adapter == "openai"


def test_default_routes_constant_shape():
    """Sanity: the default route map references only real providers."""
    for chain in DEFAULT_ROUTES.values():
        for name in chain:
            assert name in {"openai", "anthropic"}


# --- failure cases -------------------------------------------------------


def test_routes_invalid_json_raises(monkeypatch):
    monkeypatch.setenv("ROUTES", "{not valid json")
    with pytest.raises(ValueError):
        load_settings()


def test_routes_unknown_provider_raises(monkeypatch):
    monkeypatch.setenv("ROUTES", '{"router/default": ["openai", "ghost"]}')
    with pytest.raises(ValueError):
        load_settings()
