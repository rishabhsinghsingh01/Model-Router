"""Provider and routing configuration.

Loads provider connection settings (base URL, auth, upstream model, timeout)
and the model -> ordered provider chain map from environment variables. A
`.env` file is loaded automatically when `python-dotenv` is installed.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from functools import lru_cache

logger = logging.getLogger("model_router.config")

try:  # optional dependency; env vars still work without it
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover - dotenv is optional
    logger.debug("python-dotenv not installed; relying on process environment")


DEFAULT_OPENAI_BASE_URL = "https://api.openai.com"
DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com"
DEFAULT_TIMEOUT_SECONDS = 60.0

# Default route map used when ROUTES is not provided via env.
DEFAULT_ROUTES: dict[str, list[str]] = {
    "router/default": ["openai", "anthropic"],
}


@dataclass(frozen=True)
class ProviderConfig:
    """Static connection config for a single upstream provider."""

    name: str
    base_url: str
    api_key: str
    model: str
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    # Wire format to speak to this upstream ("openai" | "anthropic"). DigitalOcean
    # GenAI serverless inference is OpenAI-compatible for every model it serves,
    # so a Claude model hosted there should use the "openai" adapter.
    adapter: str = "openai"

    @property
    def is_configured(self) -> bool:
        """True when the provider has an API key set."""
        return bool(self.api_key)


@dataclass(frozen=True)
class Settings:
    """Resolved application settings."""

    providers: dict[str, ProviderConfig] = field(default_factory=dict)
    routes: dict[str, list[str]] = field(default_factory=dict)
    default_chain: list[str] = field(default_factory=list)


def _load_routes() -> dict[str, list[str]]:
    """Parse the ROUTES env var (JSON) or fall back to the default map."""
    raw = os.getenv("ROUTES")
    if not raw:
        return dict(DEFAULT_ROUTES)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.error("ROUTES env var is not valid JSON: %s", exc)
        raise ValueError(f"ROUTES is not valid JSON: {exc}") from exc
    return {str(k): list(v) for k, v in parsed.items()}


def load_settings() -> "Settings":
    """Build Settings from environment variables (and optional .env)."""
    timeout = float(os.getenv("REQUEST_TIMEOUT", DEFAULT_TIMEOUT_SECONDS))

    providers = {
        "openai": ProviderConfig(
            name="openai",
            base_url=os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL),
            api_key=os.getenv("OPENAI_API_KEY", ""),
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            timeout_seconds=timeout,
            adapter=os.getenv("OPENAI_ADAPTER", "openai"),
        ),
        "anthropic": ProviderConfig(
            name="anthropic",
            base_url=os.getenv("ANTHROPIC_BASE_URL", DEFAULT_ANTHROPIC_BASE_URL),
            api_key=os.getenv("ANTHROPIC_API_KEY", ""),
            model=os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest"),
            adapter=os.getenv("ANTHROPIC_ADAPTER", "anthropic"),
            timeout_seconds=timeout,
        ),
    }

    routes = _load_routes()

    # Validate every provider referenced by a route is known.
    for route_name, chain in routes.items():
        for provider_name in chain:
            if provider_name not in providers:
                logger.error(
                    "Route %r references unknown provider %r",
                    route_name,
                    provider_name,
                )
                raise ValueError(
                    f"Route {route_name!r} references unknown provider "
                    f"{provider_name!r}"
                )

    configured = [name for name, cfg in providers.items() if cfg.is_configured]
    if not configured:
        logger.warning(
            "No provider API keys configured; all requests will fail with 502"
        )
    else:
        logger.info("Loaded providers with credentials: %s", configured)

    default_chain = routes.get("router/default") or list(providers.keys())
    return Settings(providers=providers, routes=routes, default_chain=default_chain)


def get_provider_chain(settings: "Settings", model: str) -> list[str]:
    """Resolve a request `model` (route name) to an ordered provider chain."""
    return list(settings.routes.get(model, settings.default_chain))


@lru_cache(maxsize=1)
def get_settings() -> "Settings":
    """Cached settings accessor for use as a dependency."""
    return load_settings()
