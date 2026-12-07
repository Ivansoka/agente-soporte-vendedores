"""Multi-provider model factory. It's the ONLY place that knows about providers.

The graph receives a BaseChatModel and never asks "which provider are you?".
Adding a provider = one entry in PROVIDERS. If a provider had a different
capability that mattered, it would be declared here and passed explicitly.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

log = logging.getLogger(__name__)

MAX_TOKENS = 16000  # the model's internal reasoning consumes from this cap
DEFAULT_MODEL = "gemini-3.5-flash-lite"


# USD per million tokens (input, output), list prices as of 12/7/2026.
# Gemini on the free plan doesn't charge: it's what it would cost paying.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-4-hydrogen": (1.50, 7.50),
}


def cost_usd(model: str, tokens: dict) -> float | None:
    """Estimated cost of a turn; None if there's no price or no tokens."""
    price = PRICES.get(model)
    if not price or not tokens.get("total_tokens", tokens.get("input_tokens")):
        return None
    return (tokens.get("input_tokens", 0) * price[0]
            + tokens.get("output_tokens", 0) * price[1]) / 1_000_000


class ConfigError(Exception):
    """Invalid configuration: detected at startup, not on the first message."""


def _anthropic(model: str) -> BaseChatModel:
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(model=model, max_tokens=MAX_TOKENS)


def _google(model: str) -> BaseChatModel:
    from langchain_google_genai import ChatGoogleGenerativeAI

    # Few retries and a time cap: if Google is saturated, better to move
    # quickly to the fallback model than to wait minutes (it came with 6 retries).
    return ChatGoogleGenerativeAI(model=model, max_tokens=MAX_TOKENS, max_retries=2, timeout=60)


@dataclass(frozen=True)
class Provider:
    name: str
    prefix: str
    key_env_var: str
    create: Callable[[str], BaseChatModel]
    fallbacks: tuple[str, ...] = ()  # models to try, in order, if the main one fails


PROVIDERS = (
    Provider("anthropic", "claude-", "ANTHROPIC_API_KEY", _anthropic),
    # Fallback: another light model, from another generation (less saturated).
    Provider("google", "gemini-", "GOOGLE_API_KEY", _google,
             fallbacks=("gemini-3.1-flash-lite", "gemini-3.8-flash")),
)


def resolve_provider(model: str) -> Provider:
    for p in PROVIDERS:
        if model.startswith(p.prefix):
            return p
    known = ", ".join(f"{p.prefix}..." for p in PROVIDERS)
    raise ConfigError(f"MODEL='{model}' no corresponde a ningún proveedor ({known}).")


def configured_model() -> str:
    return os.getenv("MODEL", DEFAULT_MODEL)


def create_model(model: str | None = None) -> tuple[BaseChatModel, Provider]:
    """Reads MODEL from the environment, checks the provider's key and creates the model."""
    model = model or configured_model()
    provider = resolve_provider(model)
    if not os.getenv(provider.key_env_var):
        raise ConfigError(
            f"MODEL='{model}' usa {provider.name}, pero falta {provider.key_env_var} en el .env."
        )
    return provider.create(model), provider


DEFAULT_EMBEDDINGS = "gemini-embedding-2"


def create_embeddings() -> Embeddings | None:
    """Embeddings for policy search. Uses Gemini even if the chat is Claude
    (Anthropic doesn't offer embeddings). Without GOOGLE_API_KEY it returns None
    and the agent works without buscar_politica."""
    if not os.getenv("GOOGLE_API_KEY"):
        return None
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(
        model=os.getenv("EMBEDDINGS_MODEL", DEFAULT_EMBEDDINGS)
    )


def create_fallbacks(main: str | None = None) -> list[BaseChatModel]:
    """Fallback models, in order, if the main one fails (down, saturated,
    timeout). MODEL_FALLBACKS="a,b" picks them; "none" disables them; otherwise,
    the provider's. A fallback without a key is skipped: it's not critical."""
    main = main or configured_model()
    env = os.getenv("MODEL_FALLBACKS")
    if env is not None and env.strip().lower() == "none":
        return []
    names = [n.strip() for n in env.split(",")] if env else list(resolve_provider(main).fallbacks)
    models = []
    for name in names:
        if not name or name == main:
            continue
        try:
            models.append(create_model(name)[0])
        except ConfigError as e:
            log.warning("Respaldo %s salteado: %s", name, e)
    return models
