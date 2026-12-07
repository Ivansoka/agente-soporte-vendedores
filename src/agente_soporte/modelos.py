"""Fábrica de modelos multi-proveedor. Es el ÚNICO lugar que conoce proveedores.

El grafo recibe un BaseChatModel y nunca pregunta "¿qué proveedor sos?".
Agregar un proveedor = una entrada en PROVEEDORES. Si un proveedor tuviera
una capacidad distinta que importe, se declara acá y se pasa explícita.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

MAX_TOKENS = 16000  # el razonamiento interno del modelo consume de este tope
MODELO_POR_DEFECTO = "claude-haiku-5-5"


# USD por millón de tokens (entrada, salida), precios de lista al 7/12/2026.
# Gemini en el plan gratis no cobra: es el costo que tendría pagando.
PRECIOS = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-4-hydrogen": (1.50, 7.50),
}


def costo_usd(modelo: str, tokens: dict) -> float | None:
    """Costo estimado de un turno; None si no hay precio o no hay tokens."""
    precio = PRECIOS.get(modelo)
    if not precio or not tokens.get("total_tokens", tokens.get("input_tokens")):
        return None
    return (tokens.get("input_tokens", 0) * precio[0]
            + tokens.get("output_tokens", 0) * precio[1]) / 1_000_000


class ErrorConfiguracion(Exception):
    """Configuración inválida: se detecta al arrancar, no en el primer mensaje."""


def _anthropic(modelo: str) -> BaseChatModel:
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(model=modelo, max_tokens=MAX_TOKENS)


def _google(modelo: str) -> BaseChatModel:
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(model=modelo, max_tokens=MAX_TOKENS)


@dataclass(frozen=True)
class Proveedor:
    nombre: str
    prefijo: str
    variable_clave: str
    crear: Callable[[str], BaseChatModel]


PROVEEDORES = (
    Proveedor("anthropic", "claude-", "ANTHROPIC_API_KEY", _anthropic),
    Proveedor("google", "gemini-", "GOOGLE_API_KEY", _google),
)


def resolver_proveedor(modelo: str) -> Proveedor:
    for p in PROVEEDORES:
        if modelo.startswith(p.prefijo):
            return p
    conocidos = ", ".join(f"{p.prefijo}..." for p in PROVEEDORES)
    raise ErrorConfiguracion(f"MODEL='{modelo}' no corresponde a ningún proveedor ({conocidos}).")


def crear_modelo(modelo: str | None = None) -> tuple[BaseChatModel, Proveedor]:
    """Lee MODEL del entorno, valida que esté la clave del proveedor y crea el modelo."""
    modelo = modelo or os.getenv("MODEL", MODELO_POR_DEFECTO)
    proveedor = resolver_proveedor(modelo)
    if not os.getenv(proveedor.variable_clave):
        raise ErrorConfiguracion(
            f"MODEL='{modelo}' usa {proveedor.nombre}, pero falta {proveedor.variable_clave} en el .env."
        )
    return proveedor.crear(modelo), proveedor


EMBEDDINGS_POR_DEFECTO = "gemini-embedding-2"


def crear_embeddings() -> Embeddings | None:
    """Embeddings para buscar políticas. Usa Gemini aunque el chat sea Claude
    (Anthropic no ofrece embeddings). Sin GOOGLE_API_KEY devuelve None y el
    agente funciona sin buscar_politica."""
    if not os.getenv("GOOGLE_API_KEY"):
        return None
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(
        model=os.getenv("EMBEDDINGS_MODEL", EMBEDDINGS_POR_DEFECTO)
    )
