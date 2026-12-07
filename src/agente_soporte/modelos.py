"""Fábrica de modelos multi-proveedor. Es el ÚNICO lugar que conoce proveedores.

Cada proveedor declara sus capacidades; el grafo recibe un BaseChatModel y
parámetros explícitos, nunca pregunta "¿qué proveedor sos?". Agregar un
proveedor = una entrada en PROVEEDORES.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel

MAX_TOKENS = 16000  # el razonamiento interno del modelo consume de este tope
MODELO_POR_DEFECTO = "claude-haiku-5-5"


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
    # ¿Se puede forzar una tool por respuesta? Anthropic sí; Gemini no.
    tools_de_a_una: bool
    crear: Callable[[str], BaseChatModel]


PROVEEDORES = (
    Proveedor("anthropic", "claude-", "ANTHROPIC_API_KEY", True, _anthropic),
    Proveedor("google", "gemini-", "GOOGLE_API_KEY", False, _google),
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
