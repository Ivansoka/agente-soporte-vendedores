"""Puertos: los contratos que define el núcleo y que cumplen los adaptadores.

Viven del lado de adentro: dependen solo del dominio, nunca de una tecnología.
Las tools y el grafo conocen estos contratos; qué adaptador hay del otro lado
(JSON simulado, API HTTP, Postgres, un fake de tests) se decide al armar la app.
"""

from __future__ import annotations

from typing import Protocol

from agente_soporte.dominio import Orden, Pregunta


class MarketplaceClient(Protocol):
    """Contrato con el marketplace. `seller_id` va en TODAS las llamadas:
    el aislamiento entre vendedores no depende del LLM.

    Errores que puede lanzar (todos del dominio): OrdenNoEncontrada,
    TransicionInvalida, MarketplaceNoDisponible."""

    def obtener_orden(self, seller_id: str, order_id: str) -> Orden: ...

    def cancelar_orden(
        self, seller_id: str, order_id: str, motivo: str, idempotency_key: str
    ) -> Orden:
        """`idempotency_key`: la misma clave repetida devuelve el mismo
        resultado sin volver a cancelar (reintentos tras un timeout)."""
        ...

    def preguntas_pendientes(self, seller_id: str, limit: int = 5) -> list[Pregunta]: ...
