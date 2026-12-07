"""Adaptador simulado del puerto MarketplaceClient (JSON en memoria, con fallas).

El contrato está en puertos.py. Este adaptador es la
"API del marketplace" de la demo: lee el JSON, puede fallar a propósito
(timeout, 500) y reintenta con backoff. Mañana, un adaptador HTTP o Postgres
cumple el mismo contrato sin tocar dominio, tools ni grafo.
"""

from __future__ import annotations

import json
import logging
import os
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import TypeVar

from agente_soporte.dominio import (
    EstadoOrden,
    MarketplaceNoDisponible,
    Orden,
    OrdenNoEncontrada,
    Pregunta,
    priorizar_preguntas,
    validar_cancelacion,
)

log = logging.getLogger(__name__)

RUTA_DATOS = Path(__file__).resolve().parents[2] / "data" / "marketplace.json"

T = TypeVar("T")


# ---------- Errores transitorios (internos del adaptador) ----------

class ErrorTransitorio(Exception):
    """Falla de red/servidor que vale la pena reintentar. No sale del adaptador:
    después de los reintentos se convierte en MarketplaceNoDisponible."""


class TimeoutMarketplace(ErrorTransitorio):
    pass


class ErrorServidor(ErrorTransitorio):
    pass


# ---------- Reintentos con backoff ----------

@dataclass(frozen=True)
class PoliticaReintentos:
    intentos: int = 3
    espera_base_s: float = 0.2
    factor: float = 2.0

    def espera(self, intento: int, rng: random.Random) -> float:
        # Backoff exponencial con jitter: 0.2s, 0.4s, 0.8s... ± aleatorio,
        # para que muchos clientes no reintenten todos al mismo tiempo.
        base = self.espera_base_s * self.factor ** (intento - 1)
        return base * rng.uniform(0.5, 1.5)


def con_reintentos(
    operacion: str,
    fn: Callable[[], T],
    politica: PoliticaReintentos,
    dormir: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
) -> T:
    """Reintenta SOLO errores transitorios. Un error de dominio (orden no
    encontrada, transición inválida) no se reintenta: va a fallar igual."""
    rng = rng or random.Random()
    for intento in range(1, politica.intentos + 1):
        try:
            return fn()
        except ErrorTransitorio as e:
            if intento == politica.intentos:
                log.warning("%s: agotados %d intentos (%s)", operacion, intento, e)
                raise MarketplaceNoDisponible(operacion) from e
            espera = politica.espera(intento, rng)
            log.warning("%s: intento %d falló (%s), reintento en %.2fs",
                        operacion, intento, type(e).__name__, espera)
            dormir(espera)
    raise AssertionError("inalcanzable")


# ---------- Inyección de fallas ----------

@dataclass
class Fallas:
    """Fallas simuladas de la 'API'. `programadas` se consumen primero, en
    orden (para tests deterministas): "ok", "timeout", "500" o
    "timeout_despues" (la escritura se aplica pero la respuesta se pierde)."""

    prob_timeout: float = 0.0
    prob_error_500: float = 0.0
    latencia_s: float = 0.0
    programadas: list[str] = field(default_factory=list)
    seed: int | None = None

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    @classmethod
    def desde_env(cls) -> Fallas:
        """Para la demo: activar fallas sin tocar código."""
        return cls(
            prob_timeout=float(os.getenv("MARKETPLACE_PROB_TIMEOUT", "0")),
            prob_error_500=float(os.getenv("MARKETPLACE_PROB_500", "0")),
            latencia_s=float(os.getenv("MARKETPLACE_LATENCIA_S", "0")),
        )

    def siguiente(self) -> str:
        if self.programadas:
            return self.programadas.pop(0)
        r = self._rng.random()
        if r < self.prob_timeout:
            return "timeout"
        if r < self.prob_timeout + self.prob_error_500:
            return "500"
        return "ok"


def red_simulada(fallas: Fallas, dormir: Callable[[float], None]) -> str:
    """Simula la ida al servidor: latencia y fallas. Devuelve la falla si es
    para después ("timeout_despues"). La usan los dos adaptadores."""
    if fallas.latencia_s:
        dormir(fallas.latencia_s)
    falla = fallas.siguiente()
    if falla == "timeout":
        raise TimeoutMarketplace("timeout")
    if falla == "500":
        raise ErrorServidor("HTTP 500")
    return falla


# ---------- Adaptador simulado ----------

class MarketplaceSimulado:
    """Cumple MarketplaceClient con datos en memoria cargados del JSON.
    Las escrituras no tocan el archivo: cada ejecución arranca limpia."""

    def __init__(
        self,
        ruta: Path = RUTA_DATOS,
        fallas: Fallas | None = None,
        reintentos: PoliticaReintentos = PoliticaReintentos(),
        dormir: Callable[[float], None] = time.sleep,
        ahora: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ):
        ordenes, self._preguntas = cargar_datos(ruta)
        self._ordenes = {o.id: o for o in ordenes}
        self._fallas = fallas or Fallas()
        self._reintentos = reintentos
        self._dormir = dormir
        self._ahora = ahora
        # (seller_id, idempotency_key) -> orden resultante
        self._cancelaciones: dict[tuple[str, str], Orden] = {}

    # --- API pública (contrato) ---

    def obtener_orden(self, seller_id: str, order_id: str) -> Orden:
        return self._llamar("obtener_orden", lambda: self._obtener(seller_id, order_id))

    def cancelar_orden(
        self, seller_id: str, order_id: str, motivo: str, idempotency_key: str
    ) -> Orden:
        return self._llamar(
            "cancelar_orden",
            lambda: self._cancelar(seller_id, order_id, motivo, idempotency_key),
        )

    def preguntas_pendientes(self, seller_id: str, limit: int = 5) -> list[Pregunta]:
        def op() -> list[Pregunta]:
            self._red_antes()
            propias = [p for p in self._preguntas if p.seller_id == seller_id]
            return priorizar_preguntas(propias)[:limit]

        return self._llamar("preguntas_pendientes", op)

    def ordenes_del_periodo(self, seller_id: str, desde: datetime, hasta: datetime) -> list[Orden]:
        def op() -> list[Orden]:
            self._red_antes()
            return [o for o in self._ordenes.values()
                    if o.seller_id == seller_id and desde <= o.creada < hasta]

        return self._llamar("ordenes_del_periodo", op)

    # --- internos ---

    def _llamar(self, operacion: str, fn: Callable[[], T]) -> T:
        return con_reintentos(operacion, fn, self._reintentos, self._dormir)

    def _red_antes(self) -> str:
        return red_simulada(self._fallas, self._dormir)

    def _obtener(self, seller_id: str, order_id: str) -> Orden:
        self._red_antes()
        return self._propia(seller_id, order_id)

    def _propia(self, seller_id: str, order_id: str) -> Orden:
        orden = self._ordenes.get(order_id)
        if orden is None or orden.seller_id != seller_id:
            raise OrdenNoEncontrada(order_id)
        return orden

    def _cancelar(
        self, seller_id: str, order_id: str, motivo: str, idempotency_key: str
    ) -> Orden:
        falla = self._red_antes()
        # Idempotencia: si un reintento repite una cancelación que ya se
        # aplicó (timeout con la respuesta perdida), devuelve el mismo
        # resultado en vez de fallar con "ya está cancelada".
        previa = self._cancelaciones.get((seller_id, idempotency_key))
        if previa is not None:
            return previa
        orden = self._propia(seller_id, order_id)
        validar_cancelacion(orden)  # la regla también vale del lado del "servidor"
        cancelada = replace(orden, estado=EstadoOrden.CANCELLED, actualizada=self._ahora())
        self._ordenes[order_id] = cancelada
        self._cancelaciones[(seller_id, idempotency_key)] = cancelada
        log.info("orden %s cancelada (vendedor %s): %s", order_id, seller_id, motivo)
        if falla == "timeout_despues":
            raise TimeoutMarketplace("timeout después de escribir")
        return cancelada


def cargar_datos(ruta: Path = RUTA_DATOS) -> tuple[list[Orden], list[Pregunta]]:
    """Datos de ejemplo: los usan el simulado y el seed de Postgres."""
    # parse_float=Decimal: los montos no pasan nunca por float.
    datos = json.loads(Path(ruta).read_text(encoding="utf-8"), parse_float=Decimal)
    return ([_orden_desde_json(o) for o in datos["ordenes"]],
            [_pregunta_desde_json(p) for p in datos["preguntas"]])


def _orden_desde_json(o: dict) -> Orden:
    return Orden(
        id=o["id"], seller_id=o["seller_id"], estado=EstadoOrden(o["estado"]),
        producto=o["producto"], cantidad=o["cantidad"], total=o["total"],
        moneda=o["moneda"], creada=datetime.fromisoformat(o["creada"]),
        actualizada=datetime.fromisoformat(o["actualizada"]),
    )


def _pregunta_desde_json(p: dict) -> Pregunta:
    return Pregunta(
        id=p["id"], seller_id=p["seller_id"], producto=p["producto"],
        texto=p["texto"], creada=datetime.fromisoformat(p["creada"]),
        respondida=p["respondida"],
    )
