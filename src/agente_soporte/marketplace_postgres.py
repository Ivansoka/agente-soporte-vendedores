"""Adaptador del puerto MarketplaceClient sobre Postgres.

Mismo contrato que MarketplaceSimulado (puertos.py): dominio, tools y grafo
no cambian. Lo que cambia es dónde viven los datos:

- Las órdenes sobreviven reinicios. Los datos iniciales los carga el seed
  (`python -m agente_soporte.seed`) o `preparar()` si las tablas están vacías.
- Cancelación en UNA transacción: idempotencia → SELECT ... FOR UPDATE →
  regla del dominio → UPDATE → registro de la clave. Dos cancelaciones a la
  vez sobre la misma orden no se pisan: la segunda espera y ve "cancelled".
- La clave de idempotencia vive en una tabla (antes, en un dict en memoria).
- Errores de conexión = transitorios → mismos reintentos con backoff que el
  simulado. Las fallas simuladas (MARKETPLACE_PROB_*) también aplican.
- La prioridad de preguntas la decide el dominio (priorizar_preguntas), no
  el SQL. Con muchos datos se empujaría el orden y el límite a la consulta.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import TypeVar

import psycopg
from psycopg_pool import ConnectionPool, PoolTimeout

from agente_soporte.dominio import (
    EstadoOrden,
    Orden,
    OrdenNoEncontrada,
    Pregunta,
    priorizar_preguntas,
    validar_cancelacion,
)
from agente_soporte.marketplace import (
    RUTA_DATOS,
    ErrorServidor,
    Fallas,
    PoliticaReintentos,
    TimeoutMarketplace,
    cargar_datos,
    con_reintentos,
    red_simulada,
)

log = logging.getLogger(__name__)
T = TypeVar("T")

ESQUEMA_SQL = """
CREATE SCHEMA IF NOT EXISTS {e};
CREATE TABLE IF NOT EXISTS {e}.ordenes (
    id          text PRIMARY KEY,
    seller_id   text NOT NULL,
    estado      text NOT NULL,
    producto    text NOT NULL,
    cantidad    integer NOT NULL,
    total       numeric(14, 2) NOT NULL,
    moneda      text NOT NULL,
    creada      timestamptz NOT NULL,
    actualizada timestamptz NOT NULL
);
CREATE INDEX IF NOT EXISTS ordenes_seller_creada_idx ON {e}.ordenes (seller_id, creada);
CREATE TABLE IF NOT EXISTS {e}.preguntas (
    id         text PRIMARY KEY,
    seller_id  text NOT NULL,
    producto   text NOT NULL,
    texto      text NOT NULL,
    creada     timestamptz NOT NULL,
    respondida boolean NOT NULL
);
CREATE INDEX IF NOT EXISTS preguntas_pendientes_idx
    ON {e}.preguntas (seller_id, creada) WHERE NOT respondida;
CREATE TABLE IF NOT EXISTS {e}.cancelaciones (
    seller_id       text NOT NULL,
    idempotency_key text NOT NULL,
    order_id        text NOT NULL REFERENCES {e}.ordenes (id),
    motivo          text NOT NULL,
    creada          timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (seller_id, idempotency_key)
);
"""


class MarketplacePostgres:
    def __init__(
        self,
        pool: ConnectionPool,
        esquema: str = "marketplace",
        fallas: Fallas | None = None,
        reintentos: PoliticaReintentos = PoliticaReintentos(),
        dormir: Callable[[float], None] = time.sleep,
        ahora: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ):
        # El esquema va interpolado en el SQL: solo minúsculas y guiones bajos.
        if not re.fullmatch(r"[a-z_]+", esquema):
            raise ValueError(f"esquema inválido: {esquema!r}")
        self._pool = pool
        self._e = esquema
        self._fallas = fallas or Fallas()
        self._reintentos = reintentos
        self._dormir = dormir
        self._ahora = ahora

    # --- preparación y seed ---

    def crear_tablas(self) -> None:
        # psycopg ejecuta una sentencia por llamada: se separan por ";".
        sentencias = [x for x in ESQUEMA_SQL.format(e=self._e).split(";") if x.strip()]
        with self._pool.connection() as conn, conn.transaction():
            for sentencia in sentencias:
                conn.execute(sentencia)

    def sembrar(self, ruta: Path = RUTA_DATOS) -> tuple[int, int]:
        """Borra todo y carga los datos de ejemplo. Una transacción: o queda
        el seed completo o queda lo que había."""
        ordenes, preguntas = cargar_datos(ruta)
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(f"TRUNCATE {self._e}.cancelaciones, {self._e}.ordenes, {self._e}.preguntas")
            with conn.cursor() as cur:
                cur.executemany(
                    f"INSERT INTO {self._e}.ordenes VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                    [(o.id, o.seller_id, o.estado.value, o.producto, o.cantidad, o.total,
                      o.moneda, o.creada, o.actualizada) for o in ordenes],
                )
                cur.executemany(
                    f"INSERT INTO {self._e}.preguntas VALUES (%s,%s,%s,%s,%s,%s)",
                    [(p.id, p.seller_id, p.producto, p.texto, p.creada, p.respondida)
                     for p in preguntas],
                )
        return len(ordenes), len(preguntas)

    def preparar(self) -> None:
        """Al arrancar: crea las tablas y, si están vacías, siembra."""
        self.crear_tablas()
        with self._pool.connection() as conn:
            vacio = conn.execute(f"SELECT NOT EXISTS (SELECT 1 FROM {self._e}.ordenes) AS v").fetchone()["v"]
        if vacio:
            o, p = self.sembrar()
            log.info("Marketplace vacío: se cargaron %d órdenes y %d preguntas", o, p)

    # --- API pública (contrato) ---

    def obtener_orden(self, seller_id: str, order_id: str) -> Orden:
        def op() -> Orden:
            red_simulada(self._fallas, self._dormir)
            with self._pool.connection() as conn:
                return self._propia(conn, seller_id, order_id)
        return self._llamar("obtener_orden", op)

    def preguntas_pendientes(self, seller_id: str, limit: int = 5) -> list[Pregunta]:
        def op() -> list[Pregunta]:
            red_simulada(self._fallas, self._dormir)
            with self._pool.connection() as conn:
                filas = conn.execute(
                    f"SELECT * FROM {self._e}.preguntas WHERE seller_id = %s AND NOT respondida",
                    (seller_id,),
                ).fetchall()
            return priorizar_preguntas([_pregunta(f) for f in filas])[:limit]
        return self._llamar("preguntas_pendientes", op)

    def ordenes_del_periodo(self, seller_id: str, desde: datetime, hasta: datetime) -> list[Orden]:
        def op() -> list[Orden]:
            red_simulada(self._fallas, self._dormir)
            with self._pool.connection() as conn:
                filas = conn.execute(
                    f"SELECT * FROM {self._e}.ordenes "
                    "WHERE seller_id = %s AND creada >= %s AND creada < %s",
                    (seller_id, desde, hasta),
                ).fetchall()
            return [_orden(f) for f in filas]
        return self._llamar("ordenes_del_periodo", op)

    def cancelar_orden(
        self, seller_id: str, order_id: str, motivo: str, idempotency_key: str
    ) -> Orden:
        def op() -> Orden:
            falla = red_simulada(self._fallas, self._dormir)
            with self._pool.connection() as conn, conn.transaction():
                previa = conn.execute(
                    f"SELECT order_id FROM {self._e}.cancelaciones "
                    "WHERE seller_id = %s AND idempotency_key = %s",
                    (seller_id, idempotency_key),
                ).fetchone()
                if previa:
                    # Reintento de una cancelación que ya se aplicó: mismo resultado.
                    return self._propia(conn, seller_id, previa["order_id"])
                orden = self._propia(conn, seller_id, order_id, bloquear=True)
                validar_cancelacion(orden)  # la regla también vale del lado del "servidor"
                fila = conn.execute(
                    f"UPDATE {self._e}.ordenes SET estado = %s, actualizada = %s "
                    "WHERE id = %s RETURNING *",
                    (EstadoOrden.CANCELLED.value, self._ahora(), order_id),
                ).fetchone()
                conn.execute(
                    f"INSERT INTO {self._e}.cancelaciones (seller_id, idempotency_key, order_id, motivo) "
                    "VALUES (%s, %s, %s, %s)",
                    (seller_id, idempotency_key, order_id, motivo),
                )
            log.info("orden %s cancelada (vendedor %s): %s", order_id, seller_id, motivo)
            if falla == "timeout_despues":
                raise TimeoutMarketplace("timeout después de escribir")
            return _orden(fila)
        return self._llamar("cancelar_orden", op)

    # --- internos ---

    def _llamar(self, operacion: str, fn: Callable[[], T]) -> T:
        def con_errores_de_red() -> T:
            try:
                return fn()
            except (psycopg.OperationalError, PoolTimeout) as e:
                raise ErrorServidor(f"Postgres: {type(e).__name__}") from e
        return con_reintentos(operacion, con_errores_de_red, self._reintentos, self._dormir)

    def _propia(self, conn, seller_id: str, order_id: str, bloquear: bool = False) -> Orden:
        # seller_id en el WHERE: ajena e inexistente dan el mismo error.
        sql = f"SELECT * FROM {self._e}.ordenes WHERE id = %s AND seller_id = %s"
        fila = conn.execute(sql + (" FOR UPDATE" if bloquear else ""), (order_id, seller_id)).fetchone()
        if fila is None:
            raise OrdenNoEncontrada(order_id)
        return _orden(fila)


def _orden(f: dict) -> Orden:
    return Orden(
        id=f["id"], seller_id=f["seller_id"], estado=EstadoOrden(f["estado"]),
        producto=f["producto"], cantidad=f["cantidad"], total=f["total"],  # numeric → Decimal (psycopg)
        moneda=f["moneda"], creada=f["creada"], actualizada=f["actualizada"],
    )


def _pregunta(f: dict) -> Pregunta:
    return Pregunta(
        id=f["id"], seller_id=f["seller_id"], producto=f["producto"], texto=f["texto"],
        creada=f["creada"], respondida=f["respondida"],
    )
