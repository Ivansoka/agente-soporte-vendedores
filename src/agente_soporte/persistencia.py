"""Dónde se guarda la memoria de las conversaciones (checkpointer de LangGraph).

- Con DATABASE_URL: Postgres. Las conversaciones sobreviven reinicios y se
  pueden retomar con --thread. Las tablas las crea setup() (idempotente).
- Sin DATABASE_URL: en memoria, como antes (tests, demo sin Docker).
- Si DATABASE_URL está pero la base no responde: ErrorConfiguracion al
  arrancar, no en el primer mensaje.
"""

from __future__ import annotations

import atexit
import logging
import os
from functools import cache

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from agente_soporte.modelos import ErrorConfiguracion

log = logging.getLogger(__name__)


def pool_postgres():
    """Pool de conexiones compartido (memoria + marketplace), uno por URL.
    None sin DATABASE_URL. Si la base no responde: ErrorConfiguracion."""
    url = os.getenv("DATABASE_URL")
    return _pool(url) if url else None


@cache  # un pool por URL; si falla la conexión no se cachea y se reintenta
def _pool(url: str):
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    pool = None
    try:
        pool = ConnectionPool(
            url,
            max_size=5,
            # Lo que pide PostgresSaver: autocommit y filas como dict.
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
            open=True,
            timeout=5,
            # Verifica cada conexión antes de entregarla: si Postgres se
            # reinició, las viejas están muertas y sin esto fallaban los
            # primeros pedidos (uno por conexión del pool).
            check=ConnectionPool.check_connection,
        )
        pool.wait(timeout=5)  # falla acá si la base no responde
    except Exception as e:  # noqa: BLE001
        if pool is not None:
            pool.close()  # si no, sus hilos demoran ~20 s la salida
        raise ErrorConfiguracion(
            f"No se pudo conectar a Postgres (DATABASE_URL): {type(e).__name__}. "
            "¿Está corriendo el servicio postgres?"
        ) from e
    # Cerrar el pool al salir: si no, sus hilos demoran el cierre ~20 s.
    atexit.register(pool.close)
    return pool


def crear_checkpointer() -> BaseCheckpointSaver:
    pool = pool_postgres()
    if pool is None:
        return InMemorySaver()
    from langgraph.checkpoint.postgres import PostgresSaver

    saver = PostgresSaver(pool)
    saver.setup()  # crea/migra las tablas si hace falta (idempotente)
    log.info("Memoria de conversaciones en Postgres")
    return saver
