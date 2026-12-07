"""Where conversation memory is stored (LangGraph checkpointer).

- With DATABASE_URL: Postgres. Conversations survive restarts and can be
  resumed with --thread. Tables are created by setup() (idempotent).
- Without DATABASE_URL: in memory, as before (tests, demo without Docker).
- If DATABASE_URL is set but the database doesn't respond: ConfigError at
  startup, not on the first message.
"""

from __future__ import annotations

import atexit
import logging
import os
from functools import cache

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from support_agent.models import ConfigError

log = logging.getLogger(__name__)


def postgres_pool():
    """Shared connection pool (memory + marketplace), one per URL.
    None without DATABASE_URL. If the database doesn't respond: ConfigError."""
    url = os.getenv("DATABASE_URL")
    return _pool(url) if url else None


@cache  # one pool per URL; if the connection fails it isn't cached and is retried
def _pool(url: str):
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    pool = None
    try:
        pool = ConnectionPool(
            url,
            max_size=5,
            # What PostgresSaver requires: autocommit and rows as dicts.
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
            open=True,
            timeout=5,
            # Checks each connection before handing it out: if Postgres
            # restarted, the old ones are dead and without this the first
            # requests failed (one per pool connection).
            check=ConnectionPool.check_connection,
        )
        pool.wait(timeout=5)  # fails here if the database doesn't respond
    except Exception as e:  # noqa: BLE001
        if pool is not None:
            pool.close()  # otherwise its threads delay exit by ~20 s
        raise ConfigError(
            f"No se pudo conectar a Postgres (DATABASE_URL): {type(e).__name__}. "
            "¿Está corriendo el servicio postgres?"
        ) from e
    # Close the pool on exit: otherwise its threads delay shutdown by ~20 s.
    atexit.register(pool.close)
    return pool


def create_checkpointer() -> BaseCheckpointSaver:
    pool = postgres_pool()
    if pool is None:
        return InMemorySaver()
    from langgraph.checkpoint.postgres import PostgresSaver

    saver = PostgresSaver(pool)
    saver.setup()  # creates/migrates the tables if needed (idempotent)
    log.info("Memoria de conversaciones en Postgres")
    return saver
