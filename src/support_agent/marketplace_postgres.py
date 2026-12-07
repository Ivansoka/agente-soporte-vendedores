"""Adapter of the MarketplaceClient port on Postgres.

Same contract as SimulatedMarketplace (ports.py): domain, tools and graph
don't change. What changes is where the data lives:

- Orders survive restarts. The initial data is loaded by the seed
  (`python -m support_agent.seed`) or by `prepare()` if the tables are empty.
- Cancellation in ONE transaction: idempotency → SELECT ... FOR UPDATE →
  domain rule → UPDATE → key record. Two concurrent cancellations of the same
  order don't step on each other: the second waits and sees "cancelled".
- The idempotency key lives in a table (before, in an in-memory dict).
- Connection errors = transient → same retries with backoff as the
  simulated adapter. Simulated faults (MARKETPLACE_PROB_*) also apply.
- Question priority is decided by the domain (prioritize_questions), not by
  SQL. With lots of data, ordering and limit would be pushed to the query.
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

from support_agent.domain import (
    Order,
    OrderNotFound,
    OrderStatus,
    Question,
    prioritize_questions,
    validate_cancellation,
)
from support_agent.marketplace import (
    DATA_PATH,
    Faults,
    MarketplaceTimeout,
    RetryPolicy,
    ServerError,
    load_data,
    simulated_network,
    with_retries,
)

log = logging.getLogger(__name__)
T = TypeVar("T")

SCHEMA_SQL = """
CREATE SCHEMA IF NOT EXISTS {s};
CREATE TABLE IF NOT EXISTS {s}.orders (
    id          text PRIMARY KEY,
    seller_id   text NOT NULL,
    status      text NOT NULL,
    product     text NOT NULL,
    quantity    integer NOT NULL,
    total       numeric(14, 2) NOT NULL,
    currency    text NOT NULL,
    created_at  timestamptz NOT NULL,
    updated_at  timestamptz NOT NULL
);
CREATE INDEX IF NOT EXISTS orders_seller_created_idx ON {s}.orders (seller_id, created_at);
CREATE TABLE IF NOT EXISTS {s}.questions (
    id          text PRIMARY KEY,
    seller_id   text NOT NULL,
    product     text NOT NULL,
    text        text NOT NULL,
    created_at  timestamptz NOT NULL,
    answered    boolean NOT NULL
);
CREATE INDEX IF NOT EXISTS questions_pending_idx
    ON {s}.questions (seller_id, created_at) WHERE NOT answered;
CREATE TABLE IF NOT EXISTS {s}.cancellations (
    seller_id       text NOT NULL,
    idempotency_key text NOT NULL,
    order_id        text NOT NULL REFERENCES {s}.orders (id),
    reason          text NOT NULL,
    created_at      timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (seller_id, idempotency_key)
);
"""


class MarketplacePostgres:
    def __init__(
        self,
        pool: ConnectionPool,
        schema: str = "marketplace",
        faults: Faults | None = None,
        retries: RetryPolicy = RetryPolicy(),
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ):
        # The schema is interpolated into the SQL: lowercase and underscores only.
        if not re.fullmatch(r"[a-z_]+", schema):
            raise ValueError(f"invalid schema: {schema!r}")
        self._pool = pool
        self._s = schema
        self._faults = faults or Faults()
        self._retries = retries
        self._sleep = sleep
        self._now = now

    # --- setup and seed ---

    def create_tables(self) -> None:
        # psycopg runs one statement per call: they're split by ";".
        statements = [x for x in SCHEMA_SQL.format(s=self._s).split(";") if x.strip()]
        with self._pool.connection() as conn, conn.transaction():
            for statement in statements:
                conn.execute(statement)

    def seed(self, path: Path = DATA_PATH) -> tuple[int, int]:
        """Deletes everything and loads the sample data. One transaction: either
        the full seed is there or what was there before stays."""
        orders, questions = load_data(path)
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(f"TRUNCATE {self._s}.cancellations, {self._s}.orders, {self._s}.questions")
            with conn.cursor() as cur:
                cur.executemany(
                    f"INSERT INTO {self._s}.orders (id, seller_id, status, product, quantity, "
                    "total, currency, created_at, updated_at) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                    [(o.id, o.seller_id, o.status.value, o.product, o.quantity, o.total,
                      o.currency, o.created_at, o.updated_at) for o in orders],
                )
                cur.executemany(
                    f"INSERT INTO {self._s}.questions (id, seller_id, product, text, "
                    "created_at, answered) VALUES (%s,%s,%s,%s,%s,%s)",
                    [(q.id, q.seller_id, q.product, q.text, q.created_at, q.answered)
                     for q in questions],
                )
        return len(orders), len(questions)

    def prepare(self) -> None:
        """On startup: creates the tables and, if they're empty, seeds them."""
        self.create_tables()
        with self._pool.connection() as conn:
            empty = conn.execute(f"SELECT NOT EXISTS (SELECT 1 FROM {self._s}.orders) AS v").fetchone()["v"]
        if empty:
            o, q = self.seed()
            log.info("Marketplace vacío: se cargaron %d órdenes y %d preguntas", o, q)

    # --- public API (contract) ---

    def get_order(self, seller_id: str, order_id: str) -> Order:
        def op() -> Order:
            simulated_network(self._faults, self._sleep)
            with self._pool.connection() as conn:
                return self._own(conn, seller_id, order_id)
        return self._call("get_order", op)

    def pending_questions(self, seller_id: str, limit: int = 5) -> list[Question]:
        def op() -> list[Question]:
            simulated_network(self._faults, self._sleep)
            with self._pool.connection() as conn:
                rows = conn.execute(
                    f"SELECT * FROM {self._s}.questions WHERE seller_id = %s AND NOT answered",
                    (seller_id,),
                ).fetchall()
            return prioritize_questions([_question(r) for r in rows])[:limit]
        return self._call("pending_questions", op)

    def list_orders(
        self, seller_id: str, status: OrderStatus | None = None, limit: int = 10
    ) -> list[Order]:
        def op() -> list[Order]:
            simulated_network(self._faults, self._sleep)
            # Uses the (seller_id, created_at) index; the status filter is optional.
            with self._pool.connection() as conn:
                rows = conn.execute(
                    f"SELECT * FROM {self._s}.orders WHERE seller_id = %s "
                    "AND (%s::text IS NULL OR status = %s) "
                    "ORDER BY created_at DESC LIMIT %s",
                    (seller_id, status and status.value, status and status.value, limit),
                ).fetchall()
            return [_order(r) for r in rows]
        return self._call("list_orders", op)

    def orders_in_period(self, seller_id: str, start: datetime, end: datetime) -> list[Order]:
        def op() -> list[Order]:
            simulated_network(self._faults, self._sleep)
            with self._pool.connection() as conn:
                rows = conn.execute(
                    f"SELECT * FROM {self._s}.orders "
                    "WHERE seller_id = %s AND created_at >= %s AND created_at < %s",
                    (seller_id, start, end),
                ).fetchall()
            return [_order(r) for r in rows]
        return self._call("orders_in_period", op)

    def cancel_order(
        self, seller_id: str, order_id: str, reason: str, idempotency_key: str
    ) -> Order:
        def op() -> Order:
            fault = simulated_network(self._faults, self._sleep)
            with self._pool.connection() as conn, conn.transaction():
                previous = conn.execute(
                    f"SELECT order_id FROM {self._s}.cancellations "
                    "WHERE seller_id = %s AND idempotency_key = %s",
                    (seller_id, idempotency_key),
                ).fetchone()
                if previous:
                    # Retry of a cancellation already applied: same result.
                    return self._own(conn, seller_id, previous["order_id"])
                order = self._own(conn, seller_id, order_id, lock=True)
                validate_cancellation(order)  # the rule also applies on the "server" side
                row = conn.execute(
                    f"UPDATE {self._s}.orders SET status = %s, updated_at = %s "
                    "WHERE id = %s RETURNING *",
                    (OrderStatus.CANCELLED.value, self._now(), order_id),
                ).fetchone()
                conn.execute(
                    f"INSERT INTO {self._s}.cancellations (seller_id, idempotency_key, order_id, reason) "
                    "VALUES (%s, %s, %s, %s)",
                    (seller_id, idempotency_key, order_id, reason),
                )
            log.info("orden %s cancelada (vendedor %s): %s", order_id, seller_id, reason)
            if fault == "timeout_after":
                raise MarketplaceTimeout("timeout after writing")
            return _order(row)
        return self._call("cancel_order", op)

    # --- internals ---

    def _call(self, operation: str, fn: Callable[[], T]) -> T:
        def with_network_errors() -> T:
            try:
                return fn()
            except (psycopg.OperationalError, PoolTimeout) as e:
                raise ServerError(f"Postgres: {type(e).__name__}") from e
        return with_retries(operation, with_network_errors, self._retries, self._sleep)

    def _own(self, conn, seller_id: str, order_id: str, lock: bool = False) -> Order:
        # seller_id in the WHERE: foreign and nonexistent give the same error.
        sql = f"SELECT * FROM {self._s}.orders WHERE id = %s AND seller_id = %s"
        row = conn.execute(sql + (" FOR UPDATE" if lock else ""), (order_id, seller_id)).fetchone()
        if row is None:
            raise OrderNotFound(order_id)
        return _order(row)


def _order(r: dict) -> Order:
    return Order(
        id=r["id"], seller_id=r["seller_id"], status=OrderStatus(r["status"]),
        product=r["product"], quantity=r["quantity"], total=r["total"],  # numeric → Decimal (psycopg)
        currency=r["currency"], created_at=r["created_at"], updated_at=r["updated_at"],
    )


def _question(r: dict) -> Question:
    return Question(
        id=r["id"], seller_id=r["seller_id"], product=r["product"], text=r["text"],
        created_at=r["created_at"], answered=r["answered"],
    )
