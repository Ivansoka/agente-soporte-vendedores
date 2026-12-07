"""Simulated adapter of the MarketplaceClient port (in-memory JSON, with faults).

The contract is in ports.py. This adapter is the demo's
"marketplace API": it reads the JSON, can fail on purpose
(timeout, 500) and retries with backoff. Tomorrow, an HTTP or Postgres adapter
fulfills the same contract without touching domain, tools or graph.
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

from support_agent.domain import (
    MarketplaceUnavailable,
    Order,
    OrderNotFound,
    OrderStatus,
    Question,
    prioritize_questions,
    validate_cancellation,
)

log = logging.getLogger(__name__)

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "marketplace.json"

T = TypeVar("T")


# ---------- Transient errors (internal to the adapter) ----------

class TransientError(Exception):
    """Network/server failure worth retrying. It doesn't leave the adapter:
    after the retries it becomes MarketplaceUnavailable."""


class MarketplaceTimeout(TransientError):
    pass


class ServerError(TransientError):
    pass


# ---------- Retries with backoff ----------

@dataclass(frozen=True)
class RetryPolicy:
    attempts: int = 3
    base_delay_s: float = 0.2
    factor: float = 2.0

    def delay(self, attempt: int, rng: random.Random) -> float:
        # Exponential backoff with jitter: 0.2s, 0.4s, 0.8s... ± random,
        # so many clients don't all retry at the same time.
        base = self.base_delay_s * self.factor ** (attempt - 1)
        return base * rng.uniform(0.5, 1.5)


def with_retries(
    operation: str,
    fn: Callable[[], T],
    policy: RetryPolicy,
    sleep: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
) -> T:
    """Retries ONLY transient errors. A domain error (order not found,
    invalid transition) is not retried: it would fail anyway."""
    rng = rng or random.Random()
    for attempt in range(1, policy.attempts + 1):
        try:
            return fn()
        except TransientError as e:
            if attempt == policy.attempts:
                log.warning("%s: agotados %d intentos (%s)", operation, attempt, e)
                raise MarketplaceUnavailable(operation) from e
            delay = policy.delay(attempt, rng)
            log.warning("%s: intento %d falló (%s), reintento en %.2fs",
                        operation, attempt, type(e).__name__, delay)
            sleep(delay)
    raise AssertionError("unreachable")


# ---------- Fault injection ----------

@dataclass
class Faults:
    """Simulated 'API' faults. `scheduled` ones are consumed first, in
    order (for deterministic tests): "ok", "timeout", "500" or
    "timeout_after" (the write is applied but the response is lost)."""

    prob_timeout: float = 0.0
    prob_error_500: float = 0.0
    latency_s: float = 0.0
    scheduled: list[str] = field(default_factory=list)
    seed: int | None = None

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    @classmethod
    def from_env(cls) -> Faults:
        """For the demo: enable faults without touching code."""
        return cls(
            prob_timeout=float(os.getenv("MARKETPLACE_PROB_TIMEOUT", "0")),
            prob_error_500=float(os.getenv("MARKETPLACE_PROB_500", "0")),
            latency_s=float(os.getenv("MARKETPLACE_LATENCY_S", "0")),
        )

    def next(self) -> str:
        if self.scheduled:
            return self.scheduled.pop(0)
        r = self._rng.random()
        if r < self.prob_timeout:
            return "timeout"
        if r < self.prob_timeout + self.prob_error_500:
            return "500"
        return "ok"


def simulated_network(faults: Faults, sleep: Callable[[float], None]) -> str:
    """Simulates the trip to the server: latency and faults. Returns the fault
    if it's for later ("timeout_after"). Both adapters use it."""
    if faults.latency_s:
        sleep(faults.latency_s)
    fault = faults.next()
    if fault == "timeout":
        raise MarketplaceTimeout("timeout")
    if fault == "500":
        raise ServerError("HTTP 500")
    return fault


# ---------- Simulated adapter ----------

class SimulatedMarketplace:
    """Fulfills MarketplaceClient with in-memory data loaded from the JSON.
    Writes don't touch the file: every run starts clean."""

    def __init__(
        self,
        path: Path = DATA_PATH,
        faults: Faults | None = None,
        retries: RetryPolicy = RetryPolicy(),
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ):
        orders, self._questions = load_data(path)
        self._orders = {o.id: o for o in orders}
        self._faults = faults or Faults()
        self._retries = retries
        self._sleep = sleep
        self._now = now
        # (seller_id, idempotency_key) -> resulting order
        self._cancellations: dict[tuple[str, str], Order] = {}

    # --- public API (contract) ---

    def get_order(self, seller_id: str, order_id: str) -> Order:
        return self._call("get_order", lambda: self._get(seller_id, order_id))

    def cancel_order(
        self, seller_id: str, order_id: str, reason: str, idempotency_key: str
    ) -> Order:
        return self._call(
            "cancel_order",
            lambda: self._cancel(seller_id, order_id, reason, idempotency_key),
        )

    def list_orders(
        self, seller_id: str, status: OrderStatus | None = None, limit: int = 10
    ) -> list[Order]:
        def op() -> list[Order]:
            self._network_before()
            own = [o for o in self._orders.values() if o.seller_id == seller_id
                   and (status is None or o.status == status)]
            return sorted(own, key=lambda o: o.created_at, reverse=True)[:limit]

        return self._call("list_orders", op)

    def pending_questions(self, seller_id: str, limit: int = 5) -> list[Question]:
        def op() -> list[Question]:
            self._network_before()
            own = [q for q in self._questions if q.seller_id == seller_id]
            return prioritize_questions(own)[:limit]

        return self._call("pending_questions", op)

    def orders_in_period(self, seller_id: str, start: datetime, end: datetime) -> list[Order]:
        def op() -> list[Order]:
            self._network_before()
            return [o for o in self._orders.values()
                    if o.seller_id == seller_id and start <= o.created_at < end]

        return self._call("orders_in_period", op)

    # --- internals ---

    def _call(self, operation: str, fn: Callable[[], T]) -> T:
        return with_retries(operation, fn, self._retries, self._sleep)

    def _network_before(self) -> str:
        return simulated_network(self._faults, self._sleep)

    def _get(self, seller_id: str, order_id: str) -> Order:
        self._network_before()
        return self._own(seller_id, order_id)

    def _own(self, seller_id: str, order_id: str) -> Order:
        order = self._orders.get(order_id)
        if order is None or order.seller_id != seller_id:
            raise OrderNotFound(order_id)
        return order

    def _cancel(
        self, seller_id: str, order_id: str, reason: str, idempotency_key: str
    ) -> Order:
        fault = self._network_before()
        # Idempotency: if a retry repeats a cancellation that was already
        # applied (timeout with the response lost), it returns the same
        # result instead of failing with "already cancelled".
        previous = self._cancellations.get((seller_id, idempotency_key))
        if previous is not None:
            return previous
        order = self._own(seller_id, order_id)
        validate_cancellation(order)  # the rule also applies on the "server" side
        cancelled = replace(order, status=OrderStatus.CANCELLED, updated_at=self._now())
        self._orders[order_id] = cancelled
        self._cancellations[(seller_id, idempotency_key)] = cancelled
        log.info("orden %s cancelada (vendedor %s): %s", order_id, seller_id, reason)
        if fault == "timeout_after":
            raise MarketplaceTimeout("timeout after writing")
        return cancelled


def load_data(path: Path = DATA_PATH) -> tuple[list[Order], list[Question]]:
    """Sample data: used by the simulated adapter and the Postgres seed."""
    # parse_float=Decimal: amounts never go through float.
    data = json.loads(Path(path).read_text(encoding="utf-8"), parse_float=Decimal)
    return ([_order_from_json(o) for o in data["orders"]],
            [_question_from_json(q) for q in data["questions"]])


def _order_from_json(o: dict) -> Order:
    return Order(
        id=o["id"], seller_id=o["seller_id"], status=OrderStatus(o["status"]),
        product=o["product"], quantity=o["quantity"], total=o["total"],
        currency=o["currency"], created_at=datetime.fromisoformat(o["created_at"]),
        updated_at=datetime.fromisoformat(o["updated_at"]),
    )


def _question_from_json(q: dict) -> Question:
    return Question(
        id=q["id"], seller_id=q["seller_id"], product=q["product"],
        text=q["text"], created_at=datetime.fromisoformat(q["created_at"]),
        answered=q["answered"],
    )
