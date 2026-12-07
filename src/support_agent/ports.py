"""Ports: the contracts defined by the core and fulfilled by the adapters.

They live on the inside: they depend only on the domain, never on a technology.
Tools and graph know these contracts; which adapter sits on the other side
(simulated JSON, HTTP API, Postgres, a test fake) is decided when wiring the app.
"""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from support_agent.domain import Order, OrderStatus, PolicyMatch, Question


class MarketplaceClient(Protocol):
    """Contract with the marketplace. `seller_id` goes in ALL calls:
    isolation between sellers doesn't depend on the LLM.

    Errors it may raise (all from the domain): OrderNotFound,
    InvalidTransition, MarketplaceUnavailable."""

    def get_order(self, seller_id: str, order_id: str) -> Order: ...

    def cancel_order(
        self, seller_id: str, order_id: str, reason: str, idempotency_key: str
    ) -> Order:
        """`idempotency_key`: the same key repeated returns the same result
        without cancelling again (retries after a timeout)."""
        ...

    def list_orders(
        self, seller_id: str, status: OrderStatus | None = None, limit: int = 10
    ) -> list[Order]:
        """Seller's orders, newest first; optionally only one status."""
        ...

    def pending_questions(self, seller_id: str, limit: int = 5) -> list[Question]: ...

    def orders_in_period(
        self, seller_id: str, start: datetime, end: datetime
    ) -> list[Order]:
        """Seller's orders created in [start, end). For metrics."""
        ...


class PolicyRetriever(Protocol):
    """Marketplace policy search. Returns only the RELEVANT ones (above the
    adapter's threshold), from most to least relevant; empty list = no policy
    answers the query.

    Error it may raise: PoliciesUnavailable."""

    def search(self, query: str, k: int = 2) -> list[PolicyMatch]: ...
