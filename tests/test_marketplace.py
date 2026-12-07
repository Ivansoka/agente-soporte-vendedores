import os
import random
import threading
from datetime import datetime, timezone

import pytest

from support_agent.domain import (
    InvalidTransition,
    MarketplaceUnavailable,
    OrderNotFound,
    OrderStatus,
)
from support_agent.marketplace import (
    Faults,
    MarketplaceTimeout,
    RetryPolicy,
    SimulatedMarketplace,
    with_retries,
)
from support_agent.ports import MarketplaceClient


class Clock:
    """Records the waits instead of sleeping: instant tests."""

    def __init__(self):
        self.waits: list[float] = []

    def __call__(self, s: float) -> None:
        self.waits.append(s)


TEST_SCHEMA = "marketplace_test"  # separate: tests don't overwrite the app's data


@pytest.fixture(params=["simulated", "postgres"])
def client(request):
    """Adapter factory. Every contract test runs against BOTH:
    if both pass, they can be swapped without touching the rest (hexagonal)."""
    if request.param == "postgres":
        if not os.getenv("DATABASE_URL"):
            pytest.skip("no DATABASE_URL")
        from support_agent.marketplace_postgres import MarketplacePostgres
        from support_agent.persistence import postgres_pool

        base = MarketplacePostgres(postgres_pool(), schema=TEST_SCHEMA)
        base.create_tables()
        base.seed()  # every test starts with the sample data

    def make(*scheduled: str, attempts: int = 3):
        clock = Clock()
        kw = dict(faults=Faults(scheduled=list(scheduled)),
                  retries=RetryPolicy(attempts=attempts), sleep=clock)
        if request.param == "simulated":
            return SimulatedMarketplace(**kw), clock
        return MarketplacePostgres(postgres_pool(), schema=TEST_SCHEMA, **kw), clock

    return make


def test_fulfills_the_port(client):
    mp: MarketplaceClient = client()[0]  # structural check (Protocol)
    assert mp.get_order("S-100", "1043").id == "1043"


# ---------- Isolation ----------

def test_another_sellers_order_is_not_found(client):
    mp, _ = client()
    with pytest.raises(OrderNotFound):
        mp.get_order("S-100", "2001")  # 2001 belongs to S-200


def test_foreign_and_nonexistent_give_the_same_message(client):
    mp, _ = client()
    with pytest.raises(OrderNotFound) as foreign:
        mp.get_order("S-100", "2001")
    with pytest.raises(OrderNotFound) as nonexistent:
        mp.get_order("S-100", "9999")
    assert str(foreign.value).replace("2001", "X") == str(nonexistent.value).replace("9999", "X")


def test_cannot_cancel_a_foreign_order(client):
    mp, _ = client()
    with pytest.raises(OrderNotFound):
        mp.cancel_order("S-100", "2001", "test", idempotency_key="k1")
    assert mp.get_order("S-200", "2001").status == OrderStatus.PAID


def test_questions_only_from_the_seller_and_unanswered(client):
    mp, _ = client()
    ids = [q.id for q in mp.pending_questions("S-100", limit=10)]
    assert "Q-601" not in ids  # from S-200
    assert "Q-504" not in ids  # answered
    assert ids == ["Q-502", "Q-503", "Q-501", "Q-505"]  # oldest first


def test_questions_respect_the_limit(client):
    mp, _ = client()
    assert len(mp.pending_questions("S-100", limit=2)) == 2


def test_list_orders_newest_first_with_status_and_limit(client):
    mp, _ = client()
    assert [o.id for o in mp.list_orders("S-100")] == ["1044", "1048", "1043", "1049", "1045", "1047", "1046"]
    assert [o.id for o in mp.list_orders("S-100", OrderStatus.SHIPPED)] == ["1049", "1045"]
    assert [o.id for o in mp.list_orders("S-100", limit=2)] == ["1044", "1048"]
    assert {o.seller_id for o in mp.list_orders("S-200")} == {"S-200"}  # isolation


def test_orders_in_period_filters_seller_and_dates(client):
    mp, _ = client()
    december = (datetime(2026, 12, 1, tzinfo=timezone.utc), datetime(2027, 1, 1, tzinfo=timezone.utc))
    ids = sorted(o.id for o in mp.orders_in_period("S-100", *december))
    assert ids == ["1043", "1044", "1045", "1048", "1049"]  # no November, no S-200


# ---------- Cancellation ----------

def test_cancel_paid_order(client):
    mp, _ = client()
    order = mp.cancel_order("S-100", "1043", "arrepentido", idempotency_key="k1")
    assert order.status == OrderStatus.CANCELLED
    assert mp.get_order("S-100", "1043").status == OrderStatus.CANCELLED


def test_cancel_shipped_is_an_invalid_transition(client):
    mp, _ = client()
    with pytest.raises(InvalidTransition):
        mp.cancel_order("S-100", "1045", "test", idempotency_key="k1")


def test_cancellation_is_idempotent_if_the_response_is_lost(client):
    # 1st attempt: it's cancelled but there's a timeout when answering.
    # 2nd attempt (automatic retry): same key → same result, no error.
    mp, _ = client("timeout_after", "ok")
    order = mp.cancel_order("S-100", "1043", "test", idempotency_key="k1")
    assert order.status == OrderStatus.CANCELLED


# ---------- Retries ----------

def test_recovers_after_transient_failures(client):
    mp, clock = client("timeout", "500", "ok")
    assert mp.get_order("S-100", "1043").id == "1043"
    assert len(clock.waits) == 2


def test_retries_exhausted_is_marketplace_unavailable(client):
    mp, clock = client("timeout", "500", "timeout")
    with pytest.raises(MarketplaceUnavailable):
        mp.get_order("S-100", "1043")
    assert len(clock.waits) == 2  # waits between attempts, not after the last one


def test_domain_errors_are_not_retried(client):
    mp, clock = client()
    with pytest.raises(OrderNotFound):
        mp.get_order("S-100", "9999")
    assert clock.waits == []


def test_exponential_backoff():
    clock = Clock()
    results = iter([MarketplaceTimeout(), MarketplaceTimeout(), MarketplaceTimeout(), "ok"])

    def fn():
        r = next(results)
        if isinstance(r, Exception):
            raise r
        return r

    policy = RetryPolicy(attempts=4, base_delay_s=1.0, factor=2.0)
    assert with_retries("op", fn, policy, sleep=clock, rng=random.Random(0)) == "ok"
    # base 1, 2, 4 with ±50% jitter: each wait within its range
    for wait, base in zip(clock.waits, [1, 2, 4]):
        assert 0.5 * base <= wait <= 1.5 * base


def test_writes_do_not_touch_the_file():
    # Simulated only: every instance starts from the JSON.
    mp = SimulatedMarketplace(sleep=lambda s: None)
    mp.cancel_order("S-100", "1043", "test", idempotency_key="k1")
    other = SimulatedMarketplace(sleep=lambda s: None)
    assert other.get_order("S-100", "1043").status == OrderStatus.PAID


# ---------- Postgres only ----------

with_postgres = pytest.mark.skipif(not os.getenv("DATABASE_URL"), reason="no DATABASE_URL")


def _postgres():
    from support_agent.marketplace_postgres import MarketplacePostgres
    from support_agent.persistence import postgres_pool

    mp = MarketplacePostgres(postgres_pool(), schema=TEST_SCHEMA, sleep=lambda s: None)
    mp.create_tables()
    mp.seed()
    return mp


@with_postgres
def test_the_cancellation_survives_another_instance():
    mp = _postgres()
    mp.cancel_order("S-100", "1043", "test", idempotency_key="k1")
    from support_agent.marketplace_postgres import MarketplacePostgres
    from support_agent.persistence import postgres_pool

    other = MarketplacePostgres(postgres_pool(), schema=TEST_SCHEMA)
    assert other.get_order("S-100", "1043").status == OrderStatus.CANCELLED


@with_postgres
def test_the_seed_resets_the_data():
    mp = _postgres()
    mp.cancel_order("S-100", "1043", "test", idempotency_key="k1")
    mp.seed()
    assert mp.get_order("S-100", "1043").status == OrderStatus.PAID


@with_postgres
def test_prepare_seeds_only_when_empty():
    mp = _postgres()
    mp.cancel_order("S-100", "1043", "test", idempotency_key="k1")
    mp.prepare()  # not empty: keeps the data
    assert mp.get_order("S-100", "1043").status == OrderStatus.CANCELLED


@with_postgres
def test_two_simultaneous_cancellations_only_one_wins():
    # Two different keys = two different requests on the same order.
    # FOR UPDATE serializes: one cancels, the other sees "cancelled" and fails.
    mp = _postgres()
    results = []

    def cancel(key):
        try:
            mp.cancel_order("S-100", "1043", "test", idempotency_key=key)
            results.append("ok")
        except InvalidTransition:
            results.append("invalid_transition")

    threads = [threading.Thread(target=cancel, args=(f"k{i}",)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(results) == ["invalid_transition", "ok"]
