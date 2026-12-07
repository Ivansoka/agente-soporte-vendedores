from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from support_agent.domain import (
    InvalidTransition,
    Order,
    OrderStatus,
    Question,
    prioritize_questions,
    validate_cancellation,
)

T0 = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)


def order(status: OrderStatus) -> Order:
    return Order(
        id="1043", seller_id="S-100", status=status, product="Auriculares",
        quantity=1, total=Decimal("45999.00"), currency="ARS", created_at=T0, updated_at=T0,
    )


def question(id: str, hours_ago: int, answered: bool = False) -> Question:
    return Question(
        id=id, seller_id="S-100", product="X", text="?",
        created_at=T0 - timedelta(hours=hours_ago), answered=answered,
    )


@pytest.mark.parametrize("status", [OrderStatus.NEW, OrderStatus.PAID])
def test_new_and_paid_can_be_cancelled(status):
    validate_cancellation(order(status))  # doesn't raise


@pytest.mark.parametrize(
    "status", [OrderStatus.SHIPPED, OrderStatus.DELIVERED, OrderStatus.CANCELLED]
)
def test_cannot_cancel_after_shipping_or_cancelling(status):
    with pytest.raises(InvalidTransition) as exc:
        validate_cancellation(order(status))
    assert exc.value.status == status


def test_summary_says_whether_it_is_cancellable():
    assert order(OrderStatus.PAID).summary()["cancelable"] is True
    assert order(OrderStatus.SHIPPED).summary()["cancelable"] is False


def test_summary_does_not_expose_the_seller_id():
    # The LLM doesn't see the seller_id: it can't hallucinate it nor be injected another one.
    assert "seller_id" not in order(OrderStatus.PAID).summary()


def test_prioritize_returns_unanswered_oldest_first():
    questions = [
        question("newest", 1),
        question("oldest", 30),
        question("answered", 50, answered=True),
        question("middle", 10),
    ]
    assert [q.id for q in prioritize_questions(questions)] == ["oldest", "middle", "newest"]


def test_question_summary_marks_the_text_as_the_buyers():
    s = question("Q-1", 5).summary(now=T0)
    assert s["texto_del_comprador"] == "?"
    assert s["horas_sin_responder"] == 5


def test_dates_for_the_llm_carry_the_weekday():
    from datetime import datetime, timezone

    from support_agent.domain import date_label

    assert date_label(datetime(2026, 12, 1, 12, tzinfo=timezone.utc)) == "2026-12-01 (martes)"
    assert date_label(datetime(2026, 12, 4, 10, tzinfo=timezone.utc)) == "2026-12-04 (viernes)"
