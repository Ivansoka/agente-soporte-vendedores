"""Sales metrics: domain computation and tool. Data from data/marketplace.json."""

import json
from datetime import datetime, timezone
from decimal import Decimal

from support_agent.domain import Order, OrderStatus, Period, compute_sales_metrics, period_range
from support_agent.tools import create_tools

NOW = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)


def test_ranges():
    assert period_range(Period.CURRENT_MONTH, NOW)[0] == datetime(2026, 12, 1, tzinfo=timezone.utc)
    assert period_range(Period.PREVIOUS_MONTH, NOW) == (
        datetime(2026, 11, 1, tzinfo=timezone.utc), datetime(2026, 12, 1, tzinfo=timezone.utc))
    assert period_range(Period.PREVIOUS_MONTH, datetime(2027, 1, 15, tzinfo=timezone.utc))[0] == \
        datetime(2026, 12, 1, tzinfo=timezone.utc)  # crosses the year
    start, end = period_range(Period.LAST_7_DAYS, NOW)
    assert (end - start).days == 7


def test_period_values_are_what_the_llm_sees():
    assert [p.value for p in Period] == ["ultimos_7_dias", "ultimos_30_dias", "mes_actual", "mes_anterior"]


def metrics(mp, period, seller="S-100"):
    start, end = period_range(period, NOW)
    return compute_sales_metrics(mp.orders_in_period(seller, start, end), period, start, end)


def test_current_month(mp):
    m = metrics(mp, Period.CURRENT_MONTH)
    # December: 1043 paid, 1044 new, 1045 shipped, 1048 paid, 1049 shipped.
    assert m.orders == 5
    assert m.sales == 4  # 1044 (new) is not a sale yet
    assert m.revenue == {"ARS": Decimal("347996.00")}
    assert m.average_ticket == {"ARS": Decimal("86999.00")}
    assert m.units == 4
    assert m.cancellation_rate == 0.0


def test_previous_month_with_a_cancellation(mp):
    m = metrics(mp, Period.PREVIOUS_MONTH)
    # November: 1046 delivered (3 units), 1047 cancelled.
    assert (m.orders, m.sales, m.units) == (2, 1, 3)
    assert m.cancellation_rate == 0.5
    assert m.top_products == [{"producto": "Mouse inalámbrico M220", "unidades": 3}]


def test_without_orders_it_does_not_divide_by_zero():
    start, end = period_range(Period.CURRENT_MONTH, NOW)
    m = compute_sales_metrics([], Period.CURRENT_MONTH, start, end)
    assert (m.orders, m.cancellation_rate, m.revenue) == (0, 0.0, {})


def test_only_the_sellers_orders(mp):
    m = metrics(mp, Period.CURRENT_MONTH, seller="S-200")
    assert m.orders == 2 and "Silla gamer Pro" in [p["producto"] for p in m.top_products]


def test_the_tool_uses_the_seller_from_the_config(mp):
    t = next(t for t in create_tools(mp, now=lambda: NOW) if t.name == "metricas_ventas")
    output = json.loads(t.invoke({"periodo": "mes_actual"},
                                 config={"configurable": {"seller_id": "S-100"}}))
    assert output["facturacion"] == {"ARS": "347996.00 ARS"}
    assert output["tasa_cancelacion"] == "0%"
    assert "seller_id" not in t.tool_call_schema.model_json_schema()["properties"]


def test_the_period_has_a_readable_name(mp):
    assert metrics(mp, Period.CURRENT_MONTH).summary()["periodo"] == "diciembre de 2026 (hasta hoy)"
    assert metrics(mp, Period.PREVIOUS_MONTH).summary()["periodo"] == "noviembre de 2026"
    assert metrics(mp, Period.LAST_7_DAYS).summary()["periodo"] == "últimos 7 días"


def test_amounts_are_exact_decimals(mp):
    # With float, 0.1 + 0.2 != 0.3; with Decimal the sum of amounts is exact.
    m = metrics(mp, Period.CURRENT_MONTH)
    assert all(isinstance(o.total, Decimal) for o in mp.orders_in_period(
        "S-100", m.start, m.end))


def test_average_ticket_rounds_to_cents():
    def order(i, total):
        return Order(str(i), "S-1", OrderStatus.PAID, "x", 1, Decimal(total), "ARS", NOW, NOW)

    start, end = period_range(Period.CURRENT_MONTH, NOW)
    m = compute_sales_metrics([order(1, "10.00"), order(2, "10.00"), order(3, "10.01")],
                              Period.CURRENT_MONTH, start, end)
    assert m.average_ticket["ARS"] == Decimal("10.00")  # 30.01 / 3 = 10.0033…
    assert m.revenue["ARS"] == Decimal("30.01")
