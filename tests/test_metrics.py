"""Metrics report: pure computation and reading from Langfuse with a fake client."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from support_agent.metrics import Turn, compute, read_turns

MAIN = "gemini-3.5-flash-lite"


def turn(i, seconds=5.0, models=(MAIN,), cost=0.001, **scores):
    base = {"escalated": False, "tool_errors": 0, "rule_rejections": 0}
    return Turn(f"t{i}", "s1", seconds, cost, set(models), base | scores)


def by_name(metrics):
    return {m.name: m for m in metrics}


def test_computes_rates_and_percentiles():
    turns = [
        turn(1, 2), turn(2, 4), turn(3, 6, escalated=True),
        turn(4, 8, tool_errors=1), turn(11, 3, tool_errors=1, rule_rejections=1),
        turn(5, 40, models=("gemini-3.1-flash-lite",)),
        turn(6, 3, policy="found"), turn(7, 3, policy="not_found"),
        turn(8, 3, cancellation="confirmed"), turn(9, 3, cancellation="rejected"),
        turn(10, 3, no_text="empty"),
    ]
    m = by_name(compute(turns, MAIN))
    assert m["Derivación a humano"].value == pytest.approx(1 / 11)
    # The rule rejection (foreign order) is NOT a technical error: reported separately.
    assert m["Turnos con error técnico de tools"].value == pytest.approx(1 / 11)
    assert m["Turnos con rechazo por regla de negocio"].value == pytest.approx(1 / 11)
    assert m["Turnos con rechazo por regla de negocio"].passes is None  # informative
    assert m["Turnos atendidos por el respaldo"].value == pytest.approx(1 / 11)
    assert m["Búsquedas de políticas sin respuesta"].value == 0.5
    assert m["Búsquedas de políticas sin respuesta"].sample == 2
    assert m["Cancelaciones rechazadas por el vendedor"].value == 0.5
    assert m["Respuestas sin texto"].value == pytest.approx(1 / 11)
    # 11 - escalated - technical error - no text (the rule rejection counts as resolved)
    assert m["Resueltos sin humano (aprox.)"].value == pytest.approx(8 / 11)
    assert m["Latencia p50 por turno"].value == 3.0
    assert m["Costo promedio por turno (USD)"].value == pytest.approx(0.001)


def test_without_data_it_does_not_divide_by_zero():
    m = by_name(compute([], MAIN))
    assert all(x.value is None and x.passes is None for x in m.values())


def test_with_a_small_sample_it_does_not_alert():
    m = by_name(compute([turn(1, cancellation="rejected")] * 7, MAIN))
    canc = m["Cancelaciones rechazadas por el vendedor"]
    assert canc.value == 1.0 and canc.small_sample and canc.passes is None
    m = by_name(compute([turn(1, cancellation="rejected")] * 20, MAIN))
    assert m["Cancelaciones rechazadas por el vendedor"].passes is False  # with 20 it alerts


def test_evals():
    turns = [turn(i, eval_ok=i != 0) for i in range(20)]
    m = by_name(compute(turns, MAIN, evals=True))
    assert m["Evals OK"].value == pytest.approx(19 / 20) and m["Evals OK"].passes is False
    # In evals one case rejects on purpose: that metric doesn't apply.
    assert "Cancelaciones rechazadas por el vendedor" not in m


def test_rule_messages_are_recognized():
    from support_agent.domain import (
        InvalidTransition, MarketplaceUnavailable, OrderNotFound, OrderStatus,
        PoliciesUnavailable, is_rule_rejection,
    )

    assert is_rule_rejection(str(OrderNotFound("2001")))
    assert is_rule_rejection(str(InvalidTransition("1045", OrderStatus.SHIPPED)))
    assert is_rule_rejection("Se pidieron varias cancelaciones a la vez. Cancelá de a una orden por vez.")
    assert not is_rule_rejection(str(MarketplaceUnavailable("get_order")))
    assert not is_rule_rejection(str(PoliciesUnavailable()))
    assert not is_rule_rejection("Error invoking tool 'consultar_orden' with kwargs ...")


class FakeClient:
    """Mimics Langfuse's public API, with cursor pagination."""

    def __init__(self, roots, generations, scores):
        self.root_filters = []

        def paginated(rows):
            def get_many(limit, cursor=None, **kw):
                i = int(cursor or 0)
                page = rows[i:i + 2]  # small pages to exercise the cursor
                nxt = str(i + 2) if i + 2 < len(rows) else None
                return SimpleNamespace(data=page, meta=SimpleNamespace(cursor=nxt))
            return get_many

        def observations(limit, cursor=None, type=None, **kw):
            if type != "GENERATION":
                self.root_filters.append(kw)
            return paginated(generations if type == "GENERATION" else roots)(limit, cursor)

        self.api = SimpleNamespace(
            observations=SimpleNamespace(get_many=observations),
            scores=SimpleNamespace(get_many=paginated(scores)),
        )


def test_reads_complete_turns_from_langfuse():
    t0 = datetime(2026, 12, 7, 12, tzinfo=timezone.utc)
    root = lambda tid, ses, sec: {"traceId": tid, "sessionId": ses, "startTime": t0,
                                  "endTime": t0 + timedelta(seconds=sec)}
    client = FakeClient(
        roots=[root("a", "x1", 5), root("b", "eval-order_lookup-1", 7), root("c", "x1", 1)],
        generations=[{"traceId": "a", "totalCost": 0.001, "model": MAIN},
                     {"traceId": "a", "totalCost": 0.002, "model": MAIN},
                     {"traceId": "b", "totalCost": 0.003, "model": MAIN}],
        scores=[{"name": "escalated", "value": False, "subject": {"kind": "trace", "id": "a"}},
                {"name": "tool_errors", "value": 0.0, "subject": {"kind": "trace", "id": "a"}},
                {"name": "eval_ok", "value": True, "subject": {"kind": "trace", "id": "b"}}],
    )
    turns = {t.trace_id: t for t in read_turns(client, t0)}
    assert set(turns) == {"a", "b"}  # "c" has no scores: half of a turn with a confirmation
    assert turns["a"].cost == pytest.approx(0.003) and turns["a"].seconds == 5
    assert turns["b"].is_eval and not turns["a"].is_eval
    assert all(f["name"] == "turn" for f in client.root_filters)  # the trace run_name
