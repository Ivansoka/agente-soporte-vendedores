"""Tests of the tools inside a minimal graph (ToolNode + checkpointer),
because cancelar_orden's interrupt only works inside a graph.
No LLM: the AIMessage with tool_calls is built by hand."""

import json
from datetime import datetime, timezone
from itertools import count
from typing import Annotated, TypedDict

import pytest
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import Command

from support_agent.domain import OrderStatus
from support_agent.marketplace import Faults, RetryPolicy, SimulatedMarketplace
from support_agent.tools import create_tools

NOW = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)
_ids = count()


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def build(mp):
    g = StateGraph(State)
    g.add_node("tools", ToolNode(create_tools(mp, now=lambda: NOW)))
    g.add_edge(START, "tools")
    g.add_edge("tools", END)
    return g.compile(checkpointer=InMemorySaver())


def call(graph, name, args, seller_id="S-100", thread="t"):
    config = {"configurable": {"thread_id": thread, "seller_id": seller_id}}
    msg = AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call-{next(_ids)}"}])
    return graph.invoke({"messages": [msg]}, config), config


def last_tool_message(result) -> ToolMessage:
    msg = result["messages"][-1]
    assert isinstance(msg, ToolMessage)
    return msg


# ---------- Schemas: what the LLM sees ----------

def test_the_llm_does_not_see_seller_id_or_config(mp):
    for t in create_tools(mp):
        exposed = set(t.tool_call_schema.model_json_schema()["properties"])
        assert not exposed & {"seller_id", "config", "tool_call_id", "state"}, t.name


def test_tool_names_and_arguments_stay_in_spanish_for_the_llm(mp):
    schemas = {t.name: set(t.tool_call_schema.model_json_schema()["properties"])
               for t in create_tools(mp)}
    assert schemas == {
        "consultar_orden": {"order_id"},
        "listar_ordenes": {"estado"},
        "preguntas_pendientes": {"limit"},
        "cancelar_orden": {"order_id", "motivo"},
        "metricas_ventas": {"periodo"},
    }
    assert all(t.description.strip() for t in create_tools(mp))


# ---------- listar_ordenes ----------

def test_list_orders_newest_first_only_own(mp):
    data = json.loads(last_tool_message(call(build(mp), "listar_ordenes", {})[0]).content)
    assert [o["order_id"] for o in data["ordenes"]] == ["1044", "1048", "1043", "1049", "1045", "1047", "1046"]
    assert data["filtro"] == "todas" and data["hay_mas"] is False
    assert "cancelable" in data["ordenes"][0]  # same summary as consultar_orden


def test_list_orders_by_status(mp):
    data = json.loads(last_tool_message(call(build(mp), "listar_ordenes", {"estado": "paid"})[0]).content)
    assert [o["order_id"] for o in data["ordenes"]] == ["1048", "1043"]


def test_list_orders_caps_and_says_there_are_more(mp):
    from support_agent.tools import LIST_LIMIT

    class Many:
        def list_orders(self, seller_id, status=None, limit=10):
            return [mp.get_order("S-100", "1043")] * limit  # always fills the page

    data = json.loads(last_tool_message(call(build(Many()), "listar_ordenes", {})[0]).content)
    assert len(data["ordenes"]) == LIST_LIMIT and data["hay_mas"] is True


def test_list_orders_rejects_an_invented_status(mp):
    res, _ = call(build(mp), "listar_ordenes", {"estado": "perdida"})
    assert last_tool_message(res).status == "error"


# ---------- consultar_orden ----------

def test_get_own_order(mp):
    res, _ = call(build(mp), "consultar_orden", {"order_id": "1043"})
    msg = last_tool_message(res)
    assert msg.status == "success"
    data = json.loads(msg.content)
    assert data["estado"] == "paid" and data["cancelable"] is True


def test_get_order_accepts_hash_sign(mp):
    res, _ = call(build(mp), "consultar_orden", {"order_id": " #1043 "})
    assert json.loads(last_tool_message(res).content)["order_id"] == "1043"


def test_foreign_order_goes_back_to_the_llm_as_an_error(mp):
    res, _ = call(build(mp), "consultar_orden", {"order_id": "2001"})
    msg = last_tool_message(res)
    assert msg.status == "error"
    assert "No encontré la orden 2001" in msg.content


def test_marketplace_down_goes_back_as_an_error_without_inventing(mp):
    down = SimulatedMarketplace(
        faults=Faults(prob_timeout=1.0), retries=RetryPolicy(attempts=2),
        sleep=lambda s: None,
    )
    res, _ = call(build(down), "consultar_orden", {"order_id": "1043"})
    msg = last_tool_message(res)
    assert msg.status == "error"
    assert "no responde" in msg.content


def test_without_seller_id_fails_loudly(mp):
    graph = build(mp)
    msg = AIMessage(content="", tool_calls=[{"name": "consultar_orden", "args": {"order_id": "1043"}, "id": "x"}])
    with pytest.raises(RuntimeError, match="seller_id"):
        graph.invoke({"messages": [msg]}, {"configurable": {"thread_id": "t"}})


# ---------- preguntas_pendientes ----------

def test_seller_pending_questions(mp):
    res, _ = call(build(mp), "preguntas_pendientes", {"limit": 10})
    data = json.loads(last_tool_message(res).content)
    ids = [q["question_id"] for q in data["preguntas"]]
    assert ids == ["Q-502", "Q-503", "Q-501", "Q-505"]
    assert "aviso" in data


# ---------- cancelar_orden ----------

def test_cancel_asks_for_confirmation_before_writing(mp):
    res, _ = call(build(mp), "cancelar_orden", {"order_id": "1043", "motivo": "arrepentido"})
    pause = res["__interrupt__"][0].value
    assert pause["type"] == "cancel_confirmation"
    assert pause["order"]["order_id"] == "1043" and pause["reason"] == "arrepentido"
    assert mp.get_order("S-100", "1043").status == OrderStatus.PAID  # nothing yet


def test_cancel_confirmed(mp):
    graph = build(mp)
    _, config = call(graph, "cancelar_orden", {"order_id": "1043", "motivo": "arrepentido"})
    res = graph.invoke(Command(resume="s"), config)
    data = json.loads(last_tool_message(res).content)
    assert data["resultado"] == "cancelada"
    assert mp.get_order("S-100", "1043").status == OrderStatus.CANCELLED


def test_cancel_not_confirmed_does_not_modify(mp):
    graph = build(mp)
    _, config = call(graph, "cancelar_orden", {"order_id": "1043", "motivo": "arrepentido"})
    res = graph.invoke(Command(resume="n"), config)
    assert json.loads(last_tool_message(res).content)["resultado"] == "no_confirmada"
    assert mp.get_order("S-100", "1043").status == OrderStatus.PAID


def test_cancel_shipped_fails_without_asking_for_confirmation(mp):
    res, _ = call(build(mp), "cancelar_orden", {"order_id": "1045", "motivo": "x"})
    assert "__interrupt__" not in res
    msg = last_tool_message(res)
    assert msg.status == "error" and "shipped" in msg.content


def test_two_parallel_cancellations_are_rejected(mp):
    graph = build(mp)
    config = {"configurable": {"thread_id": "t", "seller_id": "S-100"}}
    msg = AIMessage(content="", tool_calls=[
        {"name": "cancelar_orden", "args": {"order_id": "1043", "motivo": "x"}, "id": "a"},
        {"name": "cancelar_orden", "args": {"order_id": "1044", "motivo": "x"}, "id": "b"},
    ])
    res = graph.invoke({"messages": [msg]}, config)
    assert "__interrupt__" not in res
    errors = [m for m in res["messages"] if isinstance(m, ToolMessage)]
    assert len(errors) == 2 and all(m.status == "error" for m in errors)
    assert mp.get_order("S-100", "1043").status == OrderStatus.PAID


def test_a_parallel_read_with_one_cancellation_is_allowed(mp):
    graph = build(mp)
    config = {"configurable": {"thread_id": "t", "seller_id": "S-100"}}
    msg = AIMessage(content="", tool_calls=[
        {"name": "consultar_orden", "args": {"order_id": "1044"}, "id": "a"},
        {"name": "cancelar_orden", "args": {"order_id": "1043", "motivo": "x"}, "id": "b"},
    ])
    res = graph.invoke({"messages": [msg]}, config)
    assert res["__interrupt__"][0].value["order"]["order_id"] == "1043"


def test_cancel_foreign_order_fails_without_asking_for_confirmation(mp):
    res, _ = call(build(mp), "cancelar_orden", {"order_id": "2001", "motivo": "x"})
    assert "__interrupt__" not in res
    assert last_tool_message(res).status == "error"
    assert mp.get_order("S-200", "2001").status == OrderStatus.PAID
