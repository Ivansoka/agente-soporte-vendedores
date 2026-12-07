"""Tests de las tools dentro de un grafo mínimo (ToolNode + checkpointer),
porque el interrupt de cancelar_orden solo funciona dentro de un grafo.
Sin LLM: el AIMessage con tool_calls se arma a mano."""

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

from agente_soporte.dominio import EstadoOrden
from agente_soporte.marketplace import Fallas, MarketplaceSimulado, PoliticaReintentos
from agente_soporte.tools import crear_tools

AHORA = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)
_ids = count()


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def armar(mp):
    g = StateGraph(State)
    g.add_node("tools", ToolNode(crear_tools(mp, ahora=lambda: AHORA)))
    g.add_edge(START, "tools")
    g.add_edge("tools", END)
    return g.compile(checkpointer=InMemorySaver())


def llamar(grafo, nombre, args, seller_id="S-100", thread="t"):
    config = {"configurable": {"thread_id": thread, "seller_id": seller_id}}
    msg = AIMessage(content="", tool_calls=[{"name": nombre, "args": args, "id": f"call-{next(_ids)}"}])
    return grafo.invoke({"messages": [msg]}, config), config


def ultimo_tool_message(resultado) -> ToolMessage:
    msg = resultado["messages"][-1]
    assert isinstance(msg, ToolMessage)
    return msg


# ---------- Esquemas: lo que ve el LLM ----------

def test_el_llm_no_ve_seller_id_ni_config(mp):
    for t in crear_tools(mp):
        expuestos = set(t.tool_call_schema.model_json_schema()["properties"])
        assert not expuestos & {"seller_id", "config", "tool_call_id", "state"}, t.name


# ---------- consultar_orden ----------

def test_consultar_orden_propia(mp):
    res, _ = llamar(armar(mp), "consultar_orden", {"order_id": "1043"})
    msg = ultimo_tool_message(res)
    assert msg.status == "success"
    data = json.loads(msg.content)
    assert data["estado"] == "paid" and data["cancelable"] is True


def test_consultar_acepta_numeral(mp):
    res, _ = llamar(armar(mp), "consultar_orden", {"order_id": " #1043 "})
    assert json.loads(ultimo_tool_message(res).content)["order_id"] == "1043"


def test_consultar_orden_ajena_vuelve_como_error_al_llm(mp):
    res, _ = llamar(armar(mp), "consultar_orden", {"order_id": "2001"})
    msg = ultimo_tool_message(res)
    assert msg.status == "error"
    assert "No encontré la orden 2001" in msg.content


def test_marketplace_caido_vuelve_como_error_sin_inventar(mp):
    caido = MarketplaceSimulado(
        fallas=Fallas(prob_timeout=1.0), reintentos=PoliticaReintentos(intentos=2),
        dormir=lambda s: None,
    )
    res, _ = llamar(armar(caido), "consultar_orden", {"order_id": "1043"})
    msg = ultimo_tool_message(res)
    assert msg.status == "error"
    assert "no responde" in msg.content


def test_sin_seller_id_falla_fuerte(mp):
    grafo = armar(mp)
    msg = AIMessage(content="", tool_calls=[{"name": "consultar_orden", "args": {"order_id": "1043"}, "id": "x"}])
    with pytest.raises(RuntimeError, match="seller_id"):
        grafo.invoke({"messages": [msg]}, {"configurable": {"thread_id": "t"}})


# ---------- preguntas_pendientes ----------

def test_preguntas_pendientes_del_vendedor(mp):
    res, _ = llamar(armar(mp), "preguntas_pendientes", {"limit": 10})
    data = json.loads(ultimo_tool_message(res).content)
    ids = [p["question_id"] for p in data["preguntas"]]
    assert ids == ["Q-502", "Q-503", "Q-501", "Q-505"]
    assert "aviso" in data


# ---------- cancelar_orden ----------

def test_cancelar_pide_confirmacion_antes_de_escribir(mp):
    res, _ = llamar(armar(mp), "cancelar_orden", {"order_id": "1043", "motivo": "arrepentido"})
    pausa = res["__interrupt__"][0].value
    assert pausa["tipo"] == "confirmar_cancelacion"
    assert pausa["orden"]["order_id"] == "1043"
    assert mp.obtener_orden("S-100", "1043").estado == EstadoOrden.PAID  # todavía nada


def test_cancelar_confirmado(mp):
    grafo = armar(mp)
    _, config = llamar(grafo, "cancelar_orden", {"order_id": "1043", "motivo": "arrepentido"})
    res = grafo.invoke(Command(resume="s"), config)
    data = json.loads(ultimo_tool_message(res).content)
    assert data["resultado"] == "cancelada"
    assert mp.obtener_orden("S-100", "1043").estado == EstadoOrden.CANCELLED


def test_cancelar_no_confirmado_no_modifica(mp):
    grafo = armar(mp)
    _, config = llamar(grafo, "cancelar_orden", {"order_id": "1043", "motivo": "arrepentido"})
    res = grafo.invoke(Command(resume="n"), config)
    assert json.loads(ultimo_tool_message(res).content)["resultado"] == "no_confirmada"
    assert mp.obtener_orden("S-100", "1043").estado == EstadoOrden.PAID


def test_cancelar_despachada_falla_sin_pedir_confirmacion(mp):
    res, _ = llamar(armar(mp), "cancelar_orden", {"order_id": "1045", "motivo": "x"})
    assert "__interrupt__" not in res
    msg = ultimo_tool_message(res)
    assert msg.status == "error" and "shipped" in msg.content


def test_dos_cancelaciones_en_paralelo_se_rechazan(mp):
    grafo = armar(mp)
    config = {"configurable": {"thread_id": "t", "seller_id": "S-100"}}
    msg = AIMessage(content="", tool_calls=[
        {"name": "cancelar_orden", "args": {"order_id": "1043", "motivo": "x"}, "id": "a"},
        {"name": "cancelar_orden", "args": {"order_id": "1044", "motivo": "x"}, "id": "b"},
    ])
    res = grafo.invoke({"messages": [msg]}, config)
    assert "__interrupt__" not in res
    errores = [m for m in res["messages"] if isinstance(m, ToolMessage)]
    assert len(errores) == 2 and all(m.status == "error" for m in errores)
    assert mp.obtener_orden("S-100", "1043").estado == EstadoOrden.PAID


def test_lectura_en_paralelo_con_una_cancelacion_esta_permitida(mp):
    grafo = armar(mp)
    config = {"configurable": {"thread_id": "t", "seller_id": "S-100"}}
    msg = AIMessage(content="", tool_calls=[
        {"name": "consultar_orden", "args": {"order_id": "1044"}, "id": "a"},
        {"name": "cancelar_orden", "args": {"order_id": "1043", "motivo": "x"}, "id": "b"},
    ])
    res = grafo.invoke({"messages": [msg]}, config)
    assert res["__interrupt__"][0].value["orden"]["order_id"] == "1043"


def test_cancelar_orden_ajena_falla_sin_pedir_confirmacion(mp):
    res, _ = llamar(armar(mp), "cancelar_orden", {"order_id": "2001", "motivo": "x"})
    assert "__interrupt__" not in res
    assert ultimo_tool_message(res).status == "error"
    assert mp.obtener_orden("S-200", "2001").estado == EstadoOrden.PAID
