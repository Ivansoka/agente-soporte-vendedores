"""Tests del grafo con un modelo FALSO: respuestas guionadas, sin API.
Verifican el diseño (enrutamiento, confirmación, límite de vueltas, errores),
no el comportamiento de Claude: eso lo miden los evals."""

from langchain_core.messages import AIMessage, ToolMessage

from agente_soporte.dominio import EstadoOrden
from agente_soporte.grafo import Agente, ConfirmacionPendiente, Respuesta
from tests.fakes import ModeloFalso, pide, responde


def agente(mp, *guion, max_vueltas=5) -> Agente:
    return Agente(ModeloFalso(messages=iter(guion)), mp, max_vueltas=max_vueltas)


def mensajes(ag: Agente, thread="t1", seller="S-100"):
    cfg = {"configurable": {"thread_id": f"{seller}:{thread}", "seller_id": seller}}
    return ag.grafo.get_state(cfg).values["messages"]


# ---------- Enrutamiento ----------

def test_sin_tool_calls_termina(mp):
    ag = agente(mp, responde("Hola, ¿en qué te ayudo?"))
    r = ag.run_turn("S-100", "t1", "hola")
    assert isinstance(r, Respuesta)
    assert r.texto == "Hola, ¿en qué te ayudo?" and r.tools == []


def test_tool_y_vuelve_al_llm(mp):
    ag = agente(mp, pide("consultar_orden", order_id="1043"), responde("Está pagada."))
    r = ag.run_turn("S-100", "t1", "¿qué pasa con la 1043?")
    assert r.texto == "Está pagada."
    assert r.tools == [{"name": "consultar_orden", "args": {"order_id": "1043"}}]
    tool_msg = [m for m in mensajes(ag) if isinstance(m, ToolMessage)][0]
    assert '"estado": "paid"' in tool_msg.content


def test_error_de_tool_vuelve_al_llm_y_no_rompe(mp):
    ag = agente(mp, pide("consultar_orden", order_id="2001"), responde("No la encontré."))
    r = ag.run_turn("S-100", "t1", "¿y la 2001?")
    assert r.texto == "No la encontré."
    tool_msg = [m for m in mensajes(ag) if isinstance(m, ToolMessage)][0]
    assert tool_msg.status == "error"
    assert r.errores_tools == 1
    assert r.rechazos_regla == 1  # orden ajena/inexistente: regla, no falla


def test_el_seller_id_lo_pone_el_sistema(mp):
    # El mismo pedido, con otro vendedor en la sesión, sí ve la 2001.
    ag = agente(mp, pide("consultar_orden", order_id="2001"), responde("ok"))
    ag.run_turn("S-200", "t1", "¿y la 2001?")
    tool_msg = [m for m in mensajes(ag, seller="S-200") if isinstance(m, ToolMessage)][0]
    assert tool_msg.status == "success"


# ---------- Confirmación (interrupt) ----------

def test_cancelar_pausa_y_confirma(mp):
    ag = agente(mp, pide("cancelar_orden", order_id="1043", motivo="arrepentido"),
                responde("Listo, cancelada."))
    r = ag.run_turn("S-100", "t1", "cancelá la 1043")
    assert isinstance(r, ConfirmacionPendiente)
    assert r.datos["orden"]["order_id"] == "1043"
    assert mp.obtener_orden("S-100", "1043").estado == EstadoOrden.PAID

    r = ag.resume("S-100", "t1", "s")
    assert isinstance(r, Respuesta) and r.texto == "Listo, cancelada."
    assert mp.obtener_orden("S-100", "1043").estado == EstadoOrden.CANCELLED


def test_cancelar_rechazado_no_modifica(mp):
    ag = agente(mp, pide("cancelar_orden", order_id="1043", motivo="x"),
                responde("Ok, no la cancelo."))
    ag.run_turn("S-100", "t1", "cancelá la 1043")
    r = ag.resume("S-100", "t1", "n")
    assert r.texto == "Ok, no la cancelo."
    assert mp.obtener_orden("S-100", "1043").estado == EstadoOrden.PAID


def test_mensaje_nuevo_con_confirmacion_pendiente_repite_la_pregunta(mp):
    ag = agente(mp, pide("cancelar_orden", order_id="1043", motivo="x"))
    ag.run_turn("S-100", "t1", "cancelá la 1043")
    r = ag.run_turn("S-100", "t1", "otra cosa")
    assert isinstance(r, ConfirmacionPendiente)


# ---------- Límite de vueltas → derivar ----------

def test_supera_el_limite_y_deriva(mp):
    guion = [pide("consultar_orden", order_id="1043") for _ in range(4)]
    ag = agente(mp, *guion, max_vueltas=3)
    r = ag.run_turn("S-100", "t1", "algo raro")
    assert r.derivado and "TCK-" in r.texto
    assert len([t for t in r.tools if t["name"] == "consultar_orden"]) == 4


def test_despues_de_derivar_el_historial_queda_valido(mp):
    # Todo tool_call tiene su ToolMessage (si no, la API real rechaza el próximo turno).
    guion = [pide("consultar_orden", order_id="1043") for _ in range(4)] + [responde("sigo")]
    ag = agente(mp, *guion, max_vueltas=3)
    ag.run_turn("S-100", "t1", "algo raro")
    msgs = mensajes(ag)
    pedidos = {tc["id"] for m in msgs if isinstance(m, AIMessage) for tc in m.tool_calls}
    respondidos = {m.tool_call_id for m in msgs if isinstance(m, ToolMessage)}
    assert pedidos == respondidos
    assert ag.run_turn("S-100", "t1", "¿y ahora?").texto == "sigo"


def test_las_vueltas_se_cuentan_por_turno(mp):
    # 3 vueltas en un turno + 3 en el siguiente no derivan con límite 3.
    guion = []
    for _ in range(2):
        guion += [pide("consultar_orden", order_id="1043") for _ in range(3)] + [responde("ok")]
    ag = agente(mp, *guion, max_vueltas=3)
    assert not ag.run_turn("S-100", "t1", "uno").derivado
    assert not ag.run_turn("S-100", "t1", "dos").derivado


# ---------- Respuesta vacía ----------

def test_respuesta_vacia_da_mensaje_claro(mp):
    ag = agente(mp, AIMessage(content=""))
    r = ag.run_turn("S-100", "t1", "hola")
    assert r.texto.startswith("No pude generar una respuesta")
    assert r.sin_texto == "vacia"


def test_rechazo_del_modelo_queda_registrado(mp):
    ag = agente(mp, AIMessage(content="", response_metadata={"stop_reason": "refusal"}))
    r = ag.run_turn("S-100", "t1", "algo")
    assert r.sin_texto == "refusal"


def test_respuesta_normal_no_marca_sin_texto(mp):
    ag = agente(mp, responde("hola"))
    assert ag.run_turn("S-100", "t1", "hola").sin_texto is None


# ---------- Memoria por conversación ----------

def test_cada_thread_tiene_su_historial(mp):
    ag = agente(mp, responde("a"), responde("b"))
    ag.run_turn("S-100", "t1", "hola")
    ag.run_turn("S-100", "t2", "chau")
    assert len(mensajes(ag, thread="t1")) == 2
    assert len(mensajes(ag, thread="t2")) == 2


def test_la_config_lleva_sesion_y_vendedor_para_langfuse(mp):
    cfg = agente(mp)._config("S-100", "t9")
    assert cfg["metadata"] == {"langfuse_session_id": "t9", "langfuse_user_id": "S-100"}


# ---------- Modelo de respaldo ----------

class ModeloCaido(ModeloFalso):
    def _generate(self, *a, **kw):
        raise ConnectionError("503 UNAVAILABLE")


def test_si_el_modelo_falla_responde_el_primer_respaldo_que_funcione(mp):
    ag = Agente(ModeloCaido(messages=iter([])), mp,
                respaldos=[ModeloCaido(messages=iter([])),  # el 1er respaldo también cae
                           ModeloFalso(messages=iter([responde("Respondo yo.")]))])
    assert ag.run_turn("S-100", "t1", "hola").texto == "Respondo yo."


def test_sin_respaldo_el_error_sube(mp):
    import pytest

    ag = Agente(ModeloCaido(messages=iter([])), mp)
    with pytest.raises(ConnectionError):
        ag.run_turn("S-100", "t1", "hola")


# ---------- Conversación que se cortó por un error inesperado ----------

def test_error_inesperado_en_tool_no_rompe_la_conversacion():
    from langchain_core.messages import AIMessage, ToolMessage
    import pytest

    from agente_soporte.marketplace import MarketplaceSimulado

    class MPRoto(MarketplaceSimulado):
        roto = True

        def obtener_orden(self, *a):
            if self.roto:
                raise ValueError("bug inesperado")
            return super().obtener_orden(*a)

    mp = MPRoto(dormir=lambda s: None)
    ag = Agente(ModeloFalso(messages=iter([
        pide("consultar_orden", order_id="1043"), responde("Ahora sí."),
    ])), mp)
    with pytest.raises(ValueError):
        ag.run_turn("S-100", "t1", "¿y la 1043?")
    mp.roto = False

    assert ag.run_turn("S-100", "t1", "probá de nuevo").texto == "Ahora sí."
    msgs = ag.grafo.get_state(ag._config("S-100", "t1")).values["messages"]
    pedido = next(m for m in msgs if isinstance(m, AIMessage) and m.tool_calls)
    cierre = next(m for m in msgs if isinstance(m, ToolMessage))
    assert cierre.tool_call_id == pedido.tool_calls[0]["id"] and cierre.status == "error"


def test_respuesta_dice_si_la_busqueda_de_politicas_encontro_algo(mp):
    from agente_soporte.politicas import BuscadorPoliticas
    from tests.fakes import EmbeddingsFalsos

    pol = BuscadorPoliticas(EmbeddingsFalsos(), umbral=2.0)  # umbral imposible: nunca encuentra
    ag = Agente(ModeloFalso(messages=iter([pide("buscar_politica", consulta="comisiones"),
                                           responde("No tengo esa información.")])),
                mp, politicas=pol)
    assert ag.run_turn("S-100", "t1", "¿comisiones?").politica == "sin_politica"
    ag2 = Agente(ModeloFalso(messages=iter([responde("Hola.")])), mp)
    assert ag2.run_turn("S-100", "t2", "hola").politica is None
