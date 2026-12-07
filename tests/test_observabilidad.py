"""Observabilidad con un cliente de Langfuse falso: sin red ni claves."""

from agente_soporte.grafo import Respuesta
from agente_soporte.observabilidad import Observabilidad


class ClienteFalso:
    def __init__(self, falla=False):
        self.scores, self.falla, self.flusheado = [], falla, False

    def create_score(self, **kw):
        if self.falla:
            raise ConnectionError("langfuse caído")
        self.scores.append(kw)

    def flush(self):
        self.flusheado = True


class HandlerFalso:
    def __init__(self, trace_id="tr-1"):
        self.last_trace_id = trace_id


def scores(obs_cliente):
    return {s["name"]: s["value"] for s in obs_cliente.scores}


def test_respuesta_normal_registra_derivado_y_errores():
    c = ClienteFalso()
    Observabilidad(c, HandlerFalso()).registrar(Respuesta("ok", errores_tools=1))
    assert scores(c) == {"derivado": 0, "errores_tools": 1, "rechazos_regla": 0}
    assert all(s["trace_id"] == "tr-1" for s in c.scores)


def test_derivado_y_sin_texto():
    c = ClienteFalso()
    Observabilidad(c, HandlerFalso()).registrar(
        Respuesta("...", derivado=True, sin_texto="refusal")
    )
    assert scores(c) == {"derivado": 1, "errores_tools": 0, "rechazos_regla": 0, "sin_texto": "refusal"}


def test_cancelacion_confirmada_y_rechazada():
    for respuesta, esperado in [("s", "confirmada"), ("n", "rechazada")]:
        c = ClienteFalso()
        Observabilidad(c, HandlerFalso()).registrar(Respuesta("ok"), confirmacion=respuesta)
        assert scores(c)["cancelacion"] == esperado


def test_sin_traza_no_registra_nada():
    c = ClienteFalso()
    Observabilidad(c, HandlerFalso(trace_id=None)).registrar(Respuesta("ok"))
    assert c.scores == []


def test_si_langfuse_falla_el_agente_sigue():
    Observabilidad(ClienteFalso(falla=True), HandlerFalso()).registrar(Respuesta("ok"))


def test_sin_claves_no_hay_observabilidad(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    assert Observabilidad.desde_env() is None


def test_registra_el_resultado_del_eval_con_comentario():
    c = ClienteFalso()
    Observabilidad(c, HandlerFalso()).registrar_eval(False, "falló: no vuelve a preguntar")
    assert c.scores[0]["name"] == "eval_ok" and c.scores[0]["value"] == 0
    assert c.scores[0]["comment"] == "falló: no vuelve a preguntar"
