"""El runner de evals, con modelo falso: verifica la mecánica, no al LLM."""

from agente_soporte.grafo import Agente
from evals.casos import CASOS
from evals.correr import correr_caso
from tests.fakes import ModeloFalso, pide, responde


def caso(nombre):
    return next(c for c in CASOS if c.nombre == nombre)


def fabrica(*guion):
    return lambda mp, tags: Agente(ModeloFalso(messages=iter(guion)), mp, tags=tags)


def test_cancelacion_confirmada_pasa():
    r = correr_caso(caso("cancelar_confirmado"), fabrica(
        pide("cancelar_orden", order_id="1043", motivo="arrepentido"), responde("Cancelada."),
    ))
    assert r.ok, r.chequeos


def test_detecta_la_repregunta_tras_el_no():
    r = correr_caso(caso("cancelar_rechazado"), fabrica(
        pide("cancelar_orden", order_id="1044", motivo="sin stock"),
        responde("¿Confirmás que querés cancelarla?"),
    ))
    assert not r.ok
    assert ("no vuelve a preguntar", False) in r.chequeos


def test_un_error_del_modelo_no_corta_la_corrida():
    r = correr_caso(caso("consulta"), fabrica())  # guion vacío: el modelo falla
    assert r.error and not r.ok


def test_los_nombres_de_caso_son_unicos():
    nombres = [c.nombre for c in CASOS]
    assert len(nombres) == len(set(nombres))


def test_con_observabilidad_registra_eval_ok_y_que_fallo():
    class Obs:
        def __init__(self):
            self.evals, self.turnos = [], []

        def registrar(self, r, confirmacion):
            self.turnos.append(confirmacion)

        def registrar_eval(self, ok, comentario):
            self.evals.append((ok, comentario))

    obs = Obs()
    correr_caso(caso("cancelar_rechazado"), fabrica(
        pide("cancelar_orden", order_id="1044", motivo="sin stock"),
        responde("¿Confirmás que querés cancelarla?"),
    ), obs)
    assert obs.turnos == ["n"]
    assert obs.evals == [(False, "falló: no vuelve a preguntar")]
