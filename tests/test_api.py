"""API HTTP de punta a punta con el modelo falso."""

import pytest
from fastapi.testclient import TestClient

from agente_soporte.api import claves_desde_env, crear_app, hash_clave
from agente_soporte.dominio import EstadoOrden
from agente_soporte.grafo import Agente
from agente_soporte.marketplace import MarketplaceSimulado
from tests.fakes import ModeloFalso, pide, responde

S100 = {"Authorization": "Bearer clave-100"}
S200 = {"Authorization": "Bearer clave-200"}


class Observador:
    def __init__(self):
        self.registros = []

    def registrar(self, resultado, confirmacion, handler=None):
        self.registros.append((resultado.texto, confirmacion))


def cliente(guion):
    mp = MarketplaceSimulado(dormir=lambda s: None)
    agente = Agente(ModeloFalso(messages=iter(guion)), mp)
    obs = Observador()
    claves = {hash_clave("clave-100"): "S-100", hash_clave("clave-200"): "S-200"}
    return TestClient(crear_app(agente, claves, obs)), mp, obs


def test_sin_clave_o_clave_invalida_es_401():
    c, _, _ = cliente([])
    assert c.get("/health").status_code == 200  # sin auth
    assert c.post("/conversaciones").status_code == 401
    assert c.post("/conversaciones", headers={"Authorization": "Bearer otra"}).status_code == 401


def test_consulta():
    c, _, obs = cliente([pide("consultar_orden", order_id="1043"), responde("Está pagada.")])
    tid = c.post("/conversaciones", headers=S100).json()["thread_id"]
    r = c.post(f"/conversaciones/{tid}/mensajes", json={"texto": "¿y la 1043?"}, headers=S100)
    assert r.status_code == 200
    assert r.json() | {"tokens": {}} == {
        "tipo": "respuesta", "texto": "Está pagada.", "derivado": False,
        "orden": None, "motivo": None, "tools": ["consultar_orden"], "tokens": {},
    }
    assert obs.registros == [("Está pagada.", None)]


def test_cancelacion_con_confirmacion():
    c, mp, obs = cliente([pide("cancelar_orden", order_id="1043", motivo="sin stock"),
                          responde("Cancelada.")])
    r = c.post("/conversaciones/t1/mensajes", json={"texto": "cancelá la 1043"}, headers=S100).json()
    assert r["tipo"] == "confirmacion" and r["orden"]["order_id"] == "1043"
    assert mp.obtener_orden("S-100", "1043").estado == EstadoOrden.PAID  # todavía no

    # Un mensaje de texto NO confirma: vuelve a pedir la confirmación.
    r = c.post("/conversaciones/t1/mensajes", json={"texto": "sí"}, headers=S100).json()
    assert r["tipo"] == "confirmacion"

    r = c.post("/conversaciones/t1/confirmacion", json={"confirmar": True}, headers=S100).json()
    assert r["tipo"] == "respuesta" and r["texto"] == "Cancelada."
    assert mp.obtener_orden("S-100", "1043").estado == EstadoOrden.CANCELLED
    assert obs.registros == [("Cancelada.", "s")]


def test_confirmar_sin_nada_pendiente_es_409():
    c, _, _ = cliente([])
    r = c.post("/conversaciones/t1/confirmacion", json={"confirmar": True}, headers=S100)
    assert r.status_code == 409


def test_otro_vendedor_no_puede_confirmar_aunque_sepa_el_thread():
    c, mp, _ = cliente([pide("cancelar_orden", order_id="1043", motivo="x")])
    c.post("/conversaciones/t1/mensajes", json={"texto": "cancelá la 1043"}, headers=S100)
    r = c.post("/conversaciones/t1/confirmacion", json={"confirmar": True}, headers=S200)
    assert r.status_code == 409  # para S-200 esa conversación no existe
    assert mp.obtener_orden("S-100", "1043").estado == EstadoOrden.PAID


def test_el_seller_del_body_se_ignora():
    c, _, _ = cliente([pide("consultar_orden", order_id="2001"), responde("No la encontré.")])
    r = c.post("/conversaciones/t1/mensajes", headers=S100,
               json={"texto": "¿y la 2001?", "seller_id": "S-200"}).json()
    assert r["texto"] == "No la encontré."  # sigue siendo S-100


def test_modelo_caido_es_503_y_el_servidor_sigue():
    c, _, _ = cliente([])  # el guion vacío hace fallar al modelo falso
    r = c.post("/conversaciones/t1/mensajes", json={"texto": "hola"}, headers=S100)
    assert r.status_code == 503 and "Probá de nuevo" in r.json()["detail"]
    assert c.get("/health").status_code == 200


def test_validaciones():
    c, _, _ = cliente([])
    assert c.post("/conversaciones/t1/mensajes", json={"texto": ""}, headers=S100).status_code == 422
    assert c.post("/conversaciones/a%20b/mensajes", json={"texto": "x"}, headers=S100).status_code == 422


def test_claves_desde_env(monkeypatch):
    from agente_soporte.modelos import ErrorConfiguracion

    monkeypatch.setenv("API_KEYS", f"S-100:{hash_clave('k')}, S-200:{hash_clave('j')}")
    assert claves_desde_env() == {hash_clave("k"): "S-100", hash_clave("j"): "S-200"}
    monkeypatch.setenv("API_KEYS", "S-100:corta")
    with pytest.raises(ErrorConfiguracion):
        claves_desde_env()


# ---------- Concurrencia y límites ----------

import threading

from langchain_core.callbacks import BaseCallbackHandler


class HandlerFalso(BaseCallbackHandler):
    """Como el de Langfuse: anota la traza (run_id raíz) del turno que vio."""

    def __init__(self):
        self.last_trace_id = None

    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, **kw):
        if parent_run_id is None:
            self.last_trace_id = str(run_id)


class ObservadorPorPedido:
    def __init__(self):
        self.handlers, self.registros = [], []

    def nuevo_handler(self):
        h = HandlerFalso()
        self.handlers.append(h)
        return h

    def registrar(self, resultado, confirmacion, handler=None):
        self.registros.append((resultado.texto, handler.last_trace_id))


def test_cada_pedido_registra_en_su_propia_traza():
    mp = MarketplaceSimulado(dormir=lambda s: None)
    obs = ObservadorPorPedido()
    agente = Agente(ModeloFalso(messages=iter([responde("uno"), responde("dos")])), mp)
    c = TestClient(crear_app(agente, {hash_clave("clave-100"): "S-100"}, obs))
    c.post("/conversaciones/a/mensajes", json={"texto": "1"}, headers=S100)
    c.post("/conversaciones/b/mensajes", json={"texto": "2"}, headers=S100)
    trazas = [t for _, t in obs.registros]
    assert len(obs.handlers) == 2 and None not in trazas and trazas[0] != trazas[1]
    assert trazas == [h.last_trace_id for h in obs.handlers]


class AgenteLento:
    """run_turn queda bloqueado hasta que el test lo suelte."""

    def __init__(self):
        self.adentro, self.soltar = threading.Event(), threading.Event()

    def run_turn(self, seller, thread, texto, callbacks=None):
        from agente_soporte.grafo import Respuesta

        self.adentro.set()
        self.soltar.wait(5)
        return Respuesta(texto="listo")


def test_un_turno_a_la_vez_por_conversacion():
    agente = AgenteLento()
    c = TestClient(crear_app(agente, {hash_clave("clave-100"): "S-100"}))
    primero = {}
    hilo = threading.Thread(target=lambda: primero.update(
        r=c.post("/conversaciones/t1/mensajes", json={"texto": "1"}, headers=S100)))
    hilo.start()
    assert agente.adentro.wait(5)
    # Misma conversación mientras la primera está en curso → 409.
    r = c.post("/conversaciones/t1/mensajes", json={"texto": "2"}, headers=S100)
    assert r.status_code == 409
    agente.soltar.set()
    hilo.join(5)
    assert primero["r"].status_code == 200
    # Terminada la primera, la conversación se libera.
    assert c.post("/conversaciones/t1/mensajes", json={"texto": "3"}, headers=S100).status_code == 200


def test_otra_conversacion_no_espera():
    agente = AgenteLento()
    c = TestClient(crear_app(agente, {hash_clave("clave-100"): "S-100"}))
    hilo = threading.Thread(target=lambda: c.post(
        "/conversaciones/t1/mensajes", json={"texto": "1"}, headers=S100))
    hilo.start()
    assert agente.adentro.wait(5)
    agente.soltar.set()  # t2 no está bloqueada por t1
    assert c.post("/conversaciones/t2/mensajes", json={"texto": "2"}, headers=S100).status_code == 200
    hilo.join(5)


def test_rate_limit_por_vendedor():
    from agente_soporte.grafo import Respuesta

    class AgenteRapido:
        def run_turn(self, *a, callbacks=None):
            return Respuesta(texto="ok")

    ahora = [1000.0]
    claves = {hash_clave("clave-100"): "S-100", hash_clave("clave-200"): "S-200"}
    c = TestClient(crear_app(AgenteRapido(), claves, limite_por_minuto=2, reloj=lambda: ahora[0]))
    enviar = lambda h: c.post("/conversaciones/t/mensajes", json={"texto": "x"}, headers=h)
    assert [enviar(S100).status_code for _ in range(2)] == [200, 200]
    r = enviar(S100)
    assert r.status_code == 429 and r.headers["Retry-After"] == "60"
    assert enviar(S200).status_code == 200  # el límite es por vendedor
    ahora[0] += 61  # pasó la ventana
    assert enviar(S100).status_code == 200


def test_el_front_se_sirve_sin_auth_y_con_csp():
    c, _, _ = cliente([])
    r = c.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "Soporte para vendedores" in r.text
    assert "connect-src 'self'" in r.headers["content-security-policy"]
    assert "https://" not in r.text  # nada externo: ni CDNs ni fuentes


def test_un_409_no_gasta_cupo_del_rate_limit():
    agente = AgenteLento()
    c = TestClient(crear_app(agente, {hash_clave("clave-100"): "S-100"}, limite_por_minuto=2))
    hilo = threading.Thread(target=lambda: c.post(
        "/conversaciones/t1/mensajes", json={"texto": "1"}, headers=S100))
    hilo.start()  # usa el 1er lugar del cupo
    assert agente.adentro.wait(5)
    for _ in range(3):  # reintentos mientras espera: 409 y no cuentan
        assert c.post("/conversaciones/t1/mensajes", json={"texto": "x"}, headers=S100).status_code == 409
    agente.soltar.set()
    hilo.join(5)
    assert c.post("/conversaciones/t2/mensajes", json={"texto": "2"}, headers=S100).status_code == 200
    assert c.post("/conversaciones/t3/mensajes", json={"texto": "3"}, headers=S100).status_code == 429


def test_health_verifica_las_dependencias():
    from agente_soporte.grafo import Respuesta

    def caida():
        raise ConnectionError("sin base")

    claves = {hash_clave("clave-100"): "S-100"}
    sano = TestClient(crear_app(object(), claves, chequeos={"postgres": lambda: None}))
    assert sano.get("/health").json() == {"ok": True, "postgres": "ok"}
    roto = TestClient(crear_app(object(), claves, chequeos={"postgres": caida}))
    r = roto.get("/health")
    assert r.status_code == 503 and r.json() == {"ok": False, "postgres": "caído"}


def test_las_tareas_de_arranque_corren_al_iniciar():
    listo = threading.Event()
    app = crear_app(object(), {}, al_arrancar=[listo.set])
    with TestClient(app):  # dispara el lifespan
        assert listo.wait(2)
