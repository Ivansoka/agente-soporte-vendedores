"""Memoria en Postgres. Corren solo si hay DATABASE_URL (docker compose la
define); sin base, se saltean y el resto de la suite sigue sin red."""

import os
import uuid

import pytest

from agente_soporte.grafo import Agente
from agente_soporte.marketplace import MarketplaceSimulado
from agente_soporte.modelos import ErrorConfiguracion
from agente_soporte.persistencia import crear_checkpointer
from tests.fakes import ModeloFalso, pide, responde

con_postgres = pytest.mark.skipif(not os.getenv("DATABASE_URL"), reason="sin DATABASE_URL")


def agente(checkpointer, *guion):
    mp = MarketplaceSimulado(dormir=lambda s: None)
    return Agente(ModeloFalso(messages=iter(guion)), mp, checkpointer=checkpointer)


def historial(ag, seller, thread):
    cfg = {"configurable": {"thread_id": f"{seller}:{thread}", "seller_id": seller}}
    return ag.grafo.get_state(cfg).values.get("messages", [])


def test_sin_database_url_usa_memoria(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert type(crear_checkpointer()).__name__ == "InMemorySaver"


def test_base_inalcanzable_falla_al_arrancar(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://x:x@127.0.0.1:1/x?connect_timeout=1")
    with pytest.raises(ErrorConfiguracion, match="Postgres"):
        crear_checkpointer()


@con_postgres
def test_la_conversacion_sobrevive_un_reinicio():
    thread = uuid.uuid4().hex[:8]
    primero = agente(crear_checkpointer(), responde("Hola, soy el agente."))
    primero.run_turn("S-100", thread, "hola")
    # "Reinicio": otra instancia, otro checkpointer, misma base.
    segundo = agente(crear_checkpointer())
    textos = [m.content for m in historial(segundo, "S-100", thread)]
    assert textos == ["hola", "Hola, soy el agente."]


@con_postgres
def test_una_confirmacion_pendiente_sobrevive_un_reinicio():
    thread = uuid.uuid4().hex[:8]
    primero = agente(crear_checkpointer(), pide("cancelar_orden", order_id="1043", motivo="x"))
    primero.run_turn("S-100", thread, "cancelá la 1043")
    segundo = agente(crear_checkpointer())
    r = segundo.run_turn("S-100", thread, "¿y?")  # vuelve a preguntar lo pendiente
    assert type(r).__name__ == "ConfirmacionPendiente"


@con_postgres
def test_otro_vendedor_no_ve_la_conversacion_aunque_sepa_el_id():
    thread = uuid.uuid4().hex[:8]
    ag = agente(crear_checkpointer(), responde("Tu orden 1043 está pagada."))
    ag.run_turn("S-100", thread, "¿y la 1043?")
    assert historial(ag, "S-200", thread) == []


def test_base_caida_cierra_el_pool(monkeypatch):
    import pytest

    from agente_soporte.modelos import ErrorConfiguracion
    from agente_soporte.persistencia import _pool

    cerrados = []
    import psycopg_pool

    original = psycopg_pool.ConnectionPool.close
    monkeypatch.setattr(psycopg_pool.ConnectionPool, "close",
                        lambda self, *a, **k: (cerrados.append(1), original(self, *a, **k)))
    with pytest.raises(ErrorConfiguracion):
        _pool("postgresql://nadie:nada@127.0.0.1:1/nada")
    assert cerrados
