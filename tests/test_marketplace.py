import os
import random
import threading

import pytest

from agente_soporte.dominio import (
    EstadoOrden,
    MarketplaceNoDisponible,
    OrdenNoEncontrada,
    TransicionInvalida,
)
from agente_soporte.puertos import MarketplaceClient
from agente_soporte.marketplace import (
    Fallas,
    MarketplaceSimulado,
    PoliticaReintentos,
    TimeoutMarketplace,
    con_reintentos,
)


class Reloj:
    """Registra las esperas en vez de dormir: tests instantáneos."""

    def __init__(self):
        self.esperas: list[float] = []

    def __call__(self, s: float) -> None:
        self.esperas.append(s)


ESQUEMA_TEST = "marketplace_test"  # aparte: los tests no pisan los datos de la app


@pytest.fixture(params=["simulado", "postgres"])
def cliente(request):
    """Fábrica de adaptadores. Cada test de contrato corre contra los DOS:
    si pasan ambos, se pueden intercambiar sin tocar el resto (hexagonal)."""
    if request.param == "postgres":
        if not os.getenv("DATABASE_URL"):
            pytest.skip("sin DATABASE_URL")
        from agente_soporte.marketplace_postgres import MarketplacePostgres
        from agente_soporte.persistencia import pool_postgres

        base = MarketplacePostgres(pool_postgres(), esquema=ESQUEMA_TEST)
        base.crear_tablas()
        base.sembrar()  # cada test arranca con los datos de ejemplo

    def crear(*programadas: str, intentos: int = 3):
        reloj = Reloj()
        kw = dict(fallas=Fallas(programadas=list(programadas)),
                  reintentos=PoliticaReintentos(intentos=intentos), dormir=reloj)
        if request.param == "simulado":
            return MarketplaceSimulado(**kw), reloj
        return MarketplacePostgres(pool_postgres(), esquema=ESQUEMA_TEST, **kw), reloj

    return crear


def test_cumple_el_puerto(cliente):
    mp: MarketplaceClient = cliente()[0]  # chequeo estructural (Protocol)
    assert mp.obtener_orden("S-100", "1043").id == "1043"


# ---------- Aislamiento ----------

def test_orden_de_otro_vendedor_es_no_encontrada(cliente):
    mp, _ = cliente()
    with pytest.raises(OrdenNoEncontrada):
        mp.obtener_orden("S-100", "2001")  # la 2001 es de S-200


def test_ajena_e_inexistente_dan_el_mismo_mensaje(cliente):
    mp, _ = cliente()
    with pytest.raises(OrdenNoEncontrada) as ajena:
        mp.obtener_orden("S-100", "2001")
    with pytest.raises(OrdenNoEncontrada) as inexistente:
        mp.obtener_orden("S-100", "9999")
    assert str(ajena.value).replace("2001", "X") == str(inexistente.value).replace("9999", "X")


def test_no_se_puede_cancelar_una_orden_ajena(cliente):
    mp, _ = cliente()
    with pytest.raises(OrdenNoEncontrada):
        mp.cancelar_orden("S-100", "2001", "test", idempotency_key="k1")
    assert mp.obtener_orden("S-200", "2001").estado == EstadoOrden.PAID


def test_preguntas_solo_del_vendedor_y_sin_respondidas(cliente):
    mp, _ = cliente()
    ids = [p.id for p in mp.preguntas_pendientes("S-100", limit=10)]
    assert "Q-601" not in ids  # de S-200
    assert "Q-504" not in ids  # respondida
    assert ids == ["Q-502", "Q-503", "Q-501", "Q-505"]  # más viejas primero


def test_preguntas_respeta_el_limite(cliente):
    mp, _ = cliente()
    assert len(mp.preguntas_pendientes("S-100", limit=2)) == 2


def test_ordenes_del_periodo_filtra_vendedor_y_fechas(cliente):
    from datetime import datetime, timezone

    mp, _ = cliente()
    diciembre = (datetime(2026, 12, 1, tzinfo=timezone.utc), datetime(2027, 1, 1, tzinfo=timezone.utc))
    ids = sorted(o.id for o in mp.ordenes_del_periodo("S-100", *diciembre))
    assert ids == ["1043", "1044", "1045", "1048", "1049"]  # sin noviembre ni S-200


# ---------- Cancelación ----------

def test_cancelar_orden_pagada(cliente):
    mp, _ = cliente()
    orden = mp.cancelar_orden("S-100", "1043", "arrepentido", idempotency_key="k1")
    assert orden.estado == EstadoOrden.CANCELLED
    assert mp.obtener_orden("S-100", "1043").estado == EstadoOrden.CANCELLED


def test_cancelar_despachada_es_transicion_invalida(cliente):
    mp, _ = cliente()
    with pytest.raises(TransicionInvalida):
        mp.cancelar_orden("S-100", "1045", "test", idempotency_key="k1")


def test_cancelacion_idempotente_si_se_pierde_la_respuesta(cliente):
    # 1er intento: se cancela pero hay timeout al responder.
    # 2do intento (reintento automático): misma key → mismo resultado, sin error.
    mp, _ = cliente("timeout_despues", "ok")
    orden = mp.cancelar_orden("S-100", "1043", "test", idempotency_key="k1")
    assert orden.estado == EstadoOrden.CANCELLED


# ---------- Reintentos ----------

def test_se_recupera_despues_de_fallas_transitorias(cliente):
    mp, reloj = cliente("timeout", "500", "ok")
    assert mp.obtener_orden("S-100", "1043").id == "1043"
    assert len(reloj.esperas) == 2


def test_agotados_los_reintentos_es_marketplace_no_disponible(cliente):
    mp, reloj = cliente("timeout", "500", "timeout")
    with pytest.raises(MarketplaceNoDisponible):
        mp.obtener_orden("S-100", "1043")
    assert len(reloj.esperas) == 2  # espera entre intentos, no después del último


def test_los_errores_de_dominio_no_se_reintentan(cliente):
    mp, reloj = cliente()
    with pytest.raises(OrdenNoEncontrada):
        mp.obtener_orden("S-100", "9999")
    assert reloj.esperas == []


def test_backoff_exponencial():
    reloj = Reloj()
    llamadas = iter([TimeoutMarketplace(), TimeoutMarketplace(), TimeoutMarketplace(), "ok"])

    def fn():
        r = next(llamadas)
        if isinstance(r, Exception):
            raise r
        return r

    politica = PoliticaReintentos(intentos=4, espera_base_s=1.0, factor=2.0)
    assert con_reintentos("op", fn, politica, dormir=reloj, rng=random.Random(0)) == "ok"
    # base 1, 2, 4 con jitter de ±50%: cada espera dentro de su rango
    for espera, base in zip(reloj.esperas, [1, 2, 4]):
        assert 0.5 * base <= espera <= 1.5 * base


def test_las_escrituras_no_tocan_el_archivo():
    # Solo del simulado: cada instancia arranca del JSON.
    mp = MarketplaceSimulado(dormir=lambda s: None)
    mp.cancelar_orden("S-100", "1043", "test", idempotency_key="k1")
    otro = MarketplaceSimulado(dormir=lambda s: None)
    assert otro.obtener_orden("S-100", "1043").estado == EstadoOrden.PAID


# ---------- Solo Postgres ----------

con_postgres = pytest.mark.skipif(not os.getenv("DATABASE_URL"), reason="sin DATABASE_URL")


def _postgres():
    from agente_soporte.marketplace_postgres import MarketplacePostgres
    from agente_soporte.persistencia import pool_postgres

    mp = MarketplacePostgres(pool_postgres(), esquema=ESQUEMA_TEST, dormir=lambda s: None)
    mp.crear_tablas()
    mp.sembrar()
    return mp


@con_postgres
def test_la_cancelacion_sobrevive_otra_instancia():
    mp = _postgres()
    mp.cancelar_orden("S-100", "1043", "test", idempotency_key="k1")
    from agente_soporte.marketplace_postgres import MarketplacePostgres
    from agente_soporte.persistencia import pool_postgres

    otra = MarketplacePostgres(pool_postgres(), esquema=ESQUEMA_TEST)
    assert otra.obtener_orden("S-100", "1043").estado == EstadoOrden.CANCELLED


@con_postgres
def test_el_seed_resetea_los_datos():
    mp = _postgres()
    mp.cancelar_orden("S-100", "1043", "test", idempotency_key="k1")
    mp.sembrar()
    assert mp.obtener_orden("S-100", "1043").estado == EstadoOrden.PAID


@con_postgres
def test_dos_cancelaciones_simultaneas_solo_una_gana():
    # Dos claves distintas = dos pedidos distintos sobre la misma orden.
    # FOR UPDATE serializa: uno cancela, el otro ve "cancelled" y falla.
    mp = _postgres()
    resultados = []

    def cancelar(clave):
        try:
            mp.cancelar_orden("S-100", "1043", "test", idempotency_key=clave)
            resultados.append("ok")
        except TransicionInvalida:
            resultados.append("transicion_invalida")

    hilos = [threading.Thread(target=cancelar, args=(f"k{i}",)) for i in range(2)]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join()
    assert sorted(resultados) == ["ok", "transicion_invalida"]
