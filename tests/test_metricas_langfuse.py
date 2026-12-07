"""Reporte de métricas: cálculo puro y lectura de Langfuse con un cliente falso."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from agente_soporte.metricas import Turno, calcular, leer_turnos

PRINCIPAL = "gemini-3.5-flash-lite"


def turno(i, segundos=5.0, modelos=(PRINCIPAL,), costo=0.001, **scores):
    base = {"derivado": False, "errores_tools": 0, "rechazos_regla": 0}
    return Turno(f"t{i}", "s1", segundos, costo, set(modelos), base | scores)


def por_nombre(metricas):
    return {m.nombre: m for m in metricas}


def test_calcula_tasas_y_percentiles():
    turnos = [
        turno(1, 2), turno(2, 4), turno(3, 6, derivado=True),
        turno(4, 8, errores_tools=1), turno(11, 3, errores_tools=1, rechazos_regla=1), turno(5, 40, modelos=("gemini-3.1-flash-lite",)),
        turno(6, 3, politica="encontrada"), turno(7, 3, politica="sin_politica"),
        turno(8, 3, cancelacion="confirmada"), turno(9, 3, cancelacion="rechazada"),
        turno(10, 3, sin_texto="vacia"),
    ]
    m = por_nombre(calcular(turnos, PRINCIPAL))
    assert m["Derivación a humano"].valor == pytest.approx(1 / 11)
    # El rechazo por regla (orden ajena) NO es error técnico: se informa aparte.
    assert m["Turnos con error técnico de tools"].valor == pytest.approx(1 / 11)
    assert m["Turnos con rechazo por regla de negocio"].valor == pytest.approx(1 / 11)
    assert m["Turnos con rechazo por regla de negocio"].cumple is None  # informativa
    assert m["Turnos atendidos por el respaldo"].valor == pytest.approx(1 / 11)
    assert m["Búsquedas de políticas sin respuesta"].valor == 0.5
    assert m["Búsquedas de políticas sin respuesta"].muestra == 2
    assert m["Cancelaciones rechazadas por el vendedor"].valor == 0.5
    assert m["Respuestas sin texto"].valor == pytest.approx(1 / 11)
    # 11 - derivado - error técnico - sin texto (el rechazo por regla cuenta como resuelto)
    assert m["Resueltos sin humano (aprox.)"].valor == pytest.approx(8 / 11)
    assert m["Latencia p50 por turno"].valor == 3.0
    assert m["Costo promedio por turno (USD)"].valor == pytest.approx(0.001)


def test_sin_datos_no_divide_por_cero():
    m = por_nombre(calcular([], PRINCIPAL))
    assert all(x.valor is None and x.cumple is None for x in m.values())


def test_con_muestra_chica_no_alerta():
    m = por_nombre(calcular([turno(1, cancelacion="rechazada")] * 7, PRINCIPAL))
    canc = m["Cancelaciones rechazadas por el vendedor"]
    assert canc.valor == 1.0 and canc.muestra_chica and canc.cumple is None
    m = por_nombre(calcular([turno(1, cancelacion="rechazada")] * 20, PRINCIPAL))
    assert m["Cancelaciones rechazadas por el vendedor"].cumple is False  # con 20 sí alerta


def test_evals():
    turnos = [turno(i, eval_ok=i != 0) for i in range(20)]
    m = por_nombre(calcular(turnos, PRINCIPAL, evals=True))
    assert m["Evals OK"].valor == pytest.approx(19 / 20) and m["Evals OK"].cumple is False
    # En evals hay un caso que rechaza a propósito: esa métrica no aplica.
    assert "Cancelaciones rechazadas por el vendedor" not in m


def test_los_mensajes_de_reglas_se_reconocen():
    from agente_soporte.dominio import (
        EstadoOrden, MarketplaceNoDisponible, OrdenNoEncontrada, PoliticasNoDisponibles,
        TransicionInvalida, es_rechazo_de_regla,
    )

    assert es_rechazo_de_regla(str(OrdenNoEncontrada("2001")))
    assert es_rechazo_de_regla(str(TransicionInvalida("1045", EstadoOrden.SHIPPED)))
    assert es_rechazo_de_regla("Se pidieron varias cancelaciones a la vez. Cancelá de a una orden por vez.")
    assert not es_rechazo_de_regla(str(MarketplaceNoDisponible("obtener_orden")))
    assert not es_rechazo_de_regla(str(PoliticasNoDisponibles()))
    assert not es_rechazo_de_regla("Error invoking tool 'consultar_orden' with kwargs ...")


class ClienteFalso:
    """Imita la API pública de Langfuse, con paginación por cursor."""

    def __init__(self, raices, generaciones, scores):
        def paginado(filas):
            def get_many(limit, cursor=None, **kw):
                i = int(cursor or 0)
                pagina = filas[i:i + 2]  # páginas chicas para probar el cursor
                siguiente = str(i + 2) if i + 2 < len(filas) else None
                return SimpleNamespace(data=pagina, meta=SimpleNamespace(cursor=siguiente))
            return get_many

        def observaciones(limit, cursor=None, type=None, **kw):
            return paginado(generaciones if type == "GENERATION" else raices)(limit, cursor)

        self.api = SimpleNamespace(
            observations=SimpleNamespace(get_many=observaciones),
            scores=SimpleNamespace(get_many=paginado(scores)),
        )


def test_lee_turnos_completos_de_langfuse():
    t0 = datetime(2026, 12, 7, 12, tzinfo=timezone.utc)
    raiz = lambda tid, ses, seg: {"traceId": tid, "sessionId": ses, "startTime": t0,
                                  "endTime": t0 + timedelta(seconds=seg)}
    cliente = ClienteFalso(
        raices=[raiz("a", "x1", 5), raiz("b", "eval-consulta-1", 7), raiz("c", "x1", 1)],
        generaciones=[{"traceId": "a", "totalCost": 0.001, "model": PRINCIPAL},
                      {"traceId": "a", "totalCost": 0.002, "model": PRINCIPAL},
                      {"traceId": "b", "totalCost": 0.003, "model": PRINCIPAL}],
        scores=[{"name": "derivado", "value": False, "subject": {"kind": "trace", "id": "a"}},
                {"name": "errores_tools", "value": 0.0, "subject": {"kind": "trace", "id": "a"}},
                {"name": "eval_ok", "value": True, "subject": {"kind": "trace", "id": "b"}}],
    )
    turnos = {t.trace_id: t for t in leer_turnos(cliente, t0)}
    assert set(turnos) == {"a", "b"}  # "c" no tiene scores: mitad de un turno con confirmación
    assert turnos["a"].costo == pytest.approx(0.003) and turnos["a"].segundos == 5
    assert turnos["b"].es_eval and not turnos["a"].es_eval
