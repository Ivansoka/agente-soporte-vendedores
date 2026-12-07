"""Métricas de ventas: cálculo en el dominio y tool. Datos de data/marketplace.json."""

import json
from datetime import datetime, timezone

import pytest
from decimal import Decimal

from agente_soporte.dominio import Periodo, calcular_metricas, rango
from agente_soporte.tools import crear_tools

AHORA = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)


def test_rangos():
    assert rango(Periodo.MES_ACTUAL, AHORA)[0] == datetime(2026, 12, 1, tzinfo=timezone.utc)
    assert rango(Periodo.MES_ANTERIOR, AHORA) == (
        datetime(2026, 11, 1, tzinfo=timezone.utc), datetime(2026, 12, 1, tzinfo=timezone.utc))
    assert rango(Periodo.MES_ANTERIOR, datetime(2027, 1, 15, tzinfo=timezone.utc))[0] == \
        datetime(2026, 12, 1, tzinfo=timezone.utc)  # cruza el año
    desde, hasta = rango(Periodo.ULTIMOS_7_DIAS, AHORA)
    assert (hasta - desde).days == 7


def metricas(mp, periodo, seller="S-100"):
    desde, hasta = rango(periodo, AHORA)
    return calcular_metricas(mp.ordenes_del_periodo(seller, desde, hasta), periodo, desde, hasta)


def test_mes_actual(mp):
    m = metricas(mp, Periodo.MES_ACTUAL)
    # Diciembre: 1043 paid, 1044 new, 1045 shipped, 1048 paid, 1049 shipped.
    assert m.ordenes == 5
    assert m.ventas == 4  # la 1044 (new) todavía no es venta
    assert m.facturacion == {"ARS": Decimal("347996.00")}
    assert m.ticket_promedio == {"ARS": Decimal("86999.00")}
    assert m.unidades == 4
    assert m.tasa_cancelacion == 0.0


def test_mes_anterior_con_cancelacion(mp):
    m = metricas(mp, Periodo.MES_ANTERIOR)
    # Noviembre: 1046 delivered (3 unidades), 1047 cancelled.
    assert (m.ordenes, m.ventas, m.unidades) == (2, 1, 3)
    assert m.tasa_cancelacion == 0.5
    assert m.top_productos == [{"producto": "Mouse inalámbrico M220", "unidades": 3}]


def test_sin_ordenes_no_divide_por_cero():
    desde, hasta = rango(Periodo.MES_ACTUAL, AHORA)
    m = calcular_metricas([], Periodo.MES_ACTUAL, desde, hasta)
    assert (m.ordenes, m.tasa_cancelacion, m.facturacion) == (0, 0.0, {})


def test_solo_las_ordenes_del_vendedor(mp):
    m = metricas(mp, Periodo.MES_ACTUAL, seller="S-200")
    assert m.ordenes == 2 and "Silla gamer Pro" in [p["producto"] for p in m.top_productos]


def test_la_tool_usa_el_seller_de_la_config(mp):
    t = next(t for t in crear_tools(mp, ahora=lambda: AHORA) if t.name == "metricas_ventas")
    salida = json.loads(t.invoke({"periodo": "mes_actual"},
                                 config={"configurable": {"seller_id": "S-100"}}))
    assert salida["facturacion"] == {"ARS": "347996.00 ARS"}
    assert salida["tasa_cancelacion"] == "0%"
    assert "seller_id" not in t.tool_call_schema.model_json_schema()["properties"]


def test_el_periodo_tiene_nombre_legible(mp):
    assert metricas(mp, Periodo.MES_ACTUAL).resumen()["periodo"] == "diciembre de 2026 (hasta hoy)"
    assert metricas(mp, Periodo.MES_ANTERIOR).resumen()["periodo"] == "noviembre de 2026"
    assert metricas(mp, Periodo.ULTIMOS_7_DIAS).resumen()["periodo"] == "últimos 7 días"


def test_los_montos_son_decimal_exactos(mp):
    # Con float, 0.1 + 0.2 != 0.3; con Decimal la suma de montos es exacta.
    m = metricas(mp, Periodo.MES_ACTUAL)
    assert all(isinstance(o.total, Decimal) for o in mp.ordenes_del_periodo(
        "S-100", m.desde, m.hasta))


def test_ticket_promedio_redondea_a_centavos():
    from agente_soporte.dominio import EstadoOrden, Orden

    def orden(i, total):
        return Orden(str(i), "S-1", EstadoOrden.PAID, "x", 1, Decimal(total), "ARS", AHORA, AHORA)

    desde, hasta = rango(Periodo.MES_ACTUAL, AHORA)
    m = calcular_metricas([orden(1, "10.00"), orden(2, "10.00"), orden(3, "10.01")],
                          Periodo.MES_ACTUAL, desde, hasta)
    assert m.ticket_promedio["ARS"] == Decimal("10.00")  # 30.01 / 3 = 10.0033…
    assert m.facturacion["ARS"] == Decimal("30.01")
