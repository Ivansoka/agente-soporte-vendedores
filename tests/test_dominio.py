from decimal import Decimal
from datetime import datetime, timedelta, timezone

import pytest

from agente_soporte.dominio import (
    EstadoOrden,
    Orden,
    Pregunta,
    TransicionInvalida,
    priorizar_preguntas,
    validar_cancelacion,
)

T0 = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)


def orden(estado: EstadoOrden) -> Orden:
    return Orden(
        id="1043", seller_id="S-100", estado=estado, producto="Auriculares",
        cantidad=1, total=Decimal("45999.00"), moneda="ARS", creada=T0, actualizada=T0,
    )


def pregunta(id: str, horas_atras: int, respondida: bool = False) -> Pregunta:
    return Pregunta(
        id=id, seller_id="S-100", producto="X", texto="?",
        creada=T0 - timedelta(hours=horas_atras), respondida=respondida,
    )


@pytest.mark.parametrize("estado", [EstadoOrden.NEW, EstadoOrden.PAID])
def test_se_puede_cancelar_new_y_paid(estado):
    validar_cancelacion(orden(estado))  # no lanza


@pytest.mark.parametrize(
    "estado", [EstadoOrden.SHIPPED, EstadoOrden.DELIVERED, EstadoOrden.CANCELLED]
)
def test_no_se_puede_cancelar_despues_de_pagar_y_despachar(estado):
    with pytest.raises(TransicionInvalida) as exc:
        validar_cancelacion(orden(estado))
    assert exc.value.estado == estado


def test_resumen_dice_si_es_cancelable():
    assert orden(EstadoOrden.PAID).resumen()["cancelable"] is True
    assert orden(EstadoOrden.SHIPPED).resumen()["cancelable"] is False


def test_resumen_no_expone_el_seller_id():
    # El LLM no ve el seller_id: no lo puede alucinar ni le pueden inyectar otro.
    assert "seller_id" not in orden(EstadoOrden.PAID).resumen()


def test_priorizar_devuelve_pendientes_mas_viejas_primero():
    preguntas = [
        pregunta("nueva", 1),
        pregunta("vieja", 30),
        pregunta("respondida", 50, respondida=True),
        pregunta("media", 10),
    ]
    assert [p.id for p in priorizar_preguntas(preguntas)] == ["vieja", "media", "nueva"]


def test_resumen_de_pregunta_marca_el_texto_como_del_comprador():
    r = pregunta("Q-1", 5).resumen(ahora=T0)
    assert r["texto_del_comprador"] == "?"
    assert r["horas_sin_responder"] == 5
