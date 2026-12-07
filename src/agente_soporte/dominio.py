"""Dominio puro: órdenes, preguntas, reglas y errores tipados.

No conoce LangGraph, ni el LLM, ni de dónde vienen los datos. Las reglas de
negocio viven acá y no en el prompt: el LLM puede equivocarse, la regla no.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum


class EstadoOrden(StrEnum):
    NEW = "new"
    PAID = "paid"
    SHIPPED = "shipped"
    DELIVERED = "delivered"
    CANCELLED = "cancelled"


# Única transición que el vendedor puede pedir: cancelar. Los estados de
# logística (shipped, delivered) no los cambia el vendedor (mínimo privilegio).
CANCELABLES = frozenset({EstadoOrden.NEW, EstadoOrden.PAID})


# ---------- Errores tipados ----------

class ErrorDominio(Exception):
    """Base de los errores que el agente le explica al vendedor."""


class OrdenNoEncontrada(ErrorDominio):
    """Inexistente o de otro vendedor: es el mismo error a propósito,
    así no se filtra qué órdenes existen."""

    def __init__(self, order_id: str):
        super().__init__(f"No encontré la orden {order_id}.")
        self.order_id = order_id


class TransicionInvalida(ErrorDominio):
    def __init__(self, order_id: str, estado: EstadoOrden):
        super().__init__(
            f"La orden {order_id} está en estado '{estado}' y solo se pueden "
            f"cancelar órdenes en estado {', '.join(sorted(CANCELABLES))}."
        )
        self.order_id = order_id
        self.estado = estado


# Rechazos por REGLAS DE NEGOCIO: el agente funciona bien al rechazarlos (orden
# ajena o inexistente, transición inválida, varias cancelaciones a la vez).
# Los ToolMessage solo llevan texto: las métricas los reconocen por cómo
# empieza el mensaje (un test verifica que los mensajes sigan así). Todo otro
# error de tool cuenta como técnico (lado seguro: alerta de más, no esconde).
PREFIJOS_RECHAZO_REGLA = ("No encontré la orden", "La orden ", "Se pidieron varias cancelaciones")


def es_rechazo_de_regla(mensaje: str) -> bool:
    return str(mensaje).startswith(PREFIJOS_RECHAZO_REGLA)


class MarketplaceNoDisponible(ErrorDominio):
    """La API del marketplace siguió fallando después de los reintentos."""

    def __init__(self, operacion: str):
        super().__init__(
            f"El marketplace no responde ({operacion}). No pude confirmar el "
            "dato; probá de nuevo en unos minutos."
        )
        self.operacion = operacion


# ---------- Entidades ----------

@dataclass(frozen=True)
class Orden:
    id: str
    seller_id: str
    estado: EstadoOrden
    producto: str
    cantidad: int
    total: Decimal  # plata en Decimal: float acumula errores de redondeo
    moneda: str
    creada: datetime
    actualizada: datetime

    def resumen(self) -> dict:
        """Lo que ve el LLM: chico y sin datos personales del comprador."""
        return {
            "order_id": self.id,
            "estado": self.estado.value,
            "producto": self.producto,
            "cantidad": self.cantidad,
            "total": f"{self.total:.2f} {self.moneda}",
            "creada": self.creada.date().isoformat(),
            "actualizada": self.actualizada.date().isoformat(),
            "cancelable": self.estado in CANCELABLES,
        }


@dataclass(frozen=True)
class Pregunta:
    id: str
    seller_id: str
    producto: str
    texto: str
    creada: datetime
    respondida: bool

    def resumen(self, ahora: datetime) -> dict:
        return {
            "question_id": self.id,
            "producto": self.producto,
            # Nombre explícito: es texto de un tercero, dato no confiable.
            "texto_del_comprador": self.texto,
            "horas_sin_responder": int((ahora - self.creada).total_seconds() // 3600),
        }


# ---------- Reglas ----------

def validar_cancelacion(orden: Orden) -> None:
    if orden.estado not in CANCELABLES:
        raise TransicionInvalida(orden.id, orden.estado)


def priorizar_preguntas(preguntas: list[Pregunta]) -> list[Pregunta]:
    """Pendientes, las más viejas primero: es lo que más penaliza la reputación."""
    return sorted((p for p in preguntas if not p.respondida), key=lambda p: p.creada)


# ---------- Políticas del marketplace (RAG) ----------

class PoliticasNoDisponibles(ErrorDominio):
    def __init__(self) -> None:
        super().__init__("La búsqueda de políticas no está disponible en este momento.")


@dataclass(frozen=True)
class Politica:
    id: str
    titulo: str
    texto: str


@dataclass(frozen=True)
class PoliticaEncontrada:
    politica: Politica
    relevancia: float  # similitud con la consulta (0 a 1)

    def resumen(self) -> dict:
        return {"titulo": self.politica.titulo, "texto": self.politica.texto,
                "relevancia": self.relevancia}


# ---------- Métricas de ventas ----------
# Las calcula el código, nunca el LLM: el modelo solo las lee y las explica.

class Periodo(StrEnum):
    ULTIMOS_7_DIAS = "ultimos_7_dias"
    ULTIMOS_30_DIAS = "ultimos_30_dias"
    MES_ACTUAL = "mes_actual"
    MES_ANTERIOR = "mes_anterior"


MESES = ("enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
         "agosto", "septiembre", "octubre", "noviembre", "diciembre")


def nombre_periodo(periodo: Periodo, desde: datetime) -> str:
    """Cómo se le dice al vendedor (no "mes_actual")."""
    if periodo is Periodo.ULTIMOS_7_DIAS:
        return "últimos 7 días"
    if periodo is Periodo.ULTIMOS_30_DIAS:
        return "últimos 30 días"
    mes = f"{MESES[desde.month - 1]} de {desde.year}"
    return f"{mes} (hasta hoy)" if periodo is Periodo.MES_ACTUAL else mes


def centavos(monto: Decimal) -> Decimal:
    """Redondeo comercial a 2 decimales (0,005 → 0,01), no el del banquero."""
    return monto.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


# Venta = el comprador pagó. "new" todavía no; "cancelled" ya no.
VENDIDAS = frozenset({EstadoOrden.PAID, EstadoOrden.SHIPPED, EstadoOrden.DELIVERED})


def rango(periodo: Periodo, ahora: datetime) -> tuple[datetime, datetime]:
    """[desde, hasta) del período, en la zona horaria de `ahora`."""
    inicio_mes = ahora.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    if periodo is Periodo.ULTIMOS_7_DIAS:
        return ahora - timedelta(days=7), ahora
    if periodo is Periodo.ULTIMOS_30_DIAS:
        return ahora - timedelta(days=30), ahora
    if periodo is Periodo.MES_ACTUAL:
        return inicio_mes, ahora
    inicio_anterior = (inicio_mes - timedelta(days=1)).replace(day=1)
    return inicio_anterior, inicio_mes


@dataclass(frozen=True)
class Metricas:
    periodo: Periodo
    desde: datetime
    hasta: datetime
    ordenes: int
    por_estado: dict[str, int]
    ventas: int
    unidades: int
    facturacion: dict[str, Decimal]  # por moneda
    ticket_promedio: dict[str, Decimal]
    tasa_cancelacion: float  # canceladas / órdenes del período
    top_productos: list[dict] = field(default_factory=list)

    def resumen(self) -> dict:
        return {
            "periodo": nombre_periodo(self.periodo, self.desde),
            "desde": self.desde.date().isoformat(),
            "hasta": self.hasta.date().isoformat(),
            "ordenes": self.ordenes,
            "por_estado": self.por_estado,
            "ventas": self.ventas,
            "unidades_vendidas": self.unidades,
            "facturacion": {m: f"{v:.2f} {m}" for m, v in self.facturacion.items()},
            "ticket_promedio": {m: f"{v:.2f} {m}" for m, v in self.ticket_promedio.items()},
            "tasa_cancelacion": f"{self.tasa_cancelacion:.0%}",
            "top_productos": self.top_productos,
            "nota": "venta = orden pagada, despachada o entregada",
        }


def calcular_metricas(
    ordenes: list[Orden], periodo: Periodo, desde: datetime, hasta: datetime, top: int = 3
) -> Metricas:
    vendidas = [o for o in ordenes if o.estado in VENDIDAS]
    facturacion: dict[str, Decimal] = defaultdict(Decimal)
    cantidad_por_moneda: Counter[str] = Counter()
    for o in vendidas:
        facturacion[o.moneda] += o.total
        cantidad_por_moneda[o.moneda] += 1
    unidades_por_producto: Counter[str] = Counter()
    for o in vendidas:
        unidades_por_producto[o.producto] += o.cantidad
    canceladas = sum(o.estado is EstadoOrden.CANCELLED for o in ordenes)
    return Metricas(
        periodo=periodo, desde=desde, hasta=hasta,
        ordenes=len(ordenes),
        por_estado=dict(Counter(o.estado.value for o in ordenes)),
        ventas=len(vendidas),
        unidades=sum(o.cantidad for o in vendidas),
        facturacion=dict(facturacion),
        ticket_promedio={m: centavos(facturacion[m] / n) for m, n in cantidad_por_moneda.items()},
        tasa_cancelacion=canceladas / len(ordenes) if ordenes else 0.0,
        top_productos=[{"producto": p, "unidades": u}
                       for p, u in unidades_por_producto.most_common(top)],
    )
