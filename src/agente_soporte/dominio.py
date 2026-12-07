"""Dominio puro: órdenes, preguntas, reglas y errores tipados.

No conoce LangGraph, ni el LLM, ni de dónde vienen los datos. Las reglas de
negocio viven acá y no en el prompt: el LLM puede equivocarse, la regla no.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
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
    total: float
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
