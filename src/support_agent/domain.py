"""Pure domain: orders, questions, rules and typed errors.

It knows nothing about LangGraph, the LLM or where the data comes from.
Business rules live here, not in the prompt: the LLM can be wrong, the rule can't.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum


class OrderStatus(StrEnum):
    NEW = "new"
    PAID = "paid"
    SHIPPED = "shipped"
    DELIVERED = "delivered"
    CANCELLED = "cancelled"


# The only transition the seller can request: cancel. Logistics statuses
# (shipped, delivered) are not changed by the seller (least privilege).
CANCELLABLE = frozenset({OrderStatus.NEW, OrderStatus.PAID})


# ---------- Typed errors ----------

class DomainError(Exception):
    """Base of the errors the agent explains to the seller."""


class OrderNotFound(DomainError):
    """Nonexistent or owned by another seller: same error on purpose,
    so it doesn't leak which orders exist."""

    def __init__(self, order_id: str):
        super().__init__(f"No encontré la orden {order_id}.")
        self.order_id = order_id


class InvalidTransition(DomainError):
    def __init__(self, order_id: str, status: OrderStatus):
        super().__init__(
            f"La orden {order_id} está en estado '{status}' y solo se pueden "
            f"cancelar órdenes en estado {', '.join(sorted(CANCELLABLE))}."
        )
        self.order_id = order_id
        self.status = status


# Rejections by BUSINESS RULES: the agent works correctly when it rejects them
# (foreign or nonexistent order, invalid transition, several cancellations at
# once). ToolMessages only carry text: metrics recognize them by how the
# message starts (a test checks the messages keep starting like this). Any
# other tool error counts as technical (safe side: over-alerts, never hides).
RULE_REJECTION_PREFIXES = ("No encontré la orden", "La orden ", "Se pidieron varias cancelaciones")


def is_rule_rejection(message: str) -> bool:
    return str(message).startswith(RULE_REJECTION_PREFIXES)


class MarketplaceUnavailable(DomainError):
    """The marketplace API kept failing after the retries."""

    def __init__(self, operation: str):
        super().__init__(
            f"El marketplace no responde ({operation}). No pude confirmar el "
            "dato; probá de nuevo en unos minutos."
        )
        self.operation = operation


# ---------- Entities ----------

WEEKDAYS = ("lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo")


def date_label(moment: datetime) -> str:
    """"2026-12-04 (viernes)". The weekday is computed here, not by the LLM:
    asked for "the Tuesday order", a model got the days wrong (seen in a test)."""
    return f"{moment.date().isoformat()} ({WEEKDAYS[moment.weekday()]})"


@dataclass(frozen=True)
class Order:
    id: str
    seller_id: str
    status: OrderStatus
    product: str
    quantity: int
    total: Decimal  # money as Decimal: float accumulates rounding errors
    currency: str
    created_at: datetime
    updated_at: datetime

    def summary(self) -> dict:
        """What the LLM sees: small and without the buyer's personal data."""
        return {
            "order_id": self.id,
            "estado": self.status.value,
            "producto": self.product,
            "cantidad": self.quantity,
            "total": f"{self.total:.2f} {self.currency}",
            "creada": date_label(self.created_at),
            "actualizada": date_label(self.updated_at),
            "cancelable": self.status in CANCELLABLE,
        }


@dataclass(frozen=True)
class Question:
    id: str
    seller_id: str
    product: str
    text: str
    created_at: datetime
    answered: bool

    def summary(self, now: datetime) -> dict:
        return {
            "question_id": self.id,
            "producto": self.product,
            # Explicit name: it's third-party text, untrusted data.
            "texto_del_comprador": self.text,
            "horas_sin_responder": int((now - self.created_at).total_seconds() // 3600),
        }


# ---------- Rules ----------

def validate_cancellation(order: Order) -> None:
    if order.status not in CANCELLABLE:
        raise InvalidTransition(order.id, order.status)


def prioritize_questions(questions: list[Question]) -> list[Question]:
    """Unanswered ones, oldest first: that's what hurts reputation the most."""
    return sorted((q for q in questions if not q.answered), key=lambda q: q.created_at)


# ---------- Marketplace policies (RAG) ----------

class PoliciesUnavailable(DomainError):
    def __init__(self) -> None:
        super().__init__("La búsqueda de políticas no está disponible en este momento.")


@dataclass(frozen=True)
class Policy:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class PolicyMatch:
    policy: Policy
    relevance: float  # similarity to the query (0 to 1)

    def summary(self) -> dict:
        return {"titulo": self.policy.title, "texto": self.policy.text,
                "relevancia": self.relevance}


# ---------- Sales metrics ----------
# Computed by the code, never by the LLM: the model only reads and explains them.

class Period(StrEnum):
    LAST_7_DAYS = "ultimos_7_dias"
    LAST_30_DAYS = "ultimos_30_dias"
    CURRENT_MONTH = "mes_actual"
    PREVIOUS_MONTH = "mes_anterior"


MONTH_NAMES = ("enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
               "agosto", "septiembre", "octubre", "noviembre", "diciembre")


def period_label(period: Period, start: datetime) -> str:
    """How it's named to the seller (not "mes_actual")."""
    if period is Period.LAST_7_DAYS:
        return "últimos 7 días"
    if period is Period.LAST_30_DAYS:
        return "últimos 30 días"
    month = f"{MONTH_NAMES[start.month - 1]} de {start.year}"
    return f"{month} (hasta hoy)" if period is Period.CURRENT_MONTH else month


def to_cents(amount: Decimal) -> Decimal:
    """Commercial rounding to 2 decimals (0.005 → 0.01), not banker's rounding."""
    return amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


# Sale = the buyer paid. "new" not yet; "cancelled" no longer.
SOLD_STATUSES = frozenset({OrderStatus.PAID, OrderStatus.SHIPPED, OrderStatus.DELIVERED})


def period_range(period: Period, now: datetime) -> tuple[datetime, datetime]:
    """[start, end) of the period, in the time zone of `now`."""
    month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    if period is Period.LAST_7_DAYS:
        return now - timedelta(days=7), now
    if period is Period.LAST_30_DAYS:
        return now - timedelta(days=30), now
    if period is Period.CURRENT_MONTH:
        return month_start, now
    previous_start = (month_start - timedelta(days=1)).replace(day=1)
    return previous_start, month_start


@dataclass(frozen=True)
class SalesMetrics:
    period: Period
    start: datetime
    end: datetime
    orders: int
    by_status: dict[str, int]
    sales: int
    units: int
    revenue: dict[str, Decimal]  # per currency
    average_ticket: dict[str, Decimal]
    cancellation_rate: float  # cancelled / orders in the period
    top_products: list[dict] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "periodo": period_label(self.period, self.start),
            "desde": self.start.date().isoformat(),
            "hasta": self.end.date().isoformat(),
            "ordenes": self.orders,
            "por_estado": self.by_status,
            "ventas": self.sales,
            "unidades_vendidas": self.units,
            "facturacion": {c: f"{v:.2f} {c}" for c, v in self.revenue.items()},
            "ticket_promedio": {c: f"{v:.2f} {c}" for c, v in self.average_ticket.items()},
            "tasa_cancelacion": f"{self.cancellation_rate:.0%}",
            "top_productos": self.top_products,
            "nota": "venta = orden pagada, despachada o entregada",
        }


def compute_sales_metrics(
    orders: list[Order], period: Period, start: datetime, end: datetime, top: int = 3
) -> SalesMetrics:
    sold = [o for o in orders if o.status in SOLD_STATUSES]
    revenue: dict[str, Decimal] = defaultdict(Decimal)
    count_per_currency: Counter[str] = Counter()
    for o in sold:
        revenue[o.currency] += o.total
        count_per_currency[o.currency] += 1
    units_per_product: Counter[str] = Counter()
    for o in sold:
        units_per_product[o.product] += o.quantity
    cancelled = sum(o.status is OrderStatus.CANCELLED for o in orders)
    return SalesMetrics(
        period=period, start=start, end=end,
        orders=len(orders),
        by_status=dict(Counter(o.status.value for o in orders)),
        sales=len(sold),
        units=sum(o.quantity for o in sold),
        revenue=dict(revenue),
        average_ticket={c: to_cents(revenue[c] / n) for c, n in count_per_currency.items()},
        cancellation_rate=cancelled / len(orders) if orders else 0.0,
        # top_productos goes to the LLM as is: Spanish keys.
        top_products=[{"producto": p, "unidades": u}
                      for p, u in units_per_product.most_common(top)],
    )
