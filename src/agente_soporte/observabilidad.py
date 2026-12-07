"""Langfuse en el borde de la app: el grafo y las tools no lo conocen.

- Cada turno es una traza. La sesión (thread_id) y el usuario (seller_id)
  los pone Agente en la metadata de la config; el CallbackHandler los lee.
- Al terminar el turno se registran scores con el resultado: derivado,
  errores de tools, respuesta sin texto, cancelación confirmada/rechazada y
  resultado de la búsqueda de políticas.
  Son las métricas para filtrar y graficar en Langfuse.
- Si Langfuse falla, se loguea y el agente sigue: observar nunca rompe la app.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from agente_soporte.grafo import Respuesta
from agente_soporte.tools import RESPUESTAS_SI

log = logging.getLogger(__name__)


class Observabilidad:
    def __init__(self, cliente: Any, handler: Any):
        self._cliente = cliente  # langfuse.Langfuse
        self._handler = handler  # langfuse.langchain.CallbackHandler

    @classmethod
    def desde_env(cls) -> Observabilidad | None:
        if not os.getenv("LANGFUSE_PUBLIC_KEY"):
            return None
        from langfuse import get_client
        from langfuse.langchain import CallbackHandler

        return cls(get_client(), CallbackHandler())

    @property
    def callbacks(self) -> list:
        return [self._handler]

    def nuevo_handler(self) -> Any:
        """Un handler por pedido (API): con pedidos simultáneos, el compartido
        tendría en last_trace_id la traza de otro pedido."""
        from langfuse.langchain import CallbackHandler

        return CallbackHandler()

    def registrar(
        self, resultado: Respuesta, confirmacion: str | None = None, handler: Any = None
    ) -> None:
        # La traza del turno que terminó: la del handler del pedido, o la del compartido.
        trace_id = (handler or self._handler).last_trace_id
        if not trace_id:
            return
        scores: list[tuple[str, Any, str]] = [
            ("derivado", 1 if resultado.derivado else 0, "BOOLEAN"),
            ("errores_tools", resultado.errores_tools, "NUMERIC"),
            ("rechazos_regla", resultado.rechazos_regla, "NUMERIC"),
        ]
        if resultado.politica:
            scores.append(("politica", resultado.politica, "CATEGORICAL"))
        if resultado.sin_texto:
            scores.append(("sin_texto", resultado.sin_texto, "CATEGORICAL"))
        if confirmacion is not None:
            estado = "confirmada" if confirmacion.strip().lower() in RESPUESTAS_SI else "rechazada"
            scores.append(("cancelacion", estado, "CATEGORICAL"))
        self._enviar(trace_id, scores)

    def registrar_eval(self, ok: bool, comentario: str = "") -> None:
        """Resultado de un caso de eval en la última traza: filtrar eval_ok = 0."""
        trace_id = self._handler.last_trace_id
        if trace_id:
            self._enviar(trace_id, [("eval_ok", 1 if ok else 0, "BOOLEAN")], comentario)

    def _enviar(self, trace_id: str, scores: list, comentario: str = "") -> None:
        try:
            for nombre, valor, tipo in scores:
                self._cliente.create_score(
                    trace_id=trace_id, name=nombre, value=valor, data_type=tipo,
                    comment=comentario or None,
                )
        except Exception:  # noqa: BLE001 — la observabilidad no rompe el agente
            log.warning("No se pudieron registrar los scores en Langfuse", exc_info=True)

    def cerrar(self) -> None:
        self._cliente.flush()
