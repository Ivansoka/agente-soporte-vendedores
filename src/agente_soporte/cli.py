"""CLI con rich: adaptador de entrada. Solo habla con el contrato del agente
(run_turn / resume); no sabe nada del grafo ni de las tools.

Uso:  docker compose run --rm agente            (vendedor S-100)
      docker compose run --rm agente --seller S-200
Comandos: /nuevo (conversación nueva) · /salir
"""

from __future__ import annotations

import argparse
import logging
import os
import time
import uuid
from collections.abc import Callable
from typing import Protocol

from dotenv import load_dotenv
from rich.console import Console
from rich.logging import RichHandler
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from agente_soporte.modelos import costo_usd
from agente_soporte.grafo import Agente, ConfirmacionPendiente, Respuesta, Resultado

log = logging.getLogger("agente_soporte.cli")

class Observador(Protocol):
    """Lo que la CLI necesita de la observabilidad (Langfuse u otra)."""

    def registrar(self, resultado: Respuesta, confirmacion: str | None) -> None: ...



def _nuevo_thread() -> str:
    return uuid.uuid4().hex[:8]


class CLI:
    def __init__(
        self,
        agente: Agente,
        seller_id: str,
        consola: Console,
        leer: Callable[[str], str],
        modelo: str = "",
        observador: Observador | None = None,
        thread_id: str | None = None,
    ):
        self.agente = agente
        self.seller_id = seller_id
        # Con --thread se retoma una conversación guardada (Postgres).
        self.thread_id = thread_id or _nuevo_thread()
        self.c = consola
        self.leer = leer
        self.modelo = modelo
        self.observador = observador

    def correr(self) -> None:
        self._encabezado()
        while True:
            try:
                mensaje = self.leer("[bold cyan]vos ›[/] ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not mensaje:
                continue
            if mensaje == "/salir":
                break
            if mensaje == "/nuevo":
                self.thread_id = _nuevo_thread()
                self.c.print(f"[dim]Conversación nueva ({self.thread_id}).[/]")
                continue
            self._turno(mensaje)
        self.c.print("[dim]Chau.[/]")

    # --- un turno completo (puede incluir confirmaciones) ---

    def _turno(self, mensaje: str) -> None:
        inicio = time.perf_counter()
        mostradas = 0
        confirmacion = None
        try:
            # "pensando…" mientras espera al modelo: con 10–50 s de latencia, una
            # pantalla quieta parece colgada.
            with self.c.status("[dim]pensando…[/]"):
                resultado: Resultado = self.agente.run_turn(self.seller_id, self.thread_id, mensaje)
            while isinstance(resultado, ConfirmacionPendiente):
                mostradas = self._mostrar_tools(resultado.tools, mostradas)
                confirmacion = self._pedir_confirmacion(resultado.datos)
                with self.c.status("[dim]pensando…[/]"):
                    resultado = self.agente.resume(self.seller_id, self.thread_id, confirmacion)
        except KeyboardInterrupt:
            # Cortado a mitad de turno: el historial puede haber quedado con una
            # tool pedida y sin resultado. Se arranca una conversación limpia.
            self.thread_id = _nuevo_thread()
            self.c.print(f"[yellow]Respuesta cancelada. Conversación nueva ({self.thread_id}).[/]")
            return
        except Exception as e:  # noqa: BLE001 — la CLI no se cae por un error inesperado
            # En pantalla, una línea; el traceback completo solo con LOG_LEVEL=DEBUG.
            log.debug("Error en el turno", exc_info=True)
            log.warning("Error en el turno: %s: %s", type(e).__name__, str(e)[:200])
            self.c.print(Panel(
                f"Hubo un problema procesando tu mensaje: [bold]{type(e).__name__}[/]. "
                "Probá de nuevo en un momento.",
                border_style="red", title="error",
            ))
            return
        if self.observador:
            self.observador.registrar(resultado, confirmacion)
        self._mostrar_tools(resultado.tools, mostradas)
        self._mostrar_respuesta(resultado, time.perf_counter() - inicio)

    # --- presentación ---

    def _encabezado(self) -> None:
        self.c.print(Panel(
            f"Agente de soporte para vendedores\n"
            f"[dim]vendedor[/] {self.seller_id} · [dim]conversación[/] {self.thread_id}"
            f" · [dim]modelo[/] {self.modelo or '-'}\n"
            "[dim]/nuevo = conversación nueva · /salir = salir[/]",
            border_style="cyan",
        ))

    def _mostrar_tools(self, tools: list[dict], desde: int) -> int:
        for t in tools[desde:]:
            args = ", ".join(f"{k}={v!r}" for k, v in t["args"].items())
            self.c.print(f"  [yellow]🔧 {t['name']}[/]([dim]{args}[/])")
        return len(tools)

    def _pedir_confirmacion(self, datos: dict) -> str:
        orden = datos.get("orden", {})
        tabla = Table(show_header=False, box=None)
        for campo in ("order_id", "estado", "producto", "total"):
            tabla.add_row(f"[dim]{campo}[/]", str(orden.get(campo, "")))
        tabla.add_row("[dim]motivo[/]", str(datos.get("motivo", "")))
        self.c.print(Panel(tabla, title="⚠ confirmar cancelación", border_style="red"))
        while True:
            r = self.leer("[bold red]¿Confirmás? (s/n) ›[/] ").strip().lower()
            if r in {"s", "n", "si", "sí", "no"}:
                return "s" if r.startswith("s") else "n"

    def _mostrar_respuesta(self, r: Respuesta, segundos: float) -> None:
        estilo, titulo = ("yellow", "derivado") if r.derivado else ("green", "agente")
        # Los modelos responden en Markdown: se muestra con formato, no con asteriscos.
        self.c.print(Panel(Markdown(r.texto), title=titulo, border_style=estilo, title_align="left"))
        partes = [f"⏱ {segundos:.1f} s"]
        if r.tokens.get("total_tokens"):
            partes.append(f"{r.tokens['total_tokens']:,} tokens".replace(",", "."))
        modelo = self.modelo
        if r.modelo and self.modelo and not r.modelo.endswith(self.modelo):
            # Respondió el modelo de respaldo: se avisa y se calcula con su precio.
            modelo = r.modelo.removeprefix("models/")
            partes.append(f"[yellow]respaldo: {modelo}[/]")
        costo = costo_usd(modelo, r.tokens)
        if costo is not None:
            partes.append(f"≈ USD {costo:.4f}")  # estimado; el costo real lo calcula Langfuse
        partes.append(f"{len(r.tools)} tools")
        self.c.print(f"  [dim]{' · '.join(partes)}[/]")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Agente de soporte para vendedores")
    parser.add_argument("--seller", default=os.getenv("SELLER_ID", "S-100"))
    parser.add_argument("--thread", help="retomar una conversación (necesita Postgres)")
    args = parser.parse_args()

    consola = Console()
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "WARNING"), format="%(message)s",
        handlers=[RichHandler(console=consola, show_path=False)],
    )

    from agente_soporte.grafo import crear_agente
    from agente_soporte.modelos import MODELO_POR_DEFECTO, ErrorConfiguracion

    from agente_soporte.observabilidad import Observabilidad

    obs = Observabilidad.desde_env()  # None si no hay claves de Langfuse
    try:
        agente = crear_agente(callbacks=obs.callbacks if obs else [])
    except ErrorConfiguracion as e:
        consola.print(Panel(str(e), title="configuración", border_style="red"))
        raise SystemExit(1) from e

    cli = CLI(
        agente=agente,
        seller_id=args.seller,
        thread_id=args.thread,
        consola=consola,
        leer=lambda prompt: consola.input(prompt),
        modelo=os.getenv("MODEL", MODELO_POR_DEFECTO),
        observador=obs,
    )
    try:
        cli.correr()
    finally:
        if obs:
            obs.cerrar()  # mandar las trazas pendientes antes de salir


if __name__ == "__main__":
    main()
