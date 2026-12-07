"""CLI with rich: input adapter. It only talks to the agent contract
(run_turn / resume); it knows nothing about the graph or the tools.

Usage:  docker compose run --rm agent            (seller S-100)
        docker compose run --rm agent support-agent --seller S-200
Commands (seller-facing, Spanish): /nuevo (new conversation) · /salir (exit)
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

from support_agent.graph import Agent, PendingConfirmation, Reply, TurnResult
from support_agent.models import cost_usd

log = logging.getLogger("support_agent.cli")


class Observer(Protocol):
    """What the CLI needs from observability (Langfuse or other)."""

    def record(self, result: Reply, confirmation: str | None) -> None: ...


def _new_thread() -> str:
    return uuid.uuid4().hex[:8]


class CLI:
    def __init__(
        self,
        agent: Agent,
        seller_id: str,
        console: Console,
        read: Callable[[str], str],
        model: str = "",
        observer: Observer | None = None,
        thread_id: str | None = None,
    ):
        self.agent = agent
        self.seller_id = seller_id
        # With --thread a saved conversation is resumed (Postgres).
        self.thread_id = thread_id or _new_thread()
        self.c = console
        self.read = read
        self.model = model
        self.observer = observer

    def run(self) -> None:
        self._header()
        while True:
            try:
                message = self.read("[bold cyan]vos ›[/] ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not message:
                continue
            if message == "/salir":
                break
            if message == "/nuevo":
                self.thread_id = _new_thread()
                self.c.print(f"[dim]Conversación nueva ({self.thread_id}).[/]")
                continue
            self._turn(message)
        self.c.print("[dim]Chau.[/]")

    # --- a complete turn (may include confirmations) ---

    def _turn(self, message: str) -> None:
        start = time.perf_counter()
        shown = 0
        confirmation = None
        try:
            # "pensando…" while waiting for the model: with 10–50 s of latency, a
            # still screen looks frozen.
            with self.c.status("[dim]pensando…[/]"):
                result: TurnResult = self.agent.run_turn(self.seller_id, self.thread_id, message)
            while isinstance(result, PendingConfirmation):
                shown = self._show_tools(result.tools, shown)
                confirmation = self._ask_confirmation(result.data)
                with self.c.status("[dim]pensando…[/]"):
                    result = self.agent.resume(self.seller_id, self.thread_id, confirmation)
        except KeyboardInterrupt:
            # Cut mid-turn: the history may have been left with a tool
            # requested and without a result. A clean conversation is started.
            self.thread_id = _new_thread()
            self.c.print(f"[yellow]Respuesta cancelada. Conversación nueva ({self.thread_id}).[/]")
            return
        except Exception as e:  # noqa: BLE001 — the CLI doesn't crash on an unexpected error
            # On screen, one line; the full traceback only with LOG_LEVEL=DEBUG.
            log.debug("Error en el turno", exc_info=True)
            log.warning("Error en el turno: %s: %s", type(e).__name__, str(e)[:200])
            self.c.print(Panel(
                f"Hubo un problema procesando tu mensaje: [bold]{type(e).__name__}[/]. "
                "Probá de nuevo en un momento.",
                border_style="red", title="error",
            ))
            return
        if self.observer:
            self.observer.record(result, confirmation)
        self._show_tools(result.tools, shown)
        self._show_reply(result, time.perf_counter() - start)

    # --- presentation (seller-facing text in Spanish) ---

    def _header(self) -> None:
        self.c.print(Panel(
            f"Agente de soporte para vendedores\n"
            f"[dim]vendedor[/] {self.seller_id} · [dim]conversación[/] {self.thread_id}"
            f" · [dim]modelo[/] {self.model or '-'}\n"
            "[dim]/nuevo = conversación nueva · /salir = salir[/]",
            border_style="cyan",
        ))

    def _show_tools(self, tools: list[dict], start: int) -> int:
        for t in tools[start:]:
            args = ", ".join(f"{k}={v!r}" for k, v in t["args"].items())
            self.c.print(f"  [yellow]🔧 {t['name']}[/]([dim]{args}[/])")
        return len(tools)

    def _ask_confirmation(self, data: dict) -> str:
        order = data.get("order", {})
        table = Table(show_header=False, box=None)
        # The order summary keys are the (Spanish) ones the seller and the LLM see.
        for key in ("order_id", "estado", "producto", "total"):
            table.add_row(f"[dim]{key}[/]", str(order.get(key, "")))
        table.add_row("[dim]motivo[/]", str(data.get("reason", "")))
        self.c.print(Panel(table, title="⚠ confirmar cancelación", border_style="red"))
        while True:
            r = self.read("[bold red]¿Confirmás? (s/n) ›[/] ").strip().lower()
            if r in {"s", "n", "si", "sí", "no"}:
                return "s" if r.startswith("s") else "n"

    def _show_reply(self, r: Reply, seconds: float) -> None:
        style, title = ("yellow", "derivado") if r.escalated else ("green", "agente")
        # Models answer in Markdown: shown formatted, not with asterisks.
        self.c.print(Panel(Markdown(r.text), title=title, border_style=style, title_align="left"))
        parts = [f"⏱ {seconds:.1f} s"]
        if r.tokens.get("total_tokens"):
            parts.append(f"{r.tokens['total_tokens']:,} tokens".replace(",", "."))
        model = self.model
        if r.model and self.model and not r.model.endswith(self.model):
            # The fallback model answered: it's flagged and priced with its own price.
            model = r.model.removeprefix("models/")
            parts.append(f"[yellow]respaldo: {model}[/]")
        cost = cost_usd(model, r.tokens)
        if cost is not None:
            parts.append(f"≈ USD {cost:.4f}")  # estimate; Langfuse computes the real cost
        parts.append(f"{len(r.tools)} tools")
        self.c.print(f"  [dim]{' · '.join(parts)}[/]")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Agente de soporte para vendedores")
    parser.add_argument("--seller", default=os.getenv("SELLER_ID", "S-100"))
    parser.add_argument("--thread", help="retomar una conversación (necesita Postgres)")
    args = parser.parse_args()

    console = Console()
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "WARNING"), format="%(message)s",
        handlers=[RichHandler(console=console, show_path=False)],
    )

    from support_agent.graph import create_agent
    from support_agent.models import DEFAULT_MODEL, ConfigError
    from support_agent.observability import Observability

    obs = Observability.from_env()  # None without Langfuse keys
    try:
        agent = create_agent(callbacks=obs.callbacks if obs else [])
    except ConfigError as e:
        console.print(Panel(str(e), title="configuración", border_style="red"))
        raise SystemExit(1) from e

    cli = CLI(
        agent=agent,
        seller_id=args.seller,
        thread_id=args.thread,
        console=console,
        read=lambda prompt: console.input(prompt),
        model=os.getenv("MODEL", DEFAULT_MODEL),
        observer=obs,
    )
    try:
        cli.run()
    finally:
        if obs:
            obs.close()  # send pending traces before exiting


if __name__ == "__main__":
    main()
