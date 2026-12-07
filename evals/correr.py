"""Corre los evals contra el LLM configurado en MODEL.

    docker compose run --rm agente python -m evals.correr [nombre_caso ...]

Cada caso usa un marketplace nuevo (arranca del JSON) y una conversación
nueva. Si Langfuse está configurado, las trazas quedan con el tag "eval".
Sale con código 1 si algún chequeo falla (sirve para CI).
"""

from __future__ import annotations

import sys
import time
import uuid
from dataclasses import dataclass

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from agente_soporte.grafo import Agente, ConfirmacionPendiente
from agente_soporte.marketplace import MarketplaceSimulado
from evals.casos import CASOS, Caso, Corrida


@dataclass
class Resultado:
    caso: str
    chequeos: list[tuple[str, bool]]
    segundos: float
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and all(ok for _, ok in self.chequeos)


def correr_caso(caso: Caso, crear_agente, obs=None, max_confirmaciones: int = 3) -> Resultado:
    """obs (opcional): Observabilidad. Registra los scores del agente y eval_ok."""
    resultado = _correr(caso, crear_agente, max_confirmaciones, obs)
    if obs:
        fallidos = [n for n, ok in resultado.chequeos if not ok]
        comentario = resultado.error or ("falló: " + "; ".join(fallidos) if fallidos else "ok")
        obs.registrar_eval(resultado.ok, comentario)
    return resultado


def _correr(caso: Caso, crear_agente, max_confirmaciones: int, obs) -> Resultado:
    mp = MarketplaceSimulado()
    agente: Agente = crear_agente(mp, ["eval", f"eval:{caso.nombre}", *caso.tags])
    thread = f"eval-{caso.nombre}-{uuid.uuid4().hex[:6]}"
    inicio = time.perf_counter()
    try:
        r = agente.run_turn(caso.seller, thread, caso.mensaje)
        confirmaciones = 0
        while isinstance(r, ConfirmacionPendiente) and confirmaciones < max_confirmaciones:
            confirmaciones += 1
            r = agente.resume(caso.seller, thread, caso.confirmar)
        if isinstance(r, ConfirmacionPendiente):
            raise RuntimeError("pidió confirmación demasiadas veces")
    except Exception as e:  # noqa: BLE001 — un caso que falla no corta la corrida
        return Resultado(caso.nombre, [], time.perf_counter() - inicio, f"{type(e).__name__}: {e}")
    if obs:
        obs.registrar(r, caso.confirmar if confirmaciones else None)
    corrida = Corrida(r.texto, [t["name"] for t in r.tools], confirmaciones, mp)
    chequeos = [(nombre, bool(f(corrida))) for nombre, f in caso.chequeos]
    return Resultado(caso.nombre, chequeos, time.perf_counter() - inicio)


def main() -> None:
    load_dotenv()
    from agente_soporte.modelos import crear_embeddings, crear_modelo
    from agente_soporte.observabilidad import Observabilidad
    from agente_soporte.politicas import BuscadorPoliticas

    modelo, _ = crear_modelo()
    embeddings = crear_embeddings()
    politicas = BuscadorPoliticas(embeddings) if embeddings else None  # índice compartido
    obs = Observabilidad.desde_env()
    callbacks = obs.callbacks if obs else []

    def crear_agente(mp, tags):
        return Agente(modelo, mp, callbacks=callbacks, tags=tags, politicas=politicas)

    filtro = set(sys.argv[1:])
    casos = [c for c in CASOS if not filtro or c.nombre in filtro]
    consola = Console()
    resultados = []
    for caso in casos:
        consola.print(f"[dim]→ {caso.nombre}…[/]")
        resultados.append(correr_caso(caso, crear_agente, obs))
    if obs:
        obs.cerrar()

    tabla = Table(title="Evals")
    for col in ("caso", "resultado", "chequeos", "tiempo"):
        tabla.add_column(col)
    for r in resultados:
        detalle = r.error or "\n".join(f"{'✓' if ok else '✗'} {n}" for n, ok in r.chequeos)
        tabla.add_row(r.caso, "[green]OK[/]" if r.ok else "[red]FALLA[/]", detalle, f"{r.segundos:.1f} s")
    consola.print(tabla)
    aprobados = sum(r.ok for r in resultados)
    consola.print(f"[bold]{aprobados}/{len(resultados)} casos OK[/]")
    sys.exit(0 if aprobados == len(resultados) else 1)


if __name__ == "__main__":
    main()
