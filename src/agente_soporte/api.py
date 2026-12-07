"""API HTTP con FastAPI: otro adaptador de entrada, como la CLI. Solo habla
con el contrato del agente (run_turn / resume / confirmacion_pendiente).

- Auth: API key por vendedor (Authorization: Bearer <clave>). El seller_id
  sale de la clave, NUNCA del body ni de la URL.
- Las claves no se guardan: API_KEYS tiene "seller:sha256(clave)".
- La confirmación de una cancelación es un endpoint aparte: un mensaje de
  texto nunca confirma una acción irreversible por error.
- Concurrencia: un handler de Langfuse por pedido; un solo turno a la vez por
  conversación (el segundo recibe 409); rate limit por vendedor (429).
  Los dos últimos viven en memoria: alcanzan con UNA instancia. Con varias
  réplicas irían a Redis o a un lock de Postgres.

    docker compose up api            chat: http://localhost:8000 · docs: /docs
    docker compose run --rm agente python -m agente_soporte.api clave S-100
"""

from __future__ import annotations

import hashlib
import logging
import os
import math
import secrets
import sys
import threading
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Any, Literal

from pathlib import Path as Ruta

from fastapi import Depends, FastAPI, HTTPException, Path
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from agente_soporte.grafo import Agente, ConfirmacionPendiente, Respuesta, Resultado
from agente_soporte.modelos import ErrorConfiguracion

log = logging.getLogger(__name__)

ThreadId = Path(pattern=r"^[A-Za-z0-9_-]{1,64}$")
PAGINA = Ruta(__file__).parent / "web" / "index.html"
# El front no carga nada externo y solo habla con esta API.
CSP = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
       "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


# ---------- Claves ----------

def hash_clave(clave: str) -> str:
    return hashlib.sha256(clave.encode()).hexdigest()


def claves_desde_env() -> dict[str, str]:
    """API_KEYS="S-100:<sha256>,S-200:<sha256>" → {sha256: seller_id}."""
    claves = {}
    for par in filter(None, (p.strip() for p in os.getenv("API_KEYS", "").split(","))):
        seller, _, digest = par.partition(":")
        if not seller or len(digest) != 64:
            raise ErrorConfiguracion(f"API_KEYS mal formada cerca de '{seller}': va seller:sha256.")
        claves[digest.lower()] = seller
    return claves


# ---------- Concurrencia y límites (en memoria: una instancia) ----------

class ConversacionOcupada(Exception):
    pass


class TurnosEnCurso:
    """Un turno a la vez por conversación. Dos mensajes simultáneos al mismo
    thread competirían por el mismo historial (y por la misma confirmación)."""

    def __init__(self) -> None:
        self._ocupadas: set[str] = set()
        self._lock = threading.Lock()

    @contextmanager
    def tomar(self, clave: str) -> Iterator[None]:
        with self._lock:
            if clave in self._ocupadas:
                raise ConversacionOcupada(clave)
            self._ocupadas.add(clave)
        try:
            yield
        finally:
            with self._lock:
                self._ocupadas.discard(clave)


class Limitado(Exception):
    def __init__(self, espera: float):
        self.espera = espera


class LimitePorVendedor:
    """Ventana deslizante: como mucho `por_minuto` pedidos en los últimos 60 s.
    Cada pedido llama al LLM: sin límite, un cliente con un bug (o una clave
    filtrada) consume toda la cuota del proveedor."""

    def __init__(self, por_minuto: int, reloj: Callable[[], float] = time.monotonic):
        self._max = por_minuto
        self._reloj = reloj
        self._pedidos: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def registrar(self, seller: str) -> float | None:
        """None si puede pasar; si no, los segundos hasta que se libere un lugar."""
        ahora = self._reloj()
        with self._lock:
            pedidos = self._pedidos[seller]
            while pedidos and pedidos[0] <= ahora - 60:
                pedidos.popleft()
            if len(pedidos) >= self._max:
                return pedidos[0] + 60 - ahora
            pedidos.append(ahora)
            return None


# ---------- Contrato HTTP ----------

class MensajeIn(BaseModel):
    texto: str = Field(min_length=1, max_length=4000)


class ConfirmacionIn(BaseModel):
    confirmar: bool


class Conversacion(BaseModel):
    thread_id: str


class Salida(BaseModel):
    tipo: Literal["respuesta", "confirmacion"]
    texto: str | None = None  # tipo = respuesta
    derivado: bool = False
    orden: dict | None = None  # tipo = confirmacion: qué se va a cancelar
    motivo: str | None = None
    tools: list[str] = []
    tokens: dict = {}


def _salida(r: Resultado) -> Salida:
    tools = [t["name"] for t in r.tools]
    if isinstance(r, ConfirmacionPendiente):
        return Salida(tipo="confirmacion", orden=r.datos.get("orden"),
                      motivo=r.datos.get("motivo"), tools=tools)
    return Salida(tipo="respuesta", texto=r.texto, derivado=r.derivado,
                  tools=tools, tokens=r.tokens)


# ---------- App ----------

def crear_app(
    agente: Agente,
    claves: dict[str, str],
    observador: Any = None,
    limite_por_minuto: int = 20,
    reloj: Callable[[], float] = time.monotonic,
    chequeos: dict[str, Callable[[], None]] | None = None,
    al_arrancar: list[Callable[[], None]] | None = None,
) -> FastAPI:
    """Las piezas entran por parámetro: los tests pasan un agente con modelo falso.
    `chequeos`: dependencias que /health verifica (nombre → función que falla si está caída).
    `al_arrancar`: tareas de precalentado; corren en un hilo, sin demorar el arranque."""
    en_curso = TurnosEnCurso()
    limite = LimitePorVendedor(limite_por_minuto, reloj)

    @asynccontextmanager
    async def ciclo(_app: FastAPI):
        for tarea in al_arrancar or []:
            threading.Thread(target=tarea, daemon=True).start()
        yield
        if observador is not None and hasattr(observador, "cerrar"):
            observador.cerrar()  # mandar las trazas pendientes a Langfuse

    app = FastAPI(title="Agente de soporte para vendedores", lifespan=ciclo)
    bearer = HTTPBearer(auto_error=False)

    def vendedor(cred: HTTPAuthorizationCredentials | None = Depends(bearer)) -> str:
        seller = claves.get(hash_clave(cred.credentials)) if cred else None
        if seller is None:
            raise HTTPException(401, "API key inválida o ausente.",
                                headers={"WWW-Authenticate": "Bearer"})
        return seller

    def turno(
        seller: str, thread_id: str, fn: Callable[[list | None], Resultado],
        confirmacion: str | None = None,
    ) -> Salida:
        # Handler propio del pedido: el score va a SU traza aunque haya otros en curso.
        handler = observador.nuevo_handler() if hasattr(observador, "nuevo_handler") else None
        try:
            # Primero la conversación y después el cupo: un 409 no gasta cupo
            # (no llegó a usar el LLM).
            with en_curso.tomar(f"{seller}:{thread_id}"):
                espera = limite.registrar(seller)
                if espera is not None:
                    raise Limitado(espera)
                r = fn([handler] if handler is not None else None)
        except ConversacionOcupada:
            raise HTTPException(409, "Esta conversación ya está procesando otro mensaje. "
                                     "Esperá la respuesta.") from None
        except Limitado as e:
            raise HTTPException(429, "Demasiados pedidos. Probá de nuevo en un momento.",
                                headers={"Retry-After": str(math.ceil(e.espera))}) from None
        except Exception as e:  # noqa: BLE001 — un error no tira el servidor
            log.warning("Error en el turno: %s: %s", type(e).__name__, str(e)[:200])
            log.debug("Detalle", exc_info=True)
            raise HTTPException(
                503, "No pude procesar el mensaje ahora (modelo o servicio no "
                     "disponible). Probá de nuevo en un momento.",
            ) from e
        if observador is not None and isinstance(r, Respuesta):
            observador.registrar(r, confirmacion, handler=handler)
        return _salida(r)

    @app.get("/", include_in_schema=False)
    def front() -> FileResponse:
        """Chat web: la misma API, desde el navegador (la clave la pone el vendedor)."""
        return FileResponse(PAGINA, headers={"Content-Security-Policy": CSP,
                                             "X-Content-Type-Options": "nosniff"})

    @app.get("/health")
    def health() -> JSONResponse:
        # Verifica las dependencias, no solo que el proceso responda: con la
        # base caída, la API no puede atender y tiene que decirlo (503).
        estado = {}
        for nombre, chequear in (chequeos or {}).items():
            try:
                chequear()
                estado[nombre] = "ok"
            except Exception as e:  # noqa: BLE001
                log.warning("Health: %s caído (%s)", nombre, type(e).__name__)
                estado[nombre] = "caído"
        ok = all(v == "ok" for v in estado.values())
        return JSONResponse({"ok": ok, **estado}, status_code=200 if ok else 503)

    @app.post("/conversaciones", status_code=201)
    def nueva_conversacion(seller: str = Depends(vendedor)) -> Conversacion:
        return Conversacion(thread_id=uuid.uuid4().hex[:8])

    @app.post("/conversaciones/{thread_id}/mensajes")
    def mensaje(body: MensajeIn, thread_id: str = ThreadId,
                seller: str = Depends(vendedor)) -> Salida:
        # Si hay una cancelación esperando, run_turn la devuelve de nuevo:
        # primero hay que responderla en /confirmacion.
        return turno(seller, thread_id,
                     lambda cb: agente.run_turn(seller, thread_id, body.texto, callbacks=cb))

    @app.post("/conversaciones/{thread_id}/confirmacion")
    def confirmacion(body: ConfirmacionIn, thread_id: str = ThreadId,
                     seller: str = Depends(vendedor)) -> Salida:
        if agente.confirmacion_pendiente(seller, thread_id) is None:
            raise HTTPException(409, "No hay ninguna cancelación esperando confirmación.")
        respuesta = "s" if body.confirmar else "n"
        return turno(seller, thread_id,
                     lambda cb: agente.resume(seller, thread_id, respuesta, callbacks=cb),
                     respuesta)

    return app


def app_desde_env() -> FastAPI:
    """Composition root de la API (uvicorn la llama con factory=True)."""
    from dotenv import load_dotenv

    from agente_soporte.grafo import crear_agente
    from agente_soporte.observabilidad import Observabilidad

    load_dotenv()
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(levelname)s %(name)s: %(message)s")
    claves = claves_desde_env()
    if not claves:
        raise ErrorConfiguracion(
            "Falta API_KEYS en el .env. Generá una con: "
            "python -m agente_soporte.api clave S-100"
        )
    from agente_soporte.persistencia import pool_postgres

    obs = Observabilidad.desde_env()
    agente = crear_agente(callbacks=[])  # el handler de Langfuse va por pedido
    pool = pool_postgres()  # el mismo pool del agente (cacheado por URL)
    chequeos = {"postgres": lambda: _ping(pool)} if pool is not None else {}
    return crear_app(agente, claves, obs,
                     limite_por_minuto=int(os.getenv("RATE_LIMIT_POR_MINUTO", "20")),
                     chequeos=chequeos,
                     # La primera pregunta de políticas no paga el cálculo del índice.
                     al_arrancar=[agente.politicas.precalentar] if agente.politicas else [])


def _ping(pool) -> None:
    with pool.connection(timeout=2) as conn:
        conn.execute("SELECT 1")


def main() -> None:
    if sys.argv[1:2] == ["clave"] and len(sys.argv) == 3:
        seller, clave = sys.argv[2], secrets.token_urlsafe(24)
        print(f"Clave para {seller} (guardala; no se puede recuperar):\n  {clave}")
        print(f"Agregá a API_KEYS en el .env (separadas por coma):\n  {seller}:{hash_clave(clave)}")
        return
    import uvicorn

    uvicorn.run("agente_soporte.api:app_desde_env", factory=True,
                host="0.0.0.0", port=int(os.getenv("PORT", "8000")))


if __name__ == "__main__":
    main()
