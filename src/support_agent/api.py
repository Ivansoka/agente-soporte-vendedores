"""HTTP API with FastAPI: another input adapter, like the CLI. It only talks
to the agent contract (run_turn / resume / pending_confirmation).

- Auth: one API key per seller (Authorization: Bearer <key>). The seller_id
  comes from the key, NEVER from the body or the URL.
- Keys aren't stored: API_KEYS holds "seller:sha256(key)".
- Confirming a cancellation is a separate endpoint: a text message never
  confirms an irreversible action by mistake.
- Async: endpoints are `async def` and the agent runs with ainvoke over an
  async Postgres pool. While a turn waits for the LLM (seconds), the event
  loop serves other requests: one process holds hundreds of turns at once
  instead of one thread per turn (~40). The tools stay sync: LangChain runs
  them in a thread, so they never block the loop.
- Concurrency: one Langfuse handler per request; a single turn at a time per
  conversation (the second one gets 409); rate limit per seller (429).
  The last two live in memory: enough for ONE instance. With several
  replicas they'd go to Redis or a Postgres lock.

    docker compose up api            chat: http://localhost:8000 · docs: /docs
    docker compose run --rm agent python -m support_agent.api key S-100
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import secrets
import sys
import threading
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path as FilePath
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Path
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from support_agent.graph import Agent, PendingConfirmation, Reply, ToolStarted, TurnResult
from support_agent.models import ConfigError

log = logging.getLogger(__name__)

ThreadId = Path(pattern=r"^[A-Za-z0-9_-]{1,64}$")
PAGE = FilePath(__file__).parent / "web" / "index.html"
# The front loads nothing external and only talks to this API.
CSP = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
       "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


# ---------- Keys ----------

def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def keys_from_env() -> dict[str, str]:
    """API_KEYS="S-100:<sha256>,S-200:<sha256>" → {sha256: seller_id}."""
    keys = {}
    for pair in filter(None, (p.strip() for p in os.getenv("API_KEYS", "").split(","))):
        seller, _, digest = pair.partition(":")
        if not seller or len(digest) != 64:
            raise ConfigError(f"API_KEYS mal formada cerca de '{seller}': va seller:sha256.")
        keys[digest.lower()] = seller
    return keys


# ---------- Concurrency and limits (in memory: one instance) ----------

class ConversationBusy(Exception):
    pass


class TurnsInProgress:
    """One turn at a time per conversation. Two simultaneous messages to the
    same thread would compete for the same history (and the same confirmation)."""

    def __init__(self) -> None:
        self._busy: set[str] = set()
        self._lock = threading.Lock()

    @contextmanager
    def take(self, key: str) -> Iterator[None]:
        with self._lock:
            if key in self._busy:
                raise ConversationBusy(key)
            self._busy.add(key)
        try:
            yield
        finally:
            with self._lock:
                self._busy.discard(key)


class RateLimited(Exception):
    def __init__(self, wait: float):
        self.wait = wait


class SellerRateLimiter:
    """Sliding window: at most `per_minute` requests in the last 60 s.
    Every request calls the LLM: without a limit, a client with a bug (or a
    leaked key) uses up the whole provider quota."""

    def __init__(self, per_minute: int, clock: Callable[[], float] = time.monotonic):
        self._max = per_minute
        self._clock = clock
        self._requests: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def register(self, seller: str) -> float | None:
        """None if it can go through; otherwise, the seconds until a slot frees up."""
        now = self._clock()
        with self._lock:
            requests = self._requests[seller]
            while requests and requests[0] <= now - 60:
                requests.popleft()
            if len(requests) >= self._max:
                return requests[0] + 60 - now
            requests.append(now)
            return None


# ---------- HTTP contract ----------

class MessageIn(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


class ConfirmationIn(BaseModel):
    confirm: bool


class Conversation(BaseModel):
    thread_id: str


class TurnOut(BaseModel):
    type: Literal["reply", "confirmation"]
    text: str | None = None  # type = reply
    escalated: bool = False
    order: dict | None = None  # type = confirmation: what is going to be cancelled
    reason: str | None = None
    tools: list[str] = []
    tokens: dict = {}


def _to_output(r: TurnResult) -> TurnOut:
    tools = [t["name"] for t in r.tools]
    if isinstance(r, PendingConfirmation):
        return TurnOut(type="confirmation", order=r.data.get("order"),
                       reason=r.data.get("reason"), tools=tools)
    return TurnOut(type="reply", text=r.text, escalated=r.escalated,
                   tools=tools, tokens=r.tokens)


# ---------- App ----------

def create_app(
    agent: Agent,
    keys: dict[str, str],
    observer: Any = None,
    rate_limit_per_minute: int = 20,
    clock: Callable[[], float] = time.monotonic,
    checks: dict[str, Callable[[], None]] | None = None,
    on_startup: list[Callable[[], None]] | None = None,
    open_resources: list[Callable[[], Awaitable[None]]] | None = None,
    close_resources: list[Callable[[], Awaitable[None]]] | None = None,
) -> FastAPI:
    """The pieces come in as parameters: tests pass an agent with a fake model.
    `checks`: dependencies /health verifies (name → function that fails if it's down).
    `on_startup`: warm-up tasks; they run in a thread, without delaying startup.
    `open_resources` / `close_resources`: async resources (the Postgres pool of
    the memory), opened before serving and closed on shutdown."""
    in_progress = TurnsInProgress()
    limiter = SellerRateLimiter(rate_limit_per_minute, clock)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        for open_ in open_resources or []:
            await open_()
        for task in on_startup or []:
            threading.Thread(target=task, daemon=True).start()
        yield
        if observer is not None and hasattr(observer, "close"):
            observer.close()  # send pending traces to Langfuse
        for close in close_resources or []:
            await close()

    app = FastAPI(title="Agente de soporte para vendedores", lifespan=lifespan)
    bearer = HTTPBearer(auto_error=False)

    def current_seller(cred: HTTPAuthorizationCredentials | None = Depends(bearer)) -> str:
        seller = keys.get(hash_key(cred.credentials)) if cred else None
        if seller is None:
            raise HTTPException(401, "API key inválida o ausente.",
                                headers={"WWW-Authenticate": "Bearer"})
        return seller

    async def turn(
        seller: str, thread_id: str, fn: Callable[[list | None], Awaitable[TurnResult]],
        confirmation: str | None = None,
    ) -> TurnOut:
        # The request's own handler: the score goes to ITS trace even with others in progress.
        handler = observer.new_handler() if hasattr(observer, "new_handler") else None
        try:
            # First the conversation and then the quota: a 409 doesn't use
            # quota (it never reached the LLM).
            with in_progress.take(f"{seller}:{thread_id}"):
                wait = limiter.register(seller)
                if wait is not None:
                    raise RateLimited(wait)
                r = await fn([handler] if handler is not None else None)
        except ConversationBusy:
            raise HTTPException(409, "Esta conversación ya está procesando otro mensaje. "
                                     "Esperá la respuesta.") from None
        except RateLimited as e:
            raise HTTPException(429, "Demasiados pedidos. Probá de nuevo en un momento.",
                                headers={"Retry-After": str(math.ceil(e.wait))}) from None
        except Exception as e:  # noqa: BLE001 — an error doesn't bring the server down
            log.warning("Error en el turno: %s: %s", type(e).__name__, str(e)[:200])
            log.debug("Detalle", exc_info=True)
            raise HTTPException(
                503, "No pude procesar el mensaje ahora (modelo o servicio no "
                     "disponible). Probá de nuevo en un momento.",
            ) from e
        if observer is not None and isinstance(r, Reply):
            observer.record(r, confirmation, handler=handler)
        return _to_output(r)

    def sse(event: str, data: Any) -> str:
        # ensure_ascii: U+2028/U+2029 travel escaped; raw, they break the line
        # parsing of the event in the browser and the reply would be lost.
        return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=True)}\n\n"

    @app.post("/conversations/{thread_id}/messages/stream")
    async def message_stream(body: MessageIn, thread_id: str = ThreadId,
                             seller: str = Depends(current_seller)) -> StreamingResponse:
        """Same turn as /messages, as Server-Sent Events: `tool` when the model
        decides to use a tool, then `result` (the same TurnOut) or `error`.
        409 and 429 are checked BEFORE opening the stream (real HTTP codes);
        the conversation stays taken until the stream ends."""
        taken = in_progress.take(f"{seller}:{thread_id}")
        try:
            taken.__enter__()
        except ConversationBusy:
            raise HTTPException(409, "Esta conversación ya está procesando otro mensaje. "
                                     "Esperá la respuesta.") from None
        try:
            wait = limiter.register(seller)
            if wait is not None:
                raise HTTPException(429, "Demasiados pedidos. Probá de nuevo en un momento.",
                                    headers={"Retry-After": str(math.ceil(wait))})
            handler = observer.new_handler() if hasattr(observer, "new_handler") else None
        except BaseException:
            # Anything before the stream exists (429, Langfuse failing to build the
            # handler...) releases the conversation: otherwise it stays 409 forever.
            taken.__exit__(None, None, None)
            raise
        released = False

        def release() -> None:
            nonlocal released
            if not released:
                released = True
                taken.__exit__(None, None, None)

        async def events():
            try:
                async for ev in agent.astream_turn(
                    seller, thread_id, body.text,
                    callbacks=[handler] if handler is not None else None,
                ):
                    if isinstance(ev, ToolStarted):
                        yield sse("tool", {"name": ev.name, "args": ev.args})
                        continue
                    if observer is not None and isinstance(ev, Reply):
                        observer.record(ev, None, handler=handler)
                    yield sse("result", _to_output(ev).model_dump())
            except Exception as e:  # noqa: BLE001 — the 200 already went out: it's an event
                log.warning("Error en el turno (stream): %s: %s", type(e).__name__, str(e)[:200])
                yield sse("error", {"detail": "No pude procesar el mensaje ahora (modelo o "
                                              "servicio no disponible). Probá de nuevo en un momento."})
            finally:
                release()  # also on client disconnect (the generator is cancelled)

        # The background task also releases it if the stream never started
        # (client gone before the first event): the conversation never stays taken.
        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
                                 background=BackgroundTask(release))

    @app.get("/", include_in_schema=False)
    def front() -> FileResponse:
        """Web chat: the same API, from the browser (the seller enters the key)."""
        return FileResponse(PAGE, headers={"Content-Security-Policy": CSP,
                                           "X-Content-Type-Options": "nosniff"})

    @app.get("/health")
    def health() -> JSONResponse:
        # Plain `def` on purpose: the ping uses the sync pool, and FastAPI runs
        # `def` endpoints in a thread, so it never blocks the event loop.
        # Checks the dependencies, not just that the process answers: with the
        # database down, the API can't serve and has to say so (503).
        status = {}
        for name, check in (checks or {}).items():
            try:
                check()
                status[name] = "ok"
            except Exception as e:  # noqa: BLE001
                log.warning("Health: %s caído (%s)", name, type(e).__name__)
                status[name] = "down"
        ok = all(v == "ok" for v in status.values())
        return JSONResponse({"ok": ok, **status}, status_code=200 if ok else 503)

    @app.post("/conversations", status_code=201)
    async def new_conversation(seller: str = Depends(current_seller)) -> Conversation:
        return Conversation(thread_id=uuid.uuid4().hex[:8])

    @app.post("/conversations/{thread_id}/messages")
    async def message(body: MessageIn, thread_id: str = ThreadId,
                      seller: str = Depends(current_seller)) -> TurnOut:
        # If a cancellation is waiting, arun_turn returns it again:
        # it has to be answered first at /confirmation.
        return await turn(seller, thread_id,
                          lambda cb: agent.arun_turn(seller, thread_id, body.text, callbacks=cb))

    @app.post("/conversations/{thread_id}/confirmation")
    async def confirmation(body: ConfirmationIn, thread_id: str = ThreadId,
                           seller: str = Depends(current_seller)) -> TurnOut:
        if await agent.apending_confirmation(seller, thread_id) is None:
            raise HTTPException(409, "No hay ninguna cancelación esperando confirmación.")
        answer = "s" if body.confirm else "n"
        return await turn(seller, thread_id,
                          lambda cb: agent.aresume(seller, thread_id, answer, callbacks=cb),
                          answer)

    return app


def app_from_env() -> FastAPI:
    """API composition root (uvicorn calls it with factory=True)."""
    from dotenv import load_dotenv

    from support_agent.graph import create_agent
    from support_agent.observability import Observability
    from support_agent.persistence import create_async_memory, postgres_pool

    load_dotenv()
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(levelname)s %(name)s: %(message)s")
    keys = keys_from_env()
    if not keys:
        raise ConfigError(
            "Falta API_KEYS en el .env. Generá una con: "
            "python -m support_agent.api key S-100"
        )

    obs = Observability.from_env()
    memory = create_async_memory()  # conversations: async pool, opened at startup
    # The Langfuse handler goes per request.
    agent = create_agent(callbacks=[], checkpointer=memory.saver)
    pool = postgres_pool()  # the same pool as the agent (cached by URL)
    checks = {"postgres": lambda: _ping(pool)} if pool is not None else {}
    return create_app(agent, keys, obs,
                      rate_limit_per_minute=int(os.getenv("RATE_LIMIT_PER_MINUTE", "20")),
                      checks=checks,
                      # The first policy question doesn't pay for computing the index.
                      on_startup=[agent.policies.warm_up] if agent.policies else [],
                      open_resources=[memory.open] if memory.open else [],
                      close_resources=[memory.close] if memory.close else [])


def _ping(pool) -> None:
    with pool.connection(timeout=2) as conn:
        conn.execute("SELECT 1")


def main() -> None:
    if sys.argv[1:2] == ["key"] and len(sys.argv) == 3:
        seller, key = sys.argv[2], secrets.token_urlsafe(24)
        print(f"Clave para {seller} (guardala; no se puede recuperar):\n  {key}")
        print(f"Agregá a API_KEYS en el .env (separadas por coma):\n  {seller}:{hash_key(key)}")
        return
    import uvicorn

    uvicorn.run("support_agent.api:app_from_env", factory=True,
                host="0.0.0.0", port=int(os.getenv("PORT", "8000")))


if __name__ == "__main__":
    main()
