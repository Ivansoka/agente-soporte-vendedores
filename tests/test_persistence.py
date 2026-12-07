"""Memory in Postgres. They only run with DATABASE_URL (docker compose sets
it); without a database they're skipped and the rest of the suite runs offline."""

import asyncio
import os
import uuid

import pytest

from support_agent.graph import Agent
from support_agent.marketplace import SimulatedMarketplace
from support_agent.models import ConfigError
from support_agent.persistence import create_async_memory, create_checkpointer
from tests.fakes import FakeModel, calls, replies

with_postgres = pytest.mark.skipif(not os.getenv("DATABASE_URL"), reason="no DATABASE_URL")


def agent(checkpointer, *script):
    mp = SimulatedMarketplace(sleep=lambda s: None)
    return Agent(FakeModel(messages=iter(script)), mp, checkpointer=checkpointer)


def history(ag, seller, thread):
    cfg = {"configurable": {"thread_id": f"{seller}:{thread}", "seller_id": seller}}
    return ag.graph.get_state(cfg).values.get("messages", [])


def test_without_database_url_uses_memory(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert type(create_checkpointer()).__name__ == "InMemorySaver"


def test_unreachable_database_fails_at_startup(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://x:x@127.0.0.1:1/x?connect_timeout=1")
    with pytest.raises(ConfigError, match="Postgres"):
        create_checkpointer()


@with_postgres
def test_the_conversation_survives_a_restart():
    thread = uuid.uuid4().hex[:8]
    first = agent(create_checkpointer(), replies("Hola, soy el agente."))
    first.run_turn("S-100", thread, "hola")
    # "Restart": another instance, another checkpointer, same database.
    second = agent(create_checkpointer())
    texts = [m.content for m in history(second, "S-100", thread)]
    assert texts == ["hola", "Hola, soy el agente."]


@with_postgres
def test_a_pending_confirmation_survives_a_restart():
    thread = uuid.uuid4().hex[:8]
    first = agent(create_checkpointer(), calls("cancelar_orden", order_id="1043", motivo="x"))
    first.run_turn("S-100", thread, "cancelá la 1043")
    second = agent(create_checkpointer())
    r = second.run_turn("S-100", thread, "¿y?")  # asks the pending question again
    assert type(r).__name__ == "PendingConfirmation"


@with_postgres
def test_another_seller_cannot_see_the_conversation_even_knowing_the_id():
    thread = uuid.uuid4().hex[:8]
    ag = agent(create_checkpointer(), replies("Tu orden 1043 está pagada."))
    ag.run_turn("S-100", thread, "¿y la 1043?")
    assert history(ag, "S-200", thread) == []


def test_database_down_closes_the_pool(monkeypatch):
    import psycopg_pool

    from support_agent.persistence import _pool

    closed = []
    original = psycopg_pool.ConnectionPool.close
    monkeypatch.setattr(psycopg_pool.ConnectionPool, "close",
                        lambda self, *a, **k: (closed.append(1), original(self, *a, **k)))
    with pytest.raises(ConfigError):
        _pool("postgresql://nobody:nothing@127.0.0.1:1/nothing")
    assert closed


@with_postgres
def test_the_api_async_memory_shares_conversations_with_the_cli():
    """The API (AsyncPostgresSaver) and the CLI (PostgresSaver) use the same
    tables: a conversation started in one continues in the other."""
    thread = uuid.uuid4().hex[:8]
    agent(create_checkpointer(), replies("Hola desde la CLI.")).run_turn("S-100", thread, "hola")

    async def from_the_api():
        memory = create_async_memory()
        await memory.open()
        try:
            ag = agent(memory.saver, replies("Hola desde la API."))
            return await ag.arun_turn("S-100", thread, "¿seguís?"), ag
        finally:
            await memory.close()

    r, _ = asyncio.run(from_the_api())
    assert r.text == "Hola desde la API."
    texts = [m.content for m in history(agent(create_checkpointer()), "S-100", thread)]
    assert texts == ["hola", "Hola desde la CLI.", "¿seguís?", "Hola desde la API."]


def test_without_database_url_async_memory_is_in_memory(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    memory = create_async_memory()
    assert type(memory.saver).__name__ == "InMemorySaver" and memory.open is None
