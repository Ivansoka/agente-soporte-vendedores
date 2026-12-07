"""HTTP API end to end with the fake model."""

import asyncio
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient
from langchain_core.callbacks import BaseCallbackHandler

from support_agent.api import create_app, hash_key, keys_from_env
from support_agent.domain import OrderStatus
from support_agent.graph import Agent, Reply
from support_agent.marketplace import SimulatedMarketplace
from tests.fakes import FakeModel, calls, replies

S100 = {"Authorization": "Bearer key-100"}
S200 = {"Authorization": "Bearer key-200"}


class Observer:
    def __init__(self):
        self.records = []

    def record(self, result, confirmation, handler=None):
        self.records.append((result.text, confirmation))


def client(script):
    mp = SimulatedMarketplace(sleep=lambda s: None)
    agent = Agent(FakeModel(messages=iter(script)), mp)
    obs = Observer()
    keys = {hash_key("key-100"): "S-100", hash_key("key-200"): "S-200"}
    return TestClient(create_app(agent, keys, obs)), mp, obs


def test_missing_or_invalid_key_is_401():
    c, _, _ = client([])
    assert c.get("/health").status_code == 200  # no auth
    assert c.post("/conversations").status_code == 401
    assert c.post("/conversations", headers={"Authorization": "Bearer other"}).status_code == 401


def test_lookup():
    c, _, obs = client([calls("consultar_orden", order_id="1043"), replies("Está pagada.")])
    r = c.post("/conversations", headers=S100)
    assert r.status_code == 201
    tid = r.json()["thread_id"]
    r = c.post(f"/conversations/{tid}/messages", json={"text": "¿y la 1043?"}, headers=S100)
    assert r.status_code == 200
    assert r.json() | {"tokens": {}} == {
        "type": "reply", "text": "Está pagada.", "escalated": False,
        "order": None, "reason": None, "tools": ["consultar_orden"], "tokens": {},
    }
    assert obs.records == [("Está pagada.", None)]


def test_cancellation_with_confirmation():
    c, mp, obs = client([calls("cancelar_orden", order_id="1043", motivo="sin stock"),
                         replies("Cancelada.")])
    r = c.post("/conversations/t1/messages", json={"text": "cancelá la 1043"}, headers=S100).json()
    assert r["type"] == "confirmation" and r["order"]["order_id"] == "1043"
    assert r["reason"] == "sin stock"
    assert mp.get_order("S-100", "1043").status == OrderStatus.PAID  # not yet

    # A text message does NOT confirm: it asks for the confirmation again.
    r = c.post("/conversations/t1/messages", json={"text": "sí"}, headers=S100).json()
    assert r["type"] == "confirmation"

    r = c.post("/conversations/t1/confirmation", json={"confirm": True}, headers=S100).json()
    assert r["type"] == "reply" and r["text"] == "Cancelada."
    assert mp.get_order("S-100", "1043").status == OrderStatus.CANCELLED
    assert obs.records == [("Cancelada.", "s")]


def test_confirm_with_nothing_pending_is_409():
    c, _, _ = client([])
    r = c.post("/conversations/t1/confirmation", json={"confirm": True}, headers=S100)
    assert r.status_code == 409


def test_another_seller_cannot_confirm_even_knowing_the_thread():
    c, mp, _ = client([calls("cancelar_orden", order_id="1043", motivo="x")])
    c.post("/conversations/t1/messages", json={"text": "cancelá la 1043"}, headers=S100)
    r = c.post("/conversations/t1/confirmation", json={"confirm": True}, headers=S200)
    assert r.status_code == 409  # for S-200 that conversation doesn't exist
    assert mp.get_order("S-100", "1043").status == OrderStatus.PAID


def test_the_seller_in_the_body_is_ignored():
    c, _, _ = client([calls("consultar_orden", order_id="2001"), replies("No la encontré.")])
    r = c.post("/conversations/t1/messages", headers=S100,
               json={"text": "¿y la 2001?", "seller_id": "S-200"}).json()
    assert r["text"] == "No la encontré."  # still S-100


def test_model_down_is_503_and_the_server_keeps_going():
    c, _, _ = client([])  # the empty script makes the fake model fail
    r = c.post("/conversations/t1/messages", json={"text": "hola"}, headers=S100)
    assert r.status_code == 503 and "Probá de nuevo" in r.json()["detail"]
    assert c.get("/health").status_code == 200


def test_validations():
    c, _, _ = client([])
    assert c.post("/conversations/t1/messages", json={"text": ""}, headers=S100).status_code == 422
    assert c.post("/conversations/a%20b/messages", json={"text": "x"}, headers=S100).status_code == 422


def test_keys_from_env(monkeypatch):
    from support_agent.models import ConfigError

    monkeypatch.setenv("API_KEYS", f"S-100:{hash_key('k')}, S-200:{hash_key('j')}")
    assert keys_from_env() == {hash_key("k"): "S-100", hash_key("j"): "S-200"}
    monkeypatch.setenv("API_KEYS", "S-100:short")
    with pytest.raises(ConfigError):
        keys_from_env()


# ---------- Concurrency and limits ----------

class FakeHandler(BaseCallbackHandler):
    """Like Langfuse's: notes the trace (root run_id) of the turn it saw."""

    def __init__(self):
        self.last_trace_id = None

    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, **kw):
        if parent_run_id is None:
            self.last_trace_id = str(run_id)


class PerRequestObserver:
    def __init__(self):
        self.handlers, self.records = [], []

    def new_handler(self):
        h = FakeHandler()
        self.handlers.append(h)
        return h

    def record(self, result, confirmation, handler=None):
        self.records.append((result.text, handler.last_trace_id))


def test_each_request_records_on_its_own_trace():
    mp = SimulatedMarketplace(sleep=lambda s: None)
    obs = PerRequestObserver()
    agent = Agent(FakeModel(messages=iter([replies("uno"), replies("dos")])), mp)
    c = TestClient(create_app(agent, {hash_key("key-100"): "S-100"}, obs))
    c.post("/conversations/a/messages", json={"text": "1"}, headers=S100)
    c.post("/conversations/b/messages", json={"text": "2"}, headers=S100)
    traces = [t for _, t in obs.records]
    assert len(obs.handlers) == 2 and None not in traces and traces[0] != traces[1]
    assert traces == [h.last_trace_id for h in obs.handlers]


class SlowAgent:
    """arun_turn stays waiting until the test releases it (without blocking
    the event loop: the wait goes to a thread)."""

    def __init__(self):
        self.inside, self.release = threading.Event(), threading.Event()

    async def arun_turn(self, seller, thread, text, callbacks=None):
        self.inside.set()
        await asyncio.to_thread(self.release.wait, 5)
        return Reply(text="listo")


def test_one_turn_at_a_time_per_conversation():
    agent = SlowAgent()
    c = TestClient(create_app(agent, {hash_key("key-100"): "S-100"}))
    first = {}
    thread = threading.Thread(target=lambda: first.update(
        r=c.post("/conversations/t1/messages", json={"text": "1"}, headers=S100)))
    thread.start()
    assert agent.inside.wait(5)
    # Same conversation while the first one is in progress → 409.
    r = c.post("/conversations/t1/messages", json={"text": "2"}, headers=S100)
    assert r.status_code == 409
    agent.release.set()
    thread.join(5)
    assert first["r"].status_code == 200
    # Once the first one ends, the conversation is released.
    assert c.post("/conversations/t1/messages", json={"text": "3"}, headers=S100).status_code == 200


def test_another_conversation_does_not_wait():
    agent = SlowAgent()
    c = TestClient(create_app(agent, {hash_key("key-100"): "S-100"}))
    thread = threading.Thread(target=lambda: c.post(
        "/conversations/t1/messages", json={"text": "1"}, headers=S100))
    thread.start()
    assert agent.inside.wait(5)
    agent.release.set()  # t2 isn't blocked by t1
    assert c.post("/conversations/t2/messages", json={"text": "2"}, headers=S100).status_code == 200
    thread.join(5)


def test_rate_limit_per_seller():
    class FastAgent:
        async def arun_turn(self, *a, callbacks=None):
            return Reply(text="ok")

    now = [1000.0]
    keys = {hash_key("key-100"): "S-100", hash_key("key-200"): "S-200"}
    c = TestClient(create_app(FastAgent(), keys, rate_limit_per_minute=2, clock=lambda: now[0]))
    send = lambda h: c.post("/conversations/t/messages", json={"text": "x"}, headers=h)
    assert [send(S100).status_code for _ in range(2)] == [200, 200]
    r = send(S100)
    assert r.status_code == 429 and r.headers["Retry-After"] == "60"
    assert send(S200).status_code == 200  # the limit is per seller
    now[0] += 61  # the window passed
    assert send(S100).status_code == 200


def test_the_front_is_served_without_auth_and_with_csp():
    c, _, _ = client([])
    r = c.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "Soporte para vendedores" in r.text
    assert "connect-src 'self'" in r.headers["content-security-policy"]
    assert "https://" not in r.text  # nothing external: no CDNs, no fonts
    # The front uses the current API contract.
    for path in ('"/conversations"', '"/conversations/"', '"/messages/stream"', '"/confirmation"'):
        assert path in r.text
    assert "out.type" in r.text and "{ confirm }" in r.text and "{ text }" in r.text


def test_a_409_does_not_use_rate_limit_quota():
    agent = SlowAgent()
    c = TestClient(create_app(agent, {hash_key("key-100"): "S-100"}, rate_limit_per_minute=2))
    thread = threading.Thread(target=lambda: c.post(
        "/conversations/t1/messages", json={"text": "1"}, headers=S100))
    thread.start()  # uses the 1st slot of the quota
    assert agent.inside.wait(5)
    for _ in range(3):  # retries while it waits: 409 and they don't count
        assert c.post("/conversations/t1/messages", json={"text": "x"}, headers=S100).status_code == 409
    agent.release.set()
    thread.join(5)
    assert c.post("/conversations/t2/messages", json={"text": "2"}, headers=S100).status_code == 200
    assert c.post("/conversations/t3/messages", json={"text": "3"}, headers=S100).status_code == 429


def test_health_checks_the_dependencies():
    def down():
        raise ConnectionError("no database")

    keys = {hash_key("key-100"): "S-100"}
    healthy = TestClient(create_app(object(), keys, checks={"postgres": lambda: None}))
    assert healthy.get("/health").json() == {"ok": True, "postgres": "ok"}
    broken = TestClient(create_app(object(), keys, checks={"postgres": down}))
    r = broken.get("/health")
    assert r.status_code == 503 and r.json() == {"ok": False, "postgres": "down"}


def test_startup_tasks_run_on_start():
    ready = threading.Event()
    app = create_app(object(), {}, on_startup=[ready.set])
    with TestClient(app):  # triggers the lifespan
        assert ready.wait(2)


def test_async_one_process_serves_many_turns_at_once():
    """The point of async: 20 turns that each wait 0.5 s for the "LLM" take
    ~0.5 s in total, not 10 s. Without threads: everything on one event loop."""
    import httpx

    class LLMThatTakes:
        def __init__(self):
            self.inside = self.max_inside = 0

        async def arun_turn(self, seller, thread, text, callbacks=None):
            self.inside += 1
            self.max_inside = max(self.max_inside, self.inside)
            await asyncio.sleep(0.5)  # waiting for the model: the loop serves others
            self.inside -= 1
            return Reply(text=f"ok {thread}")

    agent = LLMThatTakes()
    app = create_app(agent, {hash_key("key-100"): "S-100"}, rate_limit_per_minute=100)

    async def twenty_at_once():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://api") as c:
            return await asyncio.gather(*[
                c.post(f"/conversations/t{i}/messages", json={"text": "hola"}, headers=S100)
                for i in range(20)
            ])

    start = time.perf_counter()
    responses = asyncio.run(twenty_at_once())
    elapsed = time.perf_counter() - start
    assert [r.status_code for r in responses] == [200] * 20
    assert agent.max_inside == 20  # all 20 were waiting at the same time
    assert elapsed < 2  # one after the other it would be 10 s



# ---------- Streaming (SSE) ----------

def events_of(response) -> list[tuple[str, dict]]:
    out = []
    for block in response.text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def test_stream_sends_the_tool_and_then_the_result():
    c, _, obs = client([calls("consultar_orden", order_id="1043"), replies("Está pagada.")])
    r = c.post("/conversations/t1/messages/stream", json={"text": "¿la 1043?"}, headers=S100)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = events_of(r)
    assert events[0] == ("tool", {"name": "consultar_orden", "args": {"order_id": "1043"}})
    assert events[-1][0] == "result" and events[-1][1]["text"] == "Está pagada."
    assert obs.records == [("Está pagada.", None)]  # recorded like /messages
    # The conversation was released when the stream ended.
    c2 = c.post("/conversations/t1/messages", json={"text": "x"}, headers=S100)
    assert c2.status_code != 409


def test_stream_ends_in_the_confirmation():
    c, mp, _ = client([calls("cancelar_orden", order_id="1043", motivo="x"), replies("Cancelada.")])
    events = events_of(c.post("/conversations/t1/messages/stream", json={"text": "cancelá"}, headers=S100))
    assert events[-1][0] == "result" and events[-1][1]["type"] == "confirmation"
    r = c.post("/conversations/t1/confirmation", json={"confirm": True}, headers=S100)
    assert r.json()["text"] == "Cancelada." and mp.get_order("S-100", "1043").status == OrderStatus.CANCELLED


def test_stream_error_is_an_event_and_releases_the_conversation():
    c, _, _ = client([])  # the script runs out: the fake model fails
    events = events_of(c.post("/conversations/t1/messages/stream", json={"text": "hola"}, headers=S100))
    assert events == [("error", {"detail": events[0][1]["detail"]})] and "Probá de nuevo" in events[0][1]["detail"]
    assert c.post("/conversations/t1/messages/stream", json={"text": "x"}, headers=S100).status_code == 200


def test_stream_busy_conversation_is_a_real_409():
    agent = SlowAgent()
    c = TestClient(create_app(agent, {hash_key("key-100"): "S-100"}))
    thread = threading.Thread(target=lambda: c.post(
        "/conversations/t1/messages", json={"text": "1"}, headers=S100))
    thread.start()
    assert agent.inside.wait(5)
    r = c.post("/conversations/t1/messages/stream", json={"text": "2"}, headers=S100)
    assert r.status_code == 409  # before opening the stream: a real HTTP code
    agent.release.set()
    thread.join(5)


def test_stream_requires_the_key_and_counts_for_the_rate_limit():
    c, _, _ = client([replies("a"), replies("b"), replies("c")])
    assert c.post("/conversations/t/messages/stream", json={"text": "x"}).status_code == 401
    app_limited = create_app(Agent(FakeModel(messages=iter([replies("a")])),
                                   SimulatedMarketplace(sleep=lambda s: None)),
                             {hash_key("key-100"): "S-100"}, rate_limit_per_minute=1)
    lc = TestClient(app_limited)
    assert lc.post("/conversations/t/messages/stream", json={"text": "x"}, headers=S100).status_code == 200
    r = lc.post("/conversations/u/messages/stream", json={"text": "x"}, headers=S100)
    assert r.status_code == 429 and "Retry-After" in r.headers



def test_stream_escapes_line_separators():
    # U+2028 raw inside "data:" breaks the browser's line parsing.
    c, _, _ = client([replies("uno\u2028dos")])
    r = c.post("/conversations/t1/messages/stream", json={"text": "x"}, headers=S100)
    assert "\u2028" not in r.text and "\\u2028" in r.text
    assert events_of(r)[-1][1]["text"] == "uno\u2028dos"


def test_stream_releases_the_conversation_if_the_handler_fails():
    class BrokenObserver:
        def new_handler(self):
            raise RuntimeError("langfuse down")

    agent = Agent(FakeModel(messages=iter([replies("ok")])), SimulatedMarketplace(sleep=lambda s: None))
    c = TestClient(create_app(agent, {hash_key("key-100"): "S-100"}, BrokenObserver()),
                   raise_server_exceptions=False)
    assert c.post("/conversations/t1/messages/stream", json={"text": "x"}, headers=S100).status_code == 500
    # Same app, same conversation: it must not be stuck (409).
    ok = TestClient(c.app, raise_server_exceptions=False).post("/conversations/t1/messages/stream", json={"text": "x"}, headers=S100)
    assert ok.status_code != 409
