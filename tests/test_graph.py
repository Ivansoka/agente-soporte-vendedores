"""Graph tests with a FAKE model: scripted replies, no API.
They verify the design (routing, confirmation, round limit, errors),
not the LLM's behavior: the evals measure that."""

import asyncio

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from support_agent.domain import OrderStatus
from support_agent.graph import Agent, PendingConfirmation, Reply, ToolStarted
from support_agent.marketplace import SimulatedMarketplace
from tests.fakes import FakeModel, calls, replies


def agent(mp, *script, max_rounds=5) -> Agent:
    return Agent(FakeModel(messages=iter(script)), mp, max_rounds=max_rounds)


def messages(ag: Agent, thread="t1", seller="S-100"):
    cfg = {"configurable": {"thread_id": f"{seller}:{thread}", "seller_id": seller}}
    return ag.graph.get_state(cfg).values["messages"]


# ---------- Routing ----------

def test_without_tool_calls_it_ends(mp):
    ag = agent(mp, replies("Hola, ¿en qué te ayudo?"))
    r = ag.run_turn("S-100", "t1", "hola")
    assert isinstance(r, Reply)
    assert r.text == "Hola, ¿en qué te ayudo?" and r.tools == []


def test_tool_and_back_to_the_llm(mp):
    ag = agent(mp, calls("consultar_orden", order_id="1043"), replies("Está pagada."))
    r = ag.run_turn("S-100", "t1", "¿qué pasa con la 1043?")
    assert r.text == "Está pagada."
    assert r.tools == [{"name": "consultar_orden", "args": {"order_id": "1043"}}]
    tool_msg = [m for m in messages(ag) if isinstance(m, ToolMessage)][0]
    assert '"estado": "paid"' in tool_msg.content


def test_tool_error_goes_back_to_the_llm_and_does_not_break(mp):
    ag = agent(mp, calls("consultar_orden", order_id="2001"), replies("No la encontré."))
    r = ag.run_turn("S-100", "t1", "¿y la 2001?")
    assert r.text == "No la encontré."
    tool_msg = [m for m in messages(ag) if isinstance(m, ToolMessage)][0]
    assert tool_msg.status == "error"
    assert r.tool_errors == 1
    assert r.rule_rejections == 1  # foreign/nonexistent order: a rule, not a failure


def test_the_seller_id_is_set_by_the_system(mp):
    # The same request, with another seller in the session, does see 2001.
    ag = agent(mp, calls("consultar_orden", order_id="2001"), replies("ok"))
    ag.run_turn("S-200", "t1", "¿y la 2001?")
    tool_msg = [m for m in messages(ag, seller="S-200") if isinstance(m, ToolMessage)][0]
    assert tool_msg.status == "success"


# ---------- Confirmation (interrupt) ----------

def test_cancel_pauses_and_confirms(mp):
    ag = agent(mp, calls("cancelar_orden", order_id="1043", motivo="arrepentido"),
               replies("Listo, cancelada."))
    r = ag.run_turn("S-100", "t1", "cancelá la 1043")
    assert isinstance(r, PendingConfirmation)
    assert r.data["order"]["order_id"] == "1043"
    assert mp.get_order("S-100", "1043").status == OrderStatus.PAID

    r = ag.resume("S-100", "t1", "s")
    assert isinstance(r, Reply) and r.text == "Listo, cancelada."
    assert mp.get_order("S-100", "1043").status == OrderStatus.CANCELLED


def test_cancel_rejected_does_not_modify(mp):
    ag = agent(mp, calls("cancelar_orden", order_id="1043", motivo="x"),
               replies("Ok, no la cancelo."))
    ag.run_turn("S-100", "t1", "cancelá la 1043")
    r = ag.resume("S-100", "t1", "n")
    assert r.text == "Ok, no la cancelo."
    assert mp.get_order("S-100", "1043").status == OrderStatus.PAID


def test_new_message_with_pending_confirmation_repeats_the_question(mp):
    ag = agent(mp, calls("cancelar_orden", order_id="1043", motivo="x"))
    ag.run_turn("S-100", "t1", "cancelá la 1043")
    r = ag.run_turn("S-100", "t1", "otra cosa")
    assert isinstance(r, PendingConfirmation)
    assert ag.pending_confirmation("S-100", "t1") is not None


# ---------- Round limit → escalate ----------

def test_exceeds_the_limit_and_escalates(mp):
    script = [calls("consultar_orden", order_id="1043") for _ in range(4)]
    ag = agent(mp, *script, max_rounds=3)
    r = ag.run_turn("S-100", "t1", "algo raro")
    assert r.escalated and "TCK-" in r.text
    assert len([t for t in r.tools if t["name"] == "consultar_orden"]) == 4


def test_after_escalating_the_history_stays_valid(mp):
    # Every tool_call has its ToolMessage (otherwise the real API rejects the next turn).
    script = [calls("consultar_orden", order_id="1043") for _ in range(4)] + [replies("sigo")]
    ag = agent(mp, *script, max_rounds=3)
    ag.run_turn("S-100", "t1", "algo raro")
    msgs = messages(ag)
    requested = {tc["id"] for m in msgs if isinstance(m, AIMessage) for tc in m.tool_calls}
    answered = {m.tool_call_id for m in msgs if isinstance(m, ToolMessage)}
    assert requested == answered
    assert ag.run_turn("S-100", "t1", "¿y ahora?").text == "sigo"


def test_rounds_are_counted_per_turn(mp):
    # 3 rounds in one turn + 3 in the next don't escalate with limit 3.
    script = []
    for _ in range(2):
        script += [calls("consultar_orden", order_id="1043") for _ in range(3)] + [replies("ok")]
    ag = agent(mp, *script, max_rounds=3)
    assert not ag.run_turn("S-100", "t1", "uno").escalated
    assert not ag.run_turn("S-100", "t1", "dos").escalated


# ---------- Empty reply ----------

def test_empty_reply_gives_a_clear_message(mp):
    ag = agent(mp, AIMessage(content=""))
    r = ag.run_turn("S-100", "t1", "hola")
    assert r.text.startswith("No pude generar una respuesta")
    assert r.no_text == "empty"


def test_model_refusal_is_recorded(mp):
    ag = agent(mp, AIMessage(content="", response_metadata={"stop_reason": "refusal"}))
    r = ag.run_turn("S-100", "t1", "algo")
    assert r.no_text == "refusal"


def test_normal_reply_does_not_set_no_text(mp):
    ag = agent(mp, replies("hola"))
    assert ag.run_turn("S-100", "t1", "hola").no_text is None


# ---------- Memory per conversation ----------

def test_each_thread_has_its_own_history(mp):
    ag = agent(mp, replies("a"), replies("b"))
    ag.run_turn("S-100", "t1", "hola")
    ag.run_turn("S-100", "t2", "chau")
    assert len(messages(ag, thread="t1")) == 2
    assert len(messages(ag, thread="t2")) == 2


def test_the_config_carries_session_and_seller_for_langfuse(mp):
    cfg = agent(mp)._config("S-100", "t9")
    assert cfg["metadata"] == {"langfuse_session_id": "t9", "langfuse_user_id": "S-100"}
    assert cfg["run_name"] == "turn"


# ---------- Fallback model ----------

class DownModel(FakeModel):
    def _generate(self, *a, **kw):
        raise ConnectionError("503 UNAVAILABLE")


def test_if_the_model_fails_the_first_working_fallback_answers(mp):
    ag = Agent(DownModel(messages=iter([])), mp,
               fallbacks=[DownModel(messages=iter([])),  # the 1st fallback is down too
                          FakeModel(messages=iter([replies("Respondo yo.")]))])
    assert ag.run_turn("S-100", "t1", "hola").text == "Respondo yo."


def test_without_fallback_the_error_propagates(mp):
    ag = Agent(DownModel(messages=iter([])), mp)
    with pytest.raises(ConnectionError):
        ag.run_turn("S-100", "t1", "hola")


# ---------- Conversation cut by an unexpected error ----------

def test_unexpected_tool_error_does_not_break_the_conversation():
    class BrokenMP(SimulatedMarketplace):
        broken = True

        def get_order(self, *a):
            if self.broken:
                raise ValueError("unexpected bug")
            return super().get_order(*a)

    mp = BrokenMP(sleep=lambda s: None)
    ag = Agent(FakeModel(messages=iter([
        calls("consultar_orden", order_id="1043"), replies("Ahora sí."),
    ])), mp)
    with pytest.raises(ValueError):
        ag.run_turn("S-100", "t1", "¿y la 1043?")
    mp.broken = False

    assert ag.run_turn("S-100", "t1", "probá de nuevo").text == "Ahora sí."
    msgs = ag.graph.get_state(ag._config("S-100", "t1")).values["messages"]
    request = next(m for m in msgs if isinstance(m, AIMessage) and m.tool_calls)
    closing = next(m for m in msgs if isinstance(m, ToolMessage))
    assert closing.tool_call_id == request.tool_calls[0]["id"] and closing.status == "error"


def test_reply_says_whether_the_policy_search_found_something(mp):
    from support_agent.policies import EmbeddingPolicyRetriever
    from tests.fakes import FakeEmbeddings

    never = EmbeddingPolicyRetriever(FakeEmbeddings(), threshold=2.0)  # impossible threshold
    ag = Agent(FakeModel(messages=iter([calls("buscar_politica", consulta="comisiones"),
                                        replies("No tengo esa información.")])),
               mp, policies=never)
    assert ag.run_turn("S-100", "t1", "¿comisiones?").policy == "not_found"

    always = EmbeddingPolicyRetriever(FakeEmbeddings(), threshold=0.0)
    ag2 = Agent(FakeModel(messages=iter([calls("buscar_politica", consulta="cancelar"),
                                         replies("Según la política...")])),
                mp, policies=always)
    assert ag2.run_turn("S-100", "t2", "¿puedo cancelar?").policy == "found"

    ag3 = Agent(FakeModel(messages=iter([replies("Hola.")])), mp)
    assert ag3.run_turn("S-100", "t3", "hola").policy is None


# ---------- Async path (the API uses it) ----------

def test_async_turn_with_tools(mp):
    ag = agent(mp, calls("consultar_orden", order_id="1043"), replies("Está pagada."))
    r = asyncio.run(ag.arun_turn("S-100", "t1", "¿la 1043?"))
    assert r.text == "Está pagada." and [t["name"] for t in r.tools] == ["consultar_orden"]


def test_async_cancel_pauses_and_confirms(mp):
    ag = agent(mp, calls("cancelar_orden", order_id="1043", motivo="x"), replies("Cancelada."))

    async def flow():
        r = await ag.arun_turn("S-100", "t1", "cancelá la 1043")
        assert isinstance(r, PendingConfirmation)
        assert await ag.apending_confirmation("S-100", "t1") is not None
        assert mp.get_order("S-100", "1043").status == OrderStatus.PAID  # nothing written yet
        return await ag.aresume("S-100", "t1", "s")

    r = asyncio.run(flow())
    assert r.text == "Cancelada."
    assert mp.get_order("S-100", "1043").status == OrderStatus.CANCELLED


def test_sync_and_async_share_the_conversation(mp):
    # Same graph and memory: a conversation started sync continues async.
    ag = agent(mp, replies("Hola."), replies("Sigo acá."))
    ag.run_turn("S-100", "t1", "hola")
    r = asyncio.run(ag.arun_turn("S-100", "t1", "¿seguís?"))
    assert r.text == "Sigo acá." and len(messages(ag)) == 4



# ---------- Streaming: tool events, then the same result ----------

async def _collect(gen):
    return [ev async for ev in gen]


def test_stream_announces_the_tool_before_the_reply(mp):
    ag = agent(mp, calls("consultar_orden", order_id="1043"), replies("Está pagada."))
    events = asyncio.run(_collect(ag.astream_turn("S-100", "t1", "¿la 1043?")))
    assert events[0] == ToolStarted("consultar_orden", {"order_id": "1043"})
    assert isinstance(events[-1], Reply) and events[-1].text == "Está pagada."
    assert [t["name"] for t in events[-1].tools] == ["consultar_orden"]


def test_stream_ends_in_the_confirmation_and_resume_continues(mp):
    ag = agent(mp, calls("cancelar_orden", order_id="1043", motivo="x"), replies("Cancelada."))
    events = asyncio.run(_collect(ag.astream_turn("S-100", "t1", "cancelá la 1043")))
    assert [type(e) for e in events] == [ToolStarted, PendingConfirmation]
    assert events[-1].data["order"]["order_id"] == "1043"
    assert asyncio.run(ag.aresume("S-100", "t1", "s")).text == "Cancelada."
    assert mp.get_order("S-100", "1043").status == OrderStatus.CANCELLED


def test_stream_with_a_pending_confirmation_repeats_it(mp):
    ag = agent(mp, calls("cancelar_orden", order_id="1043", motivo="x"))
    ag.run_turn("S-100", "t1", "cancelá la 1043")
    events = asyncio.run(_collect(ag.astream_turn("S-100", "t1", "otra cosa")))
    assert len(events) == 1 and isinstance(events[0], PendingConfirmation)
