"""Observability with a fake Langfuse client: no network and no keys."""

from support_agent.graph import Reply
from support_agent.observability import Observability


class FakeClient:
    def __init__(self, fail=False):
        self.scores, self.fail, self.flushed = [], fail, False

    def create_score(self, **kw):
        if self.fail:
            raise ConnectionError("langfuse down")
        self.scores.append(kw)

    def flush(self):
        self.flushed = True


class FakeHandler:
    def __init__(self, trace_id="tr-1"):
        self.last_trace_id = trace_id


def scores(client):
    return {s["name"]: s["value"] for s in client.scores}


def test_normal_reply_records_escalated_and_errors():
    c = FakeClient()
    Observability(c, FakeHandler()).record(Reply("ok", tool_errors=1))
    assert scores(c) == {"escalated": 0, "tool_errors": 1, "rule_rejections": 0}
    assert all(s["trace_id"] == "tr-1" for s in c.scores)


def test_escalated_and_no_text():
    c = FakeClient()
    Observability(c, FakeHandler()).record(
        Reply("...", escalated=True, no_text="refusal")
    )
    assert scores(c) == {"escalated": 1, "tool_errors": 0, "rule_rejections": 0, "no_text": "refusal"}


def test_cancellation_confirmed_and_rejected():
    for answer, expected in [("s", "confirmed"), ("n", "rejected")]:
        c = FakeClient()
        Observability(c, FakeHandler()).record(Reply("ok"), confirmation=answer)
        assert scores(c)["cancellation"] == expected


def test_policy_result_is_recorded():
    c = FakeClient()
    Observability(c, FakeHandler()).record(Reply("ok", policy="not_found"))
    assert scores(c)["policy"] == "not_found"


def test_without_a_trace_nothing_is_recorded():
    c = FakeClient()
    Observability(c, FakeHandler(trace_id=None)).record(Reply("ok"))
    assert c.scores == []


def test_if_langfuse_fails_the_agent_continues():
    Observability(FakeClient(fail=True), FakeHandler()).record(Reply("ok"))


def test_without_keys_there_is_no_observability(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    assert Observability.from_env() is None


def test_records_the_eval_result_with_a_comment():
    c = FakeClient()
    Observability(c, FakeHandler()).record_eval(False, "failed: does not ask again")
    assert c.scores[0]["name"] == "eval_ok" and c.scores[0]["value"] == 0
    assert c.scores[0]["comment"] == "failed: does not ask again"
