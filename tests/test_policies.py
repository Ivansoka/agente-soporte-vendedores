"""Policy RAG with fake embeddings: ranking, threshold, index and errors.
The contract tests run against BOTH adapters (in memory and pgvector)."""

import json
import os

import pytest

from support_agent.domain import PoliciesUnavailable
from support_agent.policies import EmbeddingPolicyRetriever, cosine
from support_agent.tools import create_tools
from tests.fakes import FakeEmbeddings

TEST_SCHEMA = "marketplace_test"


def retriever(**kw) -> tuple[EmbeddingPolicyRetriever, FakeEmbeddings]:
    emb = FakeEmbeddings(fail=kw.pop("fail", False))
    return EmbeddingPolicyRetriever(emb, **kw), emb


def _pg_pool():
    from support_agent.persistence import postgres_pool

    return postgres_pool()


def _empty_pg_index():
    with _pg_pool().connection() as conn:
        conn.execute(f"DROP TABLE IF EXISTS {TEST_SCHEMA}.policies")


@pytest.fixture(params=["memory", "pgvector"])
def make(request):
    """Retriever factory: every contract test runs against both adapters."""
    if request.param == "pgvector":
        if not os.getenv("DATABASE_URL"):
            pytest.skip("no DATABASE_URL")
        from support_agent.policies_pgvector import PgVectorPolicyRetriever

        _empty_pg_index()

        def build(fail=False, **kw):
            emb = FakeEmbeddings(fail=fail)
            return PgVectorPolicyRetriever(_pg_pool(), emb, schema=TEST_SCHEMA, **kw), emb
        return build
    return retriever


def test_cosine():
    assert cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine([0, 0], [1, 0]) == 0.0  # null vector: no division by zero


def test_returns_the_most_relevant_policy_first(make):
    r, _ = make(threshold=0.5)
    found = r.search("¿puedo cancelar si ya despaché?")
    assert found[0].policy.id == "POL-CANCELACIONES"
    assert found[0].relevance >= found[-1].relevance


def test_below_the_threshold_returns_nothing(make):
    r, _ = make(threshold=0.5)
    assert r.search("¿cómo cambio mi contraseña?") == []


def test_respects_k(make):
    r, _ = make(threshold=0.0)
    assert len(r.search("cancelar", k=1)) == 1


def test_indexes_only_once_and_only_on_the_first_search(make):
    r, emb = make()
    assert emb.document_calls == 0  # starting doesn't call the API
    r.search("cancelar")
    r.search("devolución")
    assert emb.document_calls == 1 and emb.query_calls == 2


def test_if_embeddings_fail_it_is_a_domain_error(make):
    r, _ = make(fail=True)
    with pytest.raises(PoliciesUnavailable):
        r.search("cancelar")


# ---------- buscar_politica tool ----------

def policy_tool(mp, r):
    return next(t for t in create_tools(mp, policies=r) if t.name == "buscar_politica")


def test_without_retriever_there_is_no_tool(mp):
    assert "buscar_politica" not in [t.name for t in create_tools(mp)]


def test_the_tool_schema_keeps_the_spanish_argument(mp):
    r, _ = retriever()
    assert set(policy_tool(mp, r).tool_call_schema.model_json_schema()["properties"]) == {"consulta"}


def test_the_tool_returns_the_policies(mp):
    r, _ = retriever(threshold=0.5)
    output = json.loads(policy_tool(mp, r).invoke({"consulta": "¿puedo cancelar?"}))
    assert output["politicas"][0]["titulo"] == "Cancelación de órdenes"


def test_without_a_relevant_policy_it_says_so_and_asks_not_to_invent(mp):
    r, _ = retriever(threshold=0.5)
    output = json.loads(policy_tool(mp, r).invoke({"consulta": "¿cómo cambio la contraseña?"}))
    assert output["resultado"] == "sin_politica"
    assert "no inventes" in output["detalle"]


def test_if_the_search_fails_it_goes_back_to_the_llm_as_an_error(mp):
    r, _ = retriever(fail=True)
    t = policy_tool(mp, r)
    msg = t.invoke({"type": "tool_call", "id": "c1", "name": t.name,
                    "args": {"consulta": "cancelar"}})
    assert msg.status == "error" and "no está disponible" in msg.content


def test_warm_up_computes_the_index_only_once():
    class Counter(FakeEmbeddings):
        calls = 0

        def embed_documents(self, texts):
            Counter.calls += 1
            return super().embed_documents(texts)

    r = EmbeddingPolicyRetriever(Counter())
    r.warm_up()
    r.search("¿puedo cancelar?")
    assert Counter.calls == 1  # the search used the already computed index


def test_warm_up_with_the_api_down_does_not_break():
    class Down:
        def embed_documents(self, texts):
            raise ConnectionError("503")

    EmbeddingPolicyRetriever(Down()).warm_up()  # only logs



# ---------- pgvector: persistent, incremental index ----------

with_postgres = pytest.mark.skipif(not os.getenv("DATABASE_URL"), reason="no DATABASE_URL")


def _pgv(path, emb):
    from support_agent.policies_pgvector import PgVectorPolicyRetriever

    return PgVectorPolicyRetriever(_pg_pool(), emb, path=path, schema=TEST_SCHEMA, threshold=0.5)


@with_postgres
def test_pgvector_reembeds_only_what_changed(tmp_path):
    from support_agent.policies import POLICIES_PATH

    _empty_pg_index()
    policies = json.loads(POLICIES_PATH.read_text(encoding="utf-8"))
    path = tmp_path / "policies.json"
    path.write_text(json.dumps(policies), encoding="utf-8")

    first = FakeEmbeddings()
    _pgv(path, first).search("cancelar")
    assert first.documents_embedded == len(policies)

    # Restart: the index is in Postgres, nothing is embedded again.
    restart = FakeEmbeddings()
    _pgv(path, restart).search("cancelar")
    assert restart.document_calls == 0

    # One policy changes and another one is removed: only that one is embedded.
    policies[0]["text"] += " Actualizada."
    removed = policies.pop()
    path.write_text(json.dumps(policies), encoding="utf-8")
    change = FakeEmbeddings()
    _pgv(path, change).search("cancelar")
    assert change.documents_embedded == 1
    with _pg_pool().connection() as conn:
        ids = {r["id"] for r in conn.execute(f"SELECT id FROM {TEST_SCHEMA}.policies").fetchall()}
    assert removed["id"] not in ids and len(ids) == len(policies)


@with_postgres
def test_pgvector_and_memory_give_the_same_results():
    from support_agent.policies_pgvector import PgVectorPolicyRetriever

    _empty_pg_index()
    memory = EmbeddingPolicyRetriever(FakeEmbeddings(), threshold=0.3)
    pg = PgVectorPolicyRetriever(_pg_pool(), FakeEmbeddings(), schema=TEST_SCHEMA, threshold=0.3)
    for q in ["¿puedo cancelar?", "devolución de un producto", "reclamo del comprador", "contraseña"]:
        assert [(m.policy.id, m.relevance) for m in memory.search(q, k=3)] == \
               [(m.policy.id, m.relevance) for m in pg.search(q, k=3)], q



def test_fewer_vectors_than_policies_is_an_error_not_a_partial_index(make):
    r, emb = make()
    emb.embed_documents = lambda texts: [[1.0] * 7]  # one vector for 6 texts
    with pytest.raises(PoliciesUnavailable):
        r.search("cancelar")
