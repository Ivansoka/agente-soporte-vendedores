"""Second adapter of the PolicyRetriever port: the vectors live in Postgres
(pgvector), next to the marketplace data. Same threshold and same results as
the in-memory one: both pass the same contract tests.

What it adds over the in-memory index:
- The index is persisted: on startup only the policies whose text (or the
  embeddings model) changed are re-embedded. In memory, all of them were
  embedded again on every start.
- Every replica of the API shares the same index instead of building its own.
- Removing a policy from the JSON removes it from the index.

Search: cosine distance (`<=>`) computed by Postgres; relevance = 1 - distance,
the same cosine similarity as in memory. Without an ANN index: with 6 rows a
sequential scan is instantaneous. With thousands, an HNSW index (it supports
up to 2,000 dimensions with `vector`, 4,000 with `halfvec`: reduce the
embeddings' output dimensionality or use halfvec).
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
from pathlib import Path

from langchain_core.embeddings import Embeddings

from support_agent.domain import PoliciesUnavailable, Policy, PolicyMatch
from support_agent.policies import POLICIES_PATH, THRESHOLD, load_policies

log = logging.getLogger(__name__)


def _vector(values: list[float]) -> str:
    """pgvector text format: '[0.1,0.2,...]' (no extra Python dependency)."""
    return "[" + ",".join(str(float(v)) for v in values) + "]"


class PgVectorPolicyRetriever:
    def __init__(self, pool, embeddings: Embeddings, path: Path = POLICIES_PATH,
                 threshold: float = THRESHOLD, schema: str = "marketplace"):
        # The schema is interpolated into the SQL: lowercase and underscores only.
        if not re.fullmatch(r"[a-z_]+", schema):
            raise ValueError(f"invalid schema: {schema!r}")
        self._pool = pool
        self._embeddings = embeddings
        self._threshold = threshold
        self._s = schema
        self._policies = load_policies(path)
        # Part of the hash: changing the embeddings model re-embeds everything
        # (vectors from different models aren't comparable).
        self._model = getattr(embeddings, "model", type(embeddings).__name__)
        self._synced = False
        self._lock = threading.Lock()  # the warm-up and a search can overlap

    def _hash(self, p: Policy) -> str:
        return hashlib.sha256(f"{self._model}\n{p.title}\n{p.text}".encode()).hexdigest()

    def _sync(self) -> None:
        """Leaves the table equal to the JSON, embedding only what changed."""
        with self._lock:
            if self._synced:
                return
            s = self._s
            with self._pool.connection() as conn:
                conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
                conn.execute(f"CREATE SCHEMA IF NOT EXISTS {s}")
                conn.execute(
                    f"CREATE TABLE IF NOT EXISTS {s}.policies ("
                    "id text PRIMARY KEY, title text NOT NULL, text text NOT NULL, "
                    "content_hash text NOT NULL, embedding vector NOT NULL)"
                )
                stored = {r["id"]: r["content_hash"] for r in
                          conn.execute(f"SELECT id, content_hash FROM {s}.policies").fetchall()}
            changed = [p for p in self._policies if stored.get(p.id) != self._hash(p)]
            # The embeddings call happens without holding a database connection.
            vectors = self._embeddings.embed_documents(
                [f"{p.title}\n{p.text}" for p in changed]) if changed else []
            # zip would silently leave policies out of the index (and mark it synced).
            if len(vectors) != len(changed):
                raise ValueError(f"embeddings: {len(vectors)} vectors for {len(changed)} texts")
            with self._pool.connection() as conn, conn.transaction():
                for p, v in zip(changed, vectors):
                    conn.execute(
                        f"INSERT INTO {s}.policies (id, title, text, content_hash, embedding) "
                        "VALUES (%s, %s, %s, %s, %s::vector) ON CONFLICT (id) DO UPDATE SET "
                        "title = EXCLUDED.title, text = EXCLUDED.text, "
                        "content_hash = EXCLUDED.content_hash, embedding = EXCLUDED.embedding",
                        (p.id, p.title, p.text, self._hash(p), _vector(v)),
                    )
                conn.execute(f"DELETE FROM {s}.policies WHERE NOT (id = ANY(%s))",
                             ([p.id for p in self._policies],))
            self._synced = True
            log.info("Índice de políticas en pgvector listo (%d, %d recalculadas)",
                     len(self._policies), len(changed))

    def warm_up(self) -> None:
        """Syncs the index before the first question (the API calls it on
        startup). If it fails, nothing happens: it's retried on the first search."""
        try:
            self._sync()
        except Exception as e:  # noqa: BLE001
            log.warning("No se pudo precalentar el índice de políticas: %s", e)

    def search(self, query: str, k: int = 2) -> list[PolicyMatch]:
        try:
            self._sync()
            q = _vector(self._embeddings.embed_query(query))
            with self._pool.connection() as conn:
                rows = conn.execute(
                    f"SELECT id, title, text, 1 - (embedding <=> %s::vector) AS score "
                    f"FROM {self._s}.policies ORDER BY embedding <=> %s::vector, id LIMIT %s",
                    (q, q, k),
                ).fetchall()
        except Exception as e:  # embeddings or database down: domain error, not a crash
            log.warning("Búsqueda de políticas falló: %s", e)
            raise PoliciesUnavailable() from e
        return [PolicyMatch(Policy(r["id"], r["title"], r["text"]), round(float(r["score"]), 3))
                for r in rows if r["score"] >= self._threshold]
