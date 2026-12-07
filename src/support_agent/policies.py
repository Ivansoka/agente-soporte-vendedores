"""Adapter of the PolicyRetriever port: semantic search with embeddings.

- One chunk per policy: they're short texts and each one is a unit of
  meaning. With long documents they would be split by section.
- In-memory vectors and cosine similarity. With Postgres, the app uses the
  pgvector adapter instead (policies_pgvector.py): same port, same contract
  tests. This one stays for tests, evals and running without a database.
- Lazy index: vectors are computed on the first search, so starting the app
  doesn't call the API.
- The threshold lives here and not in the tool: it depends on the embeddings model.
"""

from __future__ import annotations

import json
import logging
import math
import threading
from pathlib import Path

from langchain_core.embeddings import Embeddings

from support_agent.domain import PoliciesUnavailable, Policy, PolicyMatch

log = logging.getLogger(__name__)

POLICIES_PATH = Path(__file__).resolve().parents[2] / "data" / "policies.json"
# Calibrated on 12/7 with gemini-embedding-2: queries with a policy scored
# 0.695–0.791 and queries without one, 0.510–0.639. 0.67 sits in the gap.
THRESHOLD = 0.67


def cosine(a: list[float], b: list[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


def load_policies(path: Path = POLICIES_PATH) -> list[Policy]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Policy(p["id"], p["title"], p["text"]) for p in data]


class EmbeddingPolicyRetriever:
    def __init__(self, embeddings: Embeddings, path: Path = POLICIES_PATH,
                 threshold: float = THRESHOLD):
        self._policies = load_policies(path)
        self._embeddings = embeddings
        self._threshold = threshold
        self._vectors: list[list[float]] | None = None
        self._lock = threading.Lock()  # the warm-up and a search can overlap

    def _index(self) -> list[list[float]]:
        with self._lock:
            if self._vectors is None:
                texts = [f"{p.title}\n{p.text}" for p in self._policies]
                vectors = self._embeddings.embed_documents(texts)
                # zip would silently drop the policies without a vector.
                if len(vectors) != len(texts):
                    raise ValueError(f"embeddings: {len(vectors)} vectors for {len(texts)} texts")
                self._vectors = vectors
            return self._vectors

    def warm_up(self) -> None:
        """Computes the index before the first question (the API calls it on
        startup). If it fails, nothing happens: it's retried on the first search."""
        try:
            self._index()
            log.info("Índice de políticas listo (%d)", len(self._policies))
        except Exception as e:  # noqa: BLE001
            log.warning("No se pudo precalentar el índice de políticas: %s", e)

    def search(self, query: str, k: int = 2) -> list[PolicyMatch]:
        try:
            vectors = self._index()
            q = self._embeddings.embed_query(query)
        except Exception as e:  # embeddings API down: domain error, not a crash
            log.warning("Búsqueda de políticas falló: %s", e)
            raise PoliciesUnavailable() from e
        scores = sorted(
            ((p, cosine(q, v)) for p, v in zip(self._policies, vectors)),
            key=lambda x: x[1], reverse=True,
        )
        return [PolicyMatch(p, round(s, 3)) for p, s in scores[:k] if s >= self._threshold]
