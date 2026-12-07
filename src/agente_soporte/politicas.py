"""Adaptador del puerto PolicyRetriever: búsqueda semántica con embeddings.

- Un fragmento por política: son textos cortos y cada uno es una unidad de
  sentido. Con documentos largos se partirían por secciones.
- Vectores en memoria y similitud de coseno: 6 documentos no justifican una
  base vectorial (en producción: pgvector, junto al Postgres del plan).
- Índice perezoso: los vectores se calculan en la primera búsqueda, así
  arrancar la app no llama a la API.
- El umbral vive acá y no en la tool: depende del modelo de embeddings.
"""

from __future__ import annotations

import json
import logging
import math
import threading
from pathlib import Path

from langchain_core.embeddings import Embeddings

from agente_soporte.dominio import Politica, PoliticaEncontrada, PoliticasNoDisponibles

log = logging.getLogger(__name__)

RUTA_POLITICAS = Path(__file__).resolve().parents[2] / "data" / "politicas.json"
# Calibrado el 7/12 con gemini-embedding-2: consultas con política dieron
# 0,695–0,791 y consultas sin política, 0,510–0,639. 0,67 queda en la brecha.
UMBRAL = 0.67


def coseno(a: list[float], b: list[float]) -> float:
    norma = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norma if norma else 0.0


class BuscadorPoliticas:
    def __init__(self, embeddings: Embeddings, ruta: Path = RUTA_POLITICAS,
                 umbral: float = UMBRAL):
        datos = json.loads(Path(ruta).read_text(encoding="utf-8"))
        self._politicas = [Politica(p["id"], p["titulo"], p["texto"]) for p in datos]
        self._embeddings = embeddings
        self._umbral = umbral
        self._vectores: list[list[float]] | None = None
        self._lock = threading.Lock()  # el precalentado y una búsqueda pueden coincidir

    def _indice(self) -> list[list[float]]:
        with self._lock:
            if self._vectores is None:
                textos = [f"{p.titulo}\n{p.texto}" for p in self._politicas]
                self._vectores = self._embeddings.embed_documents(textos)
            return self._vectores

    def precalentar(self) -> None:
        """Calcula el índice antes de la primera pregunta (la API lo llama al
        arrancar). Si falla, no pasa nada: se reintenta en la primera búsqueda."""
        try:
            self._indice()
            log.info("Índice de políticas listo (%d)", len(self._politicas))
        except Exception as e:  # noqa: BLE001
            log.warning("No se pudo precalentar el índice de políticas: %s", e)

    def buscar(self, consulta: str, k: int = 2) -> list[PoliticaEncontrada]:
        try:
            vectores = self._indice()
            q = self._embeddings.embed_query(consulta)
        except Exception as e:  # API de embeddings caída: error de dominio, no crash
            log.warning("Búsqueda de políticas falló: %s", e)
            raise PoliticasNoDisponibles() from e
        puntajes = sorted(
            ((p, coseno(q, v)) for p, v in zip(self._politicas, vectores)),
            key=lambda x: x[1], reverse=True,
        )
        return [PoliticaEncontrada(p, round(s, 3)) for p, s in puntajes[:k] if s >= self._umbral]
