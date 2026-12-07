"""Dobles de prueba compartidos: un modelo falso con respuestas guionadas
y atajos para armar esas respuestas. Sin API, determinístico y gratis."""

from itertools import count

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

_ids = count()


class ModeloFalso(GenericFakeChatModel):
    """Devuelve los mensajes guionados en orden. bind_tools no hace nada:
    las tools las elige el guion."""

    def bind_tools(self, tools, **kwargs):
        return self


def pide(tool: str, **args) -> AIMessage:
    """Respuesta del modelo que pide ejecutar una tool."""
    return AIMessage(content="", tool_calls=[{"name": tool, "args": args, "id": f"c{next(_ids)}"}])


def responde(texto: str) -> AIMessage:
    """Respuesta final del modelo, sin tools."""
    return AIMessage(content=texto)


class EmbeddingsFalsos:
    """Embeddings por palabras clave: determinísticos y sin red. Cada
    dimensión vale 1 si el texto contiene esa raíz. Cuenta las llamadas."""

    RAICES = ["cancel", "devol", "despach", "reclam", "pregunt", "reputaci"]

    def __init__(self, falla: bool = False):
        self.falla = falla
        self.llamadas_documentos = 0
        self.llamadas_consulta = 0

    def _vector(self, texto: str) -> list[float]:
        t = texto.lower()
        return [1.0 if r in t else 0.0 for r in self.RAICES] + [0.01]

    def embed_documents(self, textos: list[str]) -> list[list[float]]:
        if self.falla:
            raise ConnectionError("embeddings caídos")
        self.llamadas_documentos += 1
        return [self._vector(t) for t in textos]

    def embed_query(self, texto: str) -> list[float]:
        if self.falla:
            raise ConnectionError("embeddings caídos")
        self.llamadas_consulta += 1
        return self._vector(texto)
