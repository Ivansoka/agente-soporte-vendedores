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
