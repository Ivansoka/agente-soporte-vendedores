"""Shared test doubles: a fake model with scripted replies and shortcuts to
build those replies. No API, deterministic and free."""

from itertools import count

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

_ids = count()


class FakeModel(GenericFakeChatModel):
    """Returns the scripted messages in order. bind_tools does nothing:
    the script picks the tools."""

    def bind_tools(self, tools, **kwargs):
        return self


def calls(tool: str, **args) -> AIMessage:
    """Model reply that asks to run a tool."""
    return AIMessage(content="", tool_calls=[{"name": tool, "args": args, "id": f"c{next(_ids)}"}])


def replies(text: str) -> AIMessage:
    """Final model reply, without tools."""
    return AIMessage(content=text)


class FakeEmbeddings:
    """Keyword embeddings: deterministic and offline. Each dimension is 1 if
    the text contains that (Spanish) stem. Counts the calls."""

    STEMS = ["cancel", "devol", "despach", "reclam", "pregunt", "reputaci"]

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.document_calls = 0
        self.documents_embedded = 0  # texts, not calls
        self.query_calls = 0

    def _vector(self, text: str) -> list[float]:
        t = text.lower()
        return [1.0 if s in t else 0.0 for s in self.STEMS] + [0.01]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.fail:
            raise ConnectionError("embeddings down")
        self.document_calls += 1
        self.documents_embedded += len(texts)
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        if self.fail:
            raise ConnectionError("embeddings down")
        self.query_calls += 1
        return self._vector(text)
