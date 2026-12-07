"""Hello world: Claude responde y la traza aparece en Langfuse.

Correr con:  uv run python -m agente_soporte.hello
"""

import os

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langfuse import get_client
from langfuse.langchain import CallbackHandler

load_dotenv()

# Haiku para desarrollar (barato), Opus para evals y demo. Se elige en .env.
MODEL = os.getenv("MODEL", "claude-haiku-5-5")


def main() -> None:
    llm = ChatAnthropic(model=MODEL, max_tokens=16000)
    langfuse_handler = CallbackHandler()

    respuesta = llm.invoke(
        "Saludá en una línea a un vendedor de e-commerce.",
        config={
            "callbacks": [langfuse_handler],
            "run_name": "hello-world",
            "metadata": {"langfuse_tags": ["hello-world"]},
        },
    )
    print(respuesta.content)
    print("tokens:", respuesta.usage_metadata)

    # El SDK de Langfuse manda las trazas en segundo plano y por lotes.
    # Un script que termina enseguida podría salir antes de enviarlas:
    # flush() bloquea hasta que se envió todo.
    get_client().flush()


if __name__ == "__main__":
    main()
