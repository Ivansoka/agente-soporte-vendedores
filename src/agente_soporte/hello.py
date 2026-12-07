"""Hello world: el modelo (según MODEL en .env) responde y la traza aparece en Langfuse.

Correr con:  docker compose run --rm agente python -m agente_soporte.hello
"""

from dotenv import load_dotenv
from langfuse import get_client
from langfuse.langchain import CallbackHandler

from agente_soporte.modelos import crear_modelo

load_dotenv()


def main() -> None:
    llm, _ = crear_modelo()  # Claude o Gemini según MODEL en .env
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
