"""Hello world: the model (per MODEL in .env) answers and the trace shows up in Langfuse.

Run with:  docker compose run --rm agent python -m support_agent.hello
"""

from dotenv import load_dotenv
from langfuse import get_client
from langfuse.langchain import CallbackHandler

from support_agent.models import create_model

load_dotenv()


def main() -> None:
    llm, _ = create_model()  # Claude or Gemini per MODEL in .env
    langfuse_handler = CallbackHandler()

    reply = llm.invoke(
        "Saludá en una línea a un vendedor de e-commerce.",
        config={
            "callbacks": [langfuse_handler],
            "run_name": "hello-world",
            "metadata": {"langfuse_tags": ["hello-world"]},
        },
    )
    print(reply.content)
    print("tokens:", reply.usage_metadata)

    # The Langfuse SDK sends traces in the background and in batches.
    # A script that ends right away could exit before sending them:
    # flush() blocks until everything was sent.
    get_client().flush()


if __name__ == "__main__":
    main()
