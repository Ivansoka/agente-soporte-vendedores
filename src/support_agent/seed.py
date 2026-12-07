"""Loads (or resets) the marketplace sample data in Postgres.

    docker compose run --rm agent python -m support_agent.seed

Deletes orders, questions and cancellations and reloads
data/marketplace.json. It doesn't touch conversation memory.
"""

from __future__ import annotations

from dotenv import load_dotenv


def main() -> None:
    load_dotenv()
    from support_agent.marketplace_postgres import MarketplacePostgres
    from support_agent.persistence import postgres_pool

    pool = postgres_pool()
    if pool is None:
        raise SystemExit("Falta DATABASE_URL: el seed es para el marketplace en Postgres.")
    mp = MarketplacePostgres(pool)
    mp.create_tables()
    orders, questions = mp.seed()
    print(f"Seed listo: {orders} órdenes y {questions} preguntas.")


if __name__ == "__main__":
    main()
