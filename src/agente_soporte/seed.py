"""Carga (o resetea) los datos de ejemplo del marketplace en Postgres.

    docker compose run --rm agente python -m agente_soporte.seed

Borra órdenes, preguntas y cancelaciones y vuelve a cargar
data/marketplace.json. No toca la memoria de conversaciones.
"""

from __future__ import annotations

from dotenv import load_dotenv


def main() -> None:
    load_dotenv()
    from agente_soporte.marketplace_postgres import MarketplacePostgres
    from agente_soporte.persistencia import pool_postgres

    pool = pool_postgres()
    if pool is None:
        raise SystemExit("Falta DATABASE_URL: el seed es para el marketplace en Postgres.")
    mp = MarketplacePostgres(pool)
    mp.crear_tablas()
    ordenes, preguntas = mp.sembrar()
    print(f"Seed listo: {ordenes} órdenes y {preguntas} preguntas.")


if __name__ == "__main__":
    main()
