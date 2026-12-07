# Shortcuts for the Docker Compose commands. `make` alone shows the help.
.DEFAULT_GOAL := help
.PHONY: help build api cli test evals metrics seed key down logs

DC := docker compose
SELLER ?= S-100

help: ## Muestra esta ayuda
	@grep -E '^[a-z]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-8s %s\n", $$1, $$2}'
	@echo "  Variables: SELLER=S-200 (cli, key) · THREAD=<id> (cli) · CASE=<nombre> STREAM=1 (evals) · DAYS=1 EVALS=1 (metrics)"

build: ## Construye la imagen (después de cambiar dependencias)
	$(DC) build

api: ## Levanta la API + chat web en http://localhost:8000
	$(DC) up api

cli: ## Abre el chat por consola (SELLER=..., THREAD=... para retomar)
	$(DC) run --rm agent support-agent --seller $(SELLER) $(if $(THREAD),--thread $(THREAD))

test: ## Corre los tests (modelo falso, sin claves)
	$(DC) run --rm agent pytest -q

evals: ## Corre los evals con el LLM real (CASE=<nombre> para uno solo; STREAM=1 por el camino del chat web)
	$(DC) run --rm agent python -m evals.run $(if $(STREAM),--stream) $(CASE)

metrics: ## Métricas desde Langfuse (DAYS=7 por defecto; EVALS=1 para las corridas de evals)
	$(DC) run --rm --no-deps agent python -m support_agent.metrics --days $(or $(DAYS),7) $(if $(EVALS),--evals)

seed: ## Vuelve los datos de Postgres a los de ejemplo (antes de una demo)
	$(DC) run --rm agent python -m support_agent.seed

key: ## Genera una API key para SELLER (el hash va a API_KEYS en el .env)
	@$(DC) run --rm --no-deps agent python -m support_agent.api key $(SELLER)

logs: ## Muestra los logs de la API
	$(DC) logs -f api

down: ## Apaga los servicios (los datos de Postgres se conservan)
	$(DC) down
