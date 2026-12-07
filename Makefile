# Atajos para los comandos de Docker Compose. `make` solo muestra la ayuda.
.DEFAULT_GOAL := ayuda
.PHONY: ayuda build api cli test evals metricas seed clave abajo logs

DC := docker compose
SELLER ?= S-100

ayuda: ## Muestra esta ayuda
	@grep -E '^[a-z]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-8s %s\n", $$1, $$2}'
	@echo "  Variables: SELLER=S-200 (cli, clave) · THREAD=<id> (cli) · CASO=<nombre> (evals) · DIAS=1 EVALS=1 (metricas)"

build: ## Construye la imagen (después de cambiar dependencias)
	$(DC) build

api: ## Levanta la API + chat web en http://localhost:8000
	$(DC) up api

cli: ## Abre el chat por consola (SELLER=..., THREAD=... para retomar)
	$(DC) run --rm agente agente-soporte --seller $(SELLER) $(if $(THREAD),--thread $(THREAD))

test: ## Corre los tests (modelo falso, sin claves)
	$(DC) run --rm agente pytest -q

evals: ## Corre los evals con el LLM real (CASO=<nombre> para uno solo)
	$(DC) run --rm agente python -m evals.correr $(CASO)

metricas: ## Métricas desde Langfuse (DIAS=7 por defecto; EVALS=1 para las corridas de evals)
	$(DC) run --rm --no-deps agente python -m agente_soporte.metricas --dias $(or $(DIAS),7) $(if $(EVALS),--evals)

seed: ## Vuelve los datos de Postgres a los de ejemplo (antes de una demo)
	$(DC) run --rm agente python -m agente_soporte.seed

clave: ## Genera una API key para SELLER (el hash va a API_KEYS en el .env)
	@$(DC) run --rm --no-deps agente python -m agente_soporte.api clave $(SELLER)

logs: ## Muestra los logs de la API
	$(DC) logs -f api

abajo: ## Apaga los servicios (los datos de Postgres se conservan)
	$(DC) down
