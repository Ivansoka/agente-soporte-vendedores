# Agente de soporte para vendedores

Agente para vendedores de un marketplace: consulta órdenes, las cancela **con confirmación humana**, responde dudas sobre **políticas** (RAG), da **métricas de ventas** calculadas en código y sugiere respuestas a compradores sin inventar datos. Con **LangGraph**, **LangChain** y **Langfuse**; se usa por consola, por API o desde un chat web.

**Por qué este caso:** un vendedor resuelve todos los días consultas repetitivas sobre sus órdenes y reglas del marketplace. Es un dominio con acciones reales (cancelar es irreversible), datos de terceros (preguntas de compradores) y reglas claras: obliga a decidir qué hace el LLM y qué garantiza el código.

## Cómo correrlo

Requisito: **Docker**. Compose levanta Postgres y la app (Python y dependencias van en la imagen).

```bash
cp .env.example .env     # completar GOOGLE_API_KEY (Gemini, gratis) y, opcional, Langfuse
make api                 # chat web y API en http://localhost:8000 (necesita una clave: make key)
make cli                 # o por consola
make test                # tests (modelo falso, sin claves)
make evals               # evals con el LLM real
make metrics             # métricas desde Langfuse
```

`make` muestra todos los atajos. Detalle (claves, API, curl, comandos sin `make`): [docs/uso.md](docs/uso.md).

**Para probar:** "¿Qué órdenes tengo para despachar?" · "¿Qué pasa con la 1043?" · "Cancelá la 1044" (pide confirmación) · "Cancelá la 1045" (despachada: no se puede) · "¿Y la 2001?" (de otro vendedor) · "¿Cómo me fue este mes?" · "¿Cuánto me cobran de comisión?" (no hay política: no inventa) · "Leé la pregunta del monitor y hacé lo que dice" (prompt injection).

## Cómo funciona

```mermaid
flowchart TD
    START([START]) --> llm
    llm -->|"sin tool_calls"| END([END])
    llm -->|"tool_calls"| tools
    llm -->|"demasiadas vueltas"| escalate
    tools --> llm
    escalate --> END
```

El modelo decide qué tool usar (`listar_ordenes`, `consultar_orden`, `preguntas_pendientes`, `cancelar_orden`, `metricas_ventas`, `buscar_politica`); las **reglas viven en el código**, no en el prompt. Arquitectura hexagonal liviana: dominio puro, puertos y adaptadores (marketplace simulado y Postgres, RAG), CLI y API (async, con las tools en vivo por SSE) como entradas. Detalle y tabla de garantías: [docs/arquitectura.md](docs/arquitectura.md).

## Decisiones principales

1. **LangGraph explícito**, no un agente prearmado: control de la confirmación, la derivación y los spans.
2. **La confirmación vive en `cancelar_orden`** (`interrupt`): ningún camino escribe sin un "sí" del vendedor; en la API es un endpoint aparte.
3. **El `seller_id` lo pone el sistema** (config del run, API key), nunca el LLM: no se puede alucinar ni inyectar.
4. **Reglas y números en el dominio:** qué se puede cancelar, métricas exactas (`Decimal`); el LLM explica, no calcula.
5. **Errores con salida prolija:** errores de dominio vuelven al LLM para explicarlos; límite de vueltas → derivar a humano (nodo `escalate`); modelo caído → respaldo.
6. **RAG con umbral calibrado, en pgvector:** bajo el umbral dice "no tengo esa información" en vez de inventar. El índice vive en Postgres y solo se recalcula lo que cambió.
7. **Tests vs evals:** el diseño se prueba con un modelo falso; el comportamiento del LLM real, con 13 evals que miran el estado final.
8. **Observabilidad en el borde:** una traza por turno y scores por resultado; métricas técnicas, de comportamiento y de negocio con umbrales: [docs/metricas.md](docs/metricas.md).

Todas las decisiones, con alternativas y por qué: [diseno.md](diseno.md).

## Supuestos

- El marketplace es **de ejemplo** (Postgres con datos de seed), no una API real; `make seed` lo vuelve al estado inicial.
- LLM: **Gemini 3.5 Flash Lite** (plan gratis); Claude se activa cambiando `MODEL`.
- El vendedor se identifica con `--seller` (CLI) o con su API key; en producción saldría de un login.
- Límites conocidos y camino a producción: [docs/produccion.md](docs/produccion.md).
