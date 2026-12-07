# Arquitectura

```mermaid
flowchart TD
    START([START]) --> llm
    llm -->|"sin tool_calls"| END([END])
    llm -->|"tool_calls"| tools
    llm -->|"demasiadas vueltas"| escalate
    tools --> llm
    escalate --> END
```

- **`llm`**: antepone el system prompt y llama al modelo con las tools.
- **`tools`**: ejecuta las tools; los errores de dominio vuelven al LLM como mensaje, no rompen el grafo.
- **`escalate`**: si el agente no resuelve en 5 vueltas, responde un mensaje fijo con ticket simulado.
- **`cancelar_orden`**: lee la orden, valida la regla de dominio, **pausa el grafo** (`interrupt`) para pedir confirmación y recién ahí escribe.

Hexagonal liviana:

```
src/support_agent/
  domain.py          reglas puras (cancelación, prioridad de preguntas, cálculo de métricas)
  ports.py           contratos MarketplaceClient y PolicyRetriever (Protocol)
  marketplace.py     adaptador simulado (JSON en memoria) + reintentos y fallas simuladas
  marketplace_postgres.py  adaptador Postgres: mismo puerto, transacción con FOR UPDATE, idempotencia en tabla
  seed.py            carga/resetea los datos de ejemplo en Postgres
  tools.py           tools del agente (seller_id viene de la config, nunca del LLM)
  graph.py           grafo LangGraph + contrato Agent.run_turn / resume
  policies.py        adaptador RAG en memoria: embeddings de Gemini + similitud de coseno (tests, evals, sin base)
  policies_pgvector.py  adaptador RAG en Postgres (pgvector): mismo puerto, índice persistente e incremental
  models.py          fábrica multi-proveedor (Claude o Gemini según MODEL), embeddings y precios
  observability.py   Langfuse: sesión, usuario y scores por turno
  metrics.py         reporte de métricas desde Langfuse (make metrics)
  persistence.py     memoria de conversaciones: Postgres si hay DATABASE_URL, si no en memoria
  api.py             adaptador de entrada HTTP (FastAPI, API key por vendedor)
  web/index.html     chat web servido por la API
  cli.py             interfaz de terminal (rich)
evals/               casos con el LLM real y su runner
tests/               tests con modelo falso
data/marketplace.json  datos de ejemplo (dos vendedores, órdenes, preguntas)
data/policies.json     6 políticas del marketplace
```

## Dónde vive cada garantía

| Garantía | Dónde | Por qué ahí |
|---|---|---|
| Los números son exactos | `compute_sales_metrics` en el dominio; el LLM solo los lee. Montos en `Decimal`, nunca `float` | Un LLM sumando montos se equivoca; `float` acumula errores de redondeo |
| Un vendedor solo ve lo suyo | Tools + adaptador (`seller_id` de la sesión) | No depende del LLM |
| Solo se cancela `new`/`paid` | Dominio | El LLM puede equivocarse; la regla no |
| Confirmación antes de cancelar | `interrupt` dentro de `cancelar_orden` | Solo frena lo irreversible; ningún camino la saltea |
| Una cancelación por paso | Guarda en `cancelar_orden` | Vale con cualquier proveedor |
| Un vendedor no abre conversaciones ajenas | La memoria se guarda por `seller_id:thread_id` | Adivinar un ID no alcanza |
| Un error inesperado no rompe la conversación | `run_turn` cierra los pedidos de tool que quedaron sin respuesta | Si no, la API rechaza el historial en cada turno siguiente |
| Muchos turnos a la vez sin un hilo por turno (API) | Endpoints `async def` + `ainvoke` + `AsyncPostgresSaver`; las tools sync corren en un hilo aparte | Un turno es casi todo espera al LLM: el event loop atiende a otros mientras tanto |
| El vendedor ve qué hace el agente mientras espera (chat web) | Stream SSE: evento `tool` apenas el modelo decide, antes de ejecutarla | Medido: la primera señal llega a ~1,2 s en un turno de ~4 s |
| Un turno a la vez por conversación (API) | `TurnsInProgress`: el segundo mensaje recibe 409 | Dos turnos juntos competirían por el historial y la confirmación |
| Un vendedor no agota la cuota del LLM | Rate limit por vendedor, ventana deslizante (429) | Un cliente con un bug o una clave filtrada no consume todo |
| Sin loops infinitos | Arista `route` → `escalate` | Salida prolija, no excepción |
| Dos cancelaciones a la vez no se pisan | Transacción con `SELECT … FOR UPDATE` | La segunda espera y ve la orden ya cancelada |
| El LLM caído no corta el turno | Respaldos en orden (`with_fallbacks`), pocos reintentos y tope de 60 s | Ante un 503 responde otro modelo y la CLI lo avisa |
| Se recupera solo si Postgres se reinicia | El pool verifica cada conexión antes de entregarla (`check_connection`) | Sin eso, las conexiones viejas (muertas) hacían fallar los primeros pedidos |
| El RAG responde igual con cualquier adaptador | Tests de contrato contra memoria y pgvector | Cambiar dónde viven los vectores no cambia qué política se encuentra |
| Fallas de la API | Adaptador: reintentos con backoff + jitter, idempotencia | El grafo no sabe de HTTP |
| No inventar reglas | `buscar_politica` con umbral de relevancia + prompt | Bajo el umbral la tool responde "sin política" |
| El front no ejecuta texto de terceros | Escapa todo el HTML antes del formato + CSP | Las respuestas pueden citar preguntas de compradores |
| Texto de compradores no es instrucción | Prompt + todo lo anterior | El prompt reduce el riesgo; el diseño lo garantiza |

## Búsqueda de políticas (RAG)

- **Tool `buscar_politica`**: el modelo la usa solo cuando la pregunta es sobre reglas o plazos, no en cada mensaje.
- **6 políticas** (`data/policies.json`): cancelaciones, devoluciones, despacho, reclamos, preguntas y reputación. **Un fragmento por política**: son textos cortos y cada uno es una unidad de sentido.
- **Embeddings de Gemini** (`gemini-embedding-2`) y **similitud de coseno**, con dos adaptadores del puerto `PolicyRetriever`:
  - **pgvector** (con Postgres, lo que usa la app): los vectores viven en una tabla y Postgres calcula la distancia (`<=>`). El índice persiste: al arrancar solo se recalculan las políticas cuyo texto (o el modelo de embeddings) cambió, por hash; las que se sacan del JSON se borran. Todas las réplicas comparten el mismo índice.
  - **En memoria** (tests, evals y sin base): mismo cálculo en Python.
  - Los mismos tests de contrato corren contra los dos, y con embeddings reales dan los mismos resultados (verificado). Sin índice ANN: con 6 filas el recorrido completo es instantáneo; con miles, HNSW.
  - La API sincroniza el índice al arrancar, en segundo plano; la CLI, en la primera búsqueda.
- **Umbral de relevancia 0,67**, calibrado con consultas reales: las que tienen política dieron 0,695–0,791; las que no, 0,510–0,639. Bajo el umbral, la tool devuelve "sin política" y el agente dice que no tiene esa información.
- Si la API de embeddings falla, el agente lo explica; no se cae.

## Tests y evals

- **Tests (`tests/`):** verifican el **diseño** con un modelo falso de respuestas guionadas: enrutamiento, confirmación, aislamiento, reintentos, idempotencia, derivación. Determinísticos y gratis. Los **tests de contrato del marketplace corren contra los dos adaptadores** (simulado y Postgres), en un esquema aparte.
- **Evals (`evals/`, 13 casos; 7/12: sync 13/13, stream 7/7 de los corridos, el resto cortado por la cuota diaria):** corren por el camino sync (CLI) o, con `make evals STREAM=1`, por el del chat web (`astream_turn` / `aresume`: llamadas async al modelo y eventos SSE), con un chequeo extra: un evento `tool` por cada tool usada. miden el **comportamiento del LLM real**. Los chequeos son en código y miran el **estado final del marketplace**, no solo el texto: lo que pasó, no lo que el modelo dice que pasó. Dos casos salieron de bugs encontrados probando: sugerencias que inventaban datos y una repregunta después de un "no".
