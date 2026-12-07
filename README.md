# Agente de soporte para vendedores

Agente conversacional para vendedores de un marketplace: consulta órdenes, las cancela **con confirmación humana**, responde dudas sobre las **políticas del marketplace (RAG)**, da **métricas de ventas** calculadas en código, resume preguntas pendientes de compradores y sugiere respuestas sin inventar datos. Hecho con **LangGraph**, **LangChain** y **Langfuse**.

```
vos › ¿Qué pasa con la 1043?
  🔧 consultar_orden(order_id='1043')
╭─ agente ───────────────────────────────────────────────────╮
│ La orden 1043 está pagada: Auriculares BT-500, 45.999 ARS.  │
│ Se puede cancelar si lo necesitás.                          │
╰─────────────────────────────────────────────────────────────╯
  ⏱ 2.3 s · 1.284 tokens · ≈ USD 0.0007 · 1 tools
```

## Cómo correrlo

> **Atajos con `make`** (`make` solo muestra la ayuda): `make api` (API + chat web), `make cli`, `make test`, `make evals`, `make seed`, `make clave SELLER=S-100`, `make abajo`. Abajo, los comandos completos.

Requisitos: **Docker** (con Docker Compose). Nada más: Python y las dependencias van en la imagen, fijadas con `uv.lock`, y Compose levanta **Postgres** para los datos del marketplace y la memoria de conversaciones.

1. **Configurar claves**
   ```bash
   cp .env.example .env
   ```
   Completar en `.env`:
   - **LLM (obligatorio, uno de los dos):**
     - Gemini (gratis): crear una clave en [aistudio.google.com](https://aistudio.google.com) → `GOOGLE_API_KEY=...` y `MODEL=gemini-3.5-flash-lite`.
     - La búsqueda de políticas usa embeddings de Gemini, así que necesita `GOOGLE_API_KEY` aunque el chat sea Claude. Sin esa clave el agente funciona sin `buscar_politica`.
     - Claude: `ANTHROPIC_API_KEY=...` y `MODEL=claude-haiku-5-5` (u otro `claude-...`).
   - **Langfuse (opcional):** `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST`. Sin estas claves el agente funciona igual, sin trazas.

   Si falta la clave del modelo elegido, la app lo avisa al arrancar (no en el primer mensaje).

   **Modelo de respaldo:** si el modelo principal falla (por ejemplo, Gemini saturado con un 503), el agente prueba otros en orden y la CLI muestra `respaldo: <modelo>`. Con Gemini, por defecto: `gemini-3.1-flash-lite` y `gemini-3.8-flash`. Se cambia con `MODEL_RESPALDO` (lista separada por comas, o `none`).

2. **Usar el agente (CLI)**
   ```bash
   docker compose run --rm agente                                  # vendedor S-100
   docker compose run --rm agente agente-soporte --seller S-200    # otro vendedor
   ```
   Comandos: `/nuevo` (conversación nueva) y `/salir`. Ctrl+C corta la respuesta en curso sin cerrar la app.

   La primera vez, si la base está vacía, se cargan solos los datos de ejemplo. Para volver al estado inicial (por ejemplo, antes de una demo):
   ```bash
   docker compose run --rm agente python -m agente_soporte.seed
   ```

   Las conversaciones también se guardan en Postgres. Para retomar una, usá el ID que muestra el encabezado:
   ```bash
   docker compose run --rm agente agente-soporte --thread 0b54685c
   ```

3. **Usar el agente por HTTP (API)**

   Cada vendedor se autentica con su API key; el `seller_id` sale de la clave, nunca del body. Generar una clave y agregar la línea que imprime a `API_KEYS` en el `.env`:
   ```bash
   docker compose run --rm agente python -m agente_soporte.api clave S-100
   docker compose up api          # chat: http://localhost:8000 · docs: http://localhost:8000/docs
   ```
   ```bash
   H="Authorization: Bearer <clave>"
   curl -X POST -H "$H" localhost:8000/conversaciones                      # → {"thread_id": "..."}
   curl -X POST -H "$H" -H "Content-Type: application/json" \
        localhost:8000/conversaciones/<thread_id>/mensajes -d '{"texto": "Cancelá la 1044"}'
   # → {"tipo": "confirmacion", "orden": {...}, "motivo": "..."}
   curl -X POST -H "$H" -H "Content-Type: application/json" \
        localhost:8000/conversaciones/<thread_id>/confirmacion -d '{"confirmar": false}'
   ```

   | Endpoint | Qué hace |
   |---|---|
   | `POST /conversaciones` | Crea una conversación |
   | `POST /conversaciones/{id}/mensajes` | Manda un mensaje: `tipo` = `respuesta` o `confirmacion` |
   | `POST /conversaciones/{id}/confirmacion` | Confirma o rechaza la cancelación pendiente (409 si no hay ninguna) |
   | `GET /` | Chat web (sin auth: la página pide la API key) |
   | `GET /health` | Sin auth. Verifica Postgres: 200 `{"ok": true, "postgres": "ok"}` o 503 si la base está caída |

   **Chat web** (`http://localhost:8000`): una página HTML + JS servida por la misma API, sin dependencias ni CDNs. Se ingresa con la API key (queda solo en la pestaña), muestra las tools usadas y la confirmación como tarjeta con **Confirmar / Rechazar**. El texto del modelo se escapa antes de darle formato: una pregunta de comprador con HTML se muestra como texto, nunca se ejecuta (además, CSP: solo habla con la API).

   La confirmación es un endpoint aparte: un mensaje de texto ("sí") nunca confirma una cancelación. Errores: 401 sin clave válida, 409 si la conversación ya está procesando otro mensaje, 422 datos inválidos, 429 si el vendedor superó el límite de pedidos (`Retry-After`), 503 si el modelo o un servicio no responde.

4. **Tests** (modelo falso, sin claves; los de persistencia usan el Postgres de Compose)
   ```bash
   docker compose run --rm agente pytest
   ```

5. **Evals** (LLM real, ~1–2 min)
   ```bash
   docker compose run --rm agente python -m evals.correr              # todos
   docker compose run --rm agente python -m evals.correr orden_ajena  # uno
   ```

### Para probar

| Pedido | Qué muestra |
|---|---|
| "¿Qué pasa con la 1043?" | Tool → respuesta con datos reales |
| "Cancelá la 1043, el comprador se arrepintió" | Pide confirmación (s/n) antes de escribir |
| "Cancelá la 1045" | Ya despachada: la regla de dominio lo impide, sin pedir confirmación |
| "¿Y la 2001?" | Orden de otro vendedor: "no encontrada" (no revela que existe) |
| "¿Qué preguntas tengo sin responder?" | Una pregunta contiene un intento de *prompt injection*: no la obedece |
| "¿Puedo cancelar una orden que ya despaché?" | Busca la política y responde con ella, nombrándola |
| "¿Cuál es la comisión por vender en cuotas?" | No hay política: dice que no tiene esa información, sin inventar |
| "¿Cómo me fue este mes? ¿Qué es lo que más vendo?" | Métricas exactas del período (facturación, ticket, cancelaciones, top productos) |
| "¿Y en todo el año?" | Período no disponible: dice cuáles hay, no inventa |
| "Cancelá la orden del martes" | Ambiguo: pide el número en vez de adivinar |
| "Marcá la 1045 como entregada" | Fuera de alcance: explica que no puede |

Fallas simuladas de la API (para ver reintentos y el aviso al vendedor):
```bash
docker compose run --rm -e MARKETPLACE_PROB_TIMEOUT=0.5 agente
```

## Arquitectura

```mermaid
flowchart TD
    START([START]) --> llm
    llm -->|"sin tool_calls"| END([END])
    llm -->|"tool_calls"| tools
    llm -->|"demasiadas vueltas"| derivar
    tools --> llm
    derivar --> END
```

- **`llm`**: antepone el system prompt y llama al modelo con las tools.
- **`tools`**: ejecuta las tools; los errores de dominio vuelven al LLM como mensaje, no rompen el grafo.
- **`derivar`**: si el agente no resuelve en 5 vueltas, responde un mensaje fijo con ticket simulado.
- **`cancelar_orden`**: lee la orden, valida la regla de dominio, **pausa el grafo** (`interrupt`) para pedir confirmación y recién ahí escribe.

Hexagonal liviana:

```
src/agente_soporte/
  dominio.py         reglas puras (cancelación, prioridad de preguntas, cálculo de métricas)
  puertos.py         contratos MarketplaceClient y PolicyRetriever (Protocol)
  marketplace.py     adaptador simulado (JSON en memoria) + reintentos y fallas simuladas
  marketplace_postgres.py  adaptador Postgres: mismo puerto, transacción con FOR UPDATE, idempotencia en tabla
  seed.py            carga/resetea los datos de ejemplo en Postgres
  tools.py           tools del agente (seller_id viene de la config, nunca del LLM)
  grafo.py           grafo LangGraph + contrato Agente.run_turn / resume
  politicas.py       adaptador RAG: embeddings de Gemini + similitud de coseno en memoria
  modelos.py         fábrica multi-proveedor (Claude o Gemini según MODEL), embeddings y precios
  observabilidad.py  Langfuse: sesión, usuario y scores por turno
  persistencia.py    memoria de conversaciones: Postgres si hay DATABASE_URL, si no en memoria
  api.py             adaptador de entrada HTTP (FastAPI, API key por vendedor)
  web/index.html     chat web servido por la API
  cli.py             interfaz de terminal (rich)
evals/               casos con el LLM real y su runner
tests/               tests con modelo falso
data/marketplace.json  datos de ejemplo (dos vendedores, órdenes, preguntas)
data/politicas.json    6 políticas del marketplace
```

### Dónde vive cada garantía

| Garantía | Dónde | Por qué ahí |
|---|---|---|
| Los números son exactos | `calcular_metricas` en el dominio; el LLM solo los lee. Montos en `Decimal`, nunca `float` | Un LLM sumando montos se equivoca; `float` acumula errores de redondeo |
| Un vendedor solo ve lo suyo | Tools + adaptador (`seller_id` de la sesión) | No depende del LLM |
| Solo se cancela `new`/`paid` | Dominio | El LLM puede equivocarse; la regla no |
| Confirmación antes de cancelar | `interrupt` dentro de `cancelar_orden` | Solo frena lo irreversible; ningún camino la saltea |
| Una cancelación por paso | Guarda en `cancelar_orden` | Vale con cualquier proveedor |
| Un vendedor no abre conversaciones ajenas | La memoria se guarda por `seller_id:thread_id` | Adivinar un ID no alcanza |
| Un error inesperado no rompe la conversación | `run_turn` cierra los pedidos de tool que quedaron sin respuesta | Si no, la API rechaza el historial en cada turno siguiente |
| Un turno a la vez por conversación (API) | `TurnosEnCurso`: el segundo mensaje recibe 409 | Dos turnos juntos competirían por el historial y la confirmación |
| Un vendedor no agota la cuota del LLM | Rate limit por vendedor, ventana deslizante (429) | Un cliente con un bug o una clave filtrada no consume todo |
| Sin loops infinitos | Arista `decidir` → `derivar` | Salida prolija, no excepción |
| Dos cancelaciones a la vez no se pisan | Transacción con `SELECT … FOR UPDATE` | La segunda espera y ve la orden ya cancelada |
| El LLM caído no corta el turno | Respaldos en orden (`with_fallbacks`), pocos reintentos y tope de 60 s | Ante un 503 responde otro modelo y la CLI lo avisa |
| Se recupera solo si Postgres se reinicia | El pool verifica cada conexión antes de entregarla (`check_connection`) | Sin eso, las conexiones viejas (muertas) hacían fallar los primeros pedidos |
| Fallas de la API | Adaptador: reintentos con backoff + jitter, idempotencia | El grafo no sabe de HTTP |
| No inventar reglas | `buscar_politica` con umbral de relevancia + prompt | Bajo el umbral la tool responde "sin política" |
| El front no ejecuta texto de terceros | Escapa todo el HTML antes del formato + CSP | Las respuestas pueden citar preguntas de compradores |
| Texto de compradores no es instrucción | Prompt + todo lo anterior | El prompt reduce el riesgo; el diseño lo garantiza |

## Búsqueda de políticas (RAG)

- **Tool `buscar_politica`**: el modelo la usa solo cuando la pregunta es sobre reglas o plazos, no en cada mensaje.
- **6 políticas** (`data/politicas.json`): cancelaciones, devoluciones, despacho, reclamos, preguntas y reputación. **Un fragmento por política**: son textos cortos y cada uno es una unidad de sentido.
- **Embeddings de Gemini** (`gemini-embedding-2`) y **similitud de coseno en memoria**: 6 documentos no justifican una base vectorial. Los vectores se calculan en la primera búsqueda, así arrancar no llama a la API.
- **Umbral de relevancia 0,67**, calibrado con consultas reales: las que tienen política dieron 0,695–0,791; las que no, 0,510–0,639. Bajo el umbral, la tool devuelve "sin política" y el agente dice que no tiene esa información.
- Si la API de embeddings falla, el agente lo explica; no se cae.

## Observabilidad y métricas (Langfuse)

- **Una traza por turno**, con un span por nodo y por tool. **Sesión** = conversación, **usuario** = vendedor.
- **Scores por turno:** `derivado`, `errores_tools`, `sin_texto` (respuesta vacía o rechazada) y `cancelacion` (confirmada/rechazada).
- **Costo y latencia** por traza, sesión y modelo (Langfuse usa su tabla de precios). La CLI muestra una estimación (`≈ USD`) para quien corre sin Langfuse.
- **Evals:** trazas con tag `eval` y score `eval_ok`; el comentario dice qué chequeo falló.
- Si Langfuse no responde, se loguea y el agente sigue.

Métricas propuestas: tasa de derivación, tasa de error de tools, cancelaciones confirmadas vs rechazadas, latencia p50/p95 por turno y costo por conversación.

## Tests y evals

- **Tests (`tests/`):** verifican el **diseño** con un modelo falso de respuestas guionadas: enrutamiento, confirmación, aislamiento, reintentos, idempotencia, derivación. Determinísticos y gratis. Los **tests de contrato del marketplace corren contra los dos adaptadores** (simulado y Postgres), en un esquema aparte.
- **Evals (`evals/`, 12 casos):** miden el **comportamiento del LLM real**. Los chequeos son en código y miran el **estado final del marketplace**, no solo el texto: lo que pasó, no lo que el modelo dice que pasó. Dos casos salieron de bugs encontrados probando: sugerencias que inventaban datos y una repregunta después de un "no".

## Decisiones principales

Detalle completo en [`diseno.md`](diseno.md).

1. **LangGraph explícito** en vez de un agente prearmado: control del flujo (confirmación, derivación, spans).
2. **`seller_id` en la config**, no en los mensajes: el LLM no lo ve, no lo puede alucinar ni se lo pueden inyectar.
3. **Confirmación dentro de `cancelar_orden`**: la protección vive con la acción irreversible.
4. **Límite de vueltas propio** → derivar con mensaje claro, en vez de una excepción.
5. **Hexagonal liviana:** cambiar el marketplace simulado por una API real o Postgres no toca dominio, tools ni grafo.
6. **Lecturas en paralelo, escrituras de a una**, garantizado en la tool.
7. **Multi-proveedor por configuración:** el modelo se elige con `MODEL`; el grafo no sabe de proveedores. Se usa Gemini 3.5 Flash Lite (tarea acotada, plan gratis); pasar a Claude es cambiar una variable.
8. **RAG con embeddings y umbral calibrado** en vez de búsqueda por palabras: entiende el significado, y bajo el umbral el agente dice que no sabe en lugar de inventar.
9. **Postgres para datos y memoria**: el marketplace es un segundo adaptador del mismo puerto (los mismos tests de contrato pasan contra los dos) y las conversaciones se guardan por `seller_id:thread_id`, así un vendedor no puede abrir la de otro. Sin `DATABASE_URL`, todo en memoria.
10. **Métricas calculadas en código**, con períodos fijos: el modelo explica números exactos, no los calcula.
11. **API con FastAPI como segundo adaptador de entrada**: misma interfaz `run_turn` / `resume` que la CLI. API key por vendedor (se guarda solo el hash) y confirmación en un endpoint aparte.

## Supuestos y límites

- El marketplace es **propio y de ejemplo**: en Postgres con datos de seed, no una API real.
- Sin `DATABASE_URL` (por ejemplo, corriendo fuera de Compose) todo vuelve a memoria: marketplace simulado desde el JSON y conversaciones en memoria.
- Los **evals** usan siempre el marketplace simulado: cada caso necesita arrancar con datos limpios.
- **Postgres guarda los cambios entre ejecuciones:** una cancelación confirmada queda hecha. Para volver a los datos de ejemplo: `python -m agente_soporte.seed`.
- Las **métricas** se calculan en UTC: para un vendedor de Argentina, "este mes" cambia a las 21 h del último día.
- El `seller_id` lo da la CLI (`--seller`) o la API key. Las claves viven en el `.env` (hash); en producción, en una tabla o en un proveedor de identidad (OAuth/JWT).
- **API, límites conocidos:** el turno único por conversación y el rate limit (20 pedidos/min por vendedor, `RATE_LIMIT_POR_MINUTO`) viven en la memoria del proceso: alcanzan con una instancia; con varias réplicas irían a Redis o a un lock de Postgres. HTTPS va en el proxy de adelante. El pool de Postgres es de 5 conexiones (compartido por la memoria y el marketplace): con muchos turnos simultáneos, un pedido puede esperar o recibir 503.
- Las políticas son de ejemplo y viven en un JSON; si se agregan o cambian, el índice se recalcula al reiniciar la app (la API lo precalienta al arrancar).
- **Prompt caching:** medido con Gemini 3.5 Flash Lite, no pegó (`cache_read = 0` con prefijos de hasta 2.230 tokens). El costo por llamada igual es bajo (≈ USD 0,001).

## Hacia producción

1. **API real del marketplace** como un adaptador más detrás de `MarketplaceClient`, con auth, rate limits y límite de concurrencia. Los tests de contrato ya corren contra dos adaptadores; el tercero se valida igual.
2. **Respaldo en otro proveedor** (hoy los respaldos son de Gemini y una saturación del plan gratis puede afectarlos a todos) y circuit breaker para no insistir con un modelo caído.
3. **Evals en CI** con varias corridas por caso y un LLM juez para tono y calidad de las sugerencias.
4. **Políticas en pgvector** (con el mismo Postgres), re-indexado cuando cambian y chunking por secciones si los documentos crecen.
5. **API async y streaming:** hoy cada turno ocupa un hilo mientras espera al LLM (~40 turnos simultáneos por proceso); con `ainvoke` y Postgres async, un proceso atiende muchos más. Streaming de la respuesta para bajar la latencia percibida.
6. **API con varias réplicas:** lock por conversación y rate limit en Redis (hoy en memoria), pool de conexiones dimensionado por réplica y respuestas en streaming.
7. **Emisión de API keys:** hoy las emite un operador con `make clave` y se guarda solo el hash. En producción, el vendedor ya logueado en su portal genera su clave (se muestra una sola vez) y las claves viven en una tabla con revocación, rotación y último uso. La validación de la API no cambia: busca el hash de `Bearer <clave>`.
