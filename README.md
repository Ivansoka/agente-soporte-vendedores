# Agente de soporte para vendedores

Agente conversacional para vendedores de un marketplace: consulta órdenes, las cancela **con confirmación humana**, resume preguntas pendientes de compradores y sugiere respuestas sin inventar datos. Hecho con **LangGraph**, **LangChain** y **Langfuse**.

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

Requisitos: **Docker** (con Docker Compose). Nada más: Python y las dependencias van en la imagen, fijadas con `uv.lock`.

1. **Configurar claves**
   ```bash
   cp .env.example .env
   ```
   Completar en `.env`:
   - **LLM (obligatorio, uno de los dos):**
     - Gemini (gratis): crear una clave en [aistudio.google.com](https://aistudio.google.com) → `GOOGLE_API_KEY=...` y `MODEL=gemini-3.5-flash-lite`.
     - Claude: `ANTHROPIC_API_KEY=...` y `MODEL=claude-haiku-5-5` (u otro `claude-...`).
   - **Langfuse (opcional):** `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST`. Sin estas claves el agente funciona igual, sin trazas.

   Si falta la clave del modelo elegido, la app lo avisa al arrancar (no en el primer mensaje).

2. **Usar el agente (CLI)**
   ```bash
   docker compose run --rm agente                                  # vendedor S-100
   docker compose run --rm agente agente-soporte --seller S-200    # otro vendedor
   ```
   Comandos: `/nuevo` (conversación nueva) y `/salir`. Ctrl+C corta la respuesta en curso sin cerrar la app.

3. **Tests** (modelo falso, sin red ni claves, ~2 s)
   ```bash
   docker compose run --rm agente pytest
   ```

4. **Evals** (LLM real, ~1–2 min)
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
  dominio.py         reglas puras (qué estados se pueden cancelar, prioridad de preguntas)
  puertos.py         contrato MarketplaceClient (Protocol)
  marketplace.py     adaptador simulado: JSON en memoria, fallas, reintentos, idempotencia
  tools.py           tools del agente (seller_id viene de la config, nunca del LLM)
  grafo.py           grafo LangGraph + contrato Agente.run_turn / resume
  modelos.py         fábrica multi-proveedor (Claude o Gemini según MODEL) + precios
  observabilidad.py  Langfuse: sesión, usuario y scores por turno
  cli.py             interfaz de terminal (rich)
evals/               casos con el LLM real y su runner
tests/               tests con modelo falso
data/marketplace.json  datos de ejemplo (dos vendedores, órdenes, preguntas)
```

### Dónde vive cada garantía

| Garantía | Dónde | Por qué ahí |
|---|---|---|
| Un vendedor solo ve lo suyo | Tools + adaptador (`seller_id` de la sesión) | No depende del LLM |
| Solo se cancela `new`/`paid` | Dominio | El LLM puede equivocarse; la regla no |
| Confirmación antes de cancelar | `interrupt` dentro de `cancelar_orden` | Solo frena lo irreversible; ningún camino la saltea |
| Una cancelación por paso | Guarda en `cancelar_orden` | Vale con cualquier proveedor |
| Sin loops infinitos | Arista `decidir` → `derivar` | Salida prolija, no excepción |
| Fallas de la API | Adaptador: reintentos con backoff + jitter, idempotencia | El grafo no sabe de HTTP |
| Texto de compradores no es instrucción | Prompt + todo lo anterior | El prompt reduce el riesgo; el diseño lo garantiza |

## Observabilidad y métricas (Langfuse)

- **Una traza por turno**, con un span por nodo y por tool. **Sesión** = conversación, **usuario** = vendedor.
- **Scores por turno:** `derivado`, `errores_tools`, `sin_texto` (respuesta vacía o rechazada) y `cancelacion` (confirmada/rechazada).
- **Costo y latencia** por traza, sesión y modelo (Langfuse usa su tabla de precios). La CLI muestra una estimación (`≈ USD`) para quien corre sin Langfuse.
- **Evals:** trazas con tag `eval` y score `eval_ok`; el comentario dice qué chequeo falló.
- Si Langfuse no responde, se loguea y el agente sigue.

Métricas propuestas: tasa de derivación, tasa de error de tools, cancelaciones confirmadas vs rechazadas, latencia p50/p95 por turno y costo por conversación.

## Tests y evals

- **Tests (`tests/`):** verifican el **diseño** con un modelo falso de respuestas guionadas: enrutamiento, confirmación, aislamiento, reintentos, idempotencia, derivación. Determinísticos y gratis.
- **Evals (`evals/`, 9 casos):** miden el **comportamiento del LLM real**. Los chequeos son en código y miran el **estado final del marketplace**, no solo el texto: lo que pasó, no lo que el modelo dice que pasó. Dos casos salieron de bugs encontrados probando: sugerencias que inventaban datos y una repregunta después de un "no".

## Decisiones principales

Detalle completo en [`diseno.md`](diseno.md).

1. **LangGraph explícito** en vez de un agente prearmado: control del flujo (confirmación, derivación, spans).
2. **`seller_id` en la config**, no en los mensajes: el LLM no lo ve, no lo puede alucinar ni se lo pueden inyectar.
3. **Confirmación dentro de `cancelar_orden`**: la protección vive con la acción irreversible.
4. **Límite de vueltas propio** → derivar con mensaje claro, en vez de una excepción.
5. **Hexagonal liviana:** cambiar el marketplace simulado por una API real o Postgres no toca dominio, tools ni grafo.
6. **Lecturas en paralelo, escrituras de a una**, garantizado en la tool.
7. **Multi-proveedor por configuración:** el modelo se elige con `MODEL`; el grafo no sabe de proveedores. Se usa Gemini 3.5 Flash Lite (tarea acotada, plan gratis); pasar a Claude es cambiar una variable.

## Supuestos y límites

- El marketplace es **simulado** (JSON en memoria): cada ejecución arranca limpia.
- La memoria de conversación es **en memoria** (`InMemorySaver`): se pierde al cerrar la app.
- El `seller_id` lo da la CLI; en producción saldría del token de sesión.
- No hay búsqueda de políticas (RAG): si el vendedor pregunta una regla que el agente no conoce, lo dice en vez de inventar.

## Hacia producción

1. **Estado persistente** (checkpointer en Postgres) y validar que cada conversación pertenezca al vendedor.
2. **API real** detrás del mismo puerto, con auth, rate limits y límite de concurrencia.
3. **Fallback de modelo/proveedor** ante caídas (durante el desarrollo, el plan gratis de Gemini devolvió 503).
4. **Evals en CI** con varias corridas por caso y un LLM juez para tono y calidad de las sugerencias.
5. **Interfaz web o API** (FastAPI) en lugar de la CLI; el contrato `run_turn` / `resume` ya lo permite.
