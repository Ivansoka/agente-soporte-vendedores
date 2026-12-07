# Uso

Requisitos: **Docker** (con Docker Compose). Nada más: Python y las dependencias van en la imagen, fijadas con `uv.lock`, y Compose levanta **Postgres** para los datos del marketplace y la memoria de conversaciones.

## 1. Configurar claves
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

**Modelo de respaldo:** si el modelo principal falla (por ejemplo, Gemini saturado con un 503), el agente prueba otros en orden y la CLI muestra `respaldo: <modelo>`. Con Gemini, por defecto: `gemini-3.1-flash-lite` y `gemini-3.8-flash`. Se cambia con `MODEL_FALLBACKS` (lista separada por comas, o `none`).

## 2. CLI
```bash
docker compose run --rm agent                                  # vendedor S-100
docker compose run --rm agent support-agent --seller S-200     # otro vendedor
```
Comandos: `/nuevo` (conversación nueva) y `/salir`. Ctrl+C corta la respuesta en curso sin cerrar la app.

La primera vez, si la base está vacía, se cargan solos los datos de ejemplo. Para volver al estado inicial (por ejemplo, antes de una demo):
```bash
docker compose run --rm agent python -m support_agent.seed
```

Las conversaciones también se guardan en Postgres. Para retomar una, usá el ID que muestra el encabezado:
```bash
docker compose run --rm agent support-agent --thread 0b54685c
```

## 3. API y chat web

Cada vendedor se autentica con su API key; el `seller_id` sale de la clave, nunca del body. Generar una clave y agregar la línea que imprime a `API_KEYS` en el `.env`:
```bash
docker compose run --rm agent python -m support_agent.api key S-100
docker compose up api          # chat: http://localhost:8000 · docs: http://localhost:8000/docs
```
```bash
H="Authorization: Bearer <clave>"
curl -X POST -H "$H" localhost:8000/conversations                      # → {"thread_id": "..."}
curl -X POST -H "$H" -H "Content-Type: application/json" \
     localhost:8000/conversations/<thread_id>/messages -d '{"text": "Cancelá la 1044"}'
# → {"type": "confirmation", "order": {...}, "reason": "..."}
curl -X POST -H "$H" -H "Content-Type: application/json" \
     localhost:8000/conversations/<thread_id>/confirmation -d '{"confirm": false}'
```

| Endpoint | Qué hace |
|---|---|
| `POST /conversations` | Crea una conversación |
| `POST /conversations/{id}/messages` | Manda un mensaje (`{"text": ...}`): `type` = `reply` o `confirmation` |
| `POST /conversations/{id}/messages/stream` | Lo mismo como Server-Sent Events: `tool` cuando el agente decide usar una tool y al final `result` (la misma respuesta) o `error`. Lo usa el chat web |
| `POST /conversations/{id}/confirmation` | Confirma (`{"confirm": true}`) o rechaza la cancelación pendiente (409 si no hay ninguna) |
| `GET /` | Chat web (sin auth: la página pide la API key) |
| `GET /health` | Sin auth. Verifica Postgres: 200 `{"ok": true, "postgres": "ok"}` o 503 `{"ok": false, "postgres": "down"}` si la base está caída |

**Chat web** (`http://localhost:8000`): una página HTML + JS servida por la misma API, sin dependencias ni CDNs. Se ingresa con la API key (queda solo en la pestaña), muestra en vivo qué está haciendo el agente ("🔧 consultando la orden 1043…"), las tools usadas y la confirmación como tarjeta con **Confirmar / Rechazar**. El texto del modelo se escapa antes de darle formato: una pregunta de comprador con HTML se muestra como texto, nunca se ejecuta (además, CSP: solo habla con la API).

Para ver el stream por consola: `curl -N -X POST -H "$H" -H "Content-Type: application/json" localhost:8000/conversations/<thread_id>/messages/stream -d '{"text": "¿Cómo me fue este mes?"}'`.

La confirmación es un endpoint aparte: un mensaje de texto ("sí") nunca confirma una cancelación. Errores: 401 sin clave válida, 409 si la conversación ya está procesando otro mensaje, 422 datos inválidos, 429 si el vendedor superó el límite de pedidos (`Retry-After`), 503 si el modelo o un servicio no responde.

## 4. Tests

Modelo falso, sin claves; los de persistencia usan el Postgres de Compose.
```bash
docker compose run --rm agent pytest
```

## 5. Evals

LLM real, ~1–2 min. En el plan gratis de Gemini (15 pedidos por minuto), una corrida completa puede chocar con la cuota: los casos cortados por eso fallan con `RESOURCE_EXHAUSTED`; se vuelven a correr solos con `make evals CASE=<nombre>`.
```bash
docker compose run --rm agent python -m evals.run                # todos
docker compose run --rm agent python -m evals.run foreign_order  # uno
```

## Para probar

| Pedido | Qué muestra |
|---|---|
| "¿Qué órdenes tengo para despachar?" | Lista las pagadas, de la más nueva a la más vieja |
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
docker compose run --rm -e MARKETPLACE_PROB_TIMEOUT=0.5 agent
```

## Atajos (`make`)

| Comando | Qué hace |
|---|---|
| `make api` | API + chat web en http://localhost:8000 |
| `make cli` | Chat por consola (`SELLER=S-200`, `THREAD=<id>` para retomar) |
| `make test` | Tests |
| `make evals` | Evals con el LLM real (`CASE=<nombre>` para uno; `STREAM=1` por el camino del chat web) |
| `make metrics` | Métricas desde Langfuse (`DAYS=1`, `EVALS=1`) — ver [métricas](metricas.md) |
| `make seed` | Datos de ejemplo de vuelta al estado inicial |
| `make key` | API key para un vendedor (`SELLER=...`) |
| `make down` | Apaga los servicios (los datos se conservan) |
