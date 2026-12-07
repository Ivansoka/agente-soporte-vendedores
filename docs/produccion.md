# Supuestos, límites y producción

## Supuestos y límites

- El marketplace es **propio y de ejemplo**: en Postgres con datos de seed, no una API real.
- Sin `DATABASE_URL` (por ejemplo, corriendo fuera de Compose) todo vuelve a memoria: marketplace simulado desde el JSON y conversaciones en memoria.
- Los **evals** usan siempre el marketplace simulado: cada caso necesita arrancar con datos limpios.
- **Postgres guarda los cambios entre ejecuciones:** una cancelación confirmada queda hecha. Para volver a los datos de ejemplo: `python -m support_agent.seed`.
- Las **métricas y los días de la semana** de las fechas se calculan en UTC: para un vendedor de Argentina, "este mes" cambia a las 21 h del último día, y una orden creada entre las 21 y las 24 h figura con el día siguiente. En producción, todo en la zona horaria del vendedor (un dato de su cuenta).
- El `seller_id` lo da la CLI (`--seller`) o la API key. Las claves viven en el `.env` (hash); en producción, en una tabla o en un proveedor de identidad (OAuth/JWT).
- **API, límites conocidos:** el turno único por conversación y el rate limit (20 pedidos/min por vendedor, `RATE_LIMIT_PER_MINUTE`) viven en la memoria del proceso: alcanzan con una instancia; con varias réplicas irían a Redis o a un lock de Postgres. HTTPS va en el proxy de adelante. La API es async: la memoria usa un pool async de 5 conexiones y el marketplace (tools) uno sync de 5; con muchos turnos simultáneos, un pedido puede esperar o recibir 503. El techo real hoy es la cuota del LLM, no el servidor.
- Las políticas son de ejemplo y viven en un JSON; si se agregan o cambian, al reiniciar la app se recalculan solo esas (pgvector guarda el índice).
- **Postgres con pgvector:** la imagen es `pgvector/pgvector:pg17` (Debian). Un volumen creado con la imagen anterior (`postgres:17-alpine`) funciona, pero hay que reconstruir los índices una vez (`REINDEX DATABASE agente`), porque las dos imágenes ordenan el texto distinto.
- **Prompt caching:** medido con Gemini 3.5 Flash Lite, no pegó (`cache_read = 0` con prefijos de hasta 2.230 tokens). El costo por llamada igual es bajo (≈ USD 0,001).

## Hacia producción

1. **API real del marketplace** como un adaptador más detrás de `MarketplaceClient`, con auth, rate limits y límite de concurrencia. Los tests de contrato ya corren contra dos adaptadores; el tercero se valida igual.
2. **Respaldo en otro proveedor** (hoy los respaldos son de Gemini y una saturación del plan gratis puede afectarlos a todos) y circuit breaker para no insistir con un modelo caído.
3. **Evals en CI** con varias corridas por caso y un LLM juez para tono y calidad de las sugerencias.
4. **RAG con más documentos:** las políticas ya están en pgvector con re-indexado incremental. Con miles de documentos: índice HNSW (hasta 2.000 dimensiones con `vector`, 4.000 con `halfvec`: reducir la dimensión de los embeddings), chunking por secciones y una migración que cree la extensión (hoy la crea la app, porque el usuario de Compose es superusuario).
5. **Streaming del texto:** la API ya es async y ya hace streaming de eventos (las tools en vivo, SSE). El paso siguiente es mandar también el texto token a token (`stream_mode="messages"`): suma poco con Flash Lite (genera una respuesta corta en ~1 s), más con respuestas largas o modelos más lentos. Y un `Semaphore` para limitar cuántas llamadas al LLM salen a la vez, acorde a la cuota del proveedor.
6. **API con varias réplicas:** lock por conversación y rate limit en Redis (hoy en memoria), pool de conexiones dimensionado por réplica y respuestas en streaming.
7. **Emisión de API keys:** hoy las emite un operador con `make key` y se guarda solo el hash. En producción, el vendedor ya logueado en su portal genera su clave (se muestra una sola vez) y las claves viven en una tabla con revocación, rotación y último uso. La validación de la API no cambia: busca el hash de `Bearer <clave>`.
8. **Servidor MCP (si otros agentes tienen que usar estas capacidades):** sería un adaptador de entrada más, como la CLI y la API, sobre los mismos puertos y el mismo dominio. En orden:
   - Primero solo lectura: `listar_ordenes`, `consultar_orden`, `preguntas_pendientes`, `metricas_ventas`, `buscar_politica`. Sin riesgo y sin cuota de LLM: el modelo lo pone el cliente.
   - Cancelar en dos pasos: `preparar_cancelacion` valida la regla y devuelve un token de un solo uso con vencimiento; `confirmar_cancelacion(token)` ejecuta. La confirmación no puede depender del cliente MCP (algunos piden aprobación antes de una tool, otros no): vive en el servidor, como hoy el endpoint `/confirmation`.
   - Transporte HTTP con auth (OAuth según la especificación de MCP); el `seller_id` sale del token, nunca de los argumentos. Las mismas trazas en Langfuse.
   - La otra dirección: si el marketplace real publica un servidor MCP, el agente lo consume como otro adaptador de `MarketplaceClient` (`langchain-mcp-adapters`), sin tocar grafo ni dominio.
   - No se hizo: el challenge es el agente, no una plataforma de tools.
