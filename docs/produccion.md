# Supuestos, límites y producción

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
