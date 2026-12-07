# Observabilidad y métricas

## Qué se registra en Langfuse

- **Una traza por turno** (`turn`), con un span por nodo del grafo y por tool, y una *generation* por llamada al LLM (tokens, costo y modelo). **Sesión** = conversación, **usuario** = vendedor.
- **Scores al terminar cada turno** (los registra el borde, CLI o API; el grafo no conoce Langfuse):

| Score | Tipo | Para qué |
|---|---|---|
| `escalated` | booleano | El agente no resolvió y pasó a un humano |
| `tool_errors` | número | Tools que devolvieron error en el turno (todas) |
| `rule_rejections` | número | De esos, rechazos por reglas de negocio (orden ajena, cancelar una despachada): el agente funcionando bien |
| `no_text` | categoría | El modelo no devolvió texto: `refusal`, `max_tokens`, `empty` |
| `cancellation` | categoría | `confirmed` / `rejected` por el vendedor |
| `policy` | categoría | `found` / `not_found` cuando el turno buscó políticas |
| `eval_ok` | booleano | Solo en evals; el comentario dice qué chequeo falló |

- En la API, cada pedido usa su propio handler: con pedidos simultáneos, cada score va a su traza.
- Si Langfuse no responde, se loguea y el agente sigue.

## Métricas

`make metrics` las calcula desde Langfuse (`DAYS=1` para el último día, `EVALS=1` para las corridas de evals). Los umbrales son la propuesta inicial: se ajustan con datos reales.

| Grupo | Métrica | De dónde sale | Umbral | Si se desvía |
|---|---|---|---|---|
| Técnica | Latencia p50 por turno | Duración de la traza | ≤ 10 s | Ver en la traza qué span pesa (LLM, tool, embeddings) |
| Técnica | Latencia p95 por turno | Duración de la traza | ≤ 30 s | Colas del proveedor: timeout más bajo para pasar antes al respaldo, o plan pago |
| Técnica | Turnos con error técnico de tools | `tool_errors − rule_rejections` | ≤ 2 % | ¿Marketplace o embeddings caídos (reintentos agotados) o argumentos mal armados por el modelo? |
| Técnica | Turnos atendidos por el respaldo | Modelo de las generations ≠ `MODEL` | ≤ 10 % | El principal está inestable: revisar 503/timeouts o cambiarlo |
| Técnica | Costo promedio por turno | Costo de las generations | ≤ USD 0,005 | Turnos caros: historial largo o muchas vueltas |
| Comportamiento | Derivación a humano | `escalated` | ≤ 10 % | Leer esas sesiones: ¿falta una tool, una política o hay loops? |
| Comportamiento | Respuestas sin texto | `no_text` | ≤ 1 % | El motivo está en el score: prompt o tope de tokens |
| Comportamiento | Búsquedas de políticas sin respuesta | `policy` | ≤ 20 % | Agrupar las consultas: tema repetido = falta una política; si no, revisar el umbral del RAG |
| Comportamiento | Rechazos por regla de negocio | `rule_rejections` | informativa | Si sube: ¿qué piden los vendedores que no se puede? (dato de producto) |
| Comportamiento | Cancelaciones rechazadas por el vendedor | `cancellation` | ≤ 30 % | El agente propone cancelar lo que no le pidieron: revisar conversaciones y prompt |
| Comportamiento | Evals OK | `eval_ok` | 100 % | Regresión: no se despliega; el comentario dice qué falló |
| Negocio | Resueltos sin humano (aprox.) | Sin derivar, con texto y sin error técnico | ≥ 85 % | Es un proxy: validarlo con feedback del vendedor (👍/👎) antes de usarlo como KPI |

Dos reglas para no sacar conclusiones falsas:
- **Un rechazo por regla no es un error.** "No encontré la orden 2001" (de otro vendedor) es el agente protegiendo datos. Se mide aparte; sumarlo a los errores técnicos daba falsas alarmas y escondía las fallas reales.
- **Con menos de 20 casos, una métrica no alerta** (se muestra como "muestra chica"): con 7 cancelaciones, una de más o de menos mueve el porcentaje 14 puntos. En el reporte de evals, "cancelaciones rechazadas" no aplica (hay un caso que rechaza a propósito).

## Cómo las analizaría

1. **Seguimiento:** `make metrics` (o un dashboard de Langfuse con los mismos scores) a diario; en producción, alertas sobre las métricas técnicas.
2. **Ante un desvío:** filtrar en Langfuse por el score (por ejemplo `escalated = 1`), abrir las sesiones y leer la traza: qué pidió el vendedor, qué tool eligió el modelo, qué devolvió.
3. **Si es comportamiento:** escribir un caso de eval que lo reproduzca, arreglar (prompt, tool o regla), y desplegar solo con los evals en verde. Así se hizo con dos bugs reales: sugerencias que inventaban datos y una repregunta después de un "no".
4. **Si es técnico:** el span dice dónde (LLM, marketplace, embeddings); los reintentos y el respaldo quedan en los logs y en el modelo de la generation.

## Resultados al 7/12

- **Evals (47 turnos, corrida de la mañana, con los 12 casos que había entonces):** 12/12 OK; p50 5,9 s; 0 % de errores técnicos; 9 % de rechazos por regla (los casos de orden ajena y cancelar despachada); costo USD 0,0007 por turno. El p95 (36 s) supera el umbral por las colas del plan gratis de Gemini, y "Evals OK" dio 96 % porque dos corridas las cortó la cuota (15 pedidos por minuto), no el agente.
- **Prompt caching:** medido, no pegó con Gemini (`cache_read = 0` con prefijos de hasta 2.230 tokens).
