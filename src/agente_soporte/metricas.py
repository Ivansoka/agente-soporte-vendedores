"""Reporte de métricas a partir de lo que quedó en Langfuse.

    make metricas                 (uso real, últimos 7 días)
    make metricas DIAS=1 EVALS=1  (corridas de evals)

Qué se lee:
- Cada turno es una traza con raíz "turno": latencia, sesión, vendedor.
- Sus generations: costo y modelo (si no es el configurado, respondió el respaldo).
- Sus scores: derivado, errores_tools, rechazos_regla, sin_texto, cancelacion,
  politica, eval_ok.
- Errores de tools: técnicos = errores_tools − rechazos_regla. Un rechazo por
  regla (orden ajena, cancelar una despachada) es el agente funcionando bien:
  se informa aparte y no alerta.
- Con menos de MIN_MUESTRA casos, una métrica no alerta: 1 caso de más o de
  menos mueve mucho el porcentaje.
Se cuentan los turnos COMPLETOS (los que tienen scores): la mitad de un turno
que quedó esperando una confirmación no cuenta como turno aparte.

El cálculo es una función pura (`calcular`): se testea sin Langfuse.
Los umbrales son la propuesta inicial; se ajustan con datos reales.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from statistics import quantiles
from typing import Any, Callable

PREFIJO_EVAL = "eval-"  # las sesiones de los evals empiezan así (evals/correr.py)
MIN_MUESTRA = 20  # práctico, no estadístico: evita conclusiones con datos de prueba


@dataclass
class Turno:
    trace_id: str
    sesion: str | None
    segundos: float
    costo: float = 0.0
    modelos: set[str] = field(default_factory=set)
    scores: dict[str, Any] = field(default_factory=dict)

    @property
    def es_eval(self) -> bool:
        return (self.sesion or "").startswith(PREFIJO_EVAL)


@dataclass(frozen=True)
class Metrica:
    grupo: str
    nombre: str
    valor: float | None  # None = sin datos para calcularla
    formato: str  # "pct", "seg", "usd"
    umbral: float | None  # None = informativa: se muestra, no alerta
    mayor_es_mejor: bool
    si_falla: str  # qué haría si se desvía
    muestra: int = 0  # sobre cuántos casos se calculó

    @property
    def muestra_chica(self) -> bool:
        return self.valor is not None and self.muestra < MIN_MUESTRA

    @property
    def cumple(self) -> bool | None:
        """None si no hay datos, si la muestra es chica o si es informativa."""
        if self.valor is None or self.umbral is None or self.muestra_chica:
            return None
        return self.valor >= self.umbral if self.mayor_es_mejor else self.valor <= self.umbral


def _pct(parte: int, total: int) -> float | None:
    return parte / total if total else None


def _percentil(valores: list[float], p: int) -> float | None:
    if not valores:
        return None
    if len(valores) == 1:
        return valores[0]
    return quantiles(valores, n=100, method="inclusive")[p - 1]


def _tecnicos(t: Turno) -> int:
    return int((t.scores.get("errores_tools") or 0) - (t.scores.get("rechazos_regla") or 0))


def calcular(turnos: list[Turno], modelo_principal: str, evals: bool = False) -> list[Metrica]:
    n = len(turnos)
    segundos = [t.segundos for t in turnos]
    # Solo los turnos registrados con la separación (los anteriores no la tienen).
    clasificados = [t for t in turnos if "rechazos_regla" in t.scores]
    con_error_tecnico = sum(1 for t in clasificados if _tecnicos(t) > 0)
    con_rechazo = sum(1 for t in clasificados if (t.scores.get("rechazos_regla") or 0) > 0)
    respaldo = sum(1 for t in turnos if t.modelos - {modelo_principal})
    derivados = sum(1 for t in turnos if t.scores.get("derivado"))
    sin_texto = sum(1 for t in turnos if t.scores.get("sin_texto"))
    busquedas = [t for t in turnos if t.scores.get("politica")]
    sin_politica = sum(1 for t in busquedas if t.scores["politica"] == "sin_politica")
    cancelaciones = [t for t in turnos if t.scores.get("cancelacion")]
    rechazadas = sum(1 for t in cancelaciones if t.scores["cancelacion"] == "rechazada")
    evals = [t for t in turnos if "eval_ok" in t.scores]
    evals_ok = sum(1 for t in evals if t.scores["eval_ok"])
    resueltos = sum(1 for t in turnos if not t.scores.get("derivado")
                    and not t.scores.get("sin_texto") and not _tecnicos(t))

    M = Metrica
    metricas = [
        # --- Técnicas ---
        M("técnica", "Latencia p50 por turno", _percentil(segundos, 50), "seg", 10, False,
          "Ver en Langfuse qué span pesa (LLM, tool, embeddings); bajar vueltas o probar otro modelo.", n),
        M("técnica", "Latencia p95 por turno", _percentil(segundos, 95), "seg", 30, False,
          "Colas del proveedor: activar respaldo antes (timeout más bajo) o pasar a un plan pago.", n),
        M("técnica", "Turnos con error técnico de tools", _pct(con_error_tecnico, len(clasificados)), "pct",
          0.02, False,
          "Filtrar en Langfuse: ¿marketplace o embeddings caídos (reintentos agotados) o argumentos mal armados por el modelo (prompt/schema)?",
          len(clasificados)),
        M("técnica", "Turnos atendidos por el respaldo", _pct(respaldo, n), "pct", 0.10, False,
          "El modelo principal está inestable: revisar 503/timeouts; si sigue, cambiar el principal.", n),
        M("técnica", "Costo promedio por turno (USD)", sum(t.costo for t in turnos) / n if n else None,
          "usd", 0.005, False,
          "Ver qué turnos cuestan más (historial largo, muchas vueltas): recortar historial o usar un modelo más chico.", n),
        # --- Comportamiento del agente ---
        M("comportamiento", "Derivación a humano", _pct(derivados, n), "pct", 0.10, False,
          "Leer las sesiones derivadas: ¿falta una tool, una política o el modelo se traba en loops?", n),
        M("comportamiento", "Respuestas sin texto", _pct(sin_texto, n), "pct", 0.01, False,
          "Ver el motivo en el score (refusal, max_tokens): ajustar prompt o tope de tokens.", n),
        M("comportamiento", "Búsquedas de políticas sin respuesta", _pct(sin_politica, len(busquedas)), "pct",
          0.20, False,
          "Agrupar esas consultas: si se repite un tema, falta una política; si no, revisar el umbral del RAG.",
          len(busquedas)),
        M("comportamiento", "Turnos con rechazo por regla de negocio", _pct(con_rechazo, len(clasificados)),
          "pct", None, False,
          "Informativa: el agente hizo bien en rechazar. Si sube, ver qué piden los vendedores (¿falta una función?).",
          len(clasificados)),
        M("comportamiento", "Cancelaciones rechazadas por el vendedor", _pct(rechazadas, len(cancelaciones)),
          "pct", 0.30, False,
          "Muchos rechazos = el agente propone cancelar lo que no le pidieron: revisar esas conversaciones y el prompt.",
          len(cancelaciones)) if not evals else None,  # en evals hay un caso que rechaza a propósito
        M("comportamiento", "Evals OK", _pct(evals_ok, len(evals)), "pct", 1.0, True,
          "El comentario del score eval_ok dice qué chequeo falló: es una regresión, no se despliega.", len(evals)),
        # --- Negocio ---
        M("negocio", "Resueltos sin humano (aprox.)", _pct(resueltos, n), "pct", 0.85, True,
          "Proxy: sin derivar, con texto y sin errores técnicos. Validarlo con feedback del vendedor (👍/👎) antes de usarlo como KPI.", n),
    ]
    return [x for x in metricas if x is not None]


# ---------- Lectura de Langfuse ----------

def _todas(pedir: Callable[..., Any], **kw) -> list[dict]:
    """Recorre las páginas (cursor) de un endpoint de la API pública."""
    filas, cursor = [], None
    while True:
        r = pedir(limit=100, cursor=cursor, **kw)
        filas += [x if isinstance(x, dict) else x.dict() for x in r.data]
        cursor = getattr(r.meta, "cursor", None)
        if not cursor or not r.data:
            return filas


def leer_turnos(cliente: Any, desde: datetime) -> list[Turno]:
    api = cliente.api
    raices = _todas(api.observations.get_many, is_root_observation=True, name="turno",
                    from_start_time=desde, fields="core,basic")
    generaciones = _todas(api.observations.get_many, type="GENERATION",
                          from_start_time=desde, fields="core,basic,usage,cost,model")
    scores = _todas(api.scores.get_many, from_timestamp=desde, fields="core,subject")

    turnos: dict[str, Turno] = {}
    for r in raices:
        fin, inicio = r.get("endTime"), r.get("startTime")
        turnos[r["traceId"]] = Turno(
            r["traceId"], r.get("sessionId"),
            (fin - inicio).total_seconds() if fin and inicio else 0.0,
        )
    for g in generaciones:
        t = turnos.get(g.get("traceId"))
        if t:
            t.costo += g.get("totalCost") or 0.0
            if g.get("model"):
                t.modelos.add(g["model"])
    for s in scores:
        sujeto = s.get("subject") or {}
        t = turnos.get(sujeto.get("id"))
        if t:
            t.scores[s["name"]] = s.get("value")
    # Solo turnos completos: los que la CLI/API/evals registraron con scores.
    return [t for t in turnos.values() if t.scores]


# ---------- Salida ----------

def _fmt(m: Metrica, v: float | None) -> str:
    if v is None:
        return "—"
    return {"pct": f"{v:.0%}", "seg": f"{v:.1f} s", "usd": f"{v:.4f}"}[m.formato]


def mostrar(metricas: list[Metrica], titulo: str, consola) -> None:
    from rich.table import Table

    tabla = Table(title=titulo, title_justify="left")
    for col in ("grupo", "métrica", "valor", "umbral", "", "n"):
        tabla.add_column(col)
    for m in metricas:
        signo = "≥" if m.mayor_es_mejor else "≤"
        umbral = "informativa" if m.umbral is None else f"{signo} {_fmt(m, m.umbral)}"
        if m.valor is None:
            estado = "[dim]sin datos[/]"
        elif m.umbral is None:
            estado = "[dim]—[/]"
        elif m.muestra_chica:
            estado = f"[yellow]muestra chica (<{MIN_MUESTRA})[/]"
        else:
            estado = "[green]✓[/]" if m.cumple else "[red]⚠[/]"
        tabla.add_row(m.grupo, m.nombre, _fmt(m, m.valor), umbral, estado, str(m.muestra))
    consola.print(tabla)
    alertas = [m for m in metricas if m.cumple is False]
    for m in alertas:
        consola.print(f"[red]⚠ {m.nombre}:[/] {m.si_falla}")
    if not alertas:
        consola.print("[green]Ninguna métrica con muestra suficiente está fuera del umbral.[/]")


def main() -> None:
    from dotenv import load_dotenv
    from rich.console import Console

    from agente_soporte.modelos import modelo_configurado

    load_dotenv()
    p = argparse.ArgumentParser(description="Métricas del agente desde Langfuse")
    p.add_argument("--dias", type=int, default=7)
    p.add_argument("--evals", action="store_true", help="analizar corridas de evals en vez de uso real")
    a = p.parse_args()
    consola = Console()
    if not os.getenv("LANGFUSE_PUBLIC_KEY"):
        consola.print("[red]Faltan las claves de Langfuse en el .env.[/]")
        raise SystemExit(1)
    from langfuse import get_client

    desde = datetime.now(timezone.utc) - timedelta(days=a.dias)
    turnos = [t for t in leer_turnos(get_client(), desde) if t.es_eval == a.evals]
    origen = "evals" if a.evals else "uso real"
    sesiones = len({t.sesion for t in turnos})
    mostrar(calcular(turnos, modelo_configurado(), evals=a.evals),
            f"Métricas · {origen} · últimos {a.dias} días · {len(turnos)} turnos en {sesiones} conversaciones",
            consola)


if __name__ == "__main__":
    main()
