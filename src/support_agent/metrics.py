"""Metrics report from what was recorded in Langfuse.

    make metrics                 (real usage, last 7 days)
    make metrics DAYS=1 EVALS=1  (eval runs)

What's read:
- Each turn is a trace with root "turn": latency, session, seller.
- Its generations: cost and model (if it's not the configured one, the fallback answered).
- Its scores: escalated, tool_errors, rule_rejections, no_text, cancellation,
  policy, eval_ok.
- Tool errors: technical = tool_errors − rule_rejections. A rule rejection
  (foreign order, cancelling a shipped one) is the agent working correctly:
  it's reported separately and doesn't alert.
- With fewer than MIN_SAMPLE cases, a metric doesn't alert: 1 case more or
  less moves the percentage a lot.
COMPLETE turns are counted (those with scores): the half of a turn that was
left waiting for a confirmation doesn't count as a separate turn.

The computation is a pure function (`compute`): tested without Langfuse.
The thresholds are the initial proposal; they're tuned with real data.
The report (labels and advice) is in Spanish: it's read by the operators.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from statistics import quantiles
from typing import Any, Callable

EVAL_PREFIX = "eval-"  # eval sessions start like this (evals/run.py)
MIN_SAMPLE = 20  # practical, not statistical: avoids conclusions from test data


@dataclass
class Turn:
    trace_id: str
    session: str | None
    seconds: float
    cost: float = 0.0
    models: set[str] = field(default_factory=set)
    scores: dict[str, Any] = field(default_factory=dict)

    @property
    def is_eval(self) -> bool:
        return (self.session or "").startswith(EVAL_PREFIX)


@dataclass(frozen=True)
class Metric:
    group: str
    name: str
    value: float | None  # None = no data to compute it
    fmt: str  # "pct", "sec", "usd"
    threshold: float | None  # None = informative: shown, doesn't alert
    higher_is_better: bool
    if_off: str  # what to do if it deviates
    sample: int = 0  # over how many cases it was computed

    @property
    def small_sample(self) -> bool:
        return self.value is not None and self.sample < MIN_SAMPLE

    @property
    def passes(self) -> bool | None:
        """None if there's no data, the sample is small or it's informative."""
        if self.value is None or self.threshold is None or self.small_sample:
            return None
        return self.value >= self.threshold if self.higher_is_better else self.value <= self.threshold


def _pct(part: int, total: int) -> float | None:
    return part / total if total else None


def _percentile(values: list[float], p: int) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return quantiles(values, n=100, method="inclusive")[p - 1]


def _technical(t: Turn) -> int:
    return int((t.scores.get("tool_errors") or 0) - (t.scores.get("rule_rejections") or 0))


def compute(turns: list[Turn], main_model: str, evals: bool = False) -> list[Metric]:
    n = len(turns)
    seconds = [t.seconds for t in turns]
    # Only turns recorded with the split (older ones don't have it).
    classified = [t for t in turns if "rule_rejections" in t.scores]
    with_technical_error = sum(1 for t in classified if _technical(t) > 0)
    with_rejection = sum(1 for t in classified if (t.scores.get("rule_rejections") or 0) > 0)
    fallback = sum(1 for t in turns if t.models - {main_model})
    escalated = sum(1 for t in turns if t.scores.get("escalated"))
    no_text = sum(1 for t in turns if t.scores.get("no_text"))
    searches = [t for t in turns if t.scores.get("policy")]
    not_found = sum(1 for t in searches if t.scores["policy"] == "not_found")
    cancellations = [t for t in turns if t.scores.get("cancellation")]
    rejected = sum(1 for t in cancellations if t.scores["cancellation"] == "rejected")
    eval_turns = [t for t in turns if "eval_ok" in t.scores]
    evals_ok = sum(1 for t in eval_turns if t.scores["eval_ok"])
    resolved = sum(1 for t in turns if not t.scores.get("escalated")
                   and not t.scores.get("no_text") and not _technical(t))

    M = Metric
    metrics = [
        # --- Technical ---
        M("técnica", "Latencia p50 por turno", _percentile(seconds, 50), "sec", 10, False,
          "Ver en Langfuse qué span pesa (LLM, tool, embeddings); bajar vueltas o probar otro modelo.", n),
        M("técnica", "Latencia p95 por turno", _percentile(seconds, 95), "sec", 30, False,
          "Colas del proveedor: activar respaldo antes (timeout más bajo) o pasar a un plan pago.", n),
        M("técnica", "Turnos con error técnico de tools", _pct(with_technical_error, len(classified)), "pct",
          0.02, False,
          "Filtrar en Langfuse: ¿marketplace o embeddings caídos (reintentos agotados) o argumentos mal armados por el modelo (prompt/schema)?",
          len(classified)),
        M("técnica", "Turnos atendidos por el respaldo", _pct(fallback, n), "pct", 0.10, False,
          "El modelo principal está inestable: revisar 503/timeouts; si sigue, cambiar el principal.", n),
        M("técnica", "Costo promedio por turno (USD)", sum(t.cost for t in turns) / n if n else None,
          "usd", 0.005, False,
          "Ver qué turnos cuestan más (historial largo, muchas vueltas): recortar historial o usar un modelo más chico.", n),
        # --- Agent behavior ---
        M("comportamiento", "Derivación a humano", _pct(escalated, n), "pct", 0.10, False,
          "Leer las sesiones derivadas: ¿falta una tool, una política o el modelo se traba en loops?", n),
        M("comportamiento", "Respuestas sin texto", _pct(no_text, n), "pct", 0.01, False,
          "Ver el motivo en el score (refusal, max_tokens): ajustar prompt o tope de tokens.", n),
        M("comportamiento", "Búsquedas de políticas sin respuesta", _pct(not_found, len(searches)), "pct",
          0.20, False,
          "Agrupar esas consultas: si se repite un tema, falta una política; si no, revisar el umbral del RAG.",
          len(searches)),
        M("comportamiento", "Turnos con rechazo por regla de negocio", _pct(with_rejection, len(classified)),
          "pct", None, False,
          "Informativa: el agente hizo bien en rechazar. Si sube, ver qué piden los vendedores (¿falta una función?).",
          len(classified)),
        M("comportamiento", "Cancelaciones rechazadas por el vendedor", _pct(rejected, len(cancellations)),
          "pct", 0.30, False,
          "Muchos rechazos = el agente propone cancelar lo que no le pidieron: revisar esas conversaciones y el prompt.",
          len(cancellations)) if not evals else None,  # in evals one case rejects on purpose
        M("comportamiento", "Evals OK", _pct(evals_ok, len(eval_turns)), "pct", 1.0, True,
          "El comentario del score eval_ok dice qué chequeo falló: es una regresión, no se despliega.", len(eval_turns)),
        # --- Business ---
        M("negocio", "Resueltos sin humano (aprox.)", _pct(resolved, n), "pct", 0.85, True,
          "Proxy: sin derivar, con texto y sin errores técnicos. Validarlo con feedback del vendedor (👍/👎) antes de usarlo como KPI.", n),
    ]
    return [x for x in metrics if x is not None]


# ---------- Reading from Langfuse ----------

def _all_pages(fetch: Callable[..., Any], **kw) -> list[dict]:
    """Walks the pages (cursor) of a public API endpoint."""
    rows, cursor = [], None
    while True:
        r = fetch(limit=100, cursor=cursor, **kw)
        rows += [x if isinstance(x, dict) else x.dict() for x in r.data]
        cursor = getattr(r.meta, "cursor", None)
        if not cursor or not r.data:
            return rows


def read_turns(client: Any, since: datetime) -> list[Turn]:
    api = client.api
    roots = _all_pages(api.observations.get_many, is_root_observation=True, name="turn",
                       from_start_time=since, fields="core,basic")
    generations = _all_pages(api.observations.get_many, type="GENERATION",
                             from_start_time=since, fields="core,basic,usage,cost,model")
    scores = _all_pages(api.scores.get_many, from_timestamp=since, fields="core,subject")

    turns: dict[str, Turn] = {}
    for r in roots:
        end, start = r.get("endTime"), r.get("startTime")
        turns[r["traceId"]] = Turn(
            r["traceId"], r.get("sessionId"),
            (end - start).total_seconds() if end and start else 0.0,
        )
    for g in generations:
        t = turns.get(g.get("traceId"))
        if t:
            t.cost += g.get("totalCost") or 0.0
            if g.get("model"):
                t.models.add(g["model"])
    for s in scores:
        subject = s.get("subject") or {}
        t = turns.get(subject.get("id"))
        if t:
            t.scores[s["name"]] = s.get("value")
    # Only complete turns: those the CLI/API/evals recorded with scores.
    return [t for t in turns.values() if t.scores]


# ---------- Output ----------

def _fmt(m: Metric, v: float | None) -> str:
    if v is None:
        return "—"
    return {"pct": f"{v:.0%}", "sec": f"{v:.1f} s", "usd": f"{v:.4f}"}[m.fmt]


def show(metrics: list[Metric], title: str, console) -> None:
    from rich.table import Table

    table = Table(title=title, title_justify="left")
    for col in ("grupo", "métrica", "valor", "umbral", "", "n"):
        table.add_column(col)
    for m in metrics:
        sign = "≥" if m.higher_is_better else "≤"
        threshold = "informativa" if m.threshold is None else f"{sign} {_fmt(m, m.threshold)}"
        if m.value is None:
            status = "[dim]sin datos[/]"
        elif m.threshold is None:
            status = "[dim]—[/]"
        elif m.small_sample:
            status = f"[yellow]muestra chica (<{MIN_SAMPLE})[/]"
        else:
            status = "[green]✓[/]" if m.passes else "[red]⚠[/]"
        table.add_row(m.group, m.name, _fmt(m, m.value), threshold, status, str(m.sample))
    console.print(table)
    alerts = [m for m in metrics if m.passes is False]
    for m in alerts:
        console.print(f"[red]⚠ {m.name}:[/] {m.if_off}")
    if not alerts:
        console.print("[green]Ninguna métrica con muestra suficiente está fuera del umbral.[/]")


def main() -> None:
    from dotenv import load_dotenv
    from rich.console import Console

    from support_agent.models import configured_model

    load_dotenv()
    p = argparse.ArgumentParser(description="Métricas del agente desde Langfuse")
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--evals", action="store_true", help="analizar corridas de evals en vez de uso real")
    a = p.parse_args()
    console = Console()
    if not os.getenv("LANGFUSE_PUBLIC_KEY"):
        console.print("[red]Faltan las claves de Langfuse en el .env.[/]")
        raise SystemExit(1)
    from langfuse import get_client

    since = datetime.now(timezone.utc) - timedelta(days=a.days)
    turns = [t for t in read_turns(get_client(), since) if t.is_eval == a.evals]
    source = "evals" if a.evals else "uso real"
    sessions = len({t.session for t in turns})
    show(compute(turns, configured_model(), evals=a.evals),
         f"Métricas · {source} · últimos {a.days} días · {len(turns)} turnos en {sessions} conversaciones",
         console)


if __name__ == "__main__":
    main()
