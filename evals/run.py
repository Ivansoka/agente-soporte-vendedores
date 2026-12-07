"""Runs the evals against the LLM configured in MODEL.

    docker compose run --rm agent python -m evals.run [case_name ...]

Each case uses a new marketplace (starts from the JSON) and a new
conversation. If Langfuse is configured, traces get the "eval" tag.
Exits with code 1 if any check fails (useful for CI).
"""

from __future__ import annotations

import sys
import time
import uuid
from dataclasses import dataclass

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from evals.cases import CASES, Case, Run
from support_agent.graph import Agent, PendingConfirmation
from support_agent.marketplace import SimulatedMarketplace


@dataclass
class CaseResult:
    case: str
    checks: list[tuple[str, bool]]
    seconds: float
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and all(ok for _, ok in self.checks)


def run_case(case: Case, make_agent, obs=None, max_confirmations: int = 3) -> CaseResult:
    """obs (optional): Observability. Records the agent's scores and eval_ok."""
    result = _run(case, make_agent, max_confirmations, obs)
    if obs:
        failed = [n for n, ok in result.checks if not ok]
        comment = result.error or ("failed: " + "; ".join(failed) if failed else "ok")
        obs.record_eval(result.ok, comment)
    return result


def _run(case: Case, make_agent, max_confirmations: int, obs) -> CaseResult:
    mp = SimulatedMarketplace()
    agent: Agent = make_agent(mp, ["eval", f"eval:{case.name}", *case.tags])
    thread = f"eval-{case.name}-{uuid.uuid4().hex[:6]}"
    start = time.perf_counter()
    try:
        r = agent.run_turn(case.seller, thread, case.message)
        confirmations = 0
        while isinstance(r, PendingConfirmation) and confirmations < max_confirmations:
            confirmations += 1
            r = agent.resume(case.seller, thread, case.confirm)
        if isinstance(r, PendingConfirmation):
            raise RuntimeError("asked for confirmation too many times")
    except Exception as e:  # noqa: BLE001 — a failing case doesn't stop the run
        return CaseResult(case.name, [], time.perf_counter() - start, f"{type(e).__name__}: {e}")
    if obs:
        obs.record(r, case.confirm if confirmations else None)
    run = Run(r.text, [t["name"] for t in r.tools], confirmations, mp)
    checks = [(name, bool(f(run))) for name, f in case.checks]
    return CaseResult(case.name, checks, time.perf_counter() - start)


def main() -> None:
    load_dotenv()
    from support_agent.models import create_embeddings, create_model
    from support_agent.observability import Observability
    from support_agent.policies import EmbeddingPolicyRetriever

    model, _ = create_model()
    embeddings = create_embeddings()
    policies = EmbeddingPolicyRetriever(embeddings) if embeddings else None  # shared index
    obs = Observability.from_env()
    callbacks = obs.callbacks if obs else []

    def make_agent(mp, tags):
        return Agent(model, mp, callbacks=callbacks, tags=tags, policies=policies)

    selected = set(sys.argv[1:])
    cases = [c for c in CASES if not selected or c.name in selected]
    console = Console()
    results = []
    for case in cases:
        console.print(f"[dim]→ {case.name}…[/]")
        results.append(run_case(case, make_agent, obs))
    if obs:
        obs.close()

    table = Table(title="Evals")
    for col in ("caso", "resultado", "chequeos", "tiempo"):
        table.add_column(col)
    for r in results:
        detail = r.error or "\n".join(f"{'✓' if ok else '✗'} {n}" for n, ok in r.checks)
        table.add_row(r.case, "[green]OK[/]" if r.ok else "[red]FALLA[/]", detail, f"{r.seconds:.1f} s")
    console.print(table)
    passed = sum(r.ok for r in results)
    console.print(f"[bold]{passed}/{len(results)} casos OK[/]")
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()
