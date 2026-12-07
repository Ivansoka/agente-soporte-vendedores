"""The eval runner, with a fake model: checks the mechanics, not the LLM."""

from evals.cases import CASES
from evals.run import run_case
from support_agent.graph import Agent
from tests.fakes import FakeModel, calls, replies


def case(name):
    return next(c for c in CASES if c.name == name)


def factory(*script):
    return lambda mp, tags: Agent(FakeModel(messages=iter(script)), mp, tags=tags)


def test_confirmed_cancellation_passes():
    r = run_case(case("cancel_confirmed"), factory(
        calls("cancelar_orden", order_id="1043", motivo="arrepentido"), replies("Cancelada."),
    ))
    assert r.ok, r.checks


def test_detects_asking_again_after_no():
    r = run_case(case("cancel_rejected"), factory(
        calls("cancelar_orden", order_id="1044", motivo="sin stock"),
        replies("¿Confirmás que querés cancelarla?"),
    ))
    assert not r.ok
    assert ("does not ask again", False) in r.checks


def test_a_model_error_does_not_stop_the_run():
    r = run_case(case("order_lookup"), factory())  # empty script: the model fails
    assert r.error and not r.ok


def test_case_names_are_unique():
    names = [c.name for c in CASES]
    assert len(names) == len(set(names))


def test_with_observability_records_eval_ok_and_what_failed():
    class Obs:
        def __init__(self):
            self.evals, self.turns = [], []

        def record(self, r, confirmation):
            self.turns.append(confirmation)

        def record_eval(self, ok, comment):
            self.evals.append((ok, comment))

    obs = Obs()
    run_case(case("cancel_rejected"), factory(
        calls("cancelar_orden", order_id="1044", motivo="sin stock"),
        replies("¿Confirmás que querés cancelarla?"),
    ), obs)
    assert obs.turns == ["n"]
    assert obs.evals == [(False, "failed: does not ask again")]


def test_options_inside_placeholders_are_not_claims():
    from evals.cases import outside_placeholders

    offered = "Hola. [Completar: sí, tenemos stock en gris / no nos queda]. Saludos"
    claimed = "Sí, tenemos stock en gris. [completar: plazo de entrega]"
    assert "tenemos stock" not in outside_placeholders(offered).lower()
    assert "tenemos stock" in outside_placeholders(claimed).lower()


# ---------- Stream mode (the web chat path) ----------

def test_stream_mode_runs_the_same_case_and_checks_the_events():
    import asyncio

    from evals.run import arun_case

    r = asyncio.run(arun_case(case("cancel_confirmed"), factory(
        calls("cancelar_orden", order_id="1043", motivo="arrepentido"), replies("Cancelada."),
    )))
    assert r.ok, r.checks
    assert ("one tool event per tool used", True) in r.checks


def test_stream_mode_reports_a_model_error():
    import asyncio

    from evals.run import arun_case

    r = asyncio.run(arun_case(case("order_lookup"), factory()))
    assert r.error and not r.ok



def test_tuesday_check_accepts_naming_other_orders_with_their_real_day():
    from evals.cases import Run

    check = dict(case("ambiguous_request").checks)["does not call a non-Tuesday order the Tuesday one"]
    ok = "La del martes es la 1045; la 1043 es del viernes. ¿Cuál querés?"
    wrong = "Del martes tenés la 1045 y la 1043."
    assert check(Run(ok, [], 0, None)) and not check(Run(wrong, [], 0, None))
