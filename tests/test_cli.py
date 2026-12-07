"""The CLI end to end with the fake model and scripted inputs."""

from io import StringIO

from rich.console import Console

from support_agent.cli import CLI
from support_agent.domain import OrderStatus
from support_agent.graph import Agent
from support_agent.marketplace import SimulatedMarketplace
from tests.fakes import FakeModel, calls, replies


def run(model_script, inputs, mp=None):
    mp = mp or SimulatedMarketplace(sleep=lambda s: None)
    agent = Agent(FakeModel(messages=iter(model_script)), mp)
    output = StringIO()
    console = Console(file=output, width=100, color_system=None)
    pending = iter(inputs)
    CLI(agent, "S-100", console, read=lambda _: next(pending),
        model="claude-haiku-5-5").run()
    return output.getvalue(), mp


def test_lookup_shows_tool_and_reply():
    out, _ = run(
        [calls("consultar_orden", order_id="1043"), replies("La 1043 está pagada.")],
        ["¿qué pasa con la 1043?", "/salir"],
    )
    assert "🔧 consultar_orden" in out and "order_id='1043'" in out
    assert "La 1043 está pagada." in out


def test_cancellation_with_confirmation():
    out, mp = run(
        [calls("cancelar_orden", order_id="1043", motivo="arrepentido"), replies("Cancelada.")],
        ["cancelá la 1043", "quizás", "s", "/salir"],  # "quizás" is ignored and it asks again
    )
    assert "confirmar cancelación" in out and "Cancelada." in out
    assert "arrepentido" in out  # the reason is shown to the seller
    assert out.count("🔧 cancelar_orden") == 1  # not repeated after the resume
    assert mp.get_order("S-100", "1043").status == OrderStatus.CANCELLED


def test_unexpected_error_does_not_close_the_cli():
    # The script runs out: the fake model fails → the CLI shows the error and goes on.
    out, _ = run([], ["hola", "/salir"])
    assert "Hubo un problema" in out and "Chau." in out


def test_ctrl_c_mid_turn_starts_a_clean_conversation():
    class InterruptedAgent:
        def run_turn(self, *a):
            raise KeyboardInterrupt

    output = StringIO()
    inputs = iter(["hola", "/salir"])
    cli = CLI(InterruptedAgent(), "S-100", Console(file=output, color_system=None),
              read=lambda _: next(inputs))
    initial_thread = cli.thread_id
    cli.run()
    out = output.getvalue()
    assert "Respuesta cancelada" in out and "Chau." in out
    assert cli.thread_id != initial_thread


def test_the_cli_records_every_turn_in_the_observer():
    class Observer:
        def __init__(self):
            self.records = []

        def record(self, result, confirmation):
            self.records.append((result.text, confirmation))

    obs = Observer()
    mp = SimulatedMarketplace(sleep=lambda s: None)
    script = [calls("cancelar_orden", order_id="1043", motivo="x"), replies("Cancelada."),
              replies("Hola.")]
    agent = Agent(FakeModel(messages=iter(script)), mp)
    inputs = iter(["cancelá la 1043", "s", "hola", "/salir"])
    CLI(agent, "S-100", Console(file=StringIO(), color_system=None),
        read=lambda _: next(inputs), observer=obs).run()
    assert obs.records == [("Cancelada.", "s"), ("Hola.", None)]
