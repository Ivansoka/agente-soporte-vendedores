"""La CLI de punta a punta con el modelo falso y entradas guionadas."""

from io import StringIO

from rich.console import Console

from agente_soporte.cli import CLI, costo_usd
from agente_soporte.dominio import EstadoOrden
from agente_soporte.grafo import Agente
from agente_soporte.marketplace import MarketplaceSimulado
from tests.fakes import ModeloFalso, pide, responde


def correr(guion_modelo, entradas, mp=None):
    mp = mp or MarketplaceSimulado(dormir=lambda s: None)
    agente = Agente(ModeloFalso(messages=iter(guion_modelo)), mp)
    salida = StringIO()
    consola = Console(file=salida, width=100, color_system=None)
    pendientes = iter(entradas)
    CLI(agente, "S-100", consola, leer=lambda _: next(pendientes),
        modelo="claude-haiku-5-5").correr()
    return salida.getvalue(), mp


def test_consulta_muestra_tool_y_respuesta():
    out, _ = correr(
        [pide("consultar_orden", order_id="1043"), responde("La 1043 está pagada.")],
        ["¿qué pasa con la 1043?", "/salir"],
    )
    assert "🔧 consultar_orden" in out and "order_id='1043'" in out
    assert "La 1043 está pagada." in out


def test_cancelacion_con_confirmacion():
    out, mp = correr(
        [pide("cancelar_orden", order_id="1043", motivo="arrepentido"), responde("Cancelada.")],
        ["cancelá la 1043", "quizás", "s", "/salir"],  # "quizás" se ignora y vuelve a preguntar
    )
    assert "confirmar cancelación" in out and "Cancelada." in out
    assert out.count("🔧 cancelar_orden") == 1  # no se repite tras el resume
    assert mp.obtener_orden("S-100", "1043").estado == EstadoOrden.CANCELLED


def test_error_inesperado_no_cierra_la_cli():
    # El guion se agota: el modelo falso falla → la CLI muestra el error y sigue.
    out, _ = correr([], ["hola", "/salir"])
    assert "Hubo un problema" in out and "Chau." in out


def test_ctrl_c_a_mitad_de_turno_arranca_conversacion_limpia():
    class AgenteQueSeCorta:
        def run_turn(self, *a):
            raise KeyboardInterrupt

    salida = StringIO()
    entradas = iter(["hola", "/salir"])
    cli = CLI(AgenteQueSeCorta(), "S-100", Console(file=salida, color_system=None),
              leer=lambda _: next(entradas))
    thread_inicial = cli.thread_id
    cli.correr()
    out = salida.getvalue()
    assert "Respuesta cancelada" in out and "Chau." in out
    assert cli.thread_id != thread_inicial


def test_costo_por_modelo():
    tokens = {"input_tokens": 1_000_000, "output_tokens": 1_000_000}
    assert costo_usd("claude-opus-5-5", tokens) == 24.0
    assert costo_usd("modelo-desconocido", tokens) is None


def test_la_cli_registra_cada_turno_en_el_observador():
    class Observador:
        def __init__(self):
            self.registros = []

        def registrar(self, resultado, confirmacion):
            self.registros.append((resultado.texto, confirmacion))

    obs = Observador()
    mp = MarketplaceSimulado(dormir=lambda s: None)
    guion = [pide("cancelar_orden", order_id="1043", motivo="x"), responde("Cancelada."),
             responde("Hola.")]
    agente = Agente(ModeloFalso(messages=iter(guion)), mp)
    entradas = iter(["cancelá la 1043", "s", "hola", "/salir"])
    CLI(agente, "S-100", Console(file=StringIO(), color_system=None),
        leer=lambda _: next(entradas), observador=obs).correr()
    assert obs.registros == [("Cancelada.", "s"), ("Hola.", None)]
